package lsm

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// tailStore builds a store with five acknowledged writes in the WAL, closes
// it and returns the WAL path, its bytes and where each entry starts.
func tailStore(t *testing.T) (dir string, ref *refLog, walFile string, data []byte, starts []int) {
	t.Helper()
	dir = t.TempDir()
	ref = &refLog{}
	db := openTest(t, dir, Options{})
	starts = []int{walHeaderLen}
	for i := 0; i < 5; i++ {
		mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i%3)), strings.Repeat("t", 50+i), false)
		st, err := os.Stat(walPath(dir, 1))
		if err != nil {
			t.Fatal(err)
		}
		starts = append(starts, int(st.Size()))
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	walFile = walPath(dir, 1)
	data, err := os.ReadFile(walFile)
	if err != nil {
		t.Fatal(err)
	}
	return dir, ref, walFile, data, starts
}

func garbage(n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(i*37 + 11)
	}
	return b
}

// truncRef returns the reference cut back to its first n writes.
func truncRef(ref *refLog, n int) *refLog {
	return &refLog{recs: append([]domain.Record(nil), ref.recs[:n]...)}
}

// A file that grew but whose new bytes were never written ends in zeros.
// The default open cuts them off and keeps every acknowledged write.
func TestWALZeroTailIsCutOff(t *testing.T) {
	for _, extra := range []int{1, 7, 12, 40, 5000} {
		dir, ref, walFile, data, _ := tailStore(t)
		if err := os.WriteFile(walFile, append(data, make([]byte, extra)...), 0o644); err != nil {
			t.Fatal(err)
		}
		db := openTest(t, dir, Options{})
		if db.TailRecovery() != nil {
			t.Errorf("%d zero bytes: reported as a recovery", extra)
		}
		checkAll(t, db, ref, 1)
		if st, _ := os.Stat(walFile); st.Size() != int64(len(data)) {
			t.Errorf("%d zero bytes: wal is %d bytes after open, want %d", extra, st.Size(), len(data))
		}
		mustAppend(t, db, ref, "after", "the zeros", false)
		db.Close()
		db = openTest(t, dir, Options{})
		checkAll(t, db, ref, 1)
	}
}

// tailCase damages the WAL of a tailStore. kept is how many of the five
// writes survive a recovery; -1 means even RecoverTornTail must refuse.
type tailCase struct {
	name    string
	damage  func(data []byte, starts []int) []byte
	kept    int
	dropped uint64 // DroppedSeq the report must carry
}

func tailCases() []tailCase {
	return []tailCase{
		{
			// The file grew by 40 bytes of something that is not zeros.
			name: "garbage after the last entry", kept: 5,
			damage: func(d []byte, _ []int) []byte { return append(d, garbage(40)...) },
		},
		{
			// The last entry's header is on disk but its payload is zeros.
			name: "last payload zeroed", kept: 4,
			damage: func(d []byte, s []int) []byte {
				clear(d[s[4]+walEntryHeaderLen:])
				return d
			},
		},
		{
			// One flipped bit in the last entry's text: the entry still
			// decodes, so the report can name its sequence.
			name: "bit flip in the last entry", kept: 4, dropped: 5,
			damage: func(d []byte, _ []int) []byte {
				d[len(d)-3] ^= 0x08
				return d
			},
		},
		{
			name: "last entry replaced by garbage", kept: 4,
			damage: func(d []byte, s []int) []byte { return append(d[:s[4]], garbage(len(d)-s[4])...) },
		},
		{
			name: "last two entries replaced by garbage", kept: 3,
			damage: func(d []byte, s []int) []byte { return append(d[:s[3]], garbage(len(d)-s[3])...) },
		},
		{
			// Entries four and five are intact after the hole, so this is
			// not a tail. Cutting here would drop two good writes.
			name: "middle entry zeroed", kept: -1,
			damage: func(d []byte, s []int) []byte {
				clear(d[s[2]:s[3]])
				return d
			},
		},
		{
			name: "bit flip in a middle entry", kept: -1,
			damage: func(d []byte, s []int) []byte {
				d[s[1]+walEntryHeaderLen+5] ^= 0x01
				return d
			},
		},
		{
			name: "zeroed region across two middle entries", kept: -1,
			damage: func(d []byte, s []int) []byte {
				clear(d[s[1]+20 : s[3]-4])
				return d
			},
		},
	}
}

// The default open refuses every shape of damage that is not a torn or
// all-zero tail.
func TestWALBadTailIsRefusedByDefault(t *testing.T) {
	for _, c := range tailCases() {
		t.Run(c.name, func(t *testing.T) {
			dir, _, walFile, data, starts := tailStore(t)
			bad := c.damage(append([]byte(nil), data...), starts)
			if err := os.WriteFile(walFile, bad, 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("Open: %v, want ErrCorrupt", err)
			}
			after, _ := os.ReadFile(walFile)
			if !bytes.Equal(after, bad) {
				t.Fatal("a refused open changed the wal")
			}
			if _, err := os.Stat(walFile + tornSuffix); !os.IsNotExist(err) {
				t.Fatal("a refused open wrote a .torn file")
			}
		})
	}
}

// With RecoverTornTail the damaged tail is saved, cut off and reported, and
// every write before it is kept. Damage that has intact entries after it is
// still refused.
func TestWALRecoverTornTail(t *testing.T) {
	for _, c := range tailCases() {
		t.Run(c.name, func(t *testing.T) {
			dir, ref, walFile, data, starts := tailStore(t)
			bad := c.damage(append([]byte(nil), data...), starts)
			if err := os.WriteFile(walFile, bad, 0o644); err != nil {
				t.Fatal(err)
			}
			db, err := Open(dir, Options{RecoverTornTail: true})
			if c.kept < 0 {
				if !errors.Is(err, domain.ErrCorrupt) {
					t.Fatalf("Open: %v, want ErrCorrupt even with RecoverTornTail", err)
				}
				if after, _ := os.ReadFile(walFile); !bytes.Equal(after, bad) {
					t.Fatal("a refused open changed the wal")
				}
				return
			}
			if err != nil {
				t.Fatalf("Open with RecoverTornTail: %v", err)
			}
			defer func() { db.Close() }()
			rep := db.TailRecovery()
			if rep == nil {
				t.Fatal("no report")
			}
			cut := starts[c.kept]
			if rep.File != walFile || rep.Offset != int64(cut) || rep.Bytes != int64(len(bad)-cut) ||
				rep.DroppedSeq != c.dropped || rep.SavedTo != walFile+tornSuffix || rep.Cause == "" {
				t.Fatalf("report %+v; want offset %d, %d bytes, dropped seq %d", *rep, cut, len(bad)-cut, c.dropped)
			}
			saved, err := os.ReadFile(rep.SavedTo)
			if err != nil || !bytes.Equal(saved, bad[cut:]) {
				t.Fatalf("saved tail does not hold the removed bytes: %v", err)
			}
			ref = truncRef(ref, c.kept)
			checkAll(t, db, ref, 1)

			// The store carries on, and the next open is clean and strict.
			mustAppend(t, db, ref, "after", "recovery", false)
			db.Close()
			db = openTest(t, dir, Options{})
			if db.TailRecovery() != nil {
				t.Error("second open reported a recovery")
			}
			checkAll(t, db, ref, 1)
			if _, err := os.Stat(rep.SavedTo); err != nil {
				t.Errorf("the saved tail was removed by a later open: %v", err)
			}
		})
	}
}

// RecoverTornTail changes nothing for a healthy log.
func TestWALRecoverTornTailOnCleanLog(t *testing.T) {
	dir, ref, _, _, _ := tailStore(t)
	db := openTest(t, dir, Options{RecoverTornTail: true})
	if db.TailRecovery() != nil {
		t.Fatal("clean log reported a recovery")
	}
	checkAll(t, db, ref, 1)
}
