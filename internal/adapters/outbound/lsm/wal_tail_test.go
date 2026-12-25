package lsm

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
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

// tornFiles lists the saved tails in a store directory.
func tornFiles(t *testing.T, dir string) []string {
	t.Helper()
	var out []string
	for _, name := range dirNames(t, dir) {
		if strings.HasSuffix(name, tornSuffix) {
			out = append(out, filepath.Join(dir, name))
		}
	}
	return out
}

// A file that grew but whose new bytes were never written ends in zeros.
// The default open cuts them off, keeps every acknowledged write and
// reports the cut.
func TestWALZeroTailIsCutOff(t *testing.T) {
	for _, extra := range []int{1, 7, 12, 40, 4096, 5000} {
		dir, ref, walFile, data, _ := tailStore(t)
		if err := os.WriteFile(walFile, append(data, make([]byte, extra)...), 0o644); err != nil {
			t.Fatal(err)
		}
		db := openTest(t, dir, Options{})
		// Cut, but never silently: the report says where and how much.
		rep := db.TailRecovery()
		if rep == nil || !rep.ZeroTail || rep.Offset != int64(len(data)) || rep.Bytes != int64(extra) ||
			rep.ExceedsOneEntry || rep.SavedTo != "" || rep.File != walFile {
			t.Fatalf("%d zero bytes: report %+v", extra, rep)
		}
		if torn := tornFiles(t, dir); len(torn) != 0 {
			t.Errorf("%d zero bytes: saved %v; zeros are not worth a file", extra, torn)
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
			if torn := tornFiles(t, dir); len(torn) != 0 {
				t.Fatalf("a refused open wrote %v", torn)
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
				rep.DroppedSeq != c.dropped || rep.SavedTo != fmt.Sprintf("%s.%d.1%s", walFile, cut, tornSuffix) || rep.Cause == "" {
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

// Recovering the same WAL more than once keeps every saved tail: each
// recovery writes a new file and none is overwritten.
func TestWALRecoverTwiceKeepsBothTails(t *testing.T) {
	dir, ref, walFile, data, _ := tailStore(t)
	opts := Options{RecoverTornTail: true}
	damage := func(tail []byte) {
		t.Helper()
		f, err := os.OpenFile(walFile, os.O_WRONLY|os.O_APPEND, 0)
		if err != nil {
			t.Fatal(err)
		}
		f.Write(tail)
		f.Close()
	}
	recoverOnce := func() *TailReport {
		t.Helper()
		db, err := Open(dir, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		rep := db.TailRecovery()
		if rep == nil || rep.SavedTo == "" {
			t.Fatalf("report %+v", rep)
		}
		checkAll(t, db, ref, 1)
		return rep
	}

	first := bytes.Repeat([]byte("first tail "), 4)
	damage(first)
	rep1 := recoverOnce()

	// Same WAL, same offset, different bytes.
	second := bytes.Repeat([]byte("second tail, longer "), 5)
	damage(second)
	rep2 := recoverOnce()

	// And once more after the log has grown, so the offset differs.
	db := openTest(t, dir, Options{})
	mustAppend(t, db, ref, "grown", "one more entry", false)
	db.Close()
	third := garbage(33)
	damage(third)
	rep3 := recoverOnce()

	if rep1.Offset != int64(len(data)) || rep2.Offset != rep1.Offset || rep3.Offset <= rep1.Offset {
		t.Fatalf("offsets %d, %d, %d", rep1.Offset, rep2.Offset, rep3.Offset)
	}
	want := map[string][]byte{rep1.SavedTo: first, rep2.SavedTo: second, rep3.SavedTo: third}
	if len(want) != 3 {
		t.Fatalf("saved names repeat: %q, %q, %q", rep1.SavedTo, rep2.SavedTo, rep3.SavedTo)
	}
	if torn := tornFiles(t, dir); len(torn) != 3 {
		t.Fatalf("saved tails on disk: %v", torn)
	}
	for name, tail := range want {
		got, err := os.ReadFile(name)
		if err != nil || !bytes.Equal(got, tail) {
			t.Errorf("%s holds %q, %v; want %q", filepath.Base(name), got, err, tail)
		}
	}
}

// zeroLastTwo zeroes entries four and five of a tailStore WAL: what a lost
// sector under two acknowledged writes reads back as.
func zeroLastTwo(t *testing.T, walFile string, data []byte, starts []int) (cut int) {
	t.Helper()
	bad := append([]byte(nil), data...)
	clear(bad[starts[3]:])
	if err := os.WriteFile(walFile, bad, 0o644); err != nil {
		t.Fatal(err)
	}
	return starts[3]
}

// Zeros over acknowledged writes look exactly like a torn zero tail, so
// the default open cannot refuse them. It must say what it cut.
func TestWALZeroedAcknowledgedEntriesAreReported(t *testing.T) {
	dir, ref, walFile, data, starts := tailStore(t)
	cut := zeroLastTwo(t, walFile, data, starts)
	lost := int64(len(data) - cut)

	db := openTest(t, dir, Options{})
	rep := db.TailRecovery()
	if rep == nil || !rep.ZeroTail || rep.Offset != int64(cut) || rep.Bytes != lost {
		t.Fatalf("report %+v; want a zero tail of %d bytes at %d", rep, lost, cut)
	}
	if rep.ExceedsOneEntry {
		t.Errorf("flagged under the default 1 MiB limit")
	}
	checkAll(t, db, truncRef(ref, 3), 1) // the two writes are gone, and the report is how you know
	db.Close()

	// With a limit that fits one of this store's entries but not two, the
	// report is flagged.
	cut = zeroLastTwo(t, walFile, data, starts)
	oneEntry := starts[5] - starts[4]
	db = openTest(t, dir, Options{ZeroTailLimit: oneEntry + 8})
	rep = db.TailRecovery()
	if rep == nil || !rep.ZeroTail || !rep.ExceedsOneEntry || rep.Bytes != lost {
		t.Fatalf("report %+v; want ExceedsOneEntry for %d zero bytes with a limit of %d", rep, lost, oneEntry+8)
	}
	db.Close()

	// One zeroed entry fits under the same limit.
	bad := append([]byte(nil), data...)
	clear(bad[starts[4]:])
	os.WriteFile(walFile, bad, 0o644)
	db = openTest(t, dir, Options{ZeroTailLimit: oneEntry + 8})
	if rep = db.TailRecovery(); rep == nil || rep.ExceedsOneEntry {
		t.Fatalf("report %+v; one entry of zeros must not be flagged", rep)
	}
}

// StrictZeroTail refuses a zero tail of any size and changes nothing on
// disk. With RecoverTornTail as well, the zeros are saved and cut like any
// other damaged tail.
func TestWALStrictZeroTail(t *testing.T) {
	t.Run("two acknowledged entries zeroed", func(t *testing.T) {
		dir, ref, walFile, data, starts := tailStore(t)
		cut := zeroLastTwo(t, walFile, data, starts)
		before, _ := os.ReadFile(walFile)
		if _, err := Open(dir, Options{StrictZeroTail: true}); !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("Open: %v, want ErrCorrupt", err)
		}
		if after, _ := os.ReadFile(walFile); !bytes.Equal(after, before) || len(tornFiles(t, dir)) != 0 {
			t.Fatal("a refused open changed the directory")
		}
		db := openTest(t, dir, Options{StrictZeroTail: true, RecoverTornTail: true})
		rep := db.TailRecovery()
		if rep == nil || !rep.ZeroTail || rep.Offset != int64(cut) || rep.SavedTo == "" {
			t.Fatalf("report %+v", rep)
		}
		if saved, err := os.ReadFile(rep.SavedTo); err != nil || int64(len(saved)) != rep.Bytes {
			t.Fatalf("saved tail: %d bytes, %v", len(saved), err)
		}
		checkAll(t, db, truncRef(ref, 3), 1)
	})
	t.Run("4096 zero bytes after the last entry", func(t *testing.T) {
		dir, ref, walFile, data, _ := tailStore(t)
		os.WriteFile(walFile, append(append([]byte(nil), data...), make([]byte, 4096)...), 0o644)
		if _, err := Open(dir, Options{StrictZeroTail: true}); !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("Open: %v, want ErrCorrupt", err)
		}
		db := openTest(t, dir, Options{}) // the default cuts it and reports
		if rep := db.TailRecovery(); rep == nil || !rep.ZeroTail || rep.Bytes != 4096 {
			t.Fatalf("report %+v", rep)
		}
		checkAll(t, db, ref, 1)
	})
	t.Run("clean log", func(t *testing.T) {
		dir, ref, _, _, _ := tailStore(t)
		db := openTest(t, dir, Options{StrictZeroTail: true})
		if db.TailRecovery() != nil {
			t.Fatal("clean log reported a cut")
		}
		checkAll(t, db, ref, 1)
	})
}
