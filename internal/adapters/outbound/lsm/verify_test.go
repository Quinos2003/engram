package lsm

import (
	"errors"
	"os"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func TestVerifyCleanStore(t *testing.T) {
	dir, ref := corruptStore(t)
	db := openTest(t, dir, Options{CompactAt: -1, VerifyOnOpen: true})
	if err := db.Verify(bg); err != nil {
		t.Fatalf("Verify on a clean store: %v", err)
	}
	mustAppend(t, db, ref, "more", "in the memtable", false)
	if err := db.Verify(bg); err != nil {
		t.Fatalf("Verify after an append: %v", err)
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	if err := db.Verify(bg); err != nil {
		t.Fatalf("Verify after a merge: %v", err)
	}
	db.Close()
	if err := db.Verify(bg); !errors.Is(err, ErrClosed) {
		t.Fatalf("Verify after Close: %v", err)
	}
}

// Every flipped byte in a table is found by Verify, and by Open when
// VerifyOnOpen is set, including in blocks no read has touched.
func TestVerifyFindsEveryTableFlip(t *testing.T) {
	dir, _ := corruptStore(t)
	for _, path := range liveFiles(t, dir, tableSuffix) {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		plainOpenOK := 0
		for i := 0; i < len(data); i += 3 {
			bad := append([]byte(nil), data...)
			bad[i] ^= 0x02
			if err := os.WriteFile(path, bad, 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := Open(dir, Options{CompactAt: -1, VerifyOnOpen: true}); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("byte %d of %d: Open with VerifyOnOpen: %v, want ErrCorrupt", i, len(data), err)
			}
			db, err := Open(dir, Options{CompactAt: -1})
			if err != nil {
				continue // damage outside the data blocks: plain Open sees it too
			}
			plainOpenOK++
			if err := db.Verify(bg); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("byte %d of %d: Verify: %v, want ErrCorrupt", i, len(data), err)
			}
			db.Close()
		}
		if plainOpenOK == 0 {
			t.Fatal("no flip landed in a data block")
		}
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	db := openTest(t, dir, Options{CompactAt: -1, VerifyOnOpen: true})
	if err := db.Verify(bg); err != nil {
		t.Fatalf("restored store: %v", err)
	}
}

// Verify re-reads the WAL from disk, so it finds damage that happened
// after the store was opened.
func TestVerifyFindsWALDamage(t *testing.T) {
	dir, _ := corruptStore(t)
	db := openTest(t, dir, Options{CompactAt: -1})
	path := liveFiles(t, dir, walSuffix)[0]
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{3, walHeaderLen + 2, len(data) / 2, len(data) - 1} {
		bad := append([]byte(nil), data...)
		bad[i] ^= 0x02
		os.WriteFile(path, bad, 0o644)
		if err := db.Verify(bg); !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("flip at byte %d: Verify: %v, want ErrCorrupt", i, err)
		}
	}
	os.WriteFile(path, data[:len(data)-5], 0o644) // an acknowledged entry cut short
	if err := db.Verify(bg); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("short wal: Verify: %v, want ErrCorrupt", err)
	}
	os.WriteFile(path, data, 0o644)
	if err := db.Verify(bg); err != nil {
		t.Fatalf("restored wal: %v", err)
	}
}

// A store that refused a write is not corrupt, even with a partial entry at
// the end of its WAL.
func TestVerifyAfterWriteError(t *testing.T) {
	fsys := newFaultFS(1)
	db := openTest(t, t.TempDir(), Options{FS: fsys})
	if _, err := db.Append(bg, "a", "one", false); err != nil {
		t.Fatal(err)
	}
	fsys.failOp = func(op fsOp) bool { return op.kind == opSync }
	if _, err := db.Append(bg, "b", "two", false); err == nil {
		t.Fatal("append with a failing fsync succeeded")
	}
	fsys.failOp = nil
	if err := db.Verify(bg); err != nil {
		t.Fatalf("Verify after a write error: %v", err)
	}
}
