package lsm

import (
	"errors"
	"strings"
	"testing"
)

// After a failed WAL fsync the store takes no more writes, even once the
// disk works again, and keeps serving reads. The failed write was never
// acknowledged, but its bytes were written, so it is there after a reopen:
// an error from Append means "unknown", not "not stored".
func TestWriteErrorStopsWrites(t *testing.T) {
	dir := t.TempDir()
	fsys := newFaultFS(1)
	db, err := Open(dir, Options{FS: fsys})
	if err != nil {
		t.Fatal(err)
	}
	ref := &refLog{}
	mustAppend(t, db, ref, "a", "one", false)

	fsys.failOp = func(op fsOp) bool { return op.kind == opSync && strings.HasSuffix(op.path, walSuffix) }
	if _, err := db.Append(bg, "b", "two", false); !errors.Is(err, errInjected) {
		t.Fatalf("Append with a failing fsync: %v", err)
	}
	fsys.failOp = nil
	if _, err := db.Append(bg, "c", "three", false); !errors.Is(err, errInjected) {
		t.Fatalf("Append after a write error: %v, want it refused", err)
	}
	if err := db.Flush(); !errors.Is(err, errInjected) {
		t.Fatalf("Flush after a write error: %v, want it refused", err)
	}
	checkAll(t, db, ref, 1) // reads still see exactly the acknowledged write
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}

	db = openTest(t, dir, Options{})
	ref.append("b", "two", false)
	checkAll(t, db, ref, 1)
	mustAppend(t, db, ref, "c", "three", false)
	checkAll(t, db, ref, 1)
}
