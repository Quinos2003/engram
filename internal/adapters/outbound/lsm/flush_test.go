package lsm

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// dirNames lists a store directory without the lock file.
func dirNames(t *testing.T, dir string) []string {
	t.Helper()
	names, err := (OSFS{}).ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, n := range names {
		if n != lockName {
			out = append(out, n)
		}
	}
	return out
}

func countSuffix(names []string, suffix string) int {
	n := 0
	for _, name := range names {
		if strings.HasSuffix(name, suffix) {
			n++
		}
	}
	return n
}

func TestFlushMovesMemtableToTable(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{CompactAt: -1})
	ref := &refLog{}
	if err := db.Flush(); err != nil { // nothing to flush
		t.Fatal(err)
	}
	mustAppend(t, db, ref, "a", "one", false)
	mustAppend(t, db, ref, "b", "two", false)
	mustAppend(t, db, ref, "a", "", true)
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	if db.mem.count != 0 || len(db.tables) != 1 {
		t.Fatalf("after flush: %d in memtable, %d tables", db.mem.count, len(db.tables))
	}
	names := dirNames(t, dir)
	if countSuffix(names, tableSuffix) != 1 || countSuffix(names, walSuffix) != 1 || len(names) != 3 {
		t.Fatalf("directory after flush: %v", names)
	}
	checkAll(t, db, ref, 1)

	// Versions of one id now span a table and the memtable.
	mustAppend(t, db, ref, "a", "three", false)
	mustAppend(t, db, ref, "c", "four", false)
	checkAll(t, db, ref, 1)
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	mustAppend(t, db, ref, "b", "", true)
	checkAll(t, db, ref, 1)

	db.Close()
	db = openTest(t, dir, Options{CompactAt: -1})
	if len(db.tables) != 2 || db.mem.count != 1 {
		t.Fatalf("after reopen: %d tables, %d in memtable", len(db.tables), db.mem.count)
	}
	checkAll(t, db, ref, 1)
	mustAppend(t, db, ref, "d", "seven", false)
	checkAll(t, db, ref, 1)
}

func TestAppendFlushesAtThreshold(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{MemtableBytes: 2000, CompactAt: -1})
	ref := &refLog{}
	for i := 0; i < 60; i++ {
		mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i%9)), strings.Repeat("x", 100+i), i%10 == 9)
	}
	if len(db.tables) < 3 {
		t.Fatalf("%d tables after 60 appends past a 2000 byte threshold", len(db.tables))
	}
	if db.mem.bytes >= 2000 {
		t.Fatalf("memtable holds %d bytes, over the threshold", db.mem.bytes)
	}
	checkAll(t, db, ref, 1)
	db.Close()
	db = openTest(t, dir, Options{MemtableBytes: 2000, CompactAt: -1})
	checkAll(t, db, ref, 1)
}

// Open deletes tables and WALs the manifest does not name.
func TestOpenRemovesUnnamedFiles(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{CompactAt: -1})
	ref := &refLog{}
	mustAppend(t, db, ref, "a", "one", false)
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
	mustAppend(t, db, ref, "b", "two", false)
	db.Close()

	// A table that looks valid but was never added to the manifest, a
	// stale WAL and a WAL from the future.
	if _, err := writeTable(OSFS{}, dir, 50, &sliceIter{es: []entry{{id: "ghost", seq: 99, text: "boo"}}}, 4096); err != nil {
		t.Fatal(err)
	}
	writeWAL(t, walPath(dir, 1), []entry{{id: "ghost", seq: 1, text: "old"}})
	writeWAL(t, walPath(dir, 60), []entry{{id: "ghost", seq: 3, text: "new"}})

	db = openTest(t, dir, Options{CompactAt: -1})
	checkAll(t, db, ref, 1)
	for _, gone := range []string{tablePath(dir, 50), walPath(dir, 1), walPath(dir, 60)} {
		if _, err := os.Stat(gone); !os.IsNotExist(err) {
			t.Errorf("%s survived open", gone)
		}
	}
}
