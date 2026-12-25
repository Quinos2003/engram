package lsm

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func TestCompactMergesTablesAndKeepsEveryVersion(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{CompactAt: -1, BlockBytes: 256})
	ref := &refLog{}
	if err := db.Compact(); err != nil { // nothing to merge
		t.Fatal(err)
	}
	for round := 0; round < 4; round++ {
		for i := 0; i < 12; i++ {
			id := domain.RecordID(fmt.Sprintf("id-%02d", (i*5+round)%14))
			mustAppend(t, db, ref, id, fmt.Sprintf("round %d item %d %s", round, i, strings.Repeat("p", i*20)), (i+round)%6 == 0)
		}
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	mustAppend(t, db, ref, "id-03", "still in the memtable", false)
	if len(db.tables) != 4 {
		t.Fatalf("%d tables before merge", len(db.tables))
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	if len(db.tables) != 1 || db.tables[0].meta.entries != 48 {
		t.Fatalf("after merge: %d tables, first holds %d versions", len(db.tables), db.tables[0].meta.entries)
	}
	names := dirNames(t, dir)
	if countSuffix(names, tableSuffix) != 1 || len(names) != 3 {
		t.Fatalf("directory after merge: %v", names)
	}
	checkAll(t, db, ref, 1) // every as-of still answers, so no version was dropped

	if err := db.Compact(); err != nil { // one table: nothing to do
		t.Fatal(err)
	}
	db.Close()
	db = openTest(t, dir, Options{CompactAt: -1})
	checkAll(t, db, ref, 1)
	mustAppend(t, db, ref, "id-00", "after reopen", false)
	checkAll(t, db, ref, 1)
}

// With background merging on, the table count stays small however many
// flushes happen, and nothing is lost.
func TestBackgroundMergeKeepsTableCountDown(t *testing.T) {
	dir := t.TempDir()
	opts := Options{MemtableBytes: 1500, CompactAt: 3, FS: newFaultFS(1)}
	db := openTest(t, dir, opts)
	ref := &refLog{}
	for i := 0; i < 400; i++ {
		mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i%13)), strings.Repeat("y", 90+i%120), i%8 == 7)
	}
	db.settle(t)
	if err := db.BackgroundError(); err != nil {
		t.Fatalf("background merge: %v", err)
	}
	flushes := (db.nextFile - 2) / 2 // a lower bound: every flush takes two numbers
	if flushes < 30 {
		t.Fatalf("only about %d flushes; the test wants many", flushes)
	}
	if len(db.tables) > tableCapRuns*3 {
		t.Fatalf("%d tables after %d flushes", len(db.tables), flushes)
	}
	checkAll(t, db, ref, 7)
	db.Close()
	db = openTest(t, dir, opts)
	checkAll(t, db, ref, 7)
}

// tableRanges returns each table's sequence range, oldest first.
func tableRanges(db *DB) [][2]uint64 {
	var out [][2]uint64
	for _, t := range db.tables {
		out = append(out, [2]uint64{t.meta.minSeq, t.meta.maxSeq})
	}
	return out
}

// A size-tiered merge joins neighbours only, so the merged table takes
// their place and the sequence ranges stay in order with no gaps.
func TestTieredMergeReplacesNeighboursInPlace(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{CompactAt: -1})
	ref := &refLog{}
	flushOf := func(n, size int) {
		for i := 0; i < n; i++ {
			mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i%4)), strings.Repeat("s", size), false)
		}
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	flushOf(20, 2000) // one big old table
	for i := 0; i < 3; i++ {
		flushOf(2, 100) // three small ones
	}
	db.tierRun = 3
	did, err := db.compactTiered()
	if err != nil || !did {
		t.Fatalf("compactTiered: did %v, %v", did, err)
	}
	want := [][2]uint64{{1, 20}, {21, 26}}
	if got := tableRanges(db); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("table ranges %v, want %v: the big table must be left alone", got, want)
	}
	if did, _ := db.compactTiered(); did {
		t.Fatal("merged again with nothing worth merging")
	}
	checkAll(t, db, ref, 1)
	db.Close()
	db = openTest(t, dir, Options{CompactAt: -1})
	checkAll(t, db, ref, 1)
}

// A flush that lands while a merge is building its table is kept: the
// merge replaces only its own inputs.
func TestFlushDuringMergeIsKept(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{CompactAt: -1})
	ref := &refLog{}
	for round := 0; round < 3; round++ {
		for i := 0; i < 5; i++ {
			mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i)), fmt.Sprintf("round %d", round), i == round)
		}
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	ran := 0
	db.hookBeforeMergeCommit = func() {
		ran++
		mustAppend(t, db, ref, "id-1", "written during the merge", false)
		mustAppend(t, db, ref, "id-9", "also during the merge", false)
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
		mustAppend(t, db, ref, "id-2", "after that flush", false)
		checkAll(t, db, ref, 1) // reads during the merge see everything
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	db.hookBeforeMergeCommit = nil
	want := [][2]uint64{{1, 15}, {16, 17}}
	if got := tableRanges(db); ran != 1 || fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("hook ran %d times, table ranges %v, want %v", ran, got, want)
	}
	names := dirNames(t, dir)
	if countSuffix(names, tableSuffix) != 2 || countSuffix(names, walSuffix) != 1 {
		t.Fatalf("directory after merge: %v", names)
	}
	checkAll(t, db, ref, 1)
	db.Close()
	db = openTest(t, dir, Options{CompactAt: -1})
	checkAll(t, db, ref, 1)
}

// Close does not wait for a merge to finish, and the half-built table is
// cleaned up.
func TestCloseStopsMerge(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{CompactAt: -1, FS: noSyncFS{}})
	ref := &refLog{}
	for round := 0; round < 3; round++ {
		for i := 0; i < 300; i++ {
			mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i)), strings.Repeat("c", 2000), false)
		}
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
	}
	db.closing.Store(true) // what Close does first
	if err := db.Compact(); !errors.Is(err, ErrClosed) {
		t.Fatalf("Compact while closing: %v, want ErrClosed", err)
	}
	if len(db.tables) != 3 {
		t.Fatalf("%d tables after a stopped merge", len(db.tables))
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openTest(t, dir, Options{CompactAt: -1})
	checkAll(t, db, ref, 97)
	if n := countSuffix(dirNames(t, dir), tableSuffix); n != 3 {
		t.Fatalf("%d table files after reopen, want 3", n)
	}
}
