package lsm

import (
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

func TestAppendCompactsAtTableCount(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{MemtableBytes: 1500, CompactAt: 3})
	ref := &refLog{}
	for i := 0; i < 120; i++ {
		mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i%13)), strings.Repeat("y", 90+i), i%8 == 7)
		if len(db.tables) >= 3 {
			t.Fatalf("%d tables after append %d with CompactAt 3", len(db.tables), i)
		}
	}
	if db.man.nextFile < 20 {
		t.Fatalf("next file number is %d; expected many flushes and merges", db.man.nextFile)
	}
	checkAll(t, db, ref, 1)
	db.Close()
	db = openTest(t, dir, Options{MemtableBytes: 1500, CompactAt: 3})
	checkAll(t, db, ref, 1)
}
