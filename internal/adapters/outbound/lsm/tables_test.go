package lsm

import (
	"context"
	"strings"
	"testing"
)

func TestTablesCountsFlushesAndMerges(t *testing.T) {
	db, err := Open(t.TempDir(), Options{CompactAt: -1})
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if n := db.Tables(); n != 0 {
		t.Fatalf("new store has %d tables", n)
	}
	for i := 1; i <= 3; i++ {
		if _, err := db.Append(context.Background(), "id", strings.Repeat("x", i), false); err != nil {
			t.Fatal(err)
		}
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
		if n := db.Tables(); n != i {
			t.Fatalf("after %d flushes: %d tables", i, n)
		}
	}
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	if n := db.Tables(); n != 1 {
		t.Fatalf("after a full merge: %d tables", n)
	}
}
