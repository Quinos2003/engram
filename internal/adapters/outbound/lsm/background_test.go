package lsm

import (
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// mergeFailer makes every merge fail at its first disk operation while it
// is switched on. Flushes are let through: the test switches it off around
// its own writes. Nothing here runs in the background, so that is exact.
type mergeFailer struct {
	fsys *faultFS
	on   atomic.Bool
}

func newMergeFailer() *mergeFailer {
	m := &mergeFailer{fsys: newFaultFS(1)}
	m.fsys.failOp = func(op fsOp) bool { return m.on.Load() && op.kind == opCreate && isTableTmp(op) }
	return m
}

// addTable writes a few records and flushes them into one more table.
func addTable(t *testing.T, db *DB, ref *refLog, m *mergeFailer) {
	t.Helper()
	was := m.on.Swap(false)
	defer m.on.Store(was)
	for i := 0; i < 3; i++ {
		mustAppend(t, db, ref, domain.RecordID(fmt.Sprintf("id-%d", i)), strings.Repeat("b", 60), false)
	}
	if err := db.Flush(); err != nil {
		t.Fatal(err)
	}
}

// A failed background merge is counted, kept and handed to the callback.
// A pass that finds nothing to merge does not clear it. A merge that
// succeeds does.
func TestBackgroundErrorIsKeptUntilAMergeSucceeds(t *testing.T) {
	m := newMergeFailer()
	var reported []error
	// Background merging is off, so the test runs each pass itself.
	db := openTest(t, t.TempDir(), Options{
		CompactAt: -1, FS: m.fsys,
		OnBackgroundError: func(err error) { reported = append(reported, err) },
	})
	ref := &refLog{}
	db.tierRun = 2
	addTable(t, db, ref, m)
	addTable(t, db, ref, m)
	if db.BackgroundError() != nil || db.BackgroundFailures() != 0 {
		t.Fatal("a new store reports a background error")
	}

	m.on.Store(true)
	for want := 1; want <= 3; want++ {
		db.backgroundPass()
		if err := db.BackgroundError(); !errors.Is(err, errInjected) || db.BackgroundFailures() != want || len(reported) != want {
			t.Fatalf("after %d failed passes: error %v, count %d, %d callbacks", want, err, db.BackgroundFailures(), len(reported))
		}
	}
	if !errors.Is(reported[2], errInjected) {
		t.Fatalf("callback got %v", reported[2])
	}
	// The failed merges changed nothing and the store still takes writes.
	if len(db.tables) != 2 {
		t.Fatalf("%d tables", len(db.tables))
	}
	checkAll(t, db, ref, 1)
	mustAppend(t, db, ref, "id-0", "still writable", false)

	// The disk works again, but this pass has nothing to merge.
	m.on.Store(false)
	db.tierRun = 50
	db.backgroundPass()
	if err := db.BackgroundError(); !errors.Is(err, errInjected) || db.BackgroundFailures() != 3 || len(reported) != 3 {
		t.Fatalf("an idle pass changed the record: error %v, count %d, %d callbacks", err, db.BackgroundFailures(), len(reported))
	}

	// A merge that goes through clears it.
	db.tierRun = 2
	db.backgroundPass()
	if err := db.BackgroundError(); err != nil || db.BackgroundFailures() != 0 {
		t.Fatalf("after a good merge: error %v, count %d", err, db.BackgroundFailures())
	}
	if len(db.tables) != 1 || len(reported) != 3 {
		t.Fatalf("%d tables, %d callbacks", len(db.tables), len(reported))
	}
	checkAll(t, db, ref, 1)
}

// The callback also fires from the real background goroutine.
func TestBackgroundErrorCallbackFromGoroutine(t *testing.T) {
	m := newMergeFailer()
	m.on.Store(true)
	got := make(chan error, 16)
	db := openTest(t, t.TempDir(), Options{
		CompactAt: 2, FS: m.fsys,
		OnBackgroundError: func(err error) {
			select {
			case got <- err:
			default:
			}
		},
	})
	ref := &refLog{}
	// Hold merges back while the two tables are written, so the flushes
	// are never caught by the failure switch.
	db.compactMu.Lock()
	addTable(t, db, ref, m)
	addTable(t, db, ref, m)
	db.compactMu.Unlock()
	db.kick()
	if err := <-got; !errors.Is(err, errInjected) {
		t.Fatalf("callback got %v", err)
	}
	if db.BackgroundFailures() < 1 || !errors.Is(db.BackgroundError(), errInjected) {
		t.Fatalf("count %d, error %v", db.BackgroundFailures(), db.BackgroundError())
	}
}
