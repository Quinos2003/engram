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

// When merges keep failing, tables pile up. At the cap Append refuses and
// names the background error. A merge that works lifts the cap.
func TestAppendRefusesAtTableCap(t *testing.T) {
	m := newMergeFailer()
	dir := t.TempDir()
	db := openTest(t, dir, Options{CompactAt: -1, FS: m.fsys})
	ref := &refLog{}
	db.tierRun = 2
	db.maxTables = 5 // what Options.MaxTables sets when background merging is on
	m.on.Store(true)
	for len(db.tables) < 5 {
		addTable(t, db, ref, m)
		db.backgroundPass() // what the background goroutine does after a flush
	}
	if db.BackgroundFailures() != 4 { // one table has nothing to merge with
		t.Fatalf("%d failed merges, want 4", db.BackgroundFailures())
	}

	_, err := db.Append(bg, "id-0", "one too many", false)
	if !errors.Is(err, ErrTooManyTables) || !errors.Is(err, errInjected) {
		t.Fatalf("Append at the cap: %v; want ErrTooManyTables naming the background error", err)
	}
	if !strings.Contains(err.Error(), "5 tables") || !strings.Contains(err.Error(), errInjected.Error()) {
		t.Fatalf("error text does not say what is wrong: %v", err)
	}
	if last, _ := db.LastSeq(bg); last != ref.last() {
		t.Fatalf("a refused append used sequence %d", last)
	}
	checkAll(t, db, ref, 1) // reads are unaffected

	// The refusal is not sticky: once a merge gets through, writes resume.
	m.on.Store(false)
	if err := db.Compact(); err != nil {
		t.Fatal(err)
	}
	mustAppend(t, db, ref, "id-0", "after the merge", false)
	checkAll(t, db, ref, 1)

	// Without a background error the message says merges are behind.
	db.backgroundPass() // nothing to merge; the old error is cleared only by a good background merge
	db.bgMu.Lock()
	db.bgErr, db.bgFailures = nil, 0
	db.bgMu.Unlock()
	db.maxTables = 1
	if _, err := db.Append(bg, "id-0", "x", false); !errors.Is(err, ErrTooManyTables) || !strings.Contains(err.Error(), "not keeping up") {
		t.Fatalf("Append at the cap with no background error: %v", err)
	}
}

func TestTableCapDefaults(t *testing.T) {
	cases := []struct {
		opts Options
		want int
	}{
		{Options{}, 4 * tableCapRuns * 4},             // default CompactAt 4
		{Options{CompactAt: 6}, 4 * tableCapRuns * 6}, // scales with the merge width
		{Options{MaxTables: 7}, 7},                    // set by the caller
		{Options{MaxTables: -1}, 0},                   // turned off
		{Options{CompactAt: -1}, 0},                   // no background merging, no cap
		{Options{CompactAt: -1, MaxTables: 7}, 0},     // still none
	}
	for _, c := range cases {
		db := openTest(t, t.TempDir(), c.opts)
		if db.maxTables != c.want {
			t.Errorf("%+v: cap %d, want %d", c.opts, db.maxTables, c.want)
		}
		db.Close()
	}
	// The default cap is well above where the merge policy keeps the count.
	if 4*tableCapRuns*4 <= tableCapRuns*4+1 {
		t.Fatal("default cap is inside the policy's normal range")
	}
}
