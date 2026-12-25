package lsm

import (
	"context"
	"errors"
	"reflect"
	"sort"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

var bg = context.Background()

// refLog is the reference the engine is compared against: every version in
// one slice, read by walking it. The slice index is the sequence minus one.
type refLog struct{ recs []domain.Record }

func (r *refLog) append(id domain.RecordID, text string, deleted bool) domain.Seq {
	seq := domain.Seq(len(r.recs) + 1)
	r.recs = append(r.recs, domain.Record{ID: id, Seq: seq, Text: text, Deleted: deleted})
	return seq
}

func (r *refLog) last() domain.Seq { return domain.Seq(len(r.recs)) }

func (r *refLog) get(id domain.RecordID, asOf domain.Seq) (domain.Record, bool) {
	n := len(r.recs)
	if uint64(asOf) < uint64(n) {
		n = int(asOf)
	}
	for i := n - 1; i >= 0; i-- {
		if rec := r.recs[i]; rec.ID == id {
			return rec, !rec.Deleted
		}
	}
	return domain.Record{}, false
}

func (r *refLog) ids() []domain.RecordID {
	seen := map[domain.RecordID]bool{}
	var ids []domain.RecordID
	for _, rec := range r.recs {
		if !seen[rec.ID] {
			seen[rec.ID] = true
			ids = append(ids, rec.ID)
		}
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids
}

func (r *refLog) scan(asOf domain.Seq) []domain.Record {
	var out []domain.Record
	for _, id := range r.ids() {
		if rec, ok := r.get(id, asOf); ok {
			out = append(out, rec)
		}
	}
	return out
}

// checkGet compares one Get with the reference.
func checkGet(t *testing.T, db *DB, ref *refLog, id domain.RecordID, asOf domain.Seq) {
	t.Helper()
	want, live := ref.get(id, asOf)
	got, err := db.Get(bg, id, asOf)
	switch {
	case live && err != nil:
		t.Fatalf("Get(%q, %d): %v, want seq %d", id, asOf, err, want.Seq)
	case live && got != want:
		t.Fatalf("Get(%q, %d): got seq %d text %.20q, want seq %d text %.20q", id, asOf, got.Seq, got.Text, want.Seq, want.Text)
	case !live && !errors.Is(err, domain.ErrNotFound):
		t.Fatalf("Get(%q, %d): got seq %d, err %v; want ErrNotFound", id, asOf, got.Seq, err)
	}
}

// checkScan compares one Scan with the reference.
func checkScan(t *testing.T, db *DB, ref *refLog, asOf domain.Seq) {
	t.Helper()
	want := ref.scan(asOf)
	got, err := db.Scan(bg, asOf)
	if err != nil {
		t.Fatalf("Scan(%d): %v", asOf, err)
	}
	if len(got) == 0 && len(want) == 0 {
		return
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Scan(%d): got %d records, want %d", asOf, len(got), len(want))
	}
}

// checkAll compares the store with the reference: the last sequence, and
// every Get and Scan at every step-th as-of, plus zero, the latest and one
// past the latest.
func checkAll(t *testing.T, db *DB, ref *refLog, step int) {
	t.Helper()
	last, err := db.LastSeq(bg)
	if err != nil {
		t.Fatal(err)
	}
	if last != ref.last() {
		t.Fatalf("LastSeq = %d, want %d", last, ref.last())
	}
	ids := append(ref.ids(), "never-written")
	at := func(asOf domain.Seq) {
		checkScan(t, db, ref, asOf)
		for _, id := range ids {
			checkGet(t, db, ref, id, asOf)
		}
	}
	for asOf := domain.Seq(0); asOf <= last; asOf += domain.Seq(step) {
		at(asOf)
	}
	at(last)
	at(last + 3)
}

// mustAppend writes to both the store and the reference and checks they
// agree on the sequence.
func mustAppend(t *testing.T, db *DB, ref *refLog, id domain.RecordID, text string, deleted bool) {
	t.Helper()
	seq, err := db.Append(bg, id, text, deleted)
	if err != nil {
		t.Fatalf("Append(%q): %v", id, err)
	}
	if want := ref.append(id, text, deleted); seq != want {
		t.Fatalf("Append(%q) = seq %d, want %d", id, seq, want)
	}
}

// abandon drops a store the way a dead process does: nothing is flushed,
// descriptors and the directory lock just go away.
func (db *DB) abandon() {
	db.stop()
	db.compactMu.Lock()
	defer db.compactMu.Unlock()
	db.writeMu.Lock()
	defer db.writeMu.Unlock()
	db.mu.Lock()
	defer db.mu.Unlock()
	db.closed = true
	db.closeFiles()
}

// settle runs size-tiered merges until the policy has nothing left to do,
// so a test can look at the table list without racing the background.
func (db *DB) settle(t *testing.T) {
	t.Helper()
	for {
		did, err := db.compactTiered()
		if err != nil {
			t.Fatalf("merge: %v", err)
		}
		if !did {
			return
		}
	}
}
