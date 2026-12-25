package lsm

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// modelIDs is a small pool, so ids get many versions, with ids that are
// awkward as bytes: prefixes of each other, NUL, 0xff, invalid UTF-8, long.
func modelIDs() []domain.RecordID {
	ids := []domain.RecordID{
		"\x00", "\x00\x00", "a", "a\x00", "a\x00b", "aa", "ab", "b", "\xff", "\xff\xff", "\xc3\x28",
		"日本語", "with space", "with/slash", domain.RecordID(strings.Repeat("long", 80)),
	}
	for i := 0; i < 25; i++ {
		ids = append(ids, domain.RecordID(fmt.Sprintf("rec-%02d", i)))
	}
	return ids
}

func randomText(rng *rand.Rand) string {
	n := 1 + rng.Intn(300)
	switch p := rng.Intn(100); {
	case p < 3:
		n = 20_000 + rng.Intn(40_000) // far larger than a block
	case p < 15:
		n = 1000 + rng.Intn(4000)
	}
	b := make([]byte, n)
	rng.Read(b) // arbitrary bytes, including NUL and invalid UTF-8
	return string(b)
}

func randomOptions(rng *rand.Rand, fsys FS) Options {
	return Options{
		MemtableBytes: 2000 + rng.Intn(60_000),
		CompactAt:     []int{-1, 2, 3, 4, 6}[rng.Intn(5)],
		BlockBytes:    128 + rng.Intn(4000),
		FS:            fsys,
	}
}

// TestModel runs a long random sequence of operations against the engine
// and the reference and compares every result. Flushes, merges and
// close/reopen (with new thresholds) are mixed in at random.
func TestModel(t *testing.T) {
	seeds, ops := 6, 2500
	if testing.Short() {
		seeds, ops = 2, 800
	}
	for seed := 1; seed <= seeds; seed++ {
		t.Run(fmt.Sprintf("seed%d", seed), func(t *testing.T) { runModel(t, int64(seed), ops) })
	}
}

func runModel(t *testing.T, seed int64, ops int) {
	rng := rand.New(rand.NewSource(seed))
	dir := t.TempDir()
	fsys := newFaultFS(seed) // no faults here; it only skips real fsyncs
	db, err := Open(dir, randomOptions(rng, fsys))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { db.Close() }()
	ref := &refLog{}
	ids := modelIDs()
	pickID := func() domain.RecordID { return ids[rng.Intn(len(ids))] }
	pickAsOf := func() domain.Seq {
		if rng.Intn(3) == 0 {
			return ref.last()
		}
		return domain.Seq(rng.Intn(len(ref.recs) + 3)) // from zero to just past the end
	}
	counts := map[string]int{}

	for i := 0; i < ops; i++ {
		switch p := rng.Intn(100); {
		case p < 40:
			counts["put"]++
			mustAppend(t, db, ref, pickID(), randomText(rng), false)
		case p < 50:
			counts["delete"]++
			mustAppend(t, db, ref, pickID(), "", true)
		case p < 72:
			counts["get"]++
			checkGet(t, db, ref, pickID(), pickAsOf())
		case p < 82:
			counts["scan"]++
			checkScan(t, db, ref, pickAsOf())
		case p < 86:
			last, err := db.LastSeq(bg)
			if err != nil || last != ref.last() {
				t.Fatalf("op %d: LastSeq = %d, %v; want %d", i, last, err, ref.last())
			}
		case p < 91:
			counts["flush"]++
			if err := db.Flush(); err != nil {
				t.Fatalf("op %d: Flush: %v", i, err)
			}
		case p < 95:
			counts["compact"]++
			if err := db.Compact(); err != nil {
				t.Fatalf("op %d: Compact: %v", i, err)
			}
		default:
			counts["reopen"]++
			if err := db.Close(); err != nil {
				t.Fatalf("op %d: Close: %v", i, err)
			}
			if db, err = Open(dir, randomOptions(rng, fsys)); err != nil {
				t.Fatalf("op %d: reopen: %v", i, err)
			}
			last, err := db.LastSeq(bg)
			if err != nil || last != ref.last() {
				t.Fatalf("op %d: LastSeq after reopen = %d, %v; want %d", i, last, err, ref.last())
			}
		}
	}
	for _, kind := range []string{"put", "delete", "get", "scan", "flush", "compact", "reopen"} {
		if counts[kind] == 0 {
			t.Fatalf("the run never did a %s", kind)
		}
	}

	step := len(ref.recs)/40 + 1
	checkAll(t, db, ref, step)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	// Last, read it all back through the real filesystem.
	if db, err = Open(dir, Options{}); err != nil {
		t.Fatal(err)
	}
	checkAll(t, db, ref, step)
}
