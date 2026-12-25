package lsm

import (
	"math/rand"
	"testing"
)

func TestPickRun(t *testing.T) {
	cases := []struct {
		name   string
		sizes  []uint64
		minRun int
		lo, hi int
		ok     bool
	}{
		{"nothing", nil, 4, 0, 0, false},
		{"too few", []uint64{10, 10, 10}, 4, 0, 0, false},
		{"four alike", []uint64{10, 10, 10, 10}, 4, 0, 4, true},
		{"big old table is left alone", []uint64{1000, 10, 10, 10, 10}, 4, 1, 5, true},
		{"big old table, too few small ones", []uint64{1000, 10, 10, 10}, 4, 0, 0, false},
		{"small ones caught up with the old one", []uint64{40, 10, 10, 10, 10}, 4, 0, 5, true},
		{"a big table in the middle splits the run", []uint64{10, 10, 1000, 10, 10}, 4, 0, 0, false},
		{"longest run wins", []uint64{10, 10, 10, 10, 10, 10}, 4, 0, 6, true},
		{"pairs", []uint64{100, 10, 9}, 2, 1, 3, true},
	}
	for _, c := range cases {
		lo, hi, ok := pickRun(c.sizes, c.minRun)
		if ok != c.ok || (ok && (lo != c.lo || hi != c.hi)) {
			t.Errorf("%s: pickRun(%v, %d) = [%d, %d) %v; want [%d, %d) %v", c.name, c.sizes, c.minRun, lo, hi, ok, c.lo, c.hi, c.ok)
		}
	}
}

// Sizes that never form a qualifying run still get merged once there are
// too many tables.
func TestPickRunCapsTableCount(t *testing.T) {
	var sizes []uint64
	for i := 0; i <= tableCapRuns*4; i++ {
		sizes = append(sizes, 1<<uint(2*(tableCapRuns*4-i))) // each 4x the next
	}
	lo, hi, ok := pickRun(sizes, 4)
	if !ok || hi != len(sizes) || hi-lo != 4 {
		t.Fatalf("got [%d, %d) %v; want the four smallest", lo, hi, ok)
	}
	if _, _, ok := pickRun(sizes[1:], 4); ok {
		t.Fatal("merged a geometric run that is under the table cap")
	}
}

// simulate feeds flushes of about one unit each through the policy and
// returns bytes written by merges per byte flushed, and the most tables
// seen at once.
func simulate(flushes, minRun int, full bool) (amplification float64, maxTables int) {
	rng := rand.New(rand.NewSource(1))
	var sizes []uint64
	var flushed, merged uint64
	for i := 0; i < flushes; i++ {
		s := uint64(500 + rng.Intn(1000))
		sizes = append(sizes, s)
		flushed += s
		for {
			lo, hi, ok := pickRun(sizes, minRun)
			if full { // the old policy: merge everything at minRun tables
				lo, hi, ok = 0, len(sizes), len(sizes) >= minRun
			}
			if !ok {
				break
			}
			var sum uint64
			for _, s := range sizes[lo:hi] {
				sum += s
			}
			merged += sum
			sizes = append(sizes[:lo], append([]uint64{sum}, sizes[hi:]...)...)
		}
		if len(sizes) > maxTables {
			maxTables = len(sizes)
		}
	}
	return float64(merged) / float64(flushed), maxTables
}

// Write amplification must grow with the logarithm of the store size, and
// the table count must stay small.
func TestTieredPolicyWriteAmplification(t *testing.T) {
	for _, flushes := range []int{100, 1000, 10000} {
		tiered, tables := simulate(flushes, 4, false)
		full, _ := simulate(flushes, 4, true)
		t.Logf("%5d flushes: merges rewrite %.1fx the data with size tiers (at most %d tables), %.1fx with full merges",
			flushes, tiered, tables, full)
		if tables > tableCapRuns*4+1 {
			t.Errorf("%d flushes: %d tables at once", flushes, tables)
		}
		if flushes == 10000 && (tiered > 12 || tiered*20 > full) {
			t.Errorf("size-tiered amplification %.1f is not far below full-merge %.1f", tiered, full)
		}
	}
}
