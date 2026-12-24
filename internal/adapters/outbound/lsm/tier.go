package lsm

// Size-tiered merge policy.
//
// Tables are kept in sequence order and a merge only ever joins neighbours,
// so the merged table covers one unbroken range of sequences and takes its
// inputs' place in the list.
//
// A run of neighbours is worth merging when no table in it is much larger
// than the rest of the run put together. That stops a large old table from
// being rewritten every time a few small ones pile up next to it: it is
// left alone until its neighbours have grown to about its own size. Each
// version is then rewritten about once per size tier, so total bytes
// written grow as N log N in the store size, not N squared.
const (
	// A table qualifies if size <= others * mergeRatioNum / mergeRatioDen.
	mergeRatioNum = 6
	mergeRatioDen = 5
	// maxRunLen caps how many tables one merge takes.
	maxRunLen = 10
	// When no run qualifies and there are more than tableCapRuns*minRun
	// tables, the cheapest run is merged anyway so the table count, and
	// with it the cost of a read, stays bounded.
	tableCapRuns = 6
)

// pickRun chooses neighbouring tables [lo, hi) to merge, given the table
// sizes oldest first. minRun is the fewest tables worth merging. Among the
// runs that qualify it prefers the longest, then the smallest in bytes.
func pickRun(sizes []uint64, minRun int) (lo, hi int, ok bool) {
	if minRun < 2 {
		minRun = 2
	}
	maxRun := maxRunLen
	if maxRun < minRun {
		maxRun = minRun
	}
	var bestSum uint64
	consider := func(l, h int, sum uint64) {
		if !ok || h-l > hi-lo || (h-l == hi-lo && sum < bestSum) {
			lo, hi, bestSum, ok = l, h, sum, true
		}
	}
	for l := 0; l+minRun <= len(sizes); l++ {
		var sum, largest uint64
		for h := l + 1; h <= len(sizes) && h-l <= maxRun; h++ {
			s := sizes[h-1]
			sum += s
			if s > largest {
				largest = s
			}
			if h-l >= minRun && largest*mergeRatioDen <= (sum-largest)*mergeRatioNum {
				consider(l, h, sum)
			}
		}
	}
	if ok || len(sizes) <= tableCapRuns*minRun {
		return lo, hi, ok
	}
	for l := 0; l+minRun <= len(sizes); l++ {
		var sum uint64
		for _, s := range sizes[l : l+minRun] {
			sum += s
		}
		if !ok || sum < bestSum {
			lo, hi, bestSum, ok = l, l+minRun, sum, true
		}
	}
	return lo, hi, ok
}
