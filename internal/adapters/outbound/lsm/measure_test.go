package lsm

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// countingFS is the real filesystem without fsync that adds up the bytes
// written to table files.
type countingFS struct {
	noSyncFS
	tableBytes *atomic.Int64
}

type countingFile struct {
	File
	n *atomic.Int64
}

func (f countingFile) Write(p []byte) (int, error) {
	n, err := f.File.Write(p)
	f.n.Add(int64(n))
	return n, err
}

func (c countingFS) Create(name string) (File, error) {
	f, err := c.noSyncFS.Create(name)
	if err == nil && strings.HasSuffix(name, tableSuffix+tmpSuffix) {
		return countingFile{f, c.tableBytes}, nil
	}
	return f, err
}

// TestWriteAmplification measures how many bytes go into table files per
// byte of record text, over a few hundred flushes with background merging
// on. One of those bytes is the flush itself; the rest is merging.
func TestWriteAmplification(t *testing.T) {
	const records, textLen = 6000, 1000
	var tableBytes atomic.Int64
	db := openTest(t, t.TempDir(), Options{MemtableBytes: 16 << 10, CompactAt: 4, FS: countingFS{tableBytes: &tableBytes}})
	text := strings.Repeat("w", textLen)
	for i := 0; i < records; i++ {
		if _, err := db.Append(bg, domain.RecordID(fmt.Sprintf("id-%d", i%500)), text, false); err != nil {
			t.Fatal(err)
		}
	}
	db.settle(t)
	if err := db.BackgroundError(); err != nil {
		t.Fatal(err)
	}
	flushes := records * textLen / (16 << 10)
	amp := float64(tableBytes.Load()) / float64(records*textLen)
	t.Logf("%d records, about %d flushes: %.1f bytes written to tables per byte of text, %d tables at the end",
		records, flushes, amp, len(db.tables))
	// Full merges at four tables wrote about 65x here. Size tiers should
	// stay near the logarithm of the flush count.
	if amp > 10 {
		t.Errorf("write amplification %.1f is too high for size-tiered merging", amp)
	}
	if last, _ := db.LastSeq(bg); last != records {
		t.Fatalf("LastSeq %d", last)
	}
	if err := db.Verify(bg); err != nil {
		t.Fatal(err)
	}
}

// TestAppendLatencyDuringMerge appends while a large merge runs and
// reports how long the slowest append waited. ENGRAM_MERGE_MB sets the
// amount of data merged (default 24).
func TestAppendLatencyDuringMerge(t *testing.T) {
	mb := 24
	if s := os.Getenv("ENGRAM_MERGE_MB"); s != "" {
		mb, _ = strconv.Atoi(s)
	}
	if testing.Short() {
		mb = 6
	}
	// A memtable this large never flushes on its own, so the only thing an
	// append could wait for is the merge.
	db := openTest(t, t.TempDir(), Options{MemtableBytes: 1 << 30, CompactAt: -1, FS: noSyncFS{}})
	text := strings.Repeat("m", 2000)
	perTable := mb << 20 / 3 / len(text)
	for table := 0; table < 3; table++ {
		for i := 0; i < perTable; i++ {
			if _, err := db.Append(bg, domain.RecordID(fmt.Sprintf("id-%d", i)), text, false); err != nil {
				t.Fatal(err)
			}
		}
		if err := db.Flush(); err != nil {
			t.Fatal(err)
		}
	}

	var (
		wg       sync.WaitGroup
		merging  atomic.Bool
		mergeErr error
		took     time.Duration
	)
	merging.Store(true)
	wg.Add(1)
	go func() {
		defer wg.Done()
		start := time.Now()
		mergeErr = db.Compact()
		took = time.Since(start)
		merging.Store(false)
	}()
	var slowest time.Duration
	appends := 0
	for merging.Load() {
		start := time.Now()
		if _, err := db.Append(bg, "during", "a small write", false); err != nil {
			t.Fatal(err)
		}
		if d := time.Since(start); d > slowest {
			slowest = d
		}
		appends++
		time.Sleep(100 * time.Microsecond)
	}
	wg.Wait()
	if mergeErr != nil {
		t.Fatal(mergeErr)
	}
	t.Logf("merge of %d MiB took %v; %d appends ran during it, the slowest waited %v", mb, took, appends, slowest)
	if len(db.tables) != 1 {
		t.Fatalf("%d tables after the merge", len(db.tables))
	}
	// With the write lock held for the whole merge, at most one append
	// could finish before it ended.
	if appends < 5 {
		t.Errorf("only %d appends completed during a %v merge", appends, took)
	}
}
