package lsm

import (
	"fmt"
	"reflect"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// Writers and readers run together while flushes and merges happen. Run
// under -race this also checks the locking.
func TestConcurrentAppendsAndReads(t *testing.T) {
	const writers, perWriter, readers = 4, 150, 4
	dir := t.TempDir()
	opts := Options{MemtableBytes: 4000, CompactAt: 3, BlockBytes: 512, FS: newFaultFS(1)}
	db := openTest(t, dir, opts)

	var (
		wg    sync.WaitGroup
		mu    sync.Mutex
		acked []domain.Record
		done  = make(chan struct{})
		fail  = make(chan string, writers+readers)
	)
	for w := 0; w < writers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := 0; i < perWriter; i++ {
				rec := domain.Record{
					ID:      domain.RecordID(fmt.Sprintf("id-%d", (w*31+i)%25)),
					Text:    fmt.Sprintf("writer %d write %d %s", w, i, strings.Repeat("c", i%200)),
					Deleted: i%9 == 8,
				}
				seq, err := db.Append(bg, rec.ID, rec.Text, rec.Deleted)
				if err != nil {
					fail <- fmt.Sprintf("append: %v", err)
					return
				}
				rec.Seq = seq
				mu.Lock()
				acked = append(acked, rec)
				mu.Unlock()
			}
		}(w)
	}
	var rg sync.WaitGroup
	for r := 0; r < readers; r++ {
		rg.Add(1)
		go func() {
			defer rg.Done()
			for {
				select {
				case <-done:
					return
				default:
				}
				asOf, err := db.LastSeq(bg)
				if err != nil {
					fail <- fmt.Sprintf("LastSeq: %v", err)
					return
				}
				// A read at a fixed as-of gives the same answer no matter
				// what is written, flushed or merged in between.
				first, err := db.Scan(bg, asOf)
				if err != nil {
					fail <- fmt.Sprintf("Scan: %v", err)
					return
				}
				for i, rec := range first {
					if rec.Seq > asOf || (i > 0 && first[i-1].ID >= rec.ID) {
						fail <- fmt.Sprintf("Scan(%d) returned %q at seq %d out of place", asOf, rec.ID, rec.Seq)
						return
					}
					got, err := db.Get(bg, rec.ID, asOf)
					if err != nil || got != rec {
						fail <- fmt.Sprintf("Get(%q, %d) disagrees with Scan: %v", rec.ID, asOf, err)
						return
					}
				}
				again, err := db.Scan(bg, asOf)
				if err != nil || !reflect.DeepEqual(first, again) {
					fail <- fmt.Sprintf("Scan(%d) changed between two calls: %v", asOf, err)
					return
				}
			}
		}()
	}
	wg.Wait()
	close(done)
	rg.Wait()
	select {
	case msg := <-fail:
		t.Fatal(msg)
	default:
	}

	// Sequences were handed out once each, with no gaps.
	sort.Slice(acked, func(i, j int) bool { return acked[i].Seq < acked[j].Seq })
	ref := &refLog{}
	for i, rec := range acked {
		if rec.Seq != domain.Seq(i+1) {
			t.Fatalf("acknowledged sequences have a gap or repeat at %d", rec.Seq)
		}
		ref.append(rec.ID, rec.Text, rec.Deleted)
	}
	if len(acked) != writers*perWriter {
		t.Fatalf("%d writes acknowledged, want %d", len(acked), writers*perWriter)
	}
	checkAll(t, db, ref, 37)
	db.Close()
	db = openTest(t, dir, opts)
	checkAll(t, db, ref, 37)
}
