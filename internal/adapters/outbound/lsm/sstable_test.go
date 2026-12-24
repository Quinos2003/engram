package lsm

import (
	"errors"
	"fmt"
	"os"
	"reflect"
	"sort"
	"strings"
	"testing"
)

type sliceIter struct{ es []entry }

func (s *sliceIter) next() (entry, bool, error) {
	if len(s.es) == 0 {
		return entry{}, false, nil
	}
	e := s.es[0]
	s.es = s.es[1:]
	return e, true, nil
}

func sortEntries(es []entry) {
	sort.Slice(es, func(i, j int) bool { return keyLess(es[i].id, es[i].seq, es[j].id, es[j].seq) })
}

// tableEntries builds n ids with a few versions each, including tombstones
// and some texts far larger than a block.
func tableEntries(n int) []entry {
	var es []entry
	seq := uint64(0)
	for round := 0; round < 3; round++ {
		for i := 0; i < n; i++ {
			seq++
			e := entry{id: fmt.Sprintf("id-%03d", i), seq: seq, text: fmt.Sprintf("text %d of round %d", i, round)}
			switch {
			case i%7 == 3 && round == 1:
				e.deleted, e.text = true, ""
			case i%11 == 5:
				e.text = strings.Repeat(fmt.Sprintf("%d,", i), 3000)
			}
			es = append(es, e)
		}
	}
	sortEntries(es)
	return es
}

func buildTable(t *testing.T, dir string, num uint64, es []entry, blockBytes int) (*table, tableMeta) {
	t.Helper()
	meta, err := writeTable(OSFS{}, dir, num, &sliceIter{es: es}, blockBytes)
	if err != nil {
		t.Fatal(err)
	}
	tb, err := openTable(OSFS{}, dir, meta)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tb.close() })
	return tb, meta
}

func TestTableRoundTrip(t *testing.T) {
	dir := t.TempDir()
	es := tableEntries(60)
	tb, meta := buildTable(t, dir, 1, es, 512)

	if meta.entries != uint64(len(es)) || meta.minSeq != 1 || meta.maxSeq != 180 {
		t.Fatalf("meta %+v", meta)
	}
	if len(tb.index) < 10 {
		t.Fatalf("only %d blocks; the test wants many", len(tb.index))
	}
	if got := drain(t, tb.iter()); !reflect.DeepEqual(got, es) {
		t.Fatalf("iterated %d entries, want %d", len(got), len(es))
	}
	if _, err := os.Stat(tablePath(dir, 1) + tmpSuffix); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("temp file left behind: %v", err)
	}
}

func TestTableGetAsOf(t *testing.T) {
	es := tableEntries(60)
	tb, _ := buildTable(t, t.TempDir(), 1, es, 512)
	mem := newMemtable()
	bySeq := append([]entry(nil), es...)
	sort.Slice(bySeq, func(i, j int) bool { return bySeq[i].seq < bySeq[j].seq })
	for _, e := range bySeq {
		mem.put(e)
	}
	ids := append([]string{"", "id-", "id-0000", "id-999", "zzz"}, mem.ids...)
	for _, id := range ids {
		if id == "" {
			continue
		}
		for asOf := uint64(0); asOf <= 185; asOf += 3 {
			want, wantOK := mem.get(id, asOf)
			got, ok, err := tb.get(id, asOf)
			if err != nil {
				t.Fatal(err)
			}
			if ok != wantOK || got != want {
				t.Fatalf("get(%q, %d): found %v seq %d, want found %v seq %d", id, asOf, ok, got.seq, wantOK, want.seq)
			}
		}
	}
}

func TestTableSingleEntryAndEmpty(t *testing.T) {
	dir := t.TempDir()
	one := []entry{{id: "k", seq: 9, text: "v"}}
	tb, _ := buildTable(t, dir, 1, one, 4096)
	if got := drain(t, tb.iter()); !reflect.DeepEqual(got, one) {
		t.Fatalf("got %+v", got)
	}
	if _, err := writeTable(OSFS{}, dir, 2, &sliceIter{}, 4096); !errors.Is(err, errEmptyTable) {
		t.Fatalf("empty table: %v", err)
	}
	if names, _ := (OSFS{}).ReadDir(dir); len(names) != 1 {
		t.Fatalf("empty table left files behind: %v", names)
	}
}

func TestTableRejectsUnsortedInput(t *testing.T) {
	es := []entry{{id: "b", seq: 1, text: "x"}, {id: "a", seq: 2, text: "y"}}
	if _, err := writeTable(OSFS{}, t.TempDir(), 1, &sliceIter{es: es}, 4096); err == nil {
		t.Fatal("unsorted input accepted")
	}
}
