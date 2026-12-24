package lsm

import (
	"errors"
	"os"
	"reflect"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// readEverything opens a table and reads it both ways. It returns the
// first error, or the entries it read.
func readEverything(dir string, meta tableMeta, ids []string) ([]entry, error) {
	tb, err := openTable(OSFS{}, dir, meta)
	if err != nil {
		return nil, err
	}
	defer tb.close()
	var out []entry
	it := tb.iter()
	for {
		e, ok, err := it.next()
		if err != nil {
			return nil, err
		}
		if !ok {
			break
		}
		out = append(out, e)
	}
	for _, id := range ids {
		if _, _, err := tb.get(id, ^uint64(0)); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Flipping any single byte of a table is reported as ErrCorrupt by a full
// read. No flip gets through as data.
func TestTableEveryByteFlipIsCorrupt(t *testing.T) {
	dir := t.TempDir()
	es := tableEntries(12)
	_, meta := buildTable(t, dir, 1, es, 256)
	var ids []string
	for _, e := range es {
		ids = append(ids, e.id)
	}
	path := tablePath(dir, 1)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := readEverything(dir, meta, ids); err != nil || !reflect.DeepEqual(got, es) {
		t.Fatalf("clean table does not read back: %v", err)
	}
	// Large values make the file big; flipping every third byte still hits
	// every block, the bloom filter, the index and the footer.
	for i := 0; i < len(data); i += 3 {
		if i > 2000 && i < len(data)-2000 {
			i += 36 // sample the middle, cover both ends fully
		}
		bad := append([]byte(nil), data...)
		bad[i] ^= 0x04
		if err := os.WriteFile(path, bad, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := readEverything(dir, meta, ids); !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("flip at byte %d of %d: got %v, want ErrCorrupt", i, len(data), err)
		}
	}
}

func TestTableTruncatedOrMissingIsCorrupt(t *testing.T) {
	dir := t.TempDir()
	_, meta := buildTable(t, dir, 1, tableEntries(12), 256)
	path := tablePath(dir, 1)
	if err := os.Truncate(path, int64(meta.size)-1); err != nil {
		t.Fatal(err)
	}
	if _, err := openTable(OSFS{}, dir, meta); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("truncated: %v", err)
	}
	os.Remove(path)
	if _, err := openTable(OSFS{}, dir, meta); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("missing: %v", err)
	}
}

// A table whose footer is intact but does not match the manifest is
// refused: it is the wrong file.
func TestTableMetaMismatchIsCorrupt(t *testing.T) {
	dir := t.TempDir()
	_, meta := buildTable(t, dir, 1, tableEntries(12), 256)
	meta.maxSeq++
	if _, err := openTable(OSFS{}, dir, meta); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v", err)
	}
}
