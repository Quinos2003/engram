package lsm

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func sampleManifest() manifest {
	return manifest{nextFile: 9, walNum: 8, tables: []tableMeta{
		{num: 3, size: 4000, entries: 40, minSeq: 1, maxSeq: 40},
		{num: 7, size: 900, entries: 5, minSeq: 41, maxSeq: 45},
	}}
}

func TestManifestRoundTripAndReplace(t *testing.T) {
	dir := t.TempDir()
	if _, found, err := readManifest(OSFS{}, dir); found || err != nil {
		t.Fatalf("empty dir: found %v, %v", found, err)
	}
	first := manifest{nextFile: 2, walNum: 1}
	if err := writeManifest(OSFS{}, dir, first); err != nil {
		t.Fatal(err)
	}
	got, found, err := readManifest(OSFS{}, dir)
	if err != nil || !found || !reflect.DeepEqual(got, first) {
		t.Fatalf("got %+v, found %v, %v", got, found, err)
	}
	want := sampleManifest()
	if err := writeManifest(OSFS{}, dir, want); err != nil {
		t.Fatal(err)
	}
	got, _, err = readManifest(OSFS{}, dir)
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("after replace got %+v, %v", got, err)
	}
	names, _ := (OSFS{}).ReadDir(dir)
	if len(names) != 1 || names[0] != manifestName {
		t.Fatalf("directory holds %v", names)
	}
}

// Flipping any byte, cutting the file anywhere, or adding bytes makes the
// manifest fail to load with ErrCorrupt.
func TestManifestDamageIsCorrupt(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, manifestName)
	data := sampleManifest().encode()
	load := func(b []byte) error {
		if err := os.WriteFile(path, b, 0o644); err != nil {
			t.Fatal(err)
		}
		_, _, err := readManifest(OSFS{}, dir)
		return err
	}
	if err := load(data); err != nil {
		t.Fatal(err)
	}
	for i := range data {
		bad := append([]byte(nil), data...)
		bad[i] ^= 0x10
		if err := load(bad); !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("flip at byte %d: got %v", i, err)
		}
	}
	for cut := 0; cut < len(data); cut++ {
		if err := load(data[:cut]); !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("cut to %d bytes: got %v", cut, err)
		}
	}
	if err := load(append(append([]byte(nil), data...), 0)); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("trailing byte: got %v", err)
	}
}

func TestManifestRejectsImpossibleContent(t *testing.T) {
	cases := map[string]manifest{
		"wal number zero":      {nextFile: 2, walNum: 0},
		"wal past next file":   {nextFile: 2, walNum: 2},
		"table reuses wal":     {nextFile: 5, walNum: 1, tables: []tableMeta{{num: 1, size: 1, entries: 1, minSeq: 1, maxSeq: 1}}},
		"overlapping tables":   {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 1, size: 1, entries: 5, minSeq: 1, maxSeq: 5}, {num: 2, size: 1, entries: 2, minSeq: 5, maxSeq: 6}}},
		"first table missing":  {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 2, size: 1, entries: 2, minSeq: 6, maxSeq: 7}}},
		"middle table missing": {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 1, size: 1, entries: 5, minSeq: 1, maxSeq: 5}, {num: 3, size: 1, entries: 2, minSeq: 9, maxSeq: 10}}},
		"tables out of order":  {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 2, size: 1, entries: 2, minSeq: 6, maxSeq: 7}, {num: 1, size: 1, entries: 5, minSeq: 1, maxSeq: 5}}},
		"versions missing":     {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 1, size: 1, entries: 4, minSeq: 1, maxSeq: 5}}},
		"too many versions":    {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 1, size: 1, entries: 6, minSeq: 1, maxSeq: 5}}},
		"table with no rows":   {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 1, size: 1, minSeq: 1, maxSeq: 1}}},
		"table past next file": {nextFile: 5, walNum: 4, tables: []tableMeta{{num: 6, size: 1, entries: 1, minSeq: 1, maxSeq: 1}}},
	}
	for name, m := range cases {
		if _, err := decodeManifest(m.encode()); !errors.Is(err, domain.ErrCorrupt) {
			t.Errorf("%s: got %v", name, err)
		}
	}
}
