package lsm

import (
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func walEntries() []entry {
	return []entry{
		{id: "a", seq: 1, text: "one"},
		{id: "b\x00", seq: 2, text: strings.Repeat("big ", 5000)},
		{id: "a", seq: 3, deleted: true},
		{id: "c", seq: 4, text: "four"},
	}
}

func writeWAL(t *testing.T, path string, es []entry) {
	t.Helper()
	w, err := createWAL(OSFS{}, path)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range es {
		if err := w.append(e); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.close(); err != nil {
		t.Fatal(err)
	}
}

func TestWALRoundTripAndReopenAppend(t *testing.T) {
	path := filepath.Join(t.TempDir(), "1.wal")
	es := walEntries()
	writeWAL(t, path, es[:2])

	w, got, _, err := openWAL(OSFS{}, path, walOpenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, es[:2]) {
		t.Fatalf("replayed %d entries, want 2", len(got))
	}
	for _, e := range es[2:] {
		if err := w.append(e); err != nil {
			t.Fatal(err)
		}
	}
	w.close()

	w, got, _, err = openWAL(OSFS{}, path, walOpenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	w.close()
	if !reflect.DeepEqual(got, es) {
		t.Fatalf("after reopen got %d entries, want %d", len(got), len(es))
	}
}

func TestWALEmpty(t *testing.T) {
	path := filepath.Join(t.TempDir(), "1.wal")
	writeWAL(t, path, nil)
	w, got, _, err := openWAL(OSFS{}, path, walOpenOptions{})
	if err != nil || len(got) != 0 {
		t.Fatalf("got %d entries, %v", len(got), err)
	}
	w.close()
}
