package lsm

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// A log cut anywhere inside its final entry replays every earlier entry,
// is truncated back to them, and accepts new appends.
func TestWALTornTail(t *testing.T) {
	dir := t.TempDir()
	full := filepath.Join(dir, "full.wal")
	es := []entry{{id: "a", seq: 1, text: "one"}, {id: "b", seq: 2, text: "two"}, {id: "c", seq: 3, text: strings.Repeat("t", 200)}}
	writeWAL(t, full, es[:2])
	st, _ := os.Stat(full)
	keep := st.Size()
	writeWAL(t, full, es)
	data, err := os.ReadFile(full)
	if err != nil {
		t.Fatal(err)
	}
	for cut := keep + 1; cut < int64(len(data)); cut++ {
		path := filepath.Join(dir, "torn.wal")
		if err := os.WriteFile(path, data[:cut], 0o644); err != nil {
			t.Fatal(err)
		}
		w, got, _, err := openWAL(OSFS{}, path, walOpenOptions{})
		if err != nil {
			t.Fatalf("cut at %d: %v", cut, err)
		}
		if !reflect.DeepEqual(got, es[:2]) {
			t.Fatalf("cut at %d: replayed %d entries, want 2", cut, len(got))
		}
		if st, _ := os.Stat(path); st.Size() != keep {
			t.Fatalf("cut at %d: file is %d bytes after open, want %d", cut, st.Size(), keep)
		}
		next := entry{id: "d", seq: 3, text: "after the tear"}
		if err := w.append(next); err != nil {
			t.Fatal(err)
		}
		w.close()
		w, got, _, err = openWAL(OSFS{}, path, walOpenOptions{})
		if err != nil {
			t.Fatalf("cut at %d, reopen: %v", cut, err)
		}
		w.close()
		if want := append(es[:2:2], next); !reflect.DeepEqual(got, want) {
			t.Fatalf("cut at %d: after append got %d entries, want 3", cut, len(got))
		}
	}
}

// Flipping any single byte of a log makes it fail to open with ErrCorrupt.
func TestWALEveryByteFlipIsCorrupt(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "src.wal")
	writeWAL(t, src, []entry{{id: "a", seq: 1, text: "one"}, {id: "b", seq: 2, text: "two"}, {id: "a", seq: 3, deleted: true}})
	data, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "bad.wal")
	for i := range data {
		bad := append([]byte(nil), data...)
		bad[i] ^= 0x40
		if err := os.WriteFile(path, bad, 0o644); err != nil {
			t.Fatal(err)
		}
		w, _, _, err := openWAL(OSFS{}, path, walOpenOptions{})
		if !errors.Is(err, domain.ErrCorrupt) {
			if w != nil {
				w.close()
			}
			t.Fatalf("flip at byte %d of %d: got %v, want ErrCorrupt", i, len(data), err)
		}
	}
}

func TestWALRejectsShortHeader(t *testing.T) {
	path := filepath.Join(t.TempDir(), "1.wal")
	if err := os.WriteFile(path, []byte(walMagic[:5]), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, _, err := openWAL(OSFS{}, path, walOpenOptions{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v", err)
	}
}
