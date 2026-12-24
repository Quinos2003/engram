package lsm

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The crash tests are only as good as the fault filesystem, so check that
// it loses what a real disk may lose and keeps what it must keep.
func TestFaultFSPowerLossModels(t *testing.T) {
	setup := func(t *testing.T) (*faultFS, string) {
		dir := t.TempDir()
		fsys := newFaultFS(1)
		// durable: written, synced, directory synced.
		f, _ := fsys.Create(filepath.Join(dir, "durable"))
		f.Write([]byte("0123456789"))
		f.Sync()
		fsys.SyncDir(dir)
		// then five more bytes that are not synced.
		f.Write([]byte("abcde"))
		f.Close()
		// old gets replaced by a rename that is not directory-synced. The
		// creation of new.tmp is not directory-synced either.
		g, _ := fsys.Create(filepath.Join(dir, "old"))
		g.Write([]byte("old"))
		g.Sync()
		g.Close()
		fsys.SyncDir(dir)
		h, _ := fsys.Create(filepath.Join(dir, "new.tmp"))
		h.Write([]byte("new"))
		h.Sync()
		h.Close()
		fsys.Rename(filepath.Join(dir, "new.tmp"), filepath.Join(dir, "old"))
		// gone is removed without a directory sync.
		fsys.inner.Create(filepath.Join(dir, "gone"))
		fsys.Remove(filepath.Join(dir, "gone"))
		return fsys, dir
	}
	read := func(dir, name string) string {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return "<missing>"
		}
		return string(b)
	}

	fsys, dir := setup(t)
	fsys.powerLoss(t, keepAll)
	if read(dir, "durable") != "0123456789abcde" || read(dir, "old") != "new" || read(dir, "gone") != "<missing>" {
		t.Errorf("keepAll: durable=%q old=%q gone=%q", read(dir, "durable"), read(dir, "old"), read(dir, "gone"))
	}

	fsys, dir = setup(t)
	fsys.powerLoss(t, loseAll)
	if read(dir, "durable") != "0123456789" || read(dir, "old") != "old" || read(dir, "new.tmp") != "<missing>" || read(dir, "gone") != "" {
		t.Errorf("loseAll: durable=%q old=%q new.tmp=%q gone=%q", read(dir, "durable"), read(dir, "old"), read(dir, "new.tmp"), read(dir, "gone"))
	}

	fsys, dir = setup(t)
	fsys.powerLoss(t, zeroFill)
	if read(dir, "durable") != "0123456789\x00\x00\x00\x00\x00" || read(dir, "old") != "new" {
		t.Errorf("zeroFill: durable=%q old=%q", read(dir, "durable"), read(dir, "old"))
	}

	fsys, dir = setup(t)
	fsys.powerLoss(t, garbageFill)
	if d := read(dir, "durable"); len(d) != 15 || d[:10] != "0123456789" || d[10:] == "abcde" || d[10:] == "\x00\x00\x00\x00\x00" {
		t.Errorf("garbageFill: durable=%q", d)
	}

	for seed := int64(0); seed < 20; seed++ {
		fsys, dir = setup(t)
		fsys.rng.Seed(seed)
		fsys.powerLoss(t, zeroPartial)
		d := read(dir, "durable")
		kept := strings.TrimRight(d, "\x00")
		if len(d) != 15 || len(kept) < 10 || kept != "0123456789abcde"[:len(kept)] {
			t.Errorf("zeroPartial seed %d: durable=%q", seed, d)
		}
	}

	for seed := int64(0); seed < 20; seed++ {
		fsys, dir = setup(t)
		fsys.rng.Seed(seed)
		fsys.powerLoss(t, loseRandom)
		if d := read(dir, "durable"); len(d) < 10 || d != "0123456789abcde"[:len(d)] {
			t.Errorf("loseRandom seed %d: durable=%q", seed, d)
		}
		if o := read(dir, "old"); o != "old" && o != "new" {
			t.Errorf("loseRandom seed %d: old=%q", seed, o)
		}
	}
}

func TestFaultFSDiesAtChosenOperation(t *testing.T) {
	dir := t.TempDir()
	fsys := newFaultFS(1)
	fsys.crashAt = 2
	f, err := fsys.Create(filepath.Join(dir, "f")) // op 0
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write([]byte("aaaa")); err != nil { // op 1
		t.Fatal(err)
	}
	n, err := f.Write([]byte("bbbbbbbb")) // op 2: dies part way
	if !errors.Is(err, errCrashed) || n >= 8 {
		t.Fatalf("write at crash: n=%d err=%v", n, err)
	}
	if err := f.Sync(); !errors.Is(err, errCrashed) {
		t.Fatalf("sync after crash: %v", err)
	}
	if _, err := fsys.ReadDir(dir); !errors.Is(err, errCrashed) {
		t.Fatalf("readdir after crash: %v", err)
	}
	f.Close()
	if st, _ := os.Stat(filepath.Join(dir, "f")); st.Size() != int64(4+n) {
		t.Fatalf("file is %d bytes, want %d", st.Size(), 4+n)
	}
}
