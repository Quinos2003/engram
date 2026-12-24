package lsm

import (
	"errors"
	"path/filepath"
	"sort"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func TestOSFSAppendRenameAndRead(t *testing.T) {
	fsys := OSFS{}
	dir := filepath.Join(t.TempDir(), "sub")
	if err := fsys.MkdirAll(dir); err != nil {
		t.Fatal(err)
	}
	tmp, final := filepath.Join(dir, "a.tmp"), filepath.Join(dir, "a")
	f, err := fsys.Create(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write([]byte("hello ")); err != nil {
		t.Fatal(err)
	}
	if err := f.Sync(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if err := fsys.Rename(tmp, final); err != nil {
		t.Fatal(err)
	}
	if err := fsys.SyncDir(dir); err != nil {
		t.Fatal(err)
	}
	f, err = fsys.OpenAppend(final)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Write([]byte("world!!")); err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(11); err != nil {
		t.Fatal(err)
	}
	if size, err := f.Size(); err != nil || size != 11 {
		t.Fatalf("size %d, %v", size, err)
	}
	f.Close()
	got, err := readFile(fsys, final)
	if err != nil || string(got) != "hello world" {
		t.Fatalf("read %q, %v", got, err)
	}
	names, err := fsys.ReadDir(dir)
	sort.Strings(names)
	if err != nil || len(names) != 1 || names[0] != "a" {
		t.Fatalf("dir %v, %v", names, err)
	}
	if err := fsys.Remove(final); err != nil {
		t.Fatal(err)
	}
}

func TestReadAtPastEndIsCorrupt(t *testing.T) {
	fsys := OSFS{}
	name := filepath.Join(t.TempDir(), "f")
	f, err := fsys.Create(name)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	f.Write([]byte("abc"))
	if err := readAt(f, make([]byte, 4), 0); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v", err)
	}
}
