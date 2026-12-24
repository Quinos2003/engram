package lsm

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func openTest(t *testing.T, dir string, opts Options) *DB {
	t.Helper()
	db, err := Open(dir, opts)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	return db
}

func TestEmptyStore(t *testing.T) {
	db := openTest(t, t.TempDir(), Options{})
	checkAll(t, db, &refLog{}, 1)
	if _, err := db.Get(bg, "x", 0); !errors.Is(err, domain.ErrNotFound) {
		t.Fatalf("Get on empty store: %v", err)
	}
}

func TestAppendGetScanAsOf(t *testing.T) {
	db := openTest(t, t.TempDir(), Options{})
	ref := &refLog{}
	mustAppend(t, db, ref, "b", "b one", false)
	mustAppend(t, db, ref, "a", "a one", false)
	mustAppend(t, db, ref, "b", "b two", false)
	mustAppend(t, db, ref, "a", "", true)
	mustAppend(t, db, ref, "a\x00", strings.Repeat("large ", 10_000), false)
	mustAppend(t, db, ref, "a", "a back", false)
	mustAppend(t, db, ref, "\xff\x00", "bytes", false)
	checkAll(t, db, ref, 1)

	// Spot checks written out by hand, so the reference is not the only
	// judge.
	if r, err := db.Get(bg, "a", 3); err != nil || r.Seq != 2 || r.Text != "a one" {
		t.Fatalf("a at 3: %+v, %v", r, err)
	}
	if _, err := db.Get(bg, "a", 5); !errors.Is(err, domain.ErrNotFound) {
		t.Fatalf("a at 5, after its delete: %v", err)
	}
	if r, err := db.Get(bg, "a", 6); err != nil || r.Seq != 6 {
		t.Fatalf("a at 6: %+v, %v", r, err)
	}
	recs, err := db.Scan(bg, 4)
	if err != nil || len(recs) != 1 || recs[0].ID != "b" || recs[0].Seq != 3 {
		t.Fatalf("scan at 4: %+v, %v", recs, err)
	}
}

func TestReopenKeepsRecordsAndSequences(t *testing.T) {
	dir := t.TempDir()
	ref := &refLog{}
	db := openTest(t, dir, Options{})
	mustAppend(t, db, ref, "a", "one", false)
	mustAppend(t, db, ref, "b", "two", false)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openTest(t, dir, Options{})
	checkAll(t, db, ref, 1)
	mustAppend(t, db, ref, "a", "three", false) // must get sequence 3
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	db = openTest(t, dir, Options{})
	checkAll(t, db, ref, 1)
}

func TestAppendRejectsEmptyID(t *testing.T) {
	db := openTest(t, t.TempDir(), Options{})
	if _, err := db.Append(bg, "", "text", false); !errors.Is(err, domain.ErrEmptyID) {
		t.Fatalf("got %v", err)
	}
	if last, _ := db.LastSeq(bg); last != 0 {
		t.Fatalf("rejected append used sequence %d", last)
	}
}

func TestClosedStoreAndCancelledContext(t *testing.T) {
	db := openTest(t, t.TempDir(), Options{})
	ctx, cancel := context.WithCancel(bg)
	cancel()
	if _, err := db.Append(ctx, "a", "x", false); !errors.Is(err, context.Canceled) {
		t.Errorf("Append with cancelled context: %v", err)
	}
	if _, err := db.Get(ctx, "a", 1); !errors.Is(err, context.Canceled) {
		t.Errorf("Get with cancelled context: %v", err)
	}
	if _, err := db.Scan(ctx, 1); !errors.Is(err, context.Canceled) {
		t.Errorf("Scan with cancelled context: %v", err)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if err := db.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := db.Append(bg, "a", "x", false); !errors.Is(err, ErrClosed) {
		t.Errorf("Append after Close: %v", err)
	}
	if _, err := db.Get(bg, "a", 1); !errors.Is(err, ErrClosed) {
		t.Errorf("Get after Close: %v", err)
	}
	if _, err := db.Scan(bg, 1); !errors.Is(err, ErrClosed) {
		t.Errorf("Scan after Close: %v", err)
	}
	if _, err := db.LastSeq(bg); !errors.Is(err, ErrClosed) {
		t.Errorf("LastSeq after Close: %v", err)
	}
}

func TestSecondOpenIsRefused(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{})
	if _, err := Open(dir, Options{}); !errors.Is(err, ErrLocked) {
		t.Fatalf("second Open: %v, want ErrLocked", err)
	}
	if _, err := db.Append(bg, "a", "still works", false); err != nil {
		t.Fatal(err)
	}
	db.Close()
	db2, err := Open(dir, Options{})
	if err != nil {
		t.Fatalf("Open after Close: %v", err)
	}
	db2.Close()
}

// A failed open must not keep the directory locked.
func TestFailedOpenReleasesLock(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, manifestName), []byte("junk"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v", err)
	}
	os.Remove(filepath.Join(dir, manifestName))
	db, err := Open(dir, Options{})
	if err != nil {
		t.Fatalf("Open after the bad manifest was removed: %v", err)
	}
	db.Close()
}

func TestOpenRemovesTempFiles(t *testing.T) {
	dir := t.TempDir()
	ref := &refLog{}
	db := openTest(t, dir, Options{})
	mustAppend(t, db, ref, "a", "one", false)
	db.Close()
	for _, name := range []string{"000009.sst.tmp", "MANIFEST.tmp"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("half written"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	db = openTest(t, dir, Options{})
	checkAll(t, db, ref, 1)
	names, _ := (OSFS{}).ReadDir(dir)
	for _, name := range names {
		if strings.HasSuffix(name, tmpSuffix) {
			t.Errorf("%s survived open", name)
		}
	}
}

// Data files with no manifest mean the manifest was lost. Starting an empty
// store on top of them would hide every record.
func TestOpenRefusesDataWithoutManifest(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{})
	if _, err := db.Append(bg, "a", "one", false); err != nil {
		t.Fatal(err)
	}
	db.Close()
	if err := os.Remove(filepath.Join(dir, manifestName)); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v, want ErrCorrupt", err)
	}
}

func TestOpenRefusesMissingWAL(t *testing.T) {
	dir := t.TempDir()
	db := openTest(t, dir, Options{})
	db.Close()
	if err := os.Remove(walPath(dir, 1)); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v, want ErrCorrupt", err)
	}
}
