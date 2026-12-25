package lsm

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// corruptStore builds a store with two tables and entries still in the
// WAL, closes it and returns what it should hold.
func corruptStore(t *testing.T) (dir string, ref *refLog) {
	t.Helper()
	dir = t.TempDir()
	ref = &refLog{}
	db := openTest(t, dir, Options{CompactAt: -1, BlockBytes: 256})
	for round := 0; round < 3; round++ {
		for i := 0; i < 10; i++ {
			id := domain.RecordID(fmt.Sprintf("id-%d", (i+round*3)%12))
			mustAppend(t, db, ref, id, fmt.Sprintf("round %d item %d %s", round, i, strings.Repeat("q", 30+i*9)), i == 7)
		}
		if round < 2 {
			if err := db.Flush(); err != nil {
				t.Fatal(err)
			}
		}
	}
	if len(db.tables) != 2 || db.mem.count != 10 {
		t.Fatalf("setup: %d tables, %d in memtable", len(db.tables), db.mem.count)
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	return dir, ref
}

// readAllOrCorrupt opens the store and reads everything at every as-of.
// Each call must return the right answer or ErrCorrupt; a wrong answer
// fails the test. It reports whether ErrCorrupt was seen anywhere.
func readAllOrCorrupt(t *testing.T, dir string, ref *refLog, what string) (sawCorrupt bool) {
	t.Helper()
	db, err := Open(dir, Options{CompactAt: -1})
	if errors.Is(err, domain.ErrCorrupt) {
		return true
	}
	if err != nil {
		t.Fatalf("%s: Open: %v", what, err)
	}
	defer db.Close()
	if last, err := db.LastSeq(bg); err != nil || last != ref.last() {
		t.Fatalf("%s: LastSeq = %d, %v; want %d", what, last, err, ref.last())
	}
	ids := ref.ids()
	for asOf := domain.Seq(0); asOf <= ref.last(); asOf++ {
		got, err := db.Scan(bg, asOf)
		switch want := ref.scan(asOf); {
		case errors.Is(err, domain.ErrCorrupt):
			sawCorrupt = true
		case err != nil:
			t.Fatalf("%s: Scan(%d): %v", what, asOf, err)
		case len(got) != len(want):
			t.Fatalf("%s: Scan(%d) returned %d records, want %d", what, asOf, len(got), len(want))
		default:
			for i := range got {
				if got[i] != want[i] {
					t.Fatalf("%s: Scan(%d) returned wrong data for %q", what, asOf, want[i].ID)
				}
			}
		}
		for _, id := range ids {
			want, live := ref.get(id, asOf)
			got, err := db.Get(bg, id, asOf)
			switch {
			case errors.Is(err, domain.ErrCorrupt):
				sawCorrupt = true
			case errors.Is(err, domain.ErrNotFound):
				if live {
					t.Fatalf("%s: Get(%q, %d) lost a record", what, id, asOf)
				}
			case err != nil:
				t.Fatalf("%s: Get(%q, %d): %v", what, id, asOf, err)
			case !live || got != want:
				t.Fatalf("%s: Get(%q, %d) returned wrong data", what, id, asOf)
			}
		}
	}
	return sawCorrupt
}

// flipEachByte flips one byte of the file at a time and checks that the
// store notices every time and never hands back wrong data.
func flipEachByte(t *testing.T, dir string, ref *refLog, path string, stride int) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if readAllOrCorrupt(t, dir, ref, "undamaged store") {
		t.Fatal("undamaged store reported corruption")
	}
	for i := 0; i < len(data); i += stride {
		bad := append([]byte(nil), data...)
		bad[i] ^= 0x20
		if err := os.WriteFile(path, bad, 0o644); err != nil {
			t.Fatal(err)
		}
		what := fmt.Sprintf("%s with byte %d of %d flipped", filepath.Base(path), i, len(data))
		if !readAllOrCorrupt(t, dir, ref, what) {
			t.Fatalf("%s: no read reported ErrCorrupt", what)
		}
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if readAllOrCorrupt(t, dir, ref, "restored store") {
		t.Fatal("restored store reported corruption")
	}
}

func liveFiles(t *testing.T, dir, suffix string) []string {
	t.Helper()
	var out []string
	for _, name := range dirNames(t, dir) {
		if strings.HasSuffix(name, suffix) {
			out = append(out, filepath.Join(dir, name))
		}
	}
	if len(out) == 0 {
		t.Fatalf("no %s file in %s", suffix, dir)
	}
	return out
}

// A flipped byte anywhere in the WAL makes Open fail with ErrCorrupt. The
// WAL is all-or-nothing: Open does not hand out a store with part of it.
func TestCorruptWALEntry(t *testing.T) {
	dir, ref := corruptStore(t)
	wal := liveFiles(t, dir, walSuffix)[0]
	flipEachByte(t, dir, ref, wal, 1)

	data, _ := os.ReadFile(wal)
	data[len(data)/2] ^= 0x01 // inside an entry in the middle of the log
	os.WriteFile(wal, data, 0o644)
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("Open with a damaged WAL entry: %v, want ErrCorrupt", err)
	}
}

// A flipped byte anywhere in a table is reported: at Open if it is in the
// header, bloom filter, index or footer, and by the reads that touch the
// block if it is in a data block. Reads of other blocks still succeed and
// are still right.
func TestCorruptTableBlock(t *testing.T) {
	dir, ref := corruptStore(t)
	for _, table := range liveFiles(t, dir, tableSuffix) {
		flipEachByte(t, dir, ref, table, 5)
	}

	// One flip in the first data block: Open succeeds, and a read that
	// needs the block fails.
	table := liveFiles(t, dir, tableSuffix)[0]
	data, _ := os.ReadFile(table)
	data[len(tableMagic)+20] ^= 0x01
	os.WriteFile(table, data, 0o644)
	db, err := Open(dir, Options{CompactAt: -1})
	if err != nil {
		t.Fatalf("Open with a damaged data block: %v", err)
	}
	defer db.Close()
	if _, err := db.Scan(bg, ref.last()); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("Scan over a damaged block: %v, want ErrCorrupt", err)
	}
	// A merge reads every block, so it must refuse too and leave the
	// tables as they were.
	if err := db.Compact(); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("Compact over a damaged block: %v, want ErrCorrupt", err)
	}
	if len(db.tables) != 2 {
		t.Fatalf("%d tables after a refused merge", len(db.tables))
	}
}

// A flipped byte anywhere in the manifest makes Open fail with ErrCorrupt.
func TestCorruptManifest(t *testing.T) {
	dir, ref := corruptStore(t)
	flipEachByte(t, dir, ref, filepath.Join(dir, manifestName), 1)
}

// A table the manifest names but that is gone, cut short, or replaced by
// another valid table is refused at Open.
func TestCorruptMissingOrSwappedTable(t *testing.T) {
	dir, _ := corruptStore(t)
	tables := liveFiles(t, dir, tableSuffix)
	first, _ := os.ReadFile(tables[0])
	second, _ := os.ReadFile(tables[1])

	os.WriteFile(tables[0], second, 0o644)
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("swapped table: %v", err)
	}
	os.WriteFile(tables[0], first[:len(first)-7], 0o644)
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("short table: %v", err)
	}
	os.Remove(tables[0])
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("missing table: %v", err)
	}
}

// Losing a whole table would leave a hole in the sequences. Recovery
// checks that the WAL continues where the tables stop.
func TestCorruptSequenceGap(t *testing.T) {
	dir, _ := corruptStore(t)
	man, _, err := readManifest(OSFS{}, dir)
	if err != nil {
		t.Fatal(err)
	}
	man.tables = man.tables[:1] // forget the newer table
	if err := writeManifest(OSFS{}, dir, man); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir, Options{}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v, want ErrCorrupt", err)
	}
}
