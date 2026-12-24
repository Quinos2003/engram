package lsm

import (
	"fmt"
	"math/rand"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// noSyncFS is the real filesystem with fsync turned off. It shows what the
// engine costs without the disk flush.
type noSyncFS struct{ OSFS }

type noSyncFile struct{ File }

func (noSyncFile) Sync() error { return nil }

func (n noSyncFS) Create(name string) (File, error) {
	f, err := n.OSFS.Create(name)
	return noSyncFile{f}, err
}

func (n noSyncFS) OpenAppend(name string) (File, error) {
	f, err := n.OSFS.OpenAppend(name)
	return noSyncFile{f}, err
}

func (noSyncFS) SyncDir(string) error { return nil }

const benchIDs = 5000

func benchID(i int) domain.RecordID { return domain.RecordID(fmt.Sprintf("record-%06d", i%benchIDs)) }

// BenchmarkAppend writes 1 KiB records. "fsync" is the real cost of a
// durable write on this disk; "nosync" is the engine alone.
func BenchmarkAppend(b *testing.B) {
	text := strings.Repeat("x", 1024)
	for name, fsys := range map[string]FS{"fsync": OSFS{}, "nosync": noSyncFS{}} {
		b.Run(name, func(b *testing.B) {
			db, err := Open(b.TempDir(), Options{FS: fsys})
			if err != nil {
				b.Fatal(err)
			}
			defer db.Close()
			b.SetBytes(int64(len(text)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := db.Append(bg, benchID(i), text, false); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkGet reads 1 KiB records out of 15000 versions of 5000 ids.
func BenchmarkGet(b *testing.B) {
	text := strings.Repeat("x", 1024)
	const versions = 3 * benchIDs
	build := func(b *testing.B, opts Options, after func(*DB)) *DB {
		opts.FS = noSyncFS{}
		db, err := Open(b.TempDir(), opts)
		if err != nil {
			b.Fatal(err)
		}
		b.Cleanup(func() { db.Close() })
		for i := 0; i < versions; i++ {
			if _, err := db.Append(bg, benchID(i), text, false); err != nil {
				b.Fatal(err)
			}
		}
		after(db)
		return db
	}
	cases := []struct {
		name  string
		opts  Options
		after func(*DB)
		asOf  func(*rand.Rand) domain.Seq
	}{
		{"memtable/latest", Options{MemtableBytes: 1 << 30}, func(*DB) {}, func(*rand.Rand) domain.Seq { return versions }},
		{"one-table/latest", Options{MemtableBytes: 1 << 30}, func(db *DB) { db.Flush() }, func(*rand.Rand) domain.Seq { return versions }},
		{"one-table/as-of", Options{MemtableBytes: 1 << 30}, func(db *DB) { db.Flush() },
			func(r *rand.Rand) domain.Seq { return domain.Seq(1 + r.Intn(versions)) }},
		{"three-tables/latest", Options{MemtableBytes: 6 << 20, CompactAt: -1}, func(db *DB) { db.Flush() },
			func(*rand.Rand) domain.Seq { return versions }},
	}
	for _, c := range cases {
		b.Run(c.name, func(b *testing.B) {
			db := build(b, c.opts, c.after)
			rng := rand.New(rand.NewSource(1))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_, err := db.Get(bg, benchID(rng.Intn(benchIDs)), c.asOf(rng))
				if err != nil && err != domain.ErrNotFound {
					b.Fatal(err)
				}
			}
		})
	}
}
