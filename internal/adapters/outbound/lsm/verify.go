package lsm

import (
	"context"
)

// Verify reads every block of every table and the whole WAL and checks
// them: checksums, key order, entry counts, sequence ranges, and that the
// WAL matches the memtable. It returns an error wrapping domain.ErrCorrupt
// on the first thing that is wrong.
//
// Normal reads only check the blocks they touch, so damage in a block
// nobody reads stays hidden until a merge reaches it. Verify finds it.
//
// It reads the whole store, so it takes time in proportion to the store
// size. Reads and appends carry on while tables are checked; merges wait.
// Appends wait while the WAL is checked, which is at most one memtable of
// data.
func (db *DB) Verify(ctx context.Context) error {
	// Holding compactMu keeps every table in the snapshot open.
	db.compactMu.Lock()
	defer db.compactMu.Unlock()
	db.mu.RLock()
	if db.closed {
		db.mu.RUnlock()
		return ErrClosed
	}
	tables := append([]*table(nil), db.tables...)
	db.mu.RUnlock()
	for _, t := range tables {
		if err := t.verify(ctx); err != nil {
			return err
		}
	}

	db.writeMu.Lock()
	defer db.writeMu.Unlock()
	if db.closed {
		return ErrClosed
	}
	if db.failed != nil {
		// A failed write may have left a partial entry in the WAL. That is
		// expected and is cleaned up by the next open.
		return nil
	}
	data, err := readFile(db.fs, walPath(db.dir, db.man.walNum))
	if err != nil {
		return err
	}
	entries, valid, err := parseWAL(data)
	if err != nil {
		return err
	}
	if valid != len(data) || len(entries) != db.mem.count {
		return corruptf("wal %d holds %d complete entries in %d of %d bytes, memtable holds %d",
			db.man.walNum, len(entries), valid, len(data), db.mem.count)
	}
	for _, e := range entries {
		if got, ok := db.mem.get(e.id, e.seq); !ok || got != e {
			return corruptf("wal %d entry %q/%d differs from the memtable", db.man.walNum, e.id, e.seq)
		}
	}
	return nil
}

// verify reads the whole table and checks it against its index, bloom
// filter and footer.
func (t *table) verify(ctx context.Context) error {
	var (
		count   uint64
		prevID  string
		prevSeq uint64
	)
	for i, ie := range t.index {
		if err := ctx.Err(); err != nil {
			return err
		}
		block, err := t.readBlock(i)
		if err != nil {
			return err
		}
		for len(block) > 0 {
			r, n, ok := readRaw(block)
			if !ok {
				return corruptf("table %d block %d is malformed", t.meta.num, i)
			}
			id := string(r.id)
			if count > 0 && !keyLess(prevID, prevSeq, id, r.seq) {
				return corruptf("table %d block %d is out of order at %q/%d", t.meta.num, i, id, r.seq)
			}
			if r.seq < t.meta.minSeq || r.seq > t.meta.maxSeq {
				return corruptf("table %d holds sequence %d outside %d to %d", t.meta.num, r.seq, t.meta.minSeq, t.meta.maxSeq)
			}
			if id != prevID && !t.bloom.mayContain(id) {
				return corruptf("table %d bloom filter misses %q", t.meta.num, id)
			}
			prevID, prevSeq = id, r.seq
			count++
			block = block[n:]
		}
		if prevID != ie.lastID || prevSeq != ie.lastSeq {
			return corruptf("table %d block %d does not end at its index key", t.meta.num, i)
		}
	}
	if count != t.meta.entries {
		return corruptf("table %d holds %d versions, footer says %d", t.meta.num, count, t.meta.entries)
	}
	return nil
}
