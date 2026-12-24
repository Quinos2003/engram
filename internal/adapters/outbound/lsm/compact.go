package lsm

import "fmt"

// Compact merges all tables into one. It is a no-op with fewer than two
// tables. Every version is kept: as-of reads need the full history, so a
// merge only reduces the number of files a read has to look at.
func (db *DB) Compact() error {
	db.writeMu.Lock()
	defer db.writeMu.Unlock()
	if err := db.writable(); err != nil {
		return err
	}
	return db.compactLocked()
}

// compactLocked does the merge. The caller holds writeMu. Any error leaves
// the store refusing writes.
//
// The steps, and what a crash after each one leaves behind:
//
//  1. Write the merged table (temp file, fsync, rename, fsync directory).
//     Crash: a table the manifest does not name. Open deletes it; the
//     input tables are untouched.
//  2. Replace the manifest so it lists only the merged table. This is the
//     commit point. Crash after it: the input tables are no longer named,
//     and open deletes them.
//  3. Swap the in-memory table list, then close and delete the inputs.
//
// Readers hold mu for the whole of a read, so once the swap in step 3 has
// taken mu no reader is still using an input table.
func (db *DB) compactLocked() (err error) {
	if len(db.tables) < 2 {
		return nil
	}
	defer func() {
		if err != nil {
			db.failed = err
		}
	}()
	num := db.man.nextFile
	srcs := make([]iterator, len(db.tables))
	var entries uint64
	for i, t := range db.tables {
		srcs[i] = t.iter()
		entries += t.meta.entries
	}
	meta, err := writeTable(db.fs, db.dir, num, newMergeIter(srcs...), db.opts.BlockBytes)
	if err != nil {
		return err
	}
	if meta.entries != entries {
		// Never install a merge that lost or gained a version.
		db.fs.Remove(tablePath(db.dir, num))
		return fmt.Errorf("lsm: merge wrote %d versions from %d", meta.entries, entries)
	}
	merged, err := openTable(db.fs, db.dir, meta)
	if err != nil {
		return err
	}
	man := manifest{nextFile: num + 1, walNum: db.man.walNum, tables: []tableMeta{meta}}
	if err = writeManifest(db.fs, db.dir, man); err != nil {
		merged.close()
		return err
	}

	db.mu.Lock()
	old := db.tables
	db.tables = []*table{merged}
	db.mu.Unlock()
	db.man = man

	// If removing an input fails, the next open removes it.
	for _, t := range old {
		t.close()
		db.fs.Remove(tablePath(db.dir, t.meta.num))
	}
	return nil
}
