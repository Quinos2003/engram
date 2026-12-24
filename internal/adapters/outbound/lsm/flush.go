package lsm

// Flush writes the memtable to a new table and starts a new WAL. It is a
// no-op when the memtable is empty.
func (db *DB) Flush() error {
	db.writeMu.Lock()
	defer db.writeMu.Unlock()
	if err := db.writable(); err != nil {
		return err
	}
	return db.flushLocked()
}

// flushLocked does the flush. The caller holds writeMu. Any error leaves
// the store refusing writes.
//
// The steps, and what a crash after each one leaves behind:
//
//  1. Write the table (temp file, fsync, rename, fsync directory).
//     Crash: a table the manifest does not name. Open deletes it; the
//     old WAL still has every entry.
//  2. Create the next WAL, empty, and fsync it and the directory.
//     Crash: also a WAL the manifest does not name. Open deletes it.
//  3. Replace the manifest: add the table, switch to the new WAL.
//     This is the commit point. Crash after it: the old WAL is no longer
//     named, and open deletes it. Its entries are all in the table.
//  4. Swap the in-memory state and delete the old WAL.
//
// Appends go to the new WAL only after step 3, so a WAL the manifest does
// not name never holds an acknowledged write.
func (db *DB) flushLocked() (err error) {
	if db.mem.count == 0 {
		return nil
	}
	defer func() {
		if err != nil {
			db.failed = err
		}
	}()
	tableNum, walNum := db.nextFile, db.nextFile+1
	db.nextFile += 2

	// The memtable is read here without mu. That is safe: only a writer
	// changes it, and this goroutine holds writeMu.
	meta, err := writeTable(db.fs, db.dir, tableNum, db.mem.iter(), db.opts.BlockBytes)
	if err != nil {
		return err
	}
	t, err := openTable(db.fs, db.dir, meta)
	if err != nil {
		return err
	}
	w, err := createWAL(db.fs, walPath(db.dir, walNum))
	if err != nil {
		t.close()
		return err
	}
	if err = db.fs.SyncDir(db.dir); err != nil {
		t.close()
		w.close()
		return err
	}
	man := manifest{
		nextFile: db.nextFile,
		walNum:   walNum,
		tables:   append(append([]tableMeta(nil), db.man.tables...), meta),
	}
	if err = writeManifest(db.fs, db.dir, man); err != nil {
		t.close()
		w.close()
		return err
	}

	oldWAL, oldNum := db.wal, db.man.walNum
	db.mu.Lock()
	db.tables = append(db.tables, t)
	db.mem = newMemtable()
	db.mu.Unlock()
	db.wal, db.man = w, man

	// The old WAL is dead weight now. If removing it fails, the next open
	// removes it.
	oldWAL.close()
	db.fs.Remove(walPath(db.dir, oldNum))
	if db.opts.CompactAt > 0 {
		db.kick()
	}
	return nil
}
