package lsm

import (
	"errors"
	"fmt"
	"sync/atomic"
)

// errMergeStopped is returned inside a merge that was cut short because
// the store is closing.
var errMergeStopped = errors.New("lsm: merge stopped, store is closing")

// Compact merges all tables into one. It is a no-op with fewer than two
// tables. Tables flushed while it runs are kept as they are. Appends are
// not blocked while the merged table is built.
//
// The store merges on its own in the background (see Options.CompactAt), so
// this is only for a caller that wants a single table now.
func (db *DB) Compact() error {
	db.compactMu.Lock()
	defer db.compactMu.Unlock()
	tables, err := db.snapshotTables()
	if err != nil || len(tables) < 2 {
		return err
	}
	return db.mergeTables(tables)
}

// compactTiered runs one merge chosen by the size-tiered policy. It
// reports whether there was one to run.
func (db *DB) compactTiered() (bool, error) {
	db.compactMu.Lock()
	defer db.compactMu.Unlock()
	tables, err := db.snapshotTables()
	if err != nil {
		return false, err
	}
	sizes := make([]uint64, len(tables))
	for i, t := range tables {
		sizes[i] = t.meta.size
	}
	lo, hi, ok := pickRun(sizes, db.tierRun)
	if !ok {
		return false, nil
	}
	return true, db.mergeTables(tables[lo:hi])
}

// snapshotTables returns the current table list, or why the store cannot
// merge.
func (db *DB) snapshotTables() ([]*table, error) {
	db.writeMu.Lock()
	defer db.writeMu.Unlock()
	if err := db.writable(); err != nil {
		return nil, err
	}
	return append([]*table(nil), db.tables...), nil
}

// mergeTables merges inputs, which are neighbours in the table list, into
// one table that takes their place. The caller holds compactMu, so there is
// one merge at a time and nothing else closes a table.
//
// The steps, and what a crash after each one leaves behind:
//
//  1. Take the next file number (under writeMu, briefly).
//  2. Write the merged table (temp file, fsync, rename, fsync directory).
//     No lock is held: the inputs are immutable, and appends and flushes
//     carry on. Crash: a table the manifest does not name. Open deletes
//     it; the inputs are untouched.
//  3. Under writeMu, replace the manifest: the current table list with the
//     inputs swapped for the merged table. Tables flushed during step 2
//     are in the current list and stay in it. This is the commit point.
//     Crash after it: the inputs are no longer named, and open deletes
//     them.
//  4. Swap the in-memory table list, release writeMu, then close and
//     delete the inputs.
//
// Appends wait for a merge only during steps 1, 3 and the swap in 4: one
// small manifest write, however large the merge.
//
// Readers hold mu for the whole of a read, so once the swap has taken mu
// no reader is still using an input.
//
// An error before step 3 leaves the store as it was. An error in step 3
// leaves it refusing writes, because the manifest on disk is then unknown.
func (db *DB) mergeTables(inputs []*table) error {
	db.writeMu.Lock()
	if err := db.writable(); err != nil {
		db.writeMu.Unlock()
		return err
	}
	num := db.nextFile
	db.nextFile++
	db.writeMu.Unlock()

	srcs := make([]iterator, len(inputs))
	var entries uint64
	for i, t := range inputs {
		srcs[i] = t.iter()
		entries += t.meta.entries
	}
	it := &stoppableIter{it: newMergeIter(srcs...), stop: &db.closing}
	meta, err := writeTable(db.fs, db.dir, num, it, db.opts.BlockBytes)
	if err != nil {
		if errors.Is(err, errMergeStopped) {
			return ErrClosed
		}
		return err
	}
	discard := func() { db.fs.Remove(tablePath(db.dir, num)) } // best effort; open removes it anyway
	if meta.entries != entries {
		// Never install a merge that lost or gained a version.
		discard()
		return fmt.Errorf("lsm: merge wrote %d versions from %d", meta.entries, entries)
	}
	merged, err := openTable(db.fs, db.dir, meta)
	if err != nil {
		discard()
		return err
	}
	if db.hookBeforeMergeCommit != nil {
		db.hookBeforeMergeCommit()
	}

	db.writeMu.Lock()
	if err := db.writable(); err != nil {
		db.writeMu.Unlock()
		merged.close()
		discard()
		return err
	}
	// Find the inputs in the current list. Only flushes ran since the
	// snapshot, and they only add at the end, so the run is still there.
	at := -1
	for i, t := range db.tables {
		if t == inputs[0] {
			at = i
			break
		}
	}
	if at < 0 || at+len(inputs) > len(db.tables) || db.tables[at+len(inputs)-1] != inputs[len(inputs)-1] {
		db.writeMu.Unlock()
		merged.close()
		discard()
		return errors.New("lsm: merge inputs are no longer in the table list")
	}
	end := at + len(inputs)
	metas := append(append(append([]tableMeta(nil), db.man.tables[:at]...), meta), db.man.tables[end:]...)
	tables := append(append(append([]*table(nil), db.tables[:at]...), merged), db.tables[end:]...)
	man := manifest{nextFile: db.nextFile, walNum: db.man.walNum, tables: metas}
	if err := writeManifest(db.fs, db.dir, man); err != nil {
		db.failed = err
		db.writeMu.Unlock()
		merged.close()
		return err
	}
	db.mu.Lock()
	db.tables = tables
	db.mu.Unlock()
	db.man = man
	db.writeMu.Unlock()

	// If removing an input fails, the next open removes it.
	for _, t := range inputs {
		t.close()
		db.fs.Remove(tablePath(db.dir, t.meta.num))
	}
	return nil
}

// stoppableIter ends a merge early once stop is set, so Close does not
// wait for a large merge to finish.
type stoppableIter struct {
	it   iterator
	stop *atomic.Bool
}

func (s *stoppableIter) next() (entry, bool, error) {
	if s.stop.Load() {
		return entry{}, false, errMergeStopped
	}
	return s.it.next()
}

// background runs size-tiered merges whenever a flush adds a table.
func (db *DB) background() {
	defer db.bg.Done()
	for {
		select {
		case <-db.quit:
			return
		case <-db.wake:
		}
		db.backgroundPass()
	}
}

// backgroundPass runs size-tiered merges until there is nothing left to
// merge, one fails, or the store is closing.
//
// A failure is remembered, counted and passed to OnBackgroundError. Only a
// merge that succeeds clears it: a pass that finds nothing to merge says
// nothing about whether the last failure has gone away.
func (db *DB) backgroundPass() {
	for !db.closing.Load() {
		did, err := db.compactTiered()
		if errors.Is(err, ErrClosed) {
			return
		}
		if err != nil {
			db.bgMu.Lock()
			db.bgErr = err
			db.bgFailures++
			db.bgMu.Unlock()
			if db.opts.OnBackgroundError != nil {
				db.opts.OnBackgroundError(err)
			}
			return
		}
		if !did {
			return
		}
		db.bgMu.Lock()
		db.bgErr, db.bgFailures = nil, 0
		db.bgMu.Unlock()
	}
}

// kick tells the background goroutine there may be something to merge.
func (db *DB) kick() {
	select {
	case db.wake <- struct{}{}:
	default: // a wake-up is already pending
	}
}

// stop ends the background goroutine and cuts short any merge in progress.
func (db *DB) stop() {
	db.stopOnce.Do(func() {
		db.closing.Store(true)
		close(db.quit)
	})
	db.bg.Wait()
}

// BackgroundError returns the error of the last failed background merge,
// or nil if none has failed since the last one that succeeded. A merge that
// fails before its manifest update changes nothing, and the next flush
// tries again.
func (db *DB) BackgroundError() error {
	db.bgMu.Lock()
	defer db.bgMu.Unlock()
	return db.bgErr
}

// BackgroundFailures returns how many background merges have failed in a
// row. It goes back to zero when one succeeds.
func (db *DB) BackgroundFailures() int {
	db.bgMu.Lock()
	defer db.bgMu.Unlock()
	return db.bgFailures
}
