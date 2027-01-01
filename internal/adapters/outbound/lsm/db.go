package lsm

import (
	"context"
	"errors"
	"fmt"
	iofs "io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// Options tunes a store. The zero value is usable.
type Options struct {
	// MemtableBytes is the memtable size that triggers a flush to a table.
	// Default 4 MiB.
	MemtableBytes int
	// CompactAt is the fewest neighbouring tables of similar size that the
	// background merge joins into one. Default 4. A negative value turns
	// background merges off; Compact still works.
	CompactAt int
	// BlockBytes is the target size of a table data block. Default 4096.
	BlockBytes int
	// RecoverTornTail lets Open cut a damaged tail off the WAL instead of
	// failing. It applies only when the damage is at the end of the log,
	// with no intact entry after it. The removed bytes are saved next to
	// the WAL as "NNNNNN.wal.torn" and described by TailRecovery. A torn or
	// all-zero tail is cut off without this option. Leave it off unless an
	// operator has decided to give up whatever the damaged tail held: it
	// can drop a write that was acknowledged. Each recovery saves to a new
	// file; an earlier one is never overwritten.
	RecoverTornTail bool
	// StrictZeroTail makes Open refuse a WAL that ends in zero bytes
	// instead of cutting them off. By default they are cut off, because a
	// filesystem that grew the file but lost the data of the last write
	// leaves exactly that, and reported through TailRecovery, because a
	// lost sector under acknowledged writes also reads back as zeros and
	// cannot be told apart. Set this if silent storage loss worries you
	// more than a refused start after a power cut.
	StrictZeroTail bool
	// ZeroTailLimit is the largest zero tail, in bytes, that one torn
	// append could explain: the largest record you write plus a little
	// framing. A longer zero tail is still cut off, but its report has
	// ExceedsOneEntry set. Default 1 MiB.
	ZeroTailLimit int
	// MaxTables caps the number of tables while background merging is on.
	// When merges keep failing, every flush adds a table and reads slow
	// down without limit; at the cap Append returns ErrTooManyTables, which
	// names the last background error. Compact, or fixing the cause and
	// reopening, clears it. Default 24 times CompactAt. Negative means no
	// cap. Ignored when CompactAt is negative.
	MaxTables int
	// OnBackgroundError, if set, is called with the error of each failed
	// background merge. It runs on the store's background goroutine, so it
	// must not block for long and must not call Close.
	OnBackgroundError func(error)
	// VerifyOnOpen makes Open run Verify before it returns, so damage in
	// any block is found at start-up and not at the first read or merge
	// that reaches it. It reads the whole store.
	VerifyOnOpen bool
	// FS is the filesystem to use. Default is the real one.
	FS FS
}

func (o Options) withDefaults() Options {
	if o.MemtableBytes <= 0 {
		o.MemtableBytes = 4 << 20
	}
	if o.CompactAt == 0 {
		o.CompactAt = 4
	}
	if o.BlockBytes <= 0 {
		o.BlockBytes = 4096
	}
	if o.ZeroTailLimit <= 0 {
		o.ZeroTailLimit = 1 << 20
	}
	if o.FS == nil {
		o.FS = OSFS{}
	}
	return o
}

// maxEntryBytes bounds one record version. The WAL stores the entry length
// in 32 bits.
const maxEntryBytes = 1 << 30

var (
	// ErrClosed is returned by every call on a closed store.
	ErrClosed = errors.New("lsm: store is closed")
	// ErrTooLarge is returned by Append for a record over the size limit.
	ErrTooLarge = errors.New("lsm: record is too large")
	// ErrTooManyTables is returned by Append when the table count has
	// reached Options.MaxTables because background merges are failing or
	// not keeping up.
	ErrTooManyTables = errors.New("lsm: too many tables")
)

// DB is the record log. It implements ports.RecordLog.
type DB struct {
	dir  string
	fs   FS
	opts Options
	lock *os.File

	// compactMu allows one merge at a time and keeps table files open
	// while Verify reads them. It is taken before writeMu, never after.
	compactMu sync.Mutex

	// writeMu serialises everything that changes the store: Append, Flush,
	// the manifest update at the end of a merge, and Close. There is one
	// writer at a time. A merge does not hold it while it builds its table.
	writeMu sync.Mutex

	// mu guards the fields readers use. Writers change them only while
	// holding both writeMu and mu, so a writer may read them under writeMu
	// alone.
	mu      sync.RWMutex
	mem     *memtable
	tables  []*table // oldest first
	lastSeq uint64
	closed  bool

	// Writer state, guarded by writeMu.
	wal      *wal
	man      manifest
	nextFile uint64 // next unused file number; at least man.nextFile
	failed   error

	// Background merging.
	tierRun  int // fewest tables the size-tiered policy merges
	wake     chan struct{}
	quit     chan struct{}
	stopOnce sync.Once
	bg       sync.WaitGroup
	closing  atomic.Bool

	// bgMu guards the outcome of background merges.
	bgMu       sync.Mutex
	bgErr      error // the last failure; cleared only by a merge that succeeds
	bgFailures int   // failures since the last merge that succeeded

	maxTables int // zero means no cap

	// hookBeforeMergeCommit, if set, runs after a merge has built its table
	// and before it takes writeMu to commit. Tests use it to interleave a
	// flush or a crash at that point.
	hookBeforeMergeCommit func()

	tailReport *TailReport // set once by Open
}

var _ ports.RecordLog = (*DB)(nil)

// Open opens the store in dir, creating it if needed, and recovers it to
// the last acknowledged write. It returns ErrLocked if another open store
// holds the directory and an error wrapping domain.ErrCorrupt if a file
// fails its checks.
func Open(dir string, opts Options) (*DB, error) {
	opts = opts.withDefaults()
	if err := opts.FS.MkdirAll(dir); err != nil {
		return nil, err
	}
	lock, err := lockDir(filepath.Join(dir, lockName))
	if err != nil {
		return nil, err
	}
	db := &DB{
		dir: dir, fs: opts.FS, opts: opts, lock: lock, mem: newMemtable(),
		tierRun: opts.CompactAt, wake: make(chan struct{}, 1), quit: make(chan struct{}),
	}
	if db.tierRun < 2 {
		db.tierRun = 4
	}
	if opts.CompactAt > 0 && opts.MaxTables >= 0 {
		db.maxTables = opts.MaxTables
		if db.maxTables == 0 {
			db.maxTables = 4 * tableCapRuns * opts.CompactAt
		}
	}
	if err := db.recover(); err != nil {
		db.closeFiles()
		return nil, err
	}
	if opts.VerifyOnOpen {
		if err := db.Verify(context.Background()); err != nil {
			db.closeFiles()
			return nil, err
		}
	}
	if opts.CompactAt > 0 {
		db.bg.Add(1)
		go db.background()
		db.kick() // tables left unmerged by the last run
	}
	return db, nil
}

// TailRecovery returns what Open cut off the WAL, or nil if it cut nothing
// worth reporting. Check it after every Open: a report with ZeroTail set
// means bytes were dropped without proof that they were never written, and
// ExceedsOneEntry means more were dropped than one torn append explains.
func (db *DB) TailRecovery() *TailReport { return db.tailReport }

// recover brings the in-memory state in line with the directory.
func (db *DB) recover() error {
	names, err := db.fs.ReadDir(db.dir)
	if err != nil {
		return err
	}
	var walNums, tableNums []uint64
	dirty := false
	for _, name := range names {
		if strings.HasSuffix(name, tmpSuffix) {
			// A temp file is a write that never got renamed into place.
			if err := db.fs.Remove(filepath.Join(db.dir, name)); err != nil {
				return err
			}
			dirty = true
			continue
		}
		switch num, suffix, ok := parseFileName(name); {
		case !ok:
		case suffix == walSuffix:
			walNums = append(walNums, num)
		case suffix == tableSuffix:
			tableNums = append(tableNums, num)
		}
	}

	man, found, err := readManifest(db.fs, db.dir)
	if err != nil {
		return err
	}
	if !found {
		if man, err = db.initEmpty(walNums, tableNums); err != nil {
			return err
		}
		walNums = []uint64{man.walNum}
	}
	db.man = man
	db.nextFile = man.nextFile

	// Files the manifest does not name are leftovers of a flush or merge
	// that did not reach its manifest update, or files a finished one had
	// not yet deleted. Either way nothing live is in them.
	live := make(map[uint64]bool, len(man.tables))
	for _, t := range man.tables {
		live[t.num] = true
	}
	for _, num := range tableNums {
		if !live[num] {
			if err := db.fs.Remove(tablePath(db.dir, num)); err != nil {
				return err
			}
			dirty = true
		}
	}
	for _, num := range walNums {
		if num != man.walNum {
			if err := db.fs.Remove(walPath(db.dir, num)); err != nil {
				return err
			}
			dirty = true
		}
	}
	if dirty {
		if err := db.fs.SyncDir(db.dir); err != nil {
			return err
		}
	}

	last := uint64(0)
	for _, meta := range man.tables {
		t, err := openTable(db.fs, db.dir, meta)
		if err != nil {
			return err
		}
		db.tables = append(db.tables, t)
		last = meta.maxSeq
	}

	w, entries, report, err := openWAL(db.fs, walPath(db.dir, man.walNum), walOpenOptions{
		recoverTail:    db.opts.RecoverTornTail,
		strictZeroTail: db.opts.StrictZeroTail,
		zeroTailLimit:  db.opts.ZeroTailLimit,
	})
	if errors.Is(err, iofs.ErrNotExist) {
		return corruptf("wal %d is in the manifest but missing", man.walNum)
	}
	if err != nil {
		return err
	}
	db.wal = w
	db.tailReport = report
	for _, e := range entries {
		// The WAL continues exactly where the tables stop. A gap means a
		// file was lost or swapped.
		if e.seq != last+1 {
			return corruptf("wal holds sequence %d after %d", e.seq, last)
		}
		db.mem.put(e)
		last = e.seq
	}
	db.lastSeq = last
	return nil
}

// initEmpty sets up a directory that has no manifest. That is only valid
// for a directory with no data in it: tables or a WAL with entries but no
// manifest mean the manifest was lost.
func (db *DB) initEmpty(walNums, tableNums []uint64) (manifest, error) {
	if len(tableNums) > 0 {
		return manifest{}, corruptf("tables exist but there is no manifest")
	}
	for _, num := range walNums {
		// A crash during the very first open can leave an empty WAL.
		path := walPath(db.dir, num)
		f, err := db.fs.Open(path)
		if err != nil {
			return manifest{}, err
		}
		size, err := f.Size()
		f.Close()
		if err != nil {
			return manifest{}, err
		}
		if size > int64(walHeaderLen) {
			return manifest{}, corruptf("wal %d has entries but there is no manifest", num)
		}
		if err := db.fs.Remove(path); err != nil {
			return manifest{}, err
		}
	}
	// The WAL must exist durably before a manifest names it.
	man := manifest{nextFile: 2, walNum: 1}
	w, err := createWAL(db.fs, walPath(db.dir, man.walNum))
	if err != nil {
		return manifest{}, err
	}
	if err := w.close(); err != nil {
		return manifest{}, err
	}
	if err := db.fs.SyncDir(db.dir); err != nil {
		return manifest{}, err
	}
	if err := writeManifest(db.fs, db.dir, man); err != nil {
		return manifest{}, err
	}
	return man, nil
}

// closeFiles closes whatever is open and releases the directory lock.
func (db *DB) closeFiles() error {
	var first error
	keep := func(err error) {
		if err != nil && first == nil {
			first = err
		}
	}
	if db.wal != nil {
		keep(db.wal.close())
		db.wal = nil
	}
	for _, t := range db.tables {
		keep(t.close())
	}
	db.tables = nil
	if db.lock != nil {
		keep(unlockDir(db.lock))
		db.lock = nil
	}
	return first
}

// Close releases the store. The memtable is not flushed: its content is in
// the WAL and is replayed on the next open.
func (db *DB) Close() error {
	db.stop()
	db.compactMu.Lock()
	defer db.compactMu.Unlock()
	db.writeMu.Lock()
	defer db.writeMu.Unlock()
	db.mu.Lock()
	defer db.mu.Unlock()
	if db.closed {
		return nil
	}
	db.closed = true
	return db.closeFiles()
}

// writable reports why the store cannot take a write, if it cannot. The
// caller holds writeMu.
func (db *DB) writable() error {
	if db.closed {
		return ErrClosed
	}
	if db.failed != nil {
		return fmt.Errorf("lsm: store refuses writes after an earlier write error; reopen it: %w", db.failed)
	}
	return nil
}

// Append assigns the next sequence, writes the version to the WAL, fsyncs
// and then makes it visible to readers.
//
// If the WAL write or fsync fails, the store stops taking writes until it
// is reopened, because it can no longer tell what is on disk. A write that
// returned an error may still be found after a reopen if its bytes did
// reach the disk.
func (db *DB) Append(ctx context.Context, id domain.RecordID, text string, deleted bool) (domain.Seq, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if id == "" {
		return 0, domain.ErrEmptyID
	}
	if len(id)+len(text) > maxEntryBytes {
		return 0, ErrTooLarge
	}
	db.writeMu.Lock()
	defer db.writeMu.Unlock()
	if err := db.writable(); err != nil {
		return 0, err
	}
	if db.maxTables > 0 && len(db.tables) >= db.maxTables {
		err := fmt.Errorf("%w: %d tables, the limit is %d", ErrTooManyTables, len(db.tables), db.maxTables)
		if bgErr := db.BackgroundError(); bgErr != nil {
			return 0, fmt.Errorf("%w; background merges are failing: %w", err, bgErr)
		}
		return 0, fmt.Errorf("%w; background merges are not keeping up", err)
	}
	e := entry{id: string(id), seq: db.lastSeq + 1, deleted: deleted, text: text}
	if err := db.wal.append(e); err != nil {
		db.failed = err
		return 0, fmt.Errorf("lsm: wal append: %w", err)
	}
	db.mu.Lock()
	db.mem.put(e)
	db.lastSeq = e.seq
	db.mu.Unlock()
	// The write is durable and visible, so it is acknowledged whatever
	// happens next. If the flush fails, the store stops taking writes and
	// the next Append reports why.
	if db.mem.bytes >= db.opts.MemtableBytes {
		db.flushLocked()
	}
	return domain.Seq(e.seq), nil
}

// lookup finds the newest version of id with seq <= asOf. The caller holds
// mu.
func (db *DB) lookup(id string, asOf uint64) (entry, bool, error) {
	// Every sequence in the memtable is newer than every sequence in a
	// table, so a hit here is the answer.
	if e, ok := db.mem.get(id, asOf); ok {
		return e, true, nil
	}
	var best entry
	found := false
	for i := len(db.tables) - 1; i >= 0; i-- {
		t := db.tables[i]
		if t.meta.minSeq > asOf || (found && t.meta.maxSeq < best.seq) {
			continue
		}
		e, ok, err := t.get(id, asOf)
		if err != nil {
			return entry{}, false, err
		}
		if ok && (!found || e.seq > best.seq) {
			best, found = e, true
		}
	}
	return best, found, nil
}

// Get returns the newest version of id with Seq <= asOf, or
// domain.ErrNotFound if there is none or it is a tombstone.
//
// asOf is an absolute sequence here. Zero is before the first write, so
// Get(id, 0) is always ErrNotFound. "Zero means now" is a rule of the
// service, which turns zero into LastSeq before it calls this.
func (db *DB) Get(ctx context.Context, id domain.RecordID, asOf domain.Seq) (domain.Record, error) {
	if err := ctx.Err(); err != nil {
		return domain.Record{}, err
	}
	db.mu.RLock()
	defer db.mu.RUnlock()
	if db.closed {
		return domain.Record{}, ErrClosed
	}
	e, ok, err := db.lookup(string(id), uint64(asOf))
	if err != nil {
		return domain.Record{}, err
	}
	if !ok || e.deleted {
		return domain.Record{}, domain.ErrNotFound
	}
	return domain.Record{ID: domain.RecordID(e.id), Seq: domain.Seq(e.seq), Text: e.text}, nil
}

// Scan returns the records live at asOf, ordered by ID, each ID once.
//
// asOf is an absolute sequence, as in Get: Scan(0) returns nothing.
//
// Scan builds the whole result in memory, and reads every version in every
// table that could matter to do it, while holding the read lock. On a large
// store that is slow and uses memory in proportion to the live data, and a
// flush or merge that finishes meanwhile waits to install its result, which
// makes appends wait behind it.
func (db *DB) Scan(ctx context.Context, asOf domain.Seq) ([]domain.Record, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	db.mu.RLock()
	defer db.mu.RUnlock()
	if db.closed {
		return nil, ErrClosed
	}
	srcs := []iterator{db.mem.iter()}
	for _, t := range db.tables {
		if t.meta.minSeq <= uint64(asOf) {
			srcs = append(srcs, t.iter())
		}
	}
	it := newMergeIter(srcs...)
	var (
		out    []domain.Record
		cur    string
		picked bool // the version of cur that is live at asOf was already seen
		first  = true
	)
	for n := 0; ; n++ {
		if n%256 == 255 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		e, ok, err := it.next()
		if err != nil {
			return nil, err
		}
		if !ok {
			return out, nil
		}
		if first || e.id != cur {
			cur, picked, first = e.id, false, false
		}
		// Versions of one ID arrive newest first, so the first one at or
		// before asOf decides whether the ID is live.
		if picked || e.seq > uint64(asOf) {
			continue
		}
		picked = true
		if !e.deleted {
			out = append(out, domain.Record{ID: domain.RecordID(e.id), Seq: domain.Seq(e.seq), Text: e.text})
		}
	}
}

// LastSeq returns the sequence of the latest write, zero if there is none.
func (db *DB) LastSeq(ctx context.Context) (domain.Seq, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	db.mu.RLock()
	defer db.mu.RUnlock()
	if db.closed {
		return 0, ErrClosed
	}
	return domain.Seq(db.lastSeq), nil
}

// Tables returns how many tables the store holds right now. A flush adds
// one and a merge replaces several with one, so the number moves while the
// store is written to.
func (db *DB) Tables() int {
	db.mu.RLock()
	defer db.mu.RUnlock()
	return len(db.tables)
}
