package lsm

import (
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// The crash tests never kill the process. The fault filesystem dies at a
// chosen operation, the store is abandoned, powerLoss rewinds the directory
// to something a real crash could leave, and the store is reopened on the
// real filesystem and compared with the reference.
//
// The rule being checked: every write Append acknowledged is there after
// the reopen, with the same sequence, and nothing else is, except possibly
// the one write that was in flight when the crash hit. That write was never
// acknowledged, and it is allowed to be present or absent, but if present
// it must be whole and carry the next sequence.

func crashOptions(fsys FS) Options {
	// Background merging is off so that the order of disk operations is the
	// same on every run. The tests run the same merges themselves.
	return Options{MemtableBytes: 1500, CompactAt: -1, BlockBytes: 256, FS: fsys}
}

// crashState is what the test knows about a run that may have died.
type crashState struct {
	ref      *refLog        // acknowledged writes
	inFlight *domain.Record // the write that returned an error, if any
	refused  int            // times the default open refused the directory
}

// append writes one record and reports whether the run can go on.
func (c *crashState) append(db *DB, id domain.RecordID, text string, deleted bool) bool {
	seq, err := db.Append(bg, id, text, deleted)
	if err != nil {
		c.inFlight = &domain.Record{ID: id, Text: text, Deleted: deleted}
		return false
	}
	if want := c.ref.append(id, text, deleted); seq != want {
		panic(fmt.Sprintf("Append returned sequence %d, want %d", seq, want))
	}
	return true
}

// workload runs a fixed sequence of writes, flushes and merges until it
// finishes or the filesystem dies. It is the same sequence every time.
func (c *crashState) workload(db *DB, fsys *faultFS, writes int) {
	rng := rand.New(rand.NewSource(42))
	db.tierRun = 3
	for i := 0; i < writes && !fsys.isCrashed(); i++ {
		id := domain.RecordID(fmt.Sprintf("id-%d", rng.Intn(9)))
		text := strings.Repeat(string(rune('a'+i%26)), 40+rng.Intn(260))
		if !c.append(db, id, text, rng.Intn(7) == 0) {
			return
		}
		// What the background goroutine would do after a flush.
		if _, err := db.compactTiered(); err != nil {
			return
		}
		switch rng.Intn(12) {
		case 0:
			if db.Flush() != nil {
				return
			}
		case 1:
			if db.Compact() != nil {
				return
			}
		case 2:
			// A merge with a write and a flush landing in the middle of it.
			db.hookBeforeMergeCommit = func() {
				if c.append(db, "id-mid", strings.Repeat("h", 200), false) && db.Flush() == nil {
					c.append(db, "id-mid", "after the flush", false)
				}
			}
			err := db.Compact()
			db.hookBeforeMergeCommit = nil
			if err != nil || c.inFlight != nil {
				return
			}
		}
	}
}

// verify reopens the directory on the real filesystem (with fsync turned
// off, which only saves time: nothing crashes from here on) and checks the
// rule above. It then writes more, reopens again and checks again, to show the
// recovered store is a working store.
//
// strict says the default open must succeed. It is false only for the
// models that can leave garbage in the WAL tail: there the default open may
// refuse with ErrCorrupt, and then an open with RecoverTornTail must
// succeed, report what it cut, and still hold every acknowledged write.
func (c *crashState) verify(t *testing.T, dir string, strict bool) {
	t.Helper()
	db, err := Open(dir, crashOptions(noSyncFS{}))
	if err != nil && !strict && errors.Is(err, domain.ErrCorrupt) {
		c.refused++
		opts := crashOptions(noSyncFS{})
		opts.RecoverTornTail = true
		if db, err = Open(dir, opts); err == nil {
			rep := db.TailRecovery()
			if rep == nil {
				t.Fatal("the default open refused, but the recovering open cut nothing")
			}
			if saved, rerr := os.ReadFile(rep.SavedTo); rerr != nil || int64(len(saved)) != rep.Bytes {
				t.Fatalf("saved tail: %d bytes, %v; report says %d", len(saved), rerr, rep.Bytes)
			}
		}
	}
	if err != nil {
		t.Fatalf("open after crash: %v", err)
	}
	defer func() { db.Close() }()
	last, err := db.LastSeq(bg)
	if err != nil {
		t.Fatal(err)
	}
	if c.inFlight != nil && last == c.ref.last()+1 {
		c.ref.append(c.inFlight.ID, c.inFlight.Text, c.inFlight.Deleted)
	}
	checkAll(t, db, c.ref, 1)

	for i := 0; i < 6; i++ {
		mustAppend(t, db, c.ref, domain.RecordID(fmt.Sprintf("id-%d", i)), strings.Repeat("z", 400), false)
	}
	checkAll(t, db, c.ref, 5)
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if db, err = Open(dir, crashOptions(noSyncFS{})); err != nil {
		t.Fatalf("second open after crash: %v", err)
	}
	checkAll(t, db, c.ref, 5)
	for _, name := range dirNames(t, dir) {
		if strings.HasSuffix(name, tmpSuffix) {
			t.Errorf("%s left in the directory", name)
		}
	}
}

// strictModel reports whether the default open has to accept what the
// model leaves behind. Only models that put non-zero garbage where
// unsynced bytes were may be refused.
func strictModel(model int) bool { return model != garbageFill && model != zeroPartial }

func modelName(model int) string {
	return [...]string{"keepAll", "loseAll", "loseRandom", "zeroFill", "garbageFill", "zeroPartial"}[model]
}

func (op fsOp) String() string {
	kind := [...]string{"create", "write", "sync", "rename", "remove", "syncdir", "truncate"}[op.kind]
	s := kind + " " + filepath.Base(op.path)
	if op.dst != "" {
		s += " -> " + filepath.Base(op.dst)
	}
	return s
}

// TestCrashAtEveryOperation dies at each disk operation of a whole run in
// turn: the first open, every append, every flush and every merge. Half of
// the runs also die a second time, during recovery.
func TestCrashAtEveryOperation(t *testing.T) {
	const writes = 45
	// Count the operations of an undisturbed run.
	dry := newFaultFS(0)
	db, err := Open(t.TempDir(), crashOptions(dry))
	if err != nil {
		t.Fatal(err)
	}
	full := &crashState{ref: &refLog{}}
	full.workload(db, dry, writes)
	db.Close()
	total := dry.ops
	if len(full.ref.recs) < writes || total < 200 {
		t.Fatalf("dry run: %d writes, %d operations", len(full.ref.recs), total)
	}

	stride := 1
	if testing.Short() {
		stride = 7
	}
	var (
		diedMu sync.Mutex
		died   = map[string]int{}
	)
	crashAt := func(t *testing.T, at int) {
		dir := t.TempDir()
		fsys := newFaultFS(int64(at))
		fsys.crashAt = at
		c := &crashState{ref: &refLog{}}
		db, err := Open(dir, crashOptions(fsys))
		if err == nil {
			c.workload(db, fsys, writes)
			db.abandon()
		}
		if !fsys.isCrashed() {
			t.Fatalf("operation %d of %d was never reached", at, total)
		}
		op := fsys.trace[len(fsys.trace)-1]
		diedMu.Lock()
		died[op.String()[:strings.IndexByte(op.String(), ' ')]+" "+filepath.Ext(strings.TrimSuffix(op.path, tmpSuffix))]++
		diedMu.Unlock()
		model := at % numModels
		fsys.powerLoss(t, model)

		if at%7 < 3 {
			// Die again while recovering, then lose power again.
			again := newFaultFS(int64(at) + 1000)
			again.crashAt = again.rng.Intn(10)
			if db, err := Open(dir, crashOptions(again)); err == nil {
				db.abandon()
			}
			again.powerLoss(t, loseRandom)
		}
		defer func() {
			if t.Failed() {
				t.Logf("crash at operation %d (%v), model %s, %d writes acknowledged, in flight: %v",
					at, op, modelName(model), len(c.ref.recs), c.inFlight != nil)
			}
		}()
		c.verify(t, dir, strictModel(model))
	}
	// The runs are independent, so they are spread over a few parallel
	// subtests. The group finishes before the checks below.
	const shards = 6
	t.Run("sweep", func(t *testing.T) {
		for shard := 0; shard < shards; shard++ {
			t.Run(fmt.Sprintf("shard%d", shard), func(t *testing.T) {
				t.Parallel()
				for at := shard * stride; at < total; at += shards * stride {
					crashAt(t, at)
				}
			})
		}
	})
	if !testing.Short() {
		// The sweep is only worth something if it reached every kind of step.
		for _, want := range []string{"write .wal", "sync .wal", "create .sst", "write .sst", "sync .sst", "rename .sst",
			"create .wal", "create ", "write ", "sync ", "rename ", "syncdir ", "remove .wal", "remove .sst"} {
			if died[want] == 0 {
				t.Errorf("no crash landed on %q; saw %v", want, died)
			}
		}
	}
}

// crashPoint describes one named place to die.
type crashPoint struct {
	name string
	// setup brings the store to just before the step under test.
	setup func(t *testing.T, c *crashState, db *DB)
	// trigger picks the operation to die at. It is installed after setup.
	trigger func() func(fsOp) bool
	// act runs the step. It returns false if the step reported an error.
	act func(c *crashState, db *DB) bool
	// wantError says act must fail: the crash is inside the call itself.
	wantError bool
	// unsyncedEntry says the crash leaves one whole, unsynced WAL entry.
	unsyncedEntry bool
}

func nth(n int, match func(fsOp) bool) func() func(fsOp) bool {
	return func() func(fsOp) bool {
		seen := 0
		return func(op fsOp) bool {
			if !match(op) {
				return false
			}
			seen++
			return seen == n
		}
	}
}

func isWAL(op fsOp) bool      { return strings.HasSuffix(op.path, walSuffix) }
func isTableTmp(op fsOp) bool { return strings.HasSuffix(op.path, tableSuffix+tmpSuffix) }
func isManifestTmp(op fsOp) bool {
	return filepath.Base(op.path) == manifestName+tmpSuffix
}

// TestCrashPoints dies at the places the design has to get right, each
// under all three power-loss models.
func TestCrashPoints(t *testing.T) {
	someWrites := func(t *testing.T, c *crashState, db *DB) {
		for i := 0; i < 8; i++ {
			if !c.append(db, domain.RecordID(fmt.Sprintf("id-%d", i%5)), strings.Repeat("s", 100+i), i == 6) {
				t.Fatal("setup append failed")
			}
		}
	}
	// threeTables leaves three tables and a non-empty memtable.
	threeTables := func(t *testing.T, c *crashState, db *DB) {
		for round := 0; round < 3; round++ {
			someWrites(t, c, db)
			if err := db.Flush(); err != nil {
				t.Fatal(err)
			}
		}
		someWrites(t, c, db)
	}
	oneAppend := func(c *crashState, db *DB) bool {
		return c.append(db, "id-1", strings.Repeat("w", 300), false)
	}
	flush := func(c *crashState, db *DB) bool { return db.Flush() == nil }
	compact := func(c *crashState, db *DB) bool { return db.Compact() == nil }
	// compactWithFlush merges while a write and a flush land in the middle.
	compactWithFlush := func(c *crashState, db *DB) bool {
		db.hookBeforeMergeCommit = func() {
			if c.append(db, "id-mid", strings.Repeat("h", 300), false) && db.Flush() == nil {
				c.append(db, "id-mid", "after the flush", false)
			}
		}
		return db.Compact() == nil
	}

	points := []crashPoint{
		{
			// The entry is fully written but not fsynced. Append must fail.
			// The entry may or may not survive; either way no acknowledged
			// write is affected.
			name: "wal entry written, before fsync", setup: someWrites, act: oneAppend, wantError: true, unsyncedEntry: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opSync && isWAL(op) }),
		},
		{
			// The process dies part way through writing the entry, which
			// leaves a torn tail that recovery has to cut off.
			name: "wal entry half written", setup: someWrites, act: oneAppend, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opWrite && isWAL(op) }),
		},
		{
			name: "flush: table half written", setup: someWrites, act: flush, wantError: true,
			trigger: nth(3, func(op fsOp) bool { return op.kind == opWrite && isTableTmp(op) }),
		},
		{
			name: "flush: table written, before its fsync", setup: someWrites, act: flush, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opSync && isTableTmp(op) }),
		},
		{
			name: "flush: table fsynced, before its rename", setup: someWrites, act: flush, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opRename && isTableTmp(op) }),
		},
		{
			// The table has its final name but the manifest does not list
			// it. It must be ignored and removed, and the WAL replayed.
			name: "flush: table renamed, before the manifest update", setup: someWrites, act: flush, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opCreate && isManifestTmp(op) }),
		},
		{
			name: "flush: new manifest written, before its rename", setup: someWrites, act: flush, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opRename && isManifestTmp(op) }),
		},
		{
			// The rename happened but the directory was not fsynced, so
			// after power loss either manifest may be the one on disk.
			name: "flush: manifest renamed, before the directory fsync", setup: someWrites, act: flush, wantError: true,
			trigger: nth(3, func(op fsOp) bool { return op.kind == opSyncDir }),
		},
		{
			// The flush is committed; the old WAL is still there. It must
			// not be replayed on top of the table that already holds it.
			name: "flush: manifest durable, before the old wal is removed", setup: someWrites, act: flush,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opRemove && isWAL(op) }),
		},
		{
			name: "append that triggers a flush which dies", act: oneAppend,
			setup: func(t *testing.T, c *crashState, db *DB) {
				for i := 0; i < 4; i++ { // just under the 1500 byte threshold
					if !c.append(db, domain.RecordID(fmt.Sprintf("id-%d", i)), strings.Repeat("f", 300), false) {
						t.Fatal("setup append failed")
					}
				}
			},
			// The append itself is durable before the flush starts, so it
			// is acknowledged even though the flush dies.
			trigger: nth(2, func(op fsOp) bool { return op.kind == opWrite && isTableTmp(op) }),
		},
		{
			name: "merge: merged table half written", setup: threeTables, act: compact, wantError: true,
			trigger: nth(4, func(op fsOp) bool { return op.kind == opWrite && isTableTmp(op) }),
		},
		{
			name: "merge: merged table renamed, before the manifest update", setup: threeTables, act: compact, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opCreate && isManifestTmp(op) }),
		},
		{
			name: "merge: new manifest written, before its rename", setup: threeTables, act: compact, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opRename && isManifestTmp(op) }),
		},
		{
			// The merge is committed; no input table has been deleted yet.
			name: "merge: manifest durable, before the inputs are removed", setup: threeTables, act: compact,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opRemove && strings.HasSuffix(op.path, tableSuffix) }),
		},
		{
			name: "merge: some inputs removed", setup: threeTables, act: compact,
			trigger: nth(3, func(op fsOp) bool { return op.kind == opRemove && strings.HasSuffix(op.path, tableSuffix) }),
		},
		{
			// The flush committed; the merge built its table but has not
			// committed. The flushed table and the merge inputs are live.
			name: "merge: a flush landed during it, before the merge's manifest update", setup: threeTables, act: compactWithFlush, wantError: true,
			trigger: nth(2, func(op fsOp) bool { return op.kind == opCreate && isManifestTmp(op) }),
		},
		{
			// The flush itself dies inside the merge. Neither commits.
			name: "merge: the flush that landed during it dies", setup: threeTables, act: compactWithFlush, wantError: true,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opRename && isManifestTmp(op) }),
		},
		{
			// Both committed: the merged table and the flushed one are
			// live, the inputs are not.
			name: "merge: a flush landed during it, both durable, before the inputs are removed", setup: threeTables, act: compactWithFlush,
			trigger: nth(1, func(op fsOp) bool { return op.kind == opRemove && strings.HasSuffix(op.path, tableSuffix) }),
		},
	}
	for _, p := range points {
		for model := keepAll; model < numModels; model++ {
			t.Run(p.name+"/"+modelName(model), func(t *testing.T) {
				dir := t.TempDir()
				fsys := newFaultFS(int64(model) + 7)
				opts := crashOptions(fsys)
				opts.CompactAt = -1 // merges happen only where a test asks
				db, err := Open(dir, opts)
				if err != nil {
					t.Fatal(err)
				}
				c := &crashState{ref: &refLog{}}
				p.setup(t, c, db)
				fsys.mu.Lock()
				fsys.trigger = p.trigger()
				fsys.mu.Unlock()
				ok := p.act(c, db)
				if !fsys.isCrashed() {
					t.Fatal("the crash point was never reached")
				}
				if ok == p.wantError {
					t.Fatalf("step succeeded = %v, want error = %v", ok, p.wantError)
				}
				db.abandon()
				fsys.powerLoss(t, model)
				c.verify(t, dir, strictModel(model))
				if p.unsyncedEntry && model == garbageFill && c.refused != 1 {
					t.Errorf("a whole garbage entry at the end of the wal: the default open refused %d times, want 1", c.refused)
				}
			})
		}
	}
}

// TestCrashAtEveryStepOfFlushAndMerge sweeps the two multi-step changes one
// operation at a time, so no step between the named points is skipped.
func TestCrashAtEveryStepOfFlushAndMerge(t *testing.T) {
	steps := map[string]func(c *crashState, db *DB) error{
		"flush": func(c *crashState, db *DB) error { return db.Flush() },
		"merge": func(c *crashState, db *DB) error { return db.Compact() },
		"size-tiered merge": func(c *crashState, db *DB) error {
			db.tierRun = 2
			did, err := db.compactTiered()
			if err == nil && !did {
				return errors.New("the policy found nothing to merge")
			}
			return err
		},
		// Writes and a flush land after the merged table is built and
		// before the merge commits, so the two manifest updates interleave.
		"merge with a flush in the middle": func(c *crashState, db *DB) error {
			db.hookBeforeMergeCommit = func() {
				if c.append(db, "id-mid", strings.Repeat("h", 300), false) &&
					c.append(db, "id-2", "during the merge", false) && db.Flush() == nil {
					c.append(db, "id-mid", "after the flush", true)
				}
			}
			return db.Compact()
		},
	}
	for name, step := range steps {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			for model := keepAll; model < numModels; model++ {
				for k := 0; ; k++ {
					dir := t.TempDir()
					fsys := newFaultFS(int64(k*3 + model))
					opts := crashOptions(fsys)
					opts.CompactAt = -1
					db, err := Open(dir, opts)
					if err != nil {
						t.Fatal(err)
					}
					c := &crashState{ref: &refLog{}}
					for round := 0; round < 3; round++ {
						for i := 0; i < 6; i++ {
							c.append(db, domain.RecordID(fmt.Sprintf("id-%d", (i+round)%7)), strings.Repeat("m", 80+i*30), i == 4)
						}
						if round < 2 {
							if err := db.Flush(); err != nil {
								t.Fatal(err)
							}
						}
					}
					fsys.mu.Lock()
					fsys.crashAt = fsys.ops + k
					fsys.mu.Unlock()
					stepErr := step(c, db)
					crashed := fsys.isCrashed()
					if !crashed && stepErr != nil {
						t.Fatalf("%s failed without a crash: %v", name, stepErr)
					}
					db.abandon()
					fsys.powerLoss(t, model)
					c.verify(t, dir, strictModel(model))
					if t.Failed() {
						t.Fatalf("%s died at its step %d, model %s", name, k, modelName(model))
					}
					if !crashed {
						if k < 10 {
							t.Fatalf("%s took only %d operations", name, k)
						}
						break // k is past the last operation of the step
					}
				}
			}
		})
	}
}
