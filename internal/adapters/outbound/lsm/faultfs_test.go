package lsm

import (
	"errors"
	"math/rand"
	"os"
	"sort"
	"sync"
	"testing"
)

// faultFS wraps the real filesystem for tests. It does three things:
//
//   - It counts every operation that changes the disk and can fail at a
//     chosen one. From that point every call fails, like a process that
//     died there.
//   - It tracks what a real disk would have made durable: file bytes up to
//     the last Sync, and directory changes up to the last SyncDir.
//     powerLoss then rewinds the directory to a state a power cut could
//     leave.
//   - Sync does not call the real fsync, which keeps the tests fast. What
//     counts as durable is decided by the tracking above, not by the OS.
type faultFS struct {
	mu      sync.Mutex
	inner   OSFS
	ops     int
	crashAt int             // operation index to die at; -1 for never
	trigger func(fsOp) bool // dies at the first operation this accepts
	failOp  func(fsOp) bool // fails the operations this accepts, without dying
	crashed bool
	rng     *rand.Rand
	synced  map[string]int64 // files changed through this FS: durable length
	pending []dirChange      // directory changes not yet covered by SyncDir
	trace   []fsOp
}

type opKind int

const (
	opCreate opKind = iota
	opWrite
	opSync
	opRename
	opRemove
	opSyncDir
	opTruncate
)

type fsOp struct {
	kind opKind
	path string
	dst  string // rename target
}

// dirChange is one undoable directory change.
type dirChange struct {
	kind opKind // opCreate, opRename or opRemove
	path string
	dst  string
	// For a rename over an existing file, or a remove: the old content.
	had       bool
	data      []byte
	oldSynced int64
}

var (
	errCrashed  = errors.New("injected crash")
	errInjected = errors.New("injected I/O error")
)

func newFaultFS(seed int64) *faultFS {
	return &faultFS{crashAt: -1, rng: rand.New(rand.NewSource(seed)), synced: make(map[string]int64)}
}

// step records one disk-changing operation. dieNow is true only for the
// operation the crash lands on.
func (f *faultFS) step(op fsOp) (dieNow bool, err error) {
	if f.crashed {
		return false, errCrashed
	}
	idx := f.ops
	f.ops++
	f.trace = append(f.trace, op)
	if idx == f.crashAt || (f.trigger != nil && f.trigger(op)) {
		f.crashed = true
		return true, errCrashed
	}
	if f.failOp != nil && f.failOp(op) {
		return false, errInjected
	}
	return false, nil
}

func (f *faultFS) alive() error {
	if f.crashed {
		return errCrashed
	}
	return nil
}

func (f *faultFS) isCrashed() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.crashed
}

func (f *faultFS) MkdirAll(dir string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.alive(); err != nil {
		return err
	}
	return f.inner.MkdirAll(dir)
}

func (f *faultFS) Create(name string) (File, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, err := f.step(fsOp{kind: opCreate, path: name}); err != nil {
		return nil, err
	}
	_, statErr := os.Stat(name)
	file, err := f.inner.Create(name)
	if err != nil {
		return nil, err
	}
	if statErr != nil {
		f.pending = append(f.pending, dirChange{kind: opCreate, path: name})
	}
	f.synced[name] = 0
	return &faultFile{fs: f, path: name, f: file}, nil
}

func (f *faultFS) OpenAppend(name string) (File, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.alive(); err != nil {
		return nil, err
	}
	file, err := f.inner.OpenAppend(name)
	if err != nil {
		return nil, err
	}
	if _, ok := f.synced[name]; !ok {
		// Not written through this FS, so it was on disk before: durable.
		size, _ := file.Size()
		f.synced[name] = size
	}
	return &faultFile{fs: f, path: name, f: file}, nil
}

func (f *faultFS) Open(name string) (File, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.alive(); err != nil {
		return nil, err
	}
	file, err := f.inner.Open(name)
	if err != nil {
		return nil, err
	}
	return &faultFile{fs: f, path: name, f: file, readOnly: true}, nil
}

func (f *faultFS) Rename(oldName, newName string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, err := f.step(fsOp{kind: opRename, path: oldName, dst: newName}); err != nil {
		return err
	}
	ch := dirChange{kind: opRename, path: oldName, dst: newName}
	if data, err := os.ReadFile(newName); err == nil {
		ch.had, ch.data = true, data
	}
	if err := f.inner.Rename(oldName, newName); err != nil {
		return err
	}
	f.pending = append(f.pending, ch)
	if s, ok := f.synced[oldName]; ok {
		f.synced[newName] = s
		delete(f.synced, oldName)
	} else {
		delete(f.synced, newName)
	}
	return nil
}

func (f *faultFS) Remove(name string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, err := f.step(fsOp{kind: opRemove, path: name}); err != nil {
		return err
	}
	data, err := os.ReadFile(name)
	if err != nil {
		return err
	}
	ch := dirChange{kind: opRemove, path: name, had: true, data: data, oldSynced: int64(len(data))}
	if s, ok := f.synced[name]; ok {
		ch.oldSynced = s
	}
	if err := f.inner.Remove(name); err != nil {
		return err
	}
	f.pending = append(f.pending, ch)
	delete(f.synced, name)
	return nil
}

func (f *faultFS) ReadDir(dir string) ([]string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if err := f.alive(); err != nil {
		return nil, err
	}
	return f.inner.ReadDir(dir)
}

func (f *faultFS) SyncDir(dir string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, err := f.step(fsOp{kind: opSyncDir, path: dir}); err != nil {
		return err
	}
	f.pending = nil
	return nil
}

// Power-loss models.
const (
	keepAll     = iota // the process died; the OS wrote everything out
	loseAll            // nothing that was not fsynced survived
	loseRandom         // an arbitrary part of the unsynced state survived
	zeroFill           // files kept their new size, but unsynced bytes read as zeros
	garbageFill        // files kept their new size, but unsynced bytes are garbage
	zeroPartial        // like zeroFill, but a prefix of the unsynced bytes did land
	numModels
)

// The last three model a filesystem that records a file's new length before
// its data is on disk. After a power cut the file has its full length, and
// the part that was not fsynced holds zeros or stale blocks.

// powerLoss rewinds the directory to a state the given model allows.
// Directory changes are undone newest first, so what survives is a prefix
// of them, and each file keeps its durable bytes plus, at most, a prefix
// of what was written after its last Sync.
func (f *faultFS) powerLoss(t *testing.T, model int) {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	must := func(err error) {
		if err != nil {
			t.Fatalf("powerLoss: %v", err)
		}
	}
	keep := len(f.pending)
	switch model {
	case loseAll:
		keep = 0
	case loseRandom:
		keep = f.rng.Intn(len(f.pending) + 1)
	}
	for i := len(f.pending) - 1; i >= keep; i-- {
		ch := f.pending[i]
		switch ch.kind {
		case opCreate:
			if err := os.Remove(ch.path); err != nil && !errors.Is(err, os.ErrNotExist) {
				must(err)
			}
			delete(f.synced, ch.path)
		case opRename:
			must(os.Rename(ch.dst, ch.path))
			if s, ok := f.synced[ch.dst]; ok {
				f.synced[ch.path] = s
			}
			delete(f.synced, ch.dst)
			if ch.had {
				must(os.WriteFile(ch.dst, ch.data, 0o644))
			}
		case opRemove:
			must(os.WriteFile(ch.path, ch.data, 0o644))
			f.synced[ch.path] = ch.oldSynced
		}
	}
	f.pending = nil

	paths := make([]string, 0, len(f.synced))
	for p := range f.synced {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	for _, p := range paths {
		st, err := os.Stat(p)
		if err != nil {
			continue
		}
		durable := f.synced[p]
		if st.Size() <= durable {
			continue
		}
		fill := func(from int64, zero bool) {
			b := make([]byte, st.Size()-from)
			if !zero {
				f.rng.Read(b)
			}
			file, err := os.OpenFile(p, os.O_WRONLY, 0)
			must(err)
			_, err = file.WriteAt(b, from)
			must(err)
			must(file.Close())
		}
		switch model {
		case loseAll:
			must(os.Truncate(p, durable))
		case loseRandom:
			must(os.Truncate(p, durable+f.rng.Int63n(st.Size()-durable+1)))
		case zeroFill:
			fill(durable, true)
		case garbageFill:
			fill(durable, false)
		case zeroPartial:
			fill(durable+f.rng.Int63n(st.Size()-durable+1), true)
		}
	}
}

type faultFile struct {
	fs       *faultFS
	path     string
	f        File
	readOnly bool
}

func (ff *faultFile) Write(p []byte) (int, error) {
	ff.fs.mu.Lock()
	defer ff.fs.mu.Unlock()
	dieNow, err := ff.fs.step(fsOp{kind: opWrite, path: ff.path})
	if dieNow && len(p) > 0 {
		// The process died part way through the write.
		n := ff.fs.rng.Intn(len(p))
		ff.f.Write(p[:n])
		return n, err
	}
	if err != nil {
		return 0, err
	}
	return ff.f.Write(p)
}

func (ff *faultFile) ReadAt(p []byte, off int64) (int, error) {
	ff.fs.mu.Lock()
	err := ff.fs.alive()
	ff.fs.mu.Unlock()
	if err != nil {
		return 0, err
	}
	return ff.f.ReadAt(p, off)
}

func (ff *faultFile) Sync() error {
	ff.fs.mu.Lock()
	defer ff.fs.mu.Unlock()
	if _, err := ff.fs.step(fsOp{kind: opSync, path: ff.path}); err != nil {
		return err
	}
	size, err := ff.f.Size()
	if err != nil {
		return err
	}
	ff.fs.synced[ff.path] = size
	return nil
}

func (ff *faultFile) Truncate(size int64) error {
	ff.fs.mu.Lock()
	defer ff.fs.mu.Unlock()
	if _, err := ff.fs.step(fsOp{kind: opTruncate, path: ff.path}); err != nil {
		return err
	}
	if err := ff.f.Truncate(size); err != nil {
		return err
	}
	if s, ok := ff.fs.synced[ff.path]; ok && s > size {
		ff.fs.synced[ff.path] = size
	}
	return nil
}

func (ff *faultFile) Size() (int64, error) {
	ff.fs.mu.Lock()
	err := ff.fs.alive()
	ff.fs.mu.Unlock()
	if err != nil {
		return 0, err
	}
	return ff.f.Size()
}

// Close always closes the real file, so an abandoned store does not leak
// descriptors, but reports the crash.
func (ff *faultFile) Close() error {
	err := ff.f.Close()
	ff.fs.mu.Lock()
	defer ff.fs.mu.Unlock()
	if cerr := ff.fs.alive(); cerr != nil {
		return cerr
	}
	return err
}
