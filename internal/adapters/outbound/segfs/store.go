// Package segfs stores encoded segments as files, one per segment key.
//
// A key holds a record ID chosen by the caller, so no part of a key is ever
// used in a path. The file name is the SHA-256 of the whole key, and files
// are spread over 256 directories by the first byte of that hash:
//
//	<root>/<2 hex digits>/<64 hex digits>.seg
//
// File layout, all integers little endian:
//
//	magic         4 bytes  "EGSF"
//	version       1 byte   1
//	id length     uint32, then the record ID
//	seq           uint64
//	fp length     uint32, then the fingerprint key
//	blob length   uint64, then the blob
//	checksum      uint32   CRC-32C of every byte before it
//
// The root also holds a file named LOCK. A store keeps an exclusive flock on
// it from Open to Close, so one directory has one store at a time.
//
// A segment key names a record version and a model. It does not name the
// codec that wrote the blob, so one directory must be used with one codec.
// Blobs left by another codec are not lost data: the codec refuses them and
// the segment is rebuilt and overwritten, but every such read pays for a
// rebuild, and two services with different codecs on one directory would
// keep overwriting each other.
//
// The key is stored in the file so a read can tell it got the file it asked
// for. A file that is damaged or holds another key is reported as missing, so
// the caller rebuilds the segment and overwrites it.
package segfs

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

const (
	magic    = "EGSF"
	version  = 1
	segExt   = ".seg"
	lockName = "LOCK"
	tmpExt   = ".tmp"
	// fixedLen is the size of a file with an empty key and an empty blob.
	fixedLen = 4 + 1 + 4 + 8 + 4 + 8 + 4

	// DefaultMaxFileBytes is the largest segment file a store reads or
	// writes unless told otherwise. It fits the largest blob the codecs
	// produce by default, which is 2^28 values at 4 bytes each, with 1 MiB
	// to spare for the blob header, the key and the checksum.
	DefaultMaxFileBytes = 4<<28 + 1<<20
)

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// ErrLocked is returned by Open when another store, in this process or
// another, has the directory open.
var ErrLocked = errors.New("segfs: directory is locked by another store")

// Store is a ports.SegmentStore on a directory. It is safe for concurrent
// use. It holds a lock on the directory until Close, and must not be used
// after that.
type Store struct {
	root    string
	maxFile int64
	lock    *os.File
}

// Option changes how a store is opened.
type Option func(*Store)

// WithMaxFileBytes sets the largest segment file the store reads or writes.
// Get treats a larger file as damaged and never reads it into memory. Put
// refuses a blob that would make one.
func WithMaxFileBytes(n int64) Option {
	return func(s *Store) {
		if n > 0 {
			s.maxFile = n
		}
	}
}

var _ ports.SegmentStore = (*Store)(nil)

// Open returns a store on dir, creating it if needed. It locks the directory
// and fails with ErrLocked, touching nothing, if another store has it open.
// Then it removes temporary files left behind by a write that did not finish;
// with the lock held, none of them can belong to a write still in flight.
func Open(dir string, opts ...Option) (*Store, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("segfs: %w", err)
	}
	s := &Store{root: dir, maxFile: DefaultMaxFileBytes}
	for _, o := range opts {
		o(s)
	}
	lock, err := lockFile(filepath.Join(dir, lockName))
	if err != nil {
		if errors.Is(err, ErrLocked) {
			return nil, fmt.Errorf("%w: %s", ErrLocked, dir)
		}
		return nil, fmt.Errorf("segfs: lock %s: %w", dir, err)
	}
	s.lock = lock
	err = s.walk(func(path string, d fs.DirEntry) error {
		if strings.HasSuffix(d.Name(), tmpExt) {
			if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
				return err
			}
		}
		return nil
	})
	if err != nil {
		s.Close()
		return nil, fmt.Errorf("segfs: clean up %s: %w", dir, err)
	}
	return s, nil
}

// Close releases the lock on the directory. Stored segments stay.
func (s *Store) Close() error {
	if err := s.lock.Close(); err != nil && !errors.Is(err, os.ErrClosed) {
		return fmt.Errorf("segfs: %w", err)
	}
	return nil
}

// walk calls fn for every file in the store's shard directories. It ignores
// anything else in the root.
func (s *Store) walk(fn func(path string, d fs.DirEntry) error) error {
	shards, err := os.ReadDir(s.root)
	if err != nil {
		return err
	}
	for _, sh := range shards {
		if !sh.IsDir() || !isShard(sh.Name()) {
			continue
		}
		dir := filepath.Join(s.root, sh.Name())
		files, err := os.ReadDir(dir)
		if err != nil {
			return err
		}
		for _, f := range files {
			if f.Type().IsRegular() {
				if err := fn(filepath.Join(dir, f.Name()), f); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func isShard(name string) bool {
	if len(name) != 2 {
		return false
	}
	_, err := hex.DecodeString(name)
	return err == nil && name == strings.ToLower(name)
}

// appendKey writes the key with a length before each string, so no two keys
// share an encoding.
func appendKey(dst []byte, key domain.SegmentKey) []byte {
	dst = binary.LittleEndian.AppendUint32(dst, uint32(len(key.ID)))
	dst = append(dst, key.ID...)
	dst = binary.LittleEndian.AppendUint64(dst, uint64(key.Seq))
	dst = binary.LittleEndian.AppendUint32(dst, uint32(len(key.Fingerprint)))
	return append(dst, key.Fingerprint...)
}

func keyLen(key domain.SegmentKey) int { return 4 + len(key.ID) + 8 + 4 + len(key.Fingerprint) }

func checkKey(key domain.SegmentKey) error {
	if uint64(len(key.ID)) > 1<<31 || uint64(len(key.Fingerprint)) > 1<<31 {
		return errors.New("segfs: segment key is too long")
	}
	return nil
}

// path returns the shard directory and file path for a key.
func (s *Store) path(key domain.SegmentKey) (dir, file string) {
	h := sha256.New()
	h.Write([]byte("engram/segfs/key/v1"))
	h.Write(appendKey(nil, key))
	name := hex.EncodeToString(h.Sum(nil))
	dir = filepath.Join(s.root, name[:2])
	return dir, filepath.Join(dir, name+segExt)
}

// Put stores the blob under the key, replacing any earlier one. The blob is
// on disk when Put returns: it is written to a temporary file, synced, renamed
// into place, and the directory is synced. A reader sees the old blob or the
// new one, never a mix.
func (s *Store) Put(ctx context.Context, key domain.SegmentKey, blob []byte) (err error) {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := checkKey(key); err != nil {
		return err
	}
	if size := int64(fixedLen+keyLen(key)-16) + int64(len(blob)); size > s.maxFile {
		return fmt.Errorf("segfs: segment file of %d bytes is over the limit of %d", size, s.maxFile)
	}
	dir, file := s.path(key)
	if err := os.Mkdir(dir, 0o755); err == nil {
		if err := syncDir(s.root); err != nil {
			return fmt.Errorf("segfs: %w", err)
		}
	} else if !errors.Is(err, fs.ErrExist) {
		return fmt.Errorf("segfs: %w", err)
	}

	buf := make([]byte, 0, fixedLen+keyLen(key)-16+len(blob))
	buf = append(buf, magic...)
	buf = append(buf, version)
	buf = appendKey(buf, key)
	buf = binary.LittleEndian.AppendUint64(buf, uint64(len(blob)))
	buf = append(buf, blob...)
	buf = binary.LittleEndian.AppendUint32(buf, crc32.Checksum(buf, castagnoli))

	tmp, err := os.CreateTemp(dir, filepath.Base(file)+".*"+tmpExt)
	if err != nil {
		return fmt.Errorf("segfs: %w", err)
	}
	defer func() {
		if err != nil {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	if _, err = tmp.Write(buf); err != nil {
		return fmt.Errorf("segfs: %w", err)
	}
	if err = tmp.Sync(); err != nil {
		return fmt.Errorf("segfs: %w", err)
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("segfs: %w", err)
	}
	if err = os.Rename(tmp.Name(), file); err != nil {
		return fmt.Errorf("segfs: %w", err)
	}
	if err = syncDir(dir); err != nil {
		return fmt.Errorf("segfs: %w", err)
	}
	return nil
}

// Get returns the blob stored under the key. It returns domain.ErrNotFound
// if there is none. A file that fails its checksum or holds another key also
// counts as not found, and the error then matches domain.ErrCorrupt as well.
// So does a file over the store's size limit, which is not read at all.
func (s *Store) Get(ctx context.Context, key domain.SegmentKey) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	_, file := s.path(key)
	data, err := s.read(file)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, domain.ErrNotFound
	}
	var blob []byte
	if err == nil {
		blob, err = parse(data, key)
	} else if !errors.Is(err, errTooLarge) {
		return nil, fmt.Errorf("segfs: %w", err)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: %w: segfs: %s: %s", domain.ErrNotFound, domain.ErrCorrupt, filepath.Base(file), err)
	}
	return blob, nil
}

var errTooLarge = errors.New("file is over the size limit")

// read returns a file's contents. It checks the size before it allocates, and
// stops at the limit even if the file grows while it is being read.
func (s *Store) read(file string) ([]byte, error) {
	f, err := os.Open(file)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", filepath.Base(file))
	}
	size := info.Size()
	if size > s.maxFile {
		return nil, fmt.Errorf("%w: %d bytes, limit %d", errTooLarge, size, s.maxFile)
	}
	data := make([]byte, size)
	n, err := io.ReadFull(f, data)
	if err != nil && !errors.Is(err, io.ErrUnexpectedEOF) && err != io.EOF {
		return nil, err
	}
	return data[:n], nil
}

// parse checks a file's contents against the key it should hold and returns
// the blob.
func parse(data []byte, key domain.SegmentKey) ([]byte, error) {
	if len(data) < fixedLen {
		return nil, errors.New("file is too short")
	}
	if string(data[:4]) != magic {
		return nil, errors.New("bad magic")
	}
	if data[4] != version {
		return nil, fmt.Errorf("unknown version %d", data[4])
	}
	end := len(data) - 4
	if crc32.Checksum(data[:end], castagnoli) != binary.LittleEndian.Uint32(data[end:]) {
		return nil, errors.New("checksum mismatch")
	}
	want := appendKey(nil, key)
	body := data[5:end]
	if len(body) < len(want)+8 || string(body[:len(want)]) != string(want) {
		return nil, errors.New("file holds a different key")
	}
	body = body[len(want):]
	if n := binary.LittleEndian.Uint64(body); n != uint64(len(body)-8) {
		return nil, errors.New("blob length does not match the file")
	}
	blob := body[8:]
	return blob[:len(blob):len(blob)], nil
}

// Delete removes the blob stored under the key. Deleting a key that is not
// stored is not an error.
func (s *Store) Delete(ctx context.Context, key domain.SegmentKey) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	dir, file := s.path(key)
	if err := os.Remove(file); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("segfs: %w", err)
	}
	if err := syncDir(dir); err != nil {
		return fmt.Errorf("segfs: %w", err)
	}
	return nil
}

// TotalBytes returns the size of all stored segment files added up. It
// counts file sizes, so it includes the few dozen bytes of key and checksum
// each file carries, and not what the filesystem adds on top. It reads the
// directory tree on every call.
func (s *Store) TotalBytes() (int64, error) {
	var total int64
	err := s.walk(func(path string, d fs.DirEntry) error {
		if !strings.HasSuffix(d.Name(), segExt) {
			return nil
		}
		info, err := d.Info()
		if errors.Is(err, fs.ErrNotExist) {
			return nil // deleted while we were looking
		}
		if err != nil {
			return err
		}
		total += info.Size()
		return nil
	})
	if err != nil {
		return 0, fmt.Errorf("segfs: %w", err)
	}
	return total, nil
}

// syncDir flushes a directory so a rename or removal in it survives a crash.
func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	err = d.Sync()
	if cerr := d.Close(); err == nil {
		err = cerr
	}
	return err
}
