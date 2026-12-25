package lsm

import (
	"encoding/binary"
	"fmt"
	"path/filepath"
)

// WAL file layout:
//
//	magic "ENGWAL1\n"
//	entries, each:
//	  payload length u32 | crc of the length u32 | crc of the payload u32 | payload
//
// The payload is one entry in the appendEntry encoding. The length has its
// own checksum so a damaged length is never mistaken for a short file.
const (
	walMagic          = "ENGWAL1\n"
	walHeaderLen      = len(walMagic)
	walEntryHeaderLen = 12
)

type wal struct {
	f   File
	buf []byte
}

// createWAL makes a new log holding only the magic and fsyncs it. The
// caller fsyncs the directory.
func createWAL(fsys FS, path string) (*wal, error) {
	f, err := fsys.Create(path)
	if err != nil {
		return nil, err
	}
	if _, err := f.Write([]byte(walMagic)); err != nil {
		f.Close()
		return nil, err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return nil, err
	}
	return &wal{f: f}, nil
}

// append writes one entry and fsyncs. When it returns nil the entry is
// durable.
func (w *wal) append(e entry) error {
	var zero [walEntryHeaderLen]byte
	w.buf = append(w.buf[:0], zero[:]...)
	w.buf = appendEntry(w.buf, e)
	payload := w.buf[walEntryHeaderLen:]
	binary.LittleEndian.PutUint32(w.buf[0:], uint32(len(payload)))
	binary.LittleEndian.PutUint32(w.buf[4:], checksum(w.buf[:4]))
	binary.LittleEndian.PutUint32(w.buf[8:], checksum(payload))
	if _, err := w.f.Write(w.buf); err != nil {
		return err
	}
	return w.f.Sync()
}

func (w *wal) close() error { return w.f.Close() }

// How a log ends.
const (
	tailClean = iota // the last entry is complete and nothing follows it
	tailTorn         // the last entry stops short of its declared length
	tailZero         // from the first bad offset on, the file is all zero bytes
	tailBad          // something else is wrong at the first bad offset
)

// walScan is the result of reading a whole log.
type walScan struct {
	entries []entry
	valid   int // length of the good prefix
	tail    int

	// Set when tail is tailBad.
	cause       error  // what failed, wrapping domain.ErrCorrupt
	recoverable bool   // no intact entry follows the damage
	droppedSeq  uint64 // sequence of the damaged entry, if it can be read
}

// scanWAL decodes a whole log and classifies how it ends.
//
// tailTorn: the final entry stops short of its declared length. The process
// died before the entry was complete, so it was never acknowledged.
//
// tailZero: the rest of the file is zero bytes. Some filesystems grow a
// file before they write its data, so a power cut can leave zeros where the
// last write was going to go. Nothing was ever written there.
//
// tailBad: a bad length checksum, or a complete entry whose payload does
// not match its checksum or does not decode. If an intact entry can still
// be found after the damage, the damage is in the middle of the log and
// recoverable is false.
//
// The error is non-nil only for a bad file header.
func scanWAL(data []byte) (walScan, error) {
	var sc walScan
	if len(data) < walHeaderLen || string(data[:walHeaderLen]) != walMagic {
		return sc, corruptf("wal has a bad header")
	}
	off := walHeaderLen
	bad := func(cause error) (walScan, error) {
		sc.valid = off
		if allZero(data[off:]) {
			sc.tail = tailZero
			return sc, nil
		}
		sc.tail, sc.cause = tailBad, cause
		sc.recoverable = !intactEntryAfter(data, off+1)
		return sc, nil
	}
	for off < len(data) {
		rest := data[off:]
		if len(rest) < walEntryHeaderLen {
			sc.valid, sc.tail = off, tailTorn // torn inside the entry header
			if allZero(rest) {
				sc.tail = tailZero
			}
			return sc, nil
		}
		n := binary.LittleEndian.Uint32(rest[0:])
		if checksum(rest[:4]) != binary.LittleEndian.Uint32(rest[4:]) {
			return bad(corruptf("wal entry length at offset %d", off))
		}
		if uint64(len(rest)-walEntryHeaderLen) < uint64(n) {
			sc.valid, sc.tail = off, tailTorn // torn inside the payload
			return sc, nil
		}
		payload := rest[walEntryHeaderLen : walEntryHeaderLen+int(n)]
		r, used, ok := readRaw(payload)
		wellFormed := ok && used == len(payload)
		if checksum(payload) != binary.LittleEndian.Uint32(rest[8:]) {
			if wellFormed {
				sc.droppedSeq = r.seq
			}
			return bad(corruptf("wal entry at offset %d", off))
		}
		if !wellFormed {
			return bad(corruptf("wal entry at offset %d is malformed", off))
		}
		sc.entries = append(sc.entries, r.entry())
		off += walEntryHeaderLen + int(n)
	}
	sc.valid = off
	return sc, nil
}

func allZero(b []byte) bool {
	for _, c := range b {
		if c != 0 {
			return false
		}
	}
	return true
}

// intactEntryAfter reports whether a complete, checksummed entry starts at
// any offset from start on. Two checksums have to match, so a false hit in
// garbage is not a practical concern.
func intactEntryAfter(data []byte, start int) bool {
	for off := start; off+walEntryHeaderLen <= len(data); off++ {
		rest := data[off:]
		if checksum(rest[:4]) != binary.LittleEndian.Uint32(rest[4:]) {
			continue
		}
		n := binary.LittleEndian.Uint32(rest[0:])
		if uint64(len(rest)-walEntryHeaderLen) < uint64(n) {
			continue
		}
		payload := rest[walEntryHeaderLen : walEntryHeaderLen+int(n)]
		if checksum(payload) != binary.LittleEndian.Uint32(rest[8:]) {
			continue
		}
		if _, used, ok := readRaw(payload); ok && used == len(payload) {
			return true
		}
	}
	return false
}

// parseWAL decodes a whole log the strict way: a torn or all-zero tail is
// left out (valid < len(data)), any other damage is an error.
func parseWAL(data []byte) (entries []entry, valid int, err error) {
	sc, err := scanWAL(data)
	if err != nil {
		return nil, 0, err
	}
	if sc.tail == tailBad {
		return nil, 0, sc.cause
	}
	return sc.entries, sc.valid, nil
}

// TailReport says what Open removed from the end of the WAL: an all-zero
// tail, or a damaged tail under Options.RecoverTornTail. A final entry that
// simply stops short is not reported; that is an ordinary crash.
type TailReport struct {
	File   string // the WAL that was cut
	Offset int64  // where the removed bytes started
	Bytes  int64  // how many bytes were removed
	// ZeroTail is true when the removed bytes were all zero. They were not
	// saved, because there is nothing in them.
	ZeroTail bool
	// ExceedsOneEntry is true when a zero tail is longer than
	// Options.ZeroTailLimit. A crash can tear at most the one append that
	// was in flight, so a longer run of zeros is more likely storage that
	// lost acknowledged writes than a torn write.
	ExceedsOneEntry bool
	SavedTo         string // file holding the removed bytes; empty for a zero tail
	DroppedSeq      uint64 // sequence of the damaged entry; zero if unreadable
	Cause           string // the check that failed
}

const tornSuffix = ".torn"

// tornPath picks a name for saved tail bytes that no file in the directory
// has: "<wal>.<offset>.<n>.torn". An earlier save is never overwritten, so
// recovering the same WAL twice keeps both tails.
func tornPath(fsys FS, walFile string, offset int) (string, error) {
	names, err := fsys.ReadDir(filepath.Dir(walFile))
	if err != nil {
		return "", err
	}
	taken := make(map[string]bool, len(names))
	for _, n := range names {
		taken[n] = true
	}
	for n := 1; ; n++ {
		name := fmt.Sprintf("%s.%d.%d%s", filepath.Base(walFile), offset, n, tornSuffix)
		if !taken[name] {
			return filepath.Join(filepath.Dir(walFile), name), nil
		}
	}
}

// walOpenOptions are the parts of Options that decide what openWAL does
// with a bad tail.
type walOpenOptions struct {
	recoverTail    bool
	strictZeroTail bool
	zeroTailLimit  int
}

// openWAL reads an existing log and returns it ready for more appends.
//
// A torn tail is cut off. An all-zero tail is cut off and reported, or
// refused if strictZeroTail is set. Any other damage is an error, unless
// recoverTail is set and the damage is at the end of the log: then the
// damaged tail is copied to a new ".torn" file, cut off, and reported.
// With both recoverTail and strictZeroTail, a zero tail is saved and cut
// like any other damaged tail.
func openWAL(fsys FS, path string, o walOpenOptions) (w *wal, entries []entry, report *TailReport, err error) {
	f, err := fsys.OpenAppend(path)
	if err != nil {
		return nil, nil, nil, err
	}
	defer func() {
		if err != nil {
			f.Close()
		}
	}()
	size, err := f.Size()
	if err != nil {
		return nil, nil, nil, err
	}
	data := make([]byte, size)
	if err := readAt(f, data, 0); err != nil {
		return nil, nil, nil, err
	}
	sc, err := scanWAL(data)
	if err != nil {
		return nil, nil, nil, err
	}
	cut := int64(len(data) - sc.valid)
	if sc.tail == tailZero {
		if o.strictZeroTail {
			// Treat it like any other damage at the end of the log.
			sc.tail, sc.recoverable = tailBad, true
			sc.cause = corruptf("wal ends in %d zero bytes at offset %d", cut, sc.valid)
		} else {
			report = &TailReport{
				File: path, Offset: int64(sc.valid), Bytes: cut, ZeroTail: true,
				ExceedsOneEntry: cut > int64(o.zeroTailLimit), Cause: "the wal ends in zero bytes",
			}
		}
	}
	if sc.tail == tailBad {
		switch {
		case !sc.recoverable:
			return nil, nil, nil, fmt.Errorf("damage is followed by intact entries: %w", sc.cause)
		case !o.recoverTail:
			return nil, nil, nil, fmt.Errorf("damage is at the end of the wal; RecoverTornTail can cut it off: %w", sc.cause)
		}
		// Keep the bytes before removing them, durably, under a new name.
		saveTo, err := tornPath(fsys, path, sc.valid)
		if err != nil {
			return nil, nil, nil, err
		}
		report = &TailReport{
			File: path, Offset: int64(sc.valid), Bytes: cut, ZeroTail: allZero(data[sc.valid:]),
			SavedTo: saveTo, DroppedSeq: sc.droppedSeq, Cause: sc.cause.Error(),
		}
		report.ExceedsOneEntry = report.ZeroTail && cut > int64(o.zeroTailLimit)
		if err := saveFile(fsys, saveTo, data[sc.valid:]); err != nil {
			return nil, nil, nil, err
		}
	}
	if sc.valid < len(data) {
		if err := f.Truncate(int64(sc.valid)); err != nil {
			return nil, nil, nil, err
		}
		if err := f.Sync(); err != nil {
			return nil, nil, nil, err
		}
	}
	return &wal{f: f}, sc.entries, report, nil
}

// saveFile writes a new file and makes it and its directory entry durable.
func saveFile(fsys FS, path string, data []byte) error {
	f, err := fsys.Create(path)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return fsys.SyncDir(filepath.Dir(path))
}
