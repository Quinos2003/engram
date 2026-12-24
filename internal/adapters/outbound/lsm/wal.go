package lsm

import (
	"encoding/binary"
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

// parseWAL decodes a whole log. valid is the length of the good prefix.
//
// An entry that stops short of its declared end is a torn final write: the
// process died before the entry was complete, so it was never acknowledged
// and is dropped (valid < len(data)). Everything else that does not check
// out is corruption: a bad magic, a bad length checksum, or a complete
// entry whose payload checksum does not match, even if it is the last one.
func parseWAL(data []byte) (entries []entry, valid int, err error) {
	if len(data) < walHeaderLen || string(data[:walHeaderLen]) != walMagic {
		return nil, 0, corruptf("wal has a bad header")
	}
	off := walHeaderLen
	for off < len(data) {
		rest := data[off:]
		if len(rest) < walEntryHeaderLen {
			break // torn inside the entry header
		}
		n := binary.LittleEndian.Uint32(rest[0:])
		if checksum(rest[:4]) != binary.LittleEndian.Uint32(rest[4:]) {
			return nil, 0, corruptf("wal entry length at offset %d", off)
		}
		if uint64(len(rest)-walEntryHeaderLen) < uint64(n) {
			break // torn inside the payload
		}
		payload := rest[walEntryHeaderLen : walEntryHeaderLen+int(n)]
		if checksum(payload) != binary.LittleEndian.Uint32(rest[8:]) {
			return nil, 0, corruptf("wal entry at offset %d", off)
		}
		r, used, ok := readRaw(payload)
		if !ok || used != len(payload) {
			return nil, 0, corruptf("wal entry at offset %d is malformed", off)
		}
		entries = append(entries, r.entry())
		off += walEntryHeaderLen + int(n)
	}
	return entries, off, nil
}

// openWAL reads an existing log, cuts off a torn final entry and returns
// the log ready for more appends.
func openWAL(fsys FS, path string) (*wal, []entry, error) {
	f, err := fsys.OpenAppend(path)
	if err != nil {
		return nil, nil, err
	}
	size, err := f.Size()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	data := make([]byte, size)
	if err := readAt(f, data, 0); err != nil {
		f.Close()
		return nil, nil, err
	}
	entries, valid, err := parseWAL(data)
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	if valid < len(data) {
		if err := f.Truncate(int64(valid)); err != nil {
			f.Close()
			return nil, nil, err
		}
		if err := f.Sync(); err != nil {
			f.Close()
			return nil, nil, err
		}
	}
	return &wal{f: f}, entries, nil
}
