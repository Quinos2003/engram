package lsm

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// All checksums are CRC-32C. All fixed-width integers are little-endian.
var crcTable = crc32.MakeTable(crc32.Castagnoli)

func checksum(b []byte) uint32 { return crc32.Checksum(b, crcTable) }

// corruptf builds an error that wraps domain.ErrCorrupt.
func corruptf(format string, args ...any) error {
	return fmt.Errorf("lsm: "+format+": %w", append(args, domain.ErrCorrupt)...)
}

// entry is one version of a record.
type entry struct {
	id      string
	seq     uint64
	deleted bool
	text    string
}

// keyLess orders versions by ID ascending (as bytes), then by sequence
// descending, so the newest version of an ID comes first.
func keyLess(aID string, aSeq uint64, bID string, bSeq uint64) bool {
	if aID != bID {
		return aID < bID
	}
	return aSeq > bSeq
}

const flagDeleted = 1

// appendEntry encodes e onto dst:
//
//	uvarint len(id) | id | seq u64 | flags u8 | uvarint len(text) | text
func appendEntry(dst []byte, e entry) []byte {
	dst = binary.AppendUvarint(dst, uint64(len(e.id)))
	dst = append(dst, e.id...)
	dst = binary.LittleEndian.AppendUint64(dst, e.seq)
	var flags byte
	if e.deleted {
		flags = flagDeleted
	}
	dst = append(dst, flags)
	dst = binary.AppendUvarint(dst, uint64(len(e.text)))
	dst = append(dst, e.text...)
	return dst
}

// rawEntry is a decoded entry whose id and text still point into the
// buffer it was read from.
type rawEntry struct {
	id      []byte
	seq     uint64
	deleted bool
	text    []byte
}

func (r rawEntry) entry() entry {
	return entry{id: string(r.id), seq: r.seq, deleted: r.deleted, text: string(r.text)}
}

// readRaw decodes one entry from the front of b and returns how many bytes
// it used. ok is false if b does not start with a well-formed entry.
func readRaw(b []byte) (r rawEntry, n int, ok bool) {
	idLen, w := binary.Uvarint(b)
	if w <= 0 || idLen == 0 || idLen > uint64(len(b)-w) {
		return r, 0, false
	}
	n = w
	r.id = b[n : n+int(idLen)]
	n += int(idLen)
	if len(b)-n < 9 {
		return r, 0, false
	}
	r.seq = binary.LittleEndian.Uint64(b[n:])
	n += 8
	flags := b[n]
	n++
	if flags&^flagDeleted != 0 || r.seq == 0 {
		return r, 0, false
	}
	r.deleted = flags&flagDeleted != 0
	textLen, w := binary.Uvarint(b[n:])
	if w <= 0 || textLen > uint64(len(b)-n-w) {
		return r, 0, false
	}
	n += w
	r.text = b[n : n+int(textLen)]
	n += int(textLen)
	return r, n, true
}
