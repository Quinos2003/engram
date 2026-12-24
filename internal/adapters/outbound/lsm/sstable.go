package lsm

import (
	"encoding/binary"
	"errors"
	"fmt"
	iofs "io/fs"
	"sort"
)

// SSTable file layout:
//
//	magic "ENGSST1\n"
//	data blocks, each: entries in key order | crc u32
//	bloom filter over IDs: k u32 | bits | crc u32
//	index, one item per data block | crc u32
//	  uvarint len(id) | id | seq u64     last key in the block
//	  offset u64 | length u32            block position, length without crc
//	footer, 60 bytes:
//	  bloom offset u64 | bloom length u32 | index offset u64 | index length u32
//	  entry count u64 | min seq u64 | max seq u64 | crc of the footer so far u32
//	  magic "ENGSSTF\n"
//
// A block is closed once it reaches the target size, so an entry larger
// than the target gets a block of its own. Every byte of the file is
// covered by a checksum or compared against a constant.
const (
	tableMagic     = "ENGSST1\n"
	tableEndMagic  = "ENGSSTF\n"
	tableFooterLen = 60
)

// tableMeta is what the manifest records about a table.
type tableMeta struct {
	num     uint64
	size    uint64
	entries uint64
	minSeq  uint64
	maxSeq  uint64
}

type indexEntry struct {
	lastID  string
	lastSeq uint64
	off     uint64
	length  uint32
}

var errEmptyTable = errors.New("lsm: refusing to write a table with no entries")

// writeTable writes every entry from it into table num. The file is built
// under a temporary name, fsynced, renamed into place and the directory is
// fsynced, so a table that exists under its final name is complete.
func writeTable(fsys FS, dir string, num uint64, it iterator, blockBytes int) (meta tableMeta, err error) {
	final := tablePath(dir, num)
	tmp := final + tmpSuffix
	f, err := fsys.Create(tmp)
	if err != nil {
		return meta, err
	}
	closed := false
	defer func() {
		if err != nil {
			if !closed {
				f.Close()
			}
			fsys.Remove(tmp) // best effort; open removes leftovers anyway
		}
	}()

	meta.num = num
	off := uint64(0)
	write := func(b []byte) error {
		if _, err := f.Write(b); err != nil {
			return err
		}
		off += uint64(len(b))
		return nil
	}
	if err = write([]byte(tableMagic)); err != nil {
		return meta, err
	}

	var (
		block   []byte
		index   []indexEntry
		hashes  []uint64
		lastID  string
		lastSeq uint64
	)
	flushBlock := func() error {
		if len(block) == 0 {
			return nil
		}
		index = append(index, indexEntry{lastID: lastID, lastSeq: lastSeq, off: off, length: uint32(len(block))})
		block = binary.LittleEndian.AppendUint32(block, checksum(block))
		if err := write(block); err != nil {
			return err
		}
		block = block[:0]
		return nil
	}
	for {
		e, ok, nerr := it.next()
		if nerr != nil {
			return meta, nerr
		}
		if !ok {
			break
		}
		if meta.entries > 0 && !keyLess(lastID, lastSeq, e.id, e.seq) {
			return meta, fmt.Errorf("lsm: table input out of order at %q/%d", e.id, e.seq)
		}
		if meta.entries == 0 || e.id != lastID {
			hashes = append(hashes, hashID(e.id))
		}
		if meta.entries == 0 || e.seq < meta.minSeq {
			meta.minSeq = e.seq
		}
		if e.seq > meta.maxSeq {
			meta.maxSeq = e.seq
		}
		block = appendEntry(block, e)
		lastID, lastSeq = e.id, e.seq
		meta.entries++
		if len(block) >= blockBytes {
			if err = flushBlock(); err != nil {
				return meta, err
			}
		}
	}
	if meta.entries == 0 {
		return meta, errEmptyTable
	}
	if err = flushBlock(); err != nil {
		return meta, err
	}

	bloomOff := off
	bloomData := newBloom(hashes).encode()
	if err = write(binary.LittleEndian.AppendUint32(bloomData, checksum(bloomData))); err != nil {
		return meta, err
	}

	indexOff := off
	var indexData []byte
	for _, ie := range index {
		indexData = binary.AppendUvarint(indexData, uint64(len(ie.lastID)))
		indexData = append(indexData, ie.lastID...)
		indexData = binary.LittleEndian.AppendUint64(indexData, ie.lastSeq)
		indexData = binary.LittleEndian.AppendUint64(indexData, ie.off)
		indexData = binary.LittleEndian.AppendUint32(indexData, ie.length)
	}
	indexLen := len(indexData)
	if err = write(binary.LittleEndian.AppendUint32(indexData, checksum(indexData))); err != nil {
		return meta, err
	}

	footer := make([]byte, 0, tableFooterLen)
	footer = binary.LittleEndian.AppendUint64(footer, bloomOff)
	footer = binary.LittleEndian.AppendUint32(footer, uint32(len(bloomData)))
	footer = binary.LittleEndian.AppendUint64(footer, indexOff)
	footer = binary.LittleEndian.AppendUint32(footer, uint32(indexLen))
	footer = binary.LittleEndian.AppendUint64(footer, meta.entries)
	footer = binary.LittleEndian.AppendUint64(footer, meta.minSeq)
	footer = binary.LittleEndian.AppendUint64(footer, meta.maxSeq)
	footer = binary.LittleEndian.AppendUint32(footer, checksum(footer))
	footer = append(footer, tableEndMagic...)
	if err = write(footer); err != nil {
		return meta, err
	}
	meta.size = off

	if err = f.Sync(); err != nil {
		return meta, err
	}
	closed = true
	if err = f.Close(); err != nil {
		return meta, err
	}
	if err = fsys.Rename(tmp, final); err != nil {
		return meta, err
	}
	if err = fsys.SyncDir(dir); err != nil {
		return meta, err
	}
	return meta, nil
}

// table is an open SSTable. The index and bloom filter are held in memory;
// data blocks are read and checked on every use.
type table struct {
	meta  tableMeta
	f     File
	index []indexEntry
	bloom bloom
}

// openTable opens a table and checks its header, footer, bloom filter and
// index against their checksums and against what the manifest recorded.
func openTable(fsys FS, dir string, meta tableMeta) (t *table, err error) {
	f, err := fsys.Open(tablePath(dir, meta.num))
	if errors.Is(err, iofs.ErrNotExist) {
		return nil, corruptf("table %d is in the manifest but missing", meta.num)
	}
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			f.Close()
		}
	}()
	size, err := f.Size()
	if err != nil {
		return nil, err
	}
	if uint64(size) != meta.size || size < int64(len(tableMagic)+tableFooterLen) {
		return nil, corruptf("table %d is %d bytes, manifest says %d", meta.num, size, meta.size)
	}
	head := make([]byte, len(tableMagic))
	if err := readAt(f, head, 0); err != nil {
		return nil, err
	}
	if string(head) != tableMagic {
		return nil, corruptf("table %d header", meta.num)
	}
	footer := make([]byte, tableFooterLen)
	footerOff := uint64(size) - tableFooterLen
	if err := readAt(f, footer, int64(footerOff)); err != nil {
		return nil, err
	}
	if string(footer[52:]) != tableEndMagic || checksum(footer[:48]) != binary.LittleEndian.Uint32(footer[48:]) {
		return nil, corruptf("table %d footer", meta.num)
	}
	bloomOff := binary.LittleEndian.Uint64(footer[0:])
	bloomLen := uint64(binary.LittleEndian.Uint32(footer[8:]))
	indexOff := binary.LittleEndian.Uint64(footer[12:])
	indexLen := uint64(binary.LittleEndian.Uint32(footer[20:]))
	got := tableMeta{
		num:     meta.num,
		size:    meta.size,
		entries: binary.LittleEndian.Uint64(footer[24:]),
		minSeq:  binary.LittleEndian.Uint64(footer[32:]),
		maxSeq:  binary.LittleEndian.Uint64(footer[40:]),
	}
	if got != meta {
		return nil, corruptf("table %d footer disagrees with the manifest", meta.num)
	}
	// The three sections must sit back to back and end at the footer.
	if bloomOff < uint64(len(tableMagic)) || bloomOff > footerOff ||
		bloomOff+bloomLen+4 != indexOff || indexOff+indexLen+4 != footerOff {
		return nil, corruptf("table %d section offsets", meta.num)
	}
	bloomData, err := readChecked(f, bloomOff, bloomLen)
	if err != nil {
		return nil, fmt.Errorf("table %d bloom filter: %w", meta.num, err)
	}
	bl, err := decodeBloom(bloomData)
	if err != nil {
		return nil, err
	}
	indexData, err := readChecked(f, indexOff, indexLen)
	if err != nil {
		return nil, fmt.Errorf("table %d index: %w", meta.num, err)
	}
	index, err := decodeIndex(indexData, bloomOff)
	if err != nil {
		return nil, fmt.Errorf("table %d: %w", meta.num, err)
	}
	return &table{meta: meta, f: f, index: index, bloom: bl}, nil
}

// readChecked reads length bytes at off followed by their crc and verifies
// it.
func readChecked(f File, off, length uint64) ([]byte, error) {
	buf := make([]byte, length+4)
	if err := readAt(f, buf, int64(off)); err != nil {
		return nil, err
	}
	data := buf[:length]
	if checksum(data) != binary.LittleEndian.Uint32(buf[length:]) {
		return nil, corruptf("checksum mismatch at offset %d", off)
	}
	return data, nil
}

// decodeIndex parses the index and checks that the blocks tile the data
// area exactly and that their last keys ascend.
func decodeIndex(data []byte, dataEnd uint64) ([]indexEntry, error) {
	var index []indexEntry
	next := uint64(len(tableMagic))
	for len(data) > 0 {
		idLen, w := binary.Uvarint(data)
		if w <= 0 || idLen == 0 || idLen > uint64(len(data)-w) || uint64(len(data)-w)-idLen < 20 {
			return nil, corruptf("index item %d is malformed", len(index))
		}
		data = data[w:]
		ie := indexEntry{lastID: string(data[:idLen])}
		data = data[idLen:]
		ie.lastSeq = binary.LittleEndian.Uint64(data[0:])
		ie.off = binary.LittleEndian.Uint64(data[8:])
		ie.length = binary.LittleEndian.Uint32(data[16:])
		data = data[20:]
		if ie.off != next || ie.length == 0 {
			return nil, corruptf("index item %d does not follow the previous block", len(index))
		}
		if n := len(index); n > 0 && !keyLess(index[n-1].lastID, index[n-1].lastSeq, ie.lastID, ie.lastSeq) {
			return nil, corruptf("index item %d is out of order", n)
		}
		next = ie.off + uint64(ie.length) + 4
		index = append(index, ie)
	}
	if len(index) == 0 || next != dataEnd {
		return nil, corruptf("index does not cover the data blocks")
	}
	return index, nil
}

func (t *table) close() error { return t.f.Close() }

func (t *table) readBlock(i int) ([]byte, error) {
	ie := t.index[i]
	data, err := readChecked(t.f, ie.off, uint64(ie.length))
	if err != nil {
		return nil, fmt.Errorf("table %d block %d: %w", t.meta.num, i, err)
	}
	return data, nil
}

// get returns the newest version of id with seq <= asOf in this table.
func (t *table) get(id string, asOf uint64) (entry, bool, error) {
	if !t.bloom.mayContain(id) {
		return entry{}, false, nil
	}
	// The first block whose last key is at or after (id, asOf) is the only
	// one that can hold the answer.
	i := sort.Search(len(t.index), func(i int) bool {
		return !keyLess(t.index[i].lastID, t.index[i].lastSeq, id, asOf)
	})
	if i == len(t.index) {
		return entry{}, false, nil
	}
	block, err := t.readBlock(i)
	if err != nil {
		return entry{}, false, err
	}
	for len(block) > 0 {
		r, n, ok := readRaw(block)
		if !ok {
			return entry{}, false, corruptf("table %d block %d is malformed", t.meta.num, i)
		}
		// First entry at or after (id, asOf).
		if !keyLess(string(r.id), r.seq, id, asOf) {
			if string(r.id) == id {
				return r.entry(), true, nil
			}
			return entry{}, false, nil
		}
		block = block[n:]
	}
	return entry{}, false, corruptf("table %d block %d ends before its index key", t.meta.num, i)
}

func (t *table) iter() iterator { return &tableIter{t: t} }

type tableIter struct {
	t     *table
	block int
	buf   []byte
}

func (it *tableIter) next() (entry, bool, error) {
	for len(it.buf) == 0 {
		if it.block >= len(it.t.index) {
			return entry{}, false, nil
		}
		buf, err := it.t.readBlock(it.block)
		if err != nil {
			return entry{}, false, err
		}
		it.buf = buf
		it.block++
	}
	r, n, ok := readRaw(it.buf)
	if !ok {
		return entry{}, false, corruptf("table %d block %d is malformed", it.t.meta.num, it.block-1)
	}
	it.buf = it.buf[n:]
	return r.entry(), true, nil
}
