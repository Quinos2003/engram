package lsm

import (
	"encoding/binary"
	"errors"
	iofs "io/fs"
	"path/filepath"
)

// Manifest file layout:
//
//	magic "ENGMAN1\n" | payload length u32 | payload | crc of all before u32
//	payload:
//	  next file number u64 | live WAL number u64 | table count u32
//	  per table, oldest first: number u64 | size u64 | entries u64 | min seq u64 | max seq u64
//
// The manifest is the only place that says which files are live. It is
// never edited: a new one is written under a temporary name, fsynced and
// renamed over the old one, so a reader sees the old state or the new one.
const manifestMagic = "ENGMAN1\n"

type manifest struct {
	nextFile uint64 // the next unused file number
	walNum   uint64 // the one live WAL
	tables   []tableMeta
}

func (m manifest) encode() []byte {
	var payload []byte
	payload = binary.LittleEndian.AppendUint64(payload, m.nextFile)
	payload = binary.LittleEndian.AppendUint64(payload, m.walNum)
	payload = binary.LittleEndian.AppendUint32(payload, uint32(len(m.tables)))
	for _, t := range m.tables {
		for _, v := range []uint64{t.num, t.size, t.entries, t.minSeq, t.maxSeq} {
			payload = binary.LittleEndian.AppendUint64(payload, v)
		}
	}
	out := append([]byte(manifestMagic), 0, 0, 0, 0)
	binary.LittleEndian.PutUint32(out[len(manifestMagic):], uint32(len(payload)))
	out = append(out, payload...)
	return binary.LittleEndian.AppendUint32(out, checksum(out))
}

func decodeManifest(data []byte) (manifest, error) {
	var m manifest
	const head = len(manifestMagic) + 4
	if len(data) < head+4 || string(data[:len(manifestMagic)]) != manifestMagic {
		return m, corruptf("manifest header")
	}
	body, sum := data[:len(data)-4], binary.LittleEndian.Uint32(data[len(data)-4:])
	if checksum(body) != sum {
		return m, corruptf("manifest checksum")
	}
	payload := body[head:]
	if uint64(binary.LittleEndian.Uint32(data[len(manifestMagic):])) != uint64(len(payload)) || len(payload) < 20 {
		return m, corruptf("manifest length")
	}
	m.nextFile = binary.LittleEndian.Uint64(payload[0:])
	m.walNum = binary.LittleEndian.Uint64(payload[8:])
	count := binary.LittleEndian.Uint32(payload[16:])
	payload = payload[20:]
	if uint64(len(payload)) != uint64(count)*40 {
		return m, corruptf("manifest table list")
	}
	for i := uint32(0); i < count; i++ {
		p := payload[i*40:]
		m.tables = append(m.tables, tableMeta{
			num:     binary.LittleEndian.Uint64(p[0:]),
			size:    binary.LittleEndian.Uint64(p[8:]),
			entries: binary.LittleEndian.Uint64(p[16:]),
			minSeq:  binary.LittleEndian.Uint64(p[24:]),
			maxSeq:  binary.LittleEndian.Uint64(p[32:]),
		})
	}
	if err := m.check(); err != nil {
		return m, err
	}
	return m, nil
}

// check rejects a manifest that passed its checksum but cannot be right.
func (m manifest) check() error {
	if m.walNum == 0 || m.walNum >= m.nextFile {
		return corruptf("manifest names wal %d with next file %d", m.walNum, m.nextFile)
	}
	seen := map[uint64]bool{m.walNum: true}
	// Tables are listed oldest first. Each one holds every sequence in its
	// range exactly once, the first range starts at 1 and each range starts
	// right after the previous one ends. A flush writes the next unbroken
	// run of sequences, and a merge only joins tables that are neighbours
	// in this list, so both keep the rule. A manifest that lost a table
	// from the front or the middle breaks it.
	next := uint64(1)
	for _, t := range m.tables {
		if t.num == 0 || t.num >= m.nextFile || seen[t.num] {
			return corruptf("manifest table number %d", t.num)
		}
		seen[t.num] = true
		if t.minSeq != next || t.maxSeq < t.minSeq || t.entries != t.maxSeq-t.minSeq+1 {
			return corruptf("manifest table %d holds %d versions for sequences %d to %d, expected to start at %d",
				t.num, t.entries, t.minSeq, t.maxSeq, next)
		}
		next = t.maxSeq + 1
	}
	return nil
}

// writeManifest replaces the manifest atomically and durably.
func writeManifest(fsys FS, dir string, m manifest) error {
	final := filepath.Join(dir, manifestName)
	tmp := final + tmpSuffix
	f, err := fsys.Create(tmp)
	if err != nil {
		return err
	}
	if _, err := f.Write(m.encode()); err != nil {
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
	if err := fsys.Rename(tmp, final); err != nil {
		return err
	}
	return fsys.SyncDir(dir)
}

// readManifest loads the manifest. found is false if there is none.
func readManifest(fsys FS, dir string) (m manifest, found bool, err error) {
	data, err := readFile(fsys, filepath.Join(dir, manifestName))
	if errors.Is(err, iofs.ErrNotExist) {
		return m, false, nil
	}
	if err != nil {
		return m, false, err
	}
	m, err = decodeManifest(data)
	return m, err == nil, err
}
