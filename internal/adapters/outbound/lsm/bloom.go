package lsm

import (
	"encoding/binary"
	"hash/fnv"
)

// bloom is a plain bloom filter over record IDs. It can say "maybe here"
// for an ID that is absent, never "not here" for one that is present.
type bloom struct {
	k    uint32
	bits []byte
}

const (
	bloomBitsPerKey = 10
	bloomHashes     = 7
)

func hashID(id string) uint64 {
	h := fnv.New64a()
	h.Write([]byte(id))
	return h.Sum64()
}

// newBloom builds a filter from the hashes of the distinct IDs.
func newBloom(hashes []uint64) bloom {
	nbits := len(hashes) * bloomBitsPerKey
	if nbits < 64 {
		nbits = 64
	}
	b := bloom{k: bloomHashes, bits: make([]byte, (nbits+7)/8)}
	for _, h := range hashes {
		b.each(h, func(pos uint64) bool {
			b.bits[pos/8] |= 1 << (pos % 8)
			return true
		})
	}
	return b
}

// each calls fn with the k bit positions for a hash until fn returns false.
func (b bloom) each(h uint64, fn func(pos uint64) bool) {
	nbits := uint64(len(b.bits)) * 8
	h1, h2 := h&0xffffffff, h>>32|1
	for i := uint64(0); i < uint64(b.k); i++ {
		if !fn((h1 + i*h2) % nbits) {
			return
		}
	}
}

func (b bloom) mayContain(id string) bool {
	hit := true
	b.each(hashID(id), func(pos uint64) bool {
		hit = b.bits[pos/8]&(1<<(pos%8)) != 0
		return hit
	})
	return hit
}

// encode writes: k u32 | bits.
func (b bloom) encode() []byte {
	out := binary.LittleEndian.AppendUint32(nil, b.k)
	return append(out, b.bits...)
}

func decodeBloom(data []byte) (bloom, error) {
	if len(data) < 5 {
		return bloom{}, corruptf("bloom filter is %d bytes", len(data))
	}
	k := binary.LittleEndian.Uint32(data)
	if k == 0 || k > 30 {
		return bloom{}, corruptf("bloom filter has %d hashes", k)
	}
	return bloom{k: k, bits: data[4:]}, nil
}
