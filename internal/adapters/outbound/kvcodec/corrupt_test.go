package kvcodec

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"math/rand/v2"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// reseal recomputes the checksum, so a test can reach the checks behind it.
func reseal(blob []byte) []byte {
	end := len(blob) - trailerLen
	binary.LittleEndian.PutUint32(blob[end:], crc32.Checksum(blob[:end], castagnoli))
	return blob
}

func smallSegment() domain.Segment {
	return synth(rand.New(rand.NewPCG(21, 22)), testFP(2, 2, 3), 4, synthOpts{})
}

func mustEncode(t testing.TB, c *Codec, seg domain.Segment) []byte {
	t.Helper()
	blob, err := c.Encode(seg)
	if err != nil {
		t.Fatal(err)
	}
	return blob
}

func TestEveryTruncationIsCorrupt(t *testing.T) {
	for _, c := range codecs() {
		blob := mustEncode(t, c, smallSegment())
		for n := 0; n < len(blob); n++ {
			if _, err := c.Decode(blob[:n]); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: blob cut to %d of %d bytes: %v", c.Name(), n, len(blob), err)
			}
			// The same cut with a fresh checksum must fail on structure.
			if n >= trailerLen {
				cut := reseal(append(bytes.Clone(blob[:n-trailerLen]), 0, 0, 0, 0))
				if _, err := c.Decode(cut); !errors.Is(err, domain.ErrCorrupt) {
					t.Fatalf("%s: resealed blob cut to %d of %d bytes: %v", c.Name(), n, len(blob), err)
				}
			}
		}
		for _, extra := range []int{1, 4, 100} {
			long := append(bytes.Clone(blob), make([]byte, extra)...)
			if _, err := c.Decode(long); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: %d extra bytes: %v", c.Name(), extra, err)
			}
			if _, err := c.Decode(reseal(long)); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: %d extra bytes, resealed: %v", c.Name(), extra, err)
			}
		}
	}
}

func TestEveryBitFlipIsCorrupt(t *testing.T) {
	for _, c := range codecs() {
		blob := mustEncode(t, c, smallSegment())
		for i := 0; i < len(blob)*8; i++ {
			bad := bytes.Clone(blob)
			bad[i/8] ^= 1 << (i % 8)
			if _, err := c.Decode(bad); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: bit %d of byte %d flipped: %v", c.Name(), i%8, i/8, err)
			}
		}
	}
}

func TestDecodeGarbage(t *testing.T) {
	rng := rand.New(rand.NewPCG(23, 24))
	for _, c := range codecs() {
		for _, in := range [][]byte{nil, {}, []byte(magic), bytes.Repeat([]byte{0xff}, 4096), make([]byte, minBlobLen)} {
			if _, err := c.Decode(in); !errors.Is(err, domain.ErrCorrupt) {
				t.Errorf("%s: %d bytes of garbage: %v", c.Name(), len(in), err)
			}
		}
		for i := 0; i < 2000; i++ {
			in := make([]byte, rng.IntN(300))
			for j := range in {
				in[j] = byte(rng.Uint32())
			}
			copy(in, magic)
			if len(in) > 4 {
				in[4] = formatVersion
			}
			if len(in) >= minBlobLen {
				reseal(in)
			}
			if _, err := c.Decode(in); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: random bytes decoded: %v", c.Name(), err)
			}
		}
	}
}
