package kvcodec

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// F32 stores every value as a little-endian float32. It is lossless down to
// the bit, NaN payloads included, and is the reference the other codecs are
// measured against.
func F32(opts ...Option) *Codec { return newCodec("f32", f32Packer{}, opts) }

type f32Packer struct{}

func (f32Packer) bytesPerValue() int { return 4 }
func (f32Packer) size(h header) int  { return 4 * h.perTen * h.tensors }

func (f32Packer) pack(dst []byte, h header, layers []domain.LayerKV) ([]byte, error) {
	for i := 0; i < h.tensors; i++ {
		src := tensor(layers, i)
		n := len(dst)
		dst = slices.Grow(dst, 4*len(src))[:n+4*len(src)]
		out := dst[n:]
		for j, v := range src {
			binary.LittleEndian.PutUint32(out[4*j:], math.Float32bits(v))
		}
	}
	return dst, nil
}

func (f32Packer) unpack(body []byte, h header, layers []domain.LayerKV) error {
	if len(body) != 4*h.perTen*h.tensors {
		return corrupt("f32 body is %d bytes, want %d", len(body), 4*h.perTen*h.tensors)
	}
	for i := 0; i < h.tensors; i++ {
		dst := tensor(layers, i)
		in := body[4*h.perTen*i:]
		for j := range dst {
			dst[j] = math.Float32frombits(binary.LittleEndian.Uint32(in[4*j:]))
		}
	}
	return nil
}
