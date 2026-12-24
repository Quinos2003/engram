package kvcodec

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// F16 stores every value as an IEEE half, rounded to nearest even. A model
// that runs in half precision gets its own values back exactly. For other
// input the relative error is at most 2^-11 down to 2^-14, and the absolute
// error at most 2^-25 below that.
//
// A finite value beyond the half range (above 65504) is stored as the largest
// finite half and does not become infinity. Infinities and NaNs are kept.
func F16(opts ...Option) *Codec { return newCodec("f16", f16Packer{}, opts) }

type f16Packer struct{}

func (f16Packer) bytesPerValue() int { return 2 }
func (f16Packer) size(h header) int  { return 2 * h.perTen * h.tensors }

func (f16Packer) pack(dst []byte, h header, layers []domain.LayerKV) []byte {
	for i := 0; i < h.tensors; i++ {
		src := tensor(layers, i)
		n := len(dst)
		dst = slices.Grow(dst, 2*len(src))[:n+2*len(src)]
		out := dst[n:]
		for j, v := range src {
			binary.LittleEndian.PutUint16(out[2*j:], toHalfSat(v))
		}
	}
	return dst
}

func (f16Packer) unpack(body []byte, h header, layers []domain.LayerKV) error {
	if len(body) != 2*h.perTen*h.tensors {
		return corrupt("f16 body is %d bytes, want %d", len(body), 2*h.perTen*h.tensors)
	}
	tab := halfLookup()
	for i := 0; i < h.tensors; i++ {
		dst := tensor(layers, i)
		in := body[2*h.perTen*i:]
		for j := range dst {
			dst[j] = math.Float32frombits(tab[binary.LittleEndian.Uint16(in[2*j:])])
		}
	}
	return nil
}
