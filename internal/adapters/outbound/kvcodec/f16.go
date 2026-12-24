package kvcodec

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// ErrHalfRange is returned by the f16 codec's Encode when a segment holds
// finite values too large for a half. The caller must use another codec.
var ErrHalfRange = errors.New("kvcodec: value does not fit half precision")

// F16 stores every value as an IEEE half, rounded to nearest even.
//
// It is exact only for input that is already half-valued, which is what a
// model running in float16 produces. For other input, such as a bfloat16 or
// float32 model, the relative error is at most 2^-11 for magnitudes from
// 2^-14 up, and the absolute error at most 2^-25 below that. A value under
// about 6e-8 becomes a subnormal half or zero; that is ordinary rounding and
// is not reported.
//
// A finite value that would round to infinity (magnitude 65520 or more) has
// no half near it. Encode then fails with ErrHalfRange and stores nothing, so
// a large value is never changed silently. Infinities and NaNs are kept as
// they are.
func F16(opts ...Option) *Codec { return newCodec("f16", f16Packer{}, opts) }

type f16Packer struct{}

func (f16Packer) bytesPerValue() int { return 2 }
func (f16Packer) size(h header) int  { return 2 * h.perTen * h.tensors }

func (f16Packer) pack(dst []byte, h header, layers []domain.LayerKV) ([]byte, error) {
	over, largest := 0, float32(0)
	for i := 0; i < h.tensors; i++ {
		src := tensor(layers, i)
		n := len(dst)
		dst = slices.Grow(dst, 2*len(src))[:n+2*len(src)]
		out := dst[n:]
		for j, v := range src {
			hb := toHalf(v)
			if hb&0x7fff == 0x7c00 && v-v == 0 { // became infinity but was finite
				over++
				if a := float32(math.Abs(float64(v))); a > largest {
					largest = a
				}
			}
			binary.LittleEndian.PutUint16(out[2*j:], hb)
		}
	}
	if over > 0 {
		return nil, fmt.Errorf("%w: %d values are beyond the largest half (%d), the largest has magnitude %g",
			ErrHalfRange, over, halfLimit, largest)
	}
	return dst, nil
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
