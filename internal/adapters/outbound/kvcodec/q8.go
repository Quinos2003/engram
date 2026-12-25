package kvcodec

import (
	"encoding/binary"
	"math"
	"slices"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// Q8 stores every value as one byte. Each channel, meaning one (layer, key or
// value, head, dim) position followed along the token axis, gets its own
// range: a low bound and a step, both float32. A value x is stored as
// round((x-low)/step) and read back as low+q*step, so the error is at most
// half a step plus the rounding of the result to float32. The low bound is
// the channel's smallest value, exactly, and the step is its range over 255,
// so a channel far from zero is held as precisely as one around zero.
//
// One large value would stretch a channel's range and cost every other value
// in it precision. Such values are left out of the range and stored exactly,
// as float32, in an escape list. See pickRange for how they are chosen. NaN
// and infinities always go there, so they survive unchanged.
//
// Body, per tensor:
//
//	ranges    heads*dim pairs of (low float32, step float32), [head][dim].
//	          Decode refuses a range that is not finite, has a negative
//	          step, or ends beyond the largest float32.
//	bytes     heads*tokens*dim quantized values, [head][token][dim]
//	escapes   uvarint count, then per escape a uvarint index delta and a
//	          float32 value. The index is (head*dim+d)*tokens+token and
//	          strictly increases; the first delta is the index itself and
//	          later ones are the gap minus one.
//
// The ranges cost 8 bytes per channel whatever the token count, so short
// segments pay more per token than long ones.
func Q8(opts ...Option) *Codec { return newCodec("q8", q8Packer{}, opts) }

type q8Packer struct{}

const (
	// escapeBits is what one escape costs in the blob: about two bytes of
	// index and four of value.
	escapeBits = 48
	// escapeShare bounds escapes chosen by pickRange to one in this many
	// values of a channel, so on long channels they add at most about a
	// fifth to the blob.
	escapeShare = 32
	// gainCap is the most precision, in bits per value, that narrowing a
	// range is counted as buying. It keeps a range that shrinks to nothing
	// from looking infinitely good.
	gainCap = 8
	// rangeLen is the size of one channel's low bound and step.
	rangeLen = 8
	// escapeMax bounds escapes of finite values per channel, which keeps
	// pickRange cheap on long segments.
	escapeMax = 32
)

func (q8Packer) bytesPerValue() int { return 1 }

func (q8Packer) size(h header) int {
	channels := h.perTen / h.tokens
	return h.tensors * (rangeLen*channels + h.perTen + 16)
}

// pickRange chooses the bounds of one channel from its usable values, sorted
// ascending. Values outside the bounds become escapes. The bounds are always
// two of the values.
//
// Dropping the c most extreme values narrows the range from w0 to w. That
// gives each of the n values log2(w0/w) more bits of precision, counted up to
// gainCap bits, and costs c escapes. The c that gains the most bits after
// paying for its escapes wins; c = 0 always scores zero, so nothing is escaped
// unless it pays. c is at most n/escapeShare (but one is always allowed) and
// at most escapeMax.
func pickRange(s []float32) (lo, hi float32) {
	n := len(s)
	if n == 0 {
		return 0, 0
	}
	lo, hi = s[0], s[n-1]
	w0 := float64(hi) - float64(lo)
	if w0 == 0 {
		return lo, hi
	}
	best := 0.0
	for c := 1; c <= min(max(n/escapeShare, 1), escapeMax, n-1); c++ {
		// The narrowest range that drops a values from the bottom and c-a
		// from the top.
		w, wa := math.Inf(1), 0
		for a := 0; a <= c; a++ {
			if d := float64(s[n-1-(c-a)]) - float64(s[a]); d < w {
				w, wa = d, a
			}
		}
		bits := float64(gainCap)
		if w > 0 {
			bits = math.Min(math.Log2(w0/w), gainCap)
		}
		if gain := float64(n)*bits - escapeBits*float64(c); gain > best {
			best, lo, hi = gain, s[wa], s[n-1-(c-wa)]
		}
	}
	return lo, hi
}

// stepFor returns the step for a channel with bounds lo and hi: the range
// over 255 as a float32, rounded up so that 255 steps reach hi, unless that
// would carry the top of the range past the largest float32.
func stepFor(lo, hi float32) float32 {
	exact := (float64(hi) - float64(lo)) / 255
	step := float32(exact)
	if float64(step) < exact {
		if up := math.Nextafter32(step, float32(math.Inf(1))); float64(lo)+255*float64(up) <= math.MaxFloat32 {
			step = up
		}
	}
	return step
}

func (q8Packer) pack(dst []byte, h header, layers []domain.LayerKV) ([]byte, error) {
	T := h.tokens
	D := h.fp.HeadDim
	H := h.fp.KVHeads
	col := make([]float32, 0, T)
	lo := make([]float64, D)
	inv := make([]float64, D)
	var esc []byte

	for i := 0; i < h.tensors; i++ {
		src := tensor(layers, i)
		esc = esc[:0]
		nesc, last := 0, -1
		ranges := len(dst)
		dst = slices.Grow(dst, rangeLen*H*D+len(src))[:ranges+rangeLen*H*D+len(src)]
		out := dst[ranges+rangeLen*H*D:]

		for hd := 0; hd < H; hd++ {
			head := src[hd*T*D : (hd+1)*T*D]
			for d := 0; d < D; d++ {
				col = col[:0]
				for t := 0; t < T; t++ {
					if v := head[t*D+d]; v-v == 0 { // finite
						col = append(col, v)
					}
				}
				slices.Sort(col)
				l, u := pickRange(col)
				step := stepFor(l, u)
				p := dst[ranges+rangeLen*(hd*D+d):]
				binary.LittleEndian.PutUint32(p, math.Float32bits(l))
				binary.LittleEndian.PutUint32(p[4:], math.Float32bits(step))
				lo[d], inv[d] = float64(l), 0
				if step > 0 {
					inv[d] = 1 / float64(step)
				}
				if len(col) == T && l == col[0] && u == col[len(col)-1] {
					continue // nothing to escape
				}
				for t := 0; t < T; t++ {
					v := head[t*D+d]
					if v >= l && v <= u {
						continue
					}
					idx := (hd*D+d)*T + t
					esc = binary.AppendUvarint(esc, uint64(idx-last-1))
					esc = binary.LittleEndian.AppendUint32(esc, math.Float32bits(v))
					last = idx
					nesc++
				}
			}
			// Quantize row by row. A value outside the range, an escape,
			// clamps to the nearest end; NaN clamps to zero.
			q := out[hd*T*D : (hd+1)*T*D]
			for t := 0; t < T; t++ {
				row := head[t*D : (t+1)*D]
				qrow := q[t*D : (t+1)*D]
				for d, v := range row {
					x := (float64(v)-lo[d])*inv[d] + 0.5
					switch {
					case !(x > 0):
						qrow[d] = 0
					case x >= 255:
						qrow[d] = 255
					default:
						qrow[d] = uint8(x)
					}
				}
			}
		}
		dst = binary.AppendUvarint(dst, uint64(nesc))
		dst = append(dst, esc...)
	}
	return dst, nil
}

func (q8Packer) unpack(body []byte, h header, layers []domain.LayerKV) error {
	T := h.tokens
	D := h.fp.HeadDim
	H := h.fp.KVHeads
	n := h.perTen
	lo := make([]float64, D)
	step := make([]float64, D)

	for i := 0; i < h.tensors; i++ {
		if len(body) < rangeLen*H*D+n {
			return corrupt("q8 body ends inside tensor %d", i)
		}
		ranges, data := body[:rangeLen*H*D], body[rangeLen*H*D:rangeLen*H*D+n]
		body = body[rangeLen*H*D+n:]
		dst := tensor(layers, i)

		for hd := 0; hd < H; hd++ {
			for d := 0; d < D; d++ {
				p := ranges[rangeLen*(hd*D+d):]
				lo[d] = float64(math.Float32frombits(binary.LittleEndian.Uint32(p)))
				step[d] = float64(math.Float32frombits(binary.LittleEndian.Uint32(p[4:])))
				// A sound range is finite, does not run backwards and
				// ends inside float32, so every value read from it is
				// finite. This is false for NaN as well.
				if !(step[d] >= 0 && math.Abs(lo[d]) <= math.MaxFloat32 && lo[d]+255*step[d] <= math.MaxFloat32) {
					return corrupt("q8 tensor %d has a bad range for head %d dim %d", i, hd, d)
				}
			}
			for t := 0; t < T; t++ {
				qrow := data[(hd*T+t)*D : (hd*T+t+1)*D]
				row := dst[(hd*T+t)*D : (hd*T+t+1)*D]
				for d, q := range qrow {
					row[d] = float32(lo[d] + float64(q)*step[d])
				}
			}
		}

		count, w := binary.Uvarint(body)
		if w <= 0 || count > uint64(n) {
			return corrupt("q8 tensor %d has a bad escape count", i)
		}
		body = body[w:]
		idx := -1
		for ; count > 0; count-- {
			gap, w := binary.Uvarint(body)
			if w <= 0 || len(body)-w < 4 || gap >= uint64(n-idx-1) {
				return corrupt("q8 tensor %d has a bad escape", i)
			}
			idx += int(gap) + 1
			v := math.Float32frombits(binary.LittleEndian.Uint32(body[w:]))
			body = body[w+4:]
			ch, t := idx/T, idx%T
			dst[(ch/D*T+t)*D+ch%D] = v
		}
	}
	if len(body) != 0 {
		return corrupt("q8 body has %d bytes left over", len(body))
	}
	return nil
}
