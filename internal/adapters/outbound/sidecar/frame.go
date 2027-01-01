package sidecar

import (
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// Segment frame, little-endian. runtime/README.md is the reference.
//
//	 0  magic "EGS1"
//	 4  dtype u8 (1 float32, 2 float16), 3 zero bytes
//	 8  layers u32
//	12  kv_heads u32
//	16  head_dim u32
//	20  tokens u32
//	24  base_pos u32
//	28  fingerprint key, 32 raw bytes
//	60  per layer: K then V, each kv_heads*tokens*head_dim values
const (
	segmentMagic = "EGS1"
	loadMagic    = "EGL1"
	headerSize   = 60
	keySize      = 32

	dtypeFloat32 = 1
	dtypeFloat16 = 2
)

// ErrFrame means the sidecar sent bytes that are not a valid segment frame.
var ErrFrame = errors.New("sidecar: malformed segment frame")

func width(dtype byte) int {
	if dtype == dtypeFloat16 {
		return 2
	}
	return 4
}

// frameSize is the size of a segment frame. It reports false on overflow.
func frameSize(layers, heads, dim, tokens int, dtype byte) (int64, bool) {
	n := int64(headerSize)
	per := int64(2 * width(dtype))
	for _, f := range []int{layers, heads, dim, tokens} {
		if f < 0 || (f > 0 && per > math.MaxInt64/2/int64(f)) {
			return 0, false
		}
		per *= int64(f)
	}
	return n + per, true
}

func keyBytes(fp domain.Fingerprint) ([keySize]byte, error) {
	var k [keySize]byte
	raw, err := hex.DecodeString(fp.Key())
	if err != nil || len(raw) != keySize {
		return k, fmt.Errorf("sidecar: fingerprint key is not %d bytes of hex", keySize)
	}
	copy(k[:], raw)
	return k, nil
}

// writeSegment writes one frame. seg must already pass Validate.
func writeSegment(w io.Writer, seg domain.Segment, key [keySize]byte, dtype byte, scratch *[]byte) error {
	fp := seg.Fingerprint
	var h [headerSize]byte
	copy(h[:4], segmentMagic)
	h[4] = dtype
	binary.LittleEndian.PutUint32(h[8:], uint32(fp.Layers))
	binary.LittleEndian.PutUint32(h[12:], uint32(fp.KVHeads))
	binary.LittleEndian.PutUint32(h[16:], uint32(fp.HeadDim))
	binary.LittleEndian.PutUint32(h[20:], uint32(seg.Tokens))
	binary.LittleEndian.PutUint32(h[24:], uint32(seg.BasePos))
	copy(h[28:], key[:])
	if _, err := w.Write(h[:]); err != nil {
		return err
	}
	for i, l := range seg.Layers {
		for _, t := range [2][]float32{l.K, l.V} {
			b, err := packFloats(t, dtype, scratch)
			if err != nil {
				return fmt.Errorf("layer %d: %w", i, err)
			}
			if _, err := w.Write(b); err != nil {
				return err
			}
		}
	}
	return nil
}

func packFloats(t []float32, dtype byte, scratch *[]byte) ([]byte, error) {
	need := len(t) * width(dtype)
	if cap(*scratch) < need {
		*scratch = make([]byte, need)
	}
	b := (*scratch)[:need]
	if dtype == dtypeFloat16 {
		for i, f := range t {
			h := halfFromFloat32(f)
			if h&halfInf == halfInf {
				return nil, fmt.Errorf("sidecar: value %v does not fit float16", f)
			}
			binary.LittleEndian.PutUint16(b[2*i:], h)
		}
		return b, nil
	}
	for i, f := range t {
		bits := math.Float32bits(f)
		if !finite32(bits) {
			return nil, fmt.Errorf("sidecar: segment holds NaN or infinity")
		}
		binary.LittleEndian.PutUint32(b[4*i:], bits)
	}
	return b, nil
}

// readSegment parses exactly one frame and checks it against fp: shape,
// fingerprint key, token limit, base position, length and finite values.
// basePos is the model's prefix length, where every segment must start.
func readSegment(b []byte, fp domain.Fingerprint, maxTokens, basePos int) (domain.Segment, error) {
	bad := func(format string, a ...any) (domain.Segment, error) {
		return domain.Segment{}, fmt.Errorf("%w: %s", ErrFrame, fmt.Sprintf(format, a...))
	}
	if len(b) < headerSize {
		return bad("%d bytes, shorter than the header", len(b))
	}
	if string(b[:4]) != segmentMagic {
		return bad("magic is %q", b[:4])
	}
	dtype := b[4]
	if dtype != dtypeFloat32 && dtype != dtypeFloat16 {
		return bad("unknown dtype %d", dtype)
	}
	layers := binary.LittleEndian.Uint32(b[8:])
	heads := binary.LittleEndian.Uint32(b[12:])
	dim := binary.LittleEndian.Uint32(b[16:])
	tokens := binary.LittleEndian.Uint32(b[20:])
	base := binary.LittleEndian.Uint32(b[24:])
	key, err := keyBytes(fp)
	if err != nil {
		return domain.Segment{}, err
	}
	if string(b[28:60]) != string(key[:]) {
		return domain.Segment{}, fmt.Errorf("%w: sidecar returned a segment with another key", domain.ErrFingerprint)
	}
	if int64(layers) != int64(fp.Layers) || int64(heads) != int64(fp.KVHeads) || int64(dim) != int64(fp.HeadDim) {
		return bad("shape %dx%dx%d, fingerprint says %dx%dx%d", layers, heads, dim, fp.Layers, fp.KVHeads, fp.HeadDim)
	}
	if tokens == 0 || int64(tokens) > int64(maxTokens) {
		return bad("%d tokens, limit is %d", tokens, maxTokens)
	}
	if int64(base) != int64(basePos) {
		return bad("encoded at position %d, the prefix ends at %d", base, basePos)
	}
	size, ok := frameSize(fp.Layers, fp.KVHeads, fp.HeadDim, int(tokens), dtype)
	if !ok || int64(len(b)) != size {
		return bad("%d bytes, header says %d", len(b), size)
	}
	n := fp.KVHeads * int(tokens) * fp.HeadDim
	seg := domain.Segment{Fingerprint: fp, Tokens: int(tokens), BasePos: int(base), Layers: make([]domain.LayerKV, fp.Layers)}
	off := headerSize
	w := width(dtype)
	for i := range seg.Layers {
		var pair [2][]float32
		for j := range pair {
			t := make([]float32, n)
			src := b[off : off+n*w]
			if dtype == dtypeFloat16 {
				for x := range t {
					h := binary.LittleEndian.Uint16(src[2*x:])
					if h&halfInf == halfInf {
						return bad("layer %d holds NaN or infinity", i)
					}
					t[x] = float32FromHalf(h)
				}
			} else {
				for x := range t {
					bits := binary.LittleEndian.Uint32(src[4*x:])
					if !finite32(bits) {
						return bad("layer %d holds NaN or infinity", i)
					}
					t[x] = math.Float32frombits(bits)
				}
			}
			pair[j] = t
			off += n * w
		}
		seg.Layers[i] = domain.LayerKV{K: pair[0], V: pair[1]}
	}
	return seg, nil
}
