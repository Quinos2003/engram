package kvcodec

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// offsetSegment has every channel at the same offset with noise of the given
// scale around it, so the offset can be large against the range.
func offsetSegment(offset, scale float64) domain.Segment {
	rng := rand.New(rand.NewPCG(51, 52))
	fp := testFP(2, 2, 16)
	const T = 128
	seg := domain.Segment{Fingerprint: fp, Tokens: T, Layers: make([]domain.LayerKV, fp.Layers)}
	fill := func() []float32 {
		out := make([]float32, fp.KVHeads*T*fp.HeadDim)
		for i := range out {
			out[i] = float32(offset + scale*rng.NormFloat64())
		}
		return out
	}
	for i := range seg.Layers {
		seg.Layers[i] = domain.LayerKV{K: fill(), V: fill()}
	}
	return seg
}

// worstRatio returns the largest error over the ideal bound of its channel,
// which is the channel's range over 510.
func worstRatio(want, got domain.Segment) (ratio, maxErr float64) {
	H, D, T := want.Fingerprint.KVHeads, want.Fingerprint.HeadDim, want.Tokens
	for i := range want.Layers {
		for _, p := range [][2][]float32{{want.Layers[i].K, got.Layers[i].K}, {want.Layers[i].V, got.Layers[i].V}} {
			for h := 0; h < H; h++ {
				for d := 0; d < D; d++ {
					lo, hi, e := math.Inf(1), math.Inf(-1), 0.0
					for tok := 0; tok < T; tok++ {
						x := float64(p[0][(h*T+tok)*D+d])
						lo, hi = math.Min(lo, x), math.Max(hi, x)
						e = math.Max(e, math.Abs(x-float64(p[1][(h*T+tok)*D+d])))
					}
					ratio = math.Max(ratio, e/((hi-lo)/510))
					maxErr = math.Max(maxErr, e)
				}
			}
		}
	}
	return ratio, maxErr
}

// A channel far from zero must be held as precisely as one around zero. The
// ideal bound is the channel's range over 510. All that may be added is the
// rounding of the decoded value to float32, which grows with the offset: near
// 30000 a float32 moves in steps of 0.002, so half of that is added whatever
// the codec does. checkQ8Bound allows exactly that and nothing more.
func TestQ8ErrorAtLargeOffsets(t *testing.T) {
	for _, scale := range []float64{1, 0.1} {
		for _, offset := range []float64{0, 1000, 30000} {
			seg := offsetSegment(offset, scale)
			got, err := Q8().Decode(mustEncode(t, Q8(), seg))
			if err != nil {
				t.Fatal(err)
			}
			ratio, maxErr := worstRatio(seg, got)
			t.Logf("offset %g, scale %g: worst error %.4g, %.3f times the ideal bound", offset, scale, maxErr, ratio)
			checkQ8Bound(t, seg, got)
			// Where float32 rounding is small against the step, the error
			// is the ideal bound and no more.
			if scale == 1 && offset <= 1000 && ratio > 1.01 {
				t.Errorf("offset %g: error is %.3f times the ideal bound, want at most 1.01", offset, ratio)
			}
		}
	}
}
