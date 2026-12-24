package kvcodec

import (
	"math"
	"math/rand/v2"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func testFP(layers, heads, dim int) domain.Fingerprint {
	return domain.Fingerprint{
		Model: "test/model", Revision: "rev-1", Tokenizer: "tok-1", Prefix: "prefix-1",
		DType: "float16", Positions: "rope:1000000",
		Layers: layers, KVHeads: heads, HeadDim: dim,
	}
}

// synthOpts shapes a synthetic segment.
type synthOpts struct {
	// smooth is the AR(1) coefficient along the token axis: 0 makes
	// neighbouring tokens independent, 0.9 makes them move together.
	smooth float64
	// outliers is the chance that a value is pushed 15 to 40 channel
	// deviations away from its channel.
	outliers float64
	// half rounds every value to half precision, as a model running in
	// fp16 would produce.
	half bool
}

var realistic = synthOpts{smooth: 0.7, outliers: 0.001}

// synth makes a segment that looks more like KV than uniform noise does:
// every channel has its own offset and scale, a few channels sit far from
// zero, values drift along the token axis, and a few are large outliers.
// It is still made-up data. It says nothing about what a model does with the
// decoded tensors.
func synth(rng *rand.Rand, fp domain.Fingerprint, tokens int, o synthOpts) domain.Segment {
	H, D, T := fp.KVHeads, fp.HeadDim, tokens
	seg := domain.Segment{Fingerprint: fp, Tokens: T, BasePos: 17, Layers: make([]domain.LayerKV, fp.Layers)}
	fill := func(base float64) []float32 {
		out := make([]float32, H*T*D)
		for h := 0; h < H; h++ {
			for d := 0; d < D; d++ {
				scale := base * math.Exp(0.8*rng.NormFloat64())
				offset := base * rng.NormFloat64()
				if rng.Float64() < 0.05 {
					offset *= 8
				}
				z := rng.NormFloat64()
				for t := 0; t < T; t++ {
					z = o.smooth*z + math.Sqrt(1-o.smooth*o.smooth)*rng.NormFloat64()
					v := offset + scale*z
					if rng.Float64() < o.outliers {
						far := scale * (15 + 25*rng.Float64())
						if rng.IntN(2) == 0 {
							far = -far
						}
						v += far
					}
					f := float32(v)
					if o.half {
						f = fromHalf(toHalf(f))
					}
					out[(h*T+t)*D+d] = f
				}
			}
		}
		return out
	}
	for i := range seg.Layers {
		seg.Layers[i] = domain.LayerKV{K: fill(2), V: fill(0.3)}
	}
	return seg
}

// errStats compares a decoded segment with the original.
type errStats struct {
	max    float64 // largest absolute error
	rms    float64 // root mean square error
	relRMS float64 // rms error over rms of the original values
	n      int
}

func compare(a, b domain.Segment) errStats {
	var s errStats
	var se, sv float64
	for i := range a.Layers {
		for _, p := range [][2][]float32{{a.Layers[i].K, b.Layers[i].K}, {a.Layers[i].V, b.Layers[i].V}} {
			for j, x := range p[0] {
				e := math.Abs(float64(x) - float64(p[1][j]))
				s.max = math.Max(s.max, e)
				se += e * e
				sv += float64(x) * float64(x)
				s.n++
			}
		}
	}
	s.rms = math.Sqrt(se / float64(s.n))
	s.relRMS = math.Sqrt(se / sv)
	return s
}
