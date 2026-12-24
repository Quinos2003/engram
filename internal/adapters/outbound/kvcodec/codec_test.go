package kvcodec

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func codecs() []*Codec { return []*Codec{F32(), F16(), Q8()} }

func sameBits(t *testing.T, got, want domain.Segment) {
	t.Helper()
	if got.Fingerprint != want.Fingerprint || got.Tokens != want.Tokens || got.BasePos != want.BasePos {
		t.Fatalf("header differs: got %+v %d %d", got.Fingerprint, got.Tokens, got.BasePos)
	}
	if len(got.Layers) != len(want.Layers) {
		t.Fatalf("got %d layers, want %d", len(got.Layers), len(want.Layers))
	}
	for i := range want.Layers {
		for name, p := range map[string][2][]float32{"K": {got.Layers[i].K, want.Layers[i].K}, "V": {got.Layers[i].V, want.Layers[i].V}} {
			if len(p[0]) != len(p[1]) {
				t.Fatalf("layer %d %s: got %d values, want %d", i, name, len(p[0]), len(p[1]))
			}
			for j := range p[1] {
				if math.Float32bits(p[0][j]) != math.Float32bits(p[1][j]) {
					t.Fatalf("layer %d %s[%d]: got bits %#08x, want %#08x", i, name, j, math.Float32bits(p[0][j]), math.Float32bits(p[1][j]))
				}
			}
		}
	}
}

// specials are float32 bit patterns a lossless codec must not touch.
var specials = []uint32{
	0x00000000, 0x80000000, // signed zeros
	0x7f800000, 0xff800000, // infinities
	0x7fc00000, 0xffc00000, // quiet NaNs
	0x7f800001, 0xff800001, // signalling NaNs with the smallest payload
	0x7fc12345, 0xffabcdef, 0x7fffffff, // NaN payloads
	0x00000001, 0x80000001, 0x007fffff, 0x807fffff, // subnormals
	0x00800000, 0x7f7fffff, 0xff7fffff, // smallest normal, largest finite
	0x3f800000, 0x3f800001, 0xbf7fffff,
}

func TestF32IsBitExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	fp := testFP(3, 2, 8)
	seg := synth(rng, fp, 11, realistic)
	n := 0
	for i := range seg.Layers {
		for _, ten := range [][]float32{seg.Layers[i].K, seg.Layers[i].V} {
			for j := range ten {
				switch {
				case n < len(specials):
					ten[j] = math.Float32frombits(specials[n])
				case n%3 == 0:
					ten[j] = math.Float32frombits(rng.Uint32()) // any bit pattern at all
				}
				n++
			}
		}
	}
	seg.BasePos = -5
	blob, err := F32().Encode(seg)
	if err != nil {
		t.Fatal(err)
	}
	got, err := F32().Decode(blob)
	if err != nil {
		t.Fatal(err)
	}
	sameBits(t, got, seg)
	if err := got.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestF16IsBitExactOnHalfInput(t *testing.T) {
	fp := testFP(2, 2, 16)
	o := realistic
	o.half = true
	seg := synth(rand.New(rand.NewPCG(5, 6)), fp, 33, o)
	// Every kind of half: zeros, subnormals, infinities, NaNs with payloads.
	for j, h := range []uint16{0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7c01, 0x7fff, 0xfd55} {
		seg.Layers[1].V[j] = fromHalf(h)
	}
	blob, err := F16().Encode(seg)
	if err != nil {
		t.Fatal(err)
	}
	got, err := F16().Decode(blob)
	if err != nil {
		t.Fatal(err)
	}
	sameBits(t, got, seg)
}

func TestF16KeepsNonFiniteAndRoundsSmallValues(t *testing.T) {
	seg := synth(rand.New(rand.NewPCG(7, 8)), testFP(1, 1, 4), 2, synthOpts{})
	k := seg.Layers[0].K
	k[0], k[1], k[2], k[3] = float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN()), 1e-30
	k[4], k[5], k[6], k[7] = 65504, -65519.996, 4e-8, -1e-10
	got, err := F16().Decode(mustEncode(t, F16(), seg))
	if err != nil {
		t.Fatal(err)
	}
	g := got.Layers[0].K
	if !math.IsInf(float64(g[0]), 1) || !math.IsInf(float64(g[1]), -1) || g[2] == g[2] {
		t.Errorf("non-finite values came back as %v", g[:3])
	}
	// Small values round to a subnormal or to zero without an error, and
	// the largest values that still round to a finite half are accepted.
	if g[3] != 0 || g[4] != 65504 || g[5] != -65504 || g[6] != fromHalf(1) || g[7] != 0 || !math.Signbit(float64(g[7])) {
		t.Errorf("got %v", g[3:8])
	}
}

func TestF16RefusesValuesBeyondHalf(t *testing.T) {
	for _, vals := range [][]float32{{65520}, {-65520}, {1e30, -70000, 3e38}} {
		seg := synth(rand.New(rand.NewPCG(7, 8)), testFP(2, 1, 4), 2, synthOpts{})
		for i, v := range vals {
			seg.Layers[1].V[i] = v
		}
		// Infinity next to them is not what gets reported.
		seg.Layers[0].K[0] = float32(math.Inf(1))
		_, err := F16().Encode(seg)
		if !errors.Is(err, ErrHalfRange) {
			t.Fatalf("%v: got %v", vals, err)
		}
		largest := float32(0)
		for _, v := range vals {
			largest = max(largest, float32(math.Abs(float64(v))))
		}
		want := fmt.Sprintf("%d values", len(vals))
		if msg := err.Error(); !strings.Contains(msg, want) || !strings.Contains(msg, fmt.Sprint(largest)) {
			t.Errorf("%v: error does not name the count and the largest value: %v", vals, err)
		}
		// The other codecs take the same segment.
		for _, c := range []*Codec{F32(), Q8()} {
			if _, err := c.Encode(seg); err != nil {
				t.Errorf("%s: %v", c.Name(), err)
			}
		}
	}
}

func TestQ8KeepsNonFiniteAndOutliers(t *testing.T) {
	seg := synth(rand.New(rand.NewPCG(9, 10)), testFP(2, 2, 4), 64, synthOpts{})
	T, D := 64, 4
	at := func(ten []float32, h, tok, d int) *float32 { return &ten[(h*T+tok)*D+d] }
	nan := math.Float32frombits(0x7fc12345)
	*at(seg.Layers[0].K, 0, 3, 1) = nan
	*at(seg.Layers[0].K, 1, 63, 3) = float32(math.Inf(1))
	*at(seg.Layers[1].V, 1, 0, 0) = float32(math.Inf(-1))
	*at(seg.Layers[1].V, 0, 40, 2) = 1e6 // far outside its channel
	for tok := 0; tok < T; tok++ {
		*at(seg.Layers[1].K, 1, tok, 2) = nan // a channel with no finite value
		*at(seg.Layers[0].V, 0, tok, 0) = 4.5 // a constant channel
	}
	blob, err := Q8().Encode(seg)
	if err != nil {
		t.Fatal(err)
	}
	got, err := Q8().Decode(blob)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name      string
		got, want float32
	}{
		{"NaN", *at(got.Layers[0].K, 0, 3, 1), nan},
		{"+Inf", *at(got.Layers[0].K, 1, 63, 3), float32(math.Inf(1))},
		{"-Inf", *at(got.Layers[1].V, 1, 0, 0), float32(math.Inf(-1))},
		{"outlier", *at(got.Layers[1].V, 0, 40, 2), 1e6},
		{"all-NaN channel", *at(got.Layers[1].K, 1, 17, 2), nan},
		{"constant channel", *at(got.Layers[0].V, 0, 9, 0), 4.5},
	} {
		if math.Float32bits(c.got) != math.Float32bits(c.want) {
			t.Errorf("%s: got %g (%#08x), want %g", c.name, c.got, math.Float32bits(c.got), c.want)
		}
	}
	// The outlier must not have widened its channel: the rest of that
	// channel is still within half a step of a range without it.
	checkQ8Bound(t, seg, got)
}

// checkQ8Bound checks every finite value against the bound Q8 promises: half
// a step of its channel, where the step is at most the channel's finite range
// over 255, plus the rounding of the result to float32.
func checkQ8Bound(t *testing.T, want, got domain.Segment) {
	t.Helper()
	H, D, T := want.Fingerprint.KVHeads, want.Fingerprint.HeadDim, want.Tokens
	for i := range want.Layers {
		for _, p := range [][2][]float32{{want.Layers[i].K, got.Layers[i].K}, {want.Layers[i].V, got.Layers[i].V}} {
			for h := 0; h < H; h++ {
				for d := 0; d < D; d++ {
					lo, hi := math.Inf(1), math.Inf(-1)
					for tok := 0; tok < T; tok++ {
						if v := float64(p[0][(h*T+tok)*D+d]); !math.IsNaN(v) && !math.IsInf(v, 0) {
							lo, hi = math.Min(lo, v), math.Max(hi, v)
						}
					}
					for tok := 0; tok < T; tok++ {
						x, y := float64(p[0][(h*T+tok)*D+d]), float64(p[1][(h*T+tok)*D+d])
						if math.IsNaN(x) || math.IsInf(x, 0) {
							continue
						}
						bound := (hi-lo)/510*(1+1e-6) + halfULP(x)
						if e := math.Abs(x - y); e > bound {
							t.Fatalf("layer %d head %d dim %d token %d: error %g over bound %g (range %g)", i, h, d, tok, e, bound, hi-lo)
						}
					}
				}
			}
		}
	}
}

// halfULP is the most that rounding a value near x to float32 can move it.
func halfULP(x float64) float64 {
	f := float32(math.Abs(x))
	return float64(math.Nextafter32(f, float32(math.Inf(1)))-f) / 2
}

func TestErrorBoundsOnRealisticData(t *testing.T) {
	fp := testFP(4, 2, 64)
	for _, o := range []synthOpts{realistic, {smooth: 0, outliers: 0.001}, {smooth: 0.95}} {
		seg := synth(rand.New(rand.NewPCG(11, 12)), fp, 96, o)
		for _, c := range codecs() {
			blob, err := c.Encode(seg)
			if err != nil {
				t.Fatal(err)
			}
			got, err := c.Decode(blob)
			if err != nil {
				t.Fatal(err)
			}
			s := compare(seg, got)
			t.Logf("%-3s smooth=%.2f outliers=%g: max abs %.3g, rms %.3g, rms/signal %.3g", c.Name(), o.smooth, o.outliers, s.max, s.rms, s.relRMS)
			switch c.Name() {
			case "f32":
				sameBits(t, got, seg)
			case "f16":
				for i := range seg.Layers {
					for _, p := range [][2][]float32{{seg.Layers[i].K, got.Layers[i].K}, {seg.Layers[i].V, got.Layers[i].V}} {
						for j, x := range p[0] {
							a := math.Abs(float64(x))
							bound := math.Max(a*math.Ldexp(1, -11), math.Ldexp(1, -25))
							if e := math.Abs(float64(x) - float64(p[1][j])); e > bound {
								t.Fatalf("f16: %g came back as %g, error %g over bound %g", x, p[1][j], e, bound)
							}
						}
					}
				}
			case "q8":
				checkQ8Bound(t, seg, got)
				if s.relRMS > 0.02 {
					t.Errorf("q8 rms error is %.3g of the signal, want under 0.02", s.relRMS)
				}
			}
		}
	}
}

func TestPickRange(t *testing.T) {
	body := make([]float32, 0, 100)
	for i := 0; i < 96; i++ {
		body = append(body, float32(i)/95) // 0..1
	}
	cases := []struct {
		name   string
		in     []float32
		lo, hi float32
	}{
		{"empty", nil, 0, 0},
		{"one value", []float32{3}, 3, 3},
		{"no outliers", body, 0, 1},
		{"one high outlier", append(append([]float32{}, body...), 50), 0, 1},
		{"one low outlier", append([]float32{-50}, body...), 0, 1},
		{"one each side", append(append([]float32{-50}, body...), 80), 0, 1},
		{"too few values to escape", []float32{0, 1, 2, 3, 1000}, 0, 1000},
		{"mild tail is kept", append(append([]float32{}, body...), 1.3), 0, 1.3},
		{"two values", []float32{1, 2}, 1, 2},
		{"short channel, far outlier", []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1000}, 0, 11},
		{"short channel, near outlier", []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 40}, 0, 40},
		{"all equal but one", []float32{2, 2, 2, 2, 2, 2, 2, 9}, 2, 2},
	}
	for _, c := range cases {
		if lo, hi := pickRange(c.in); lo != c.lo || hi != c.hi {
			t.Errorf("%s: got [%g, %g], want [%g, %g]", c.name, lo, hi, c.lo, c.hi)
		}
	}
}

func TestEncodeRejectsBadSegments(t *testing.T) {
	good := synth(rand.New(rand.NewPCG(13, 14)), testFP(2, 2, 4), 3, synthOpts{})
	short := good
	short.Layers = good.Layers[:1]
	long := good
	long.Fingerprint.Model = strings.Repeat("m", 70000)
	empty := domain.Segment{Fingerprint: testFP(2, 0, 4), Tokens: 3, Layers: make([]domain.LayerKV, 2)}
	for _, c := range codecs() {
		for name, seg := range map[string]domain.Segment{"missing layer": short, "long string": long, "zero heads": empty} {
			if _, err := c.Encode(seg); err == nil {
				t.Errorf("%s: %s accepted", c.Name(), name)
			}
		}
		small := newCodec(c.name, c.p, []Option{WithMaxElements(10)})
		if _, err := small.Encode(good); err == nil {
			t.Errorf("%s: segment over the limit accepted", c.Name())
		}
		blob, err := c.Encode(good)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := small.Decode(blob); !errors.Is(err, domain.ErrCorrupt) {
			t.Errorf("%s: decode over the limit returned %v", c.Name(), err)
		}
	}
}

func TestDecodeRefusesAnotherCodec(t *testing.T) {
	seg := synth(rand.New(rand.NewPCG(15, 16)), testFP(1, 1, 4), 2, synthOpts{})
	for _, enc := range codecs() {
		blob, err := enc.Encode(seg)
		if err != nil {
			t.Fatal(err)
		}
		for _, dec := range codecs() {
			_, err := dec.Decode(blob)
			if enc == dec || enc.Name() == dec.Name() {
				if err != nil {
					t.Errorf("%s: %v", enc.Name(), err)
				}
				continue
			}
			if !errors.Is(err, ErrWrongCodec) || !errors.Is(err, domain.ErrCorrupt) {
				t.Errorf("%s blob in %s codec: %v", enc.Name(), dec.Name(), err)
			}
		}
	}
}

func TestDecodedLayersDoNotOverlap(t *testing.T) {
	seg := synth(rand.New(rand.NewPCG(17, 18)), testFP(2, 1, 2), 2, synthOpts{})
	blob, _ := F32().Encode(seg)
	got, err := F32().Decode(blob)
	if err != nil {
		t.Fatal(err)
	}
	first := got.Layers[0].V[0]
	got.Layers[0].K = append(got.Layers[0].K, 99)
	if got.Layers[0].V[0] != first {
		t.Fatal("append to K overwrote V")
	}
}
