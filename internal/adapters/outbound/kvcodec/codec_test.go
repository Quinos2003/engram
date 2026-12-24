package kvcodec

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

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

func TestF16SaturatesAndKeepsNonFinite(t *testing.T) {
	seg := synth(rand.New(rand.NewPCG(7, 8)), testFP(1, 1, 4), 2, synthOpts{})
	k := seg.Layers[0].K
	k[0], k[1], k[2], k[3] = 1e30, -70000, float32(math.Inf(1)), float32(math.NaN())
	k[4], k[5] = float32(math.Inf(-1)), 1e-30
	blob, err := F16().Encode(seg)
	if err != nil {
		t.Fatal(err)
	}
	got, err := F16().Decode(blob)
	if err != nil {
		t.Fatal(err)
	}
	g := got.Layers[0].K
	if g[0] != 65504 || g[1] != -65504 {
		t.Errorf("out-of-range values became %g and %g, want 65504 and -65504", g[0], g[1])
	}
	if !math.IsInf(float64(g[2]), 1) || !math.IsInf(float64(g[4]), -1) || g[3] == g[3] || g[5] != 0 {
		t.Errorf("got %v", g[:6])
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
