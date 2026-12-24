package kvcodec

import (
	"math"
	"math/rand/v2"
	"sort"
	"testing"
)

// halfValues returns every non-negative finite half as a float64, ascending.
// It is built from the definition, not from halfBits.
func halfValues() []float64 {
	v := make([]float64, 0, 0x7c00)
	for h := 0; h < 0x7c00; h++ {
		exp, man := h>>10, h&0x3ff
		if exp == 0 {
			v = append(v, math.Ldexp(float64(man), -24))
		} else {
			v = append(v, math.Ldexp(float64(man|0x400), exp-25))
		}
	}
	return v
}

// refToHalf rounds by searching the list of half values. Slow and separate
// from toHalf on purpose.
func refToHalf(vals []float64, f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	if f != f {
		p := uint16(b & 0x7fffff >> 13)
		if p == 0 {
			p = 0x200
		}
		return sign | 0x7c00 | p
	}
	a := math.Abs(float64(f))
	if a >= 65520 { // halfway between the largest half and 2^16
		return sign | 0x7c00
	}
	i := sort.SearchFloat64s(vals, a) // first value >= a
	if i == len(vals) {
		return sign | uint16(len(vals)-1)
	}
	if vals[i] == a || i == 0 {
		return sign | uint16(i)
	}
	lo, hi := a-vals[i-1], vals[i]-a
	switch {
	case lo < hi:
		return sign | uint16(i-1)
	case hi < lo:
		return sign | uint16(i)
	case i&1 == 0: // tie: the even pattern wins
		return sign | uint16(i)
	}
	return sign | uint16(i-1)
}

func TestHalfToFloatMatchesDefinition(t *testing.T) {
	vals := halfValues()
	for h, want := range vals {
		for _, sign := range []uint16{0, 0x8000} {
			w := want
			if sign != 0 {
				w = -w
			}
			got := fromHalf(uint16(h) | sign)
			if float64(got) != w || math.Signbit(float64(got)) != (sign != 0) {
				t.Fatalf("half %#04x: got %g, want %g", uint16(h)|sign, got, w)
			}
		}
	}
	if !math.IsInf(float64(fromHalf(0x7c00)), 1) || !math.IsInf(float64(fromHalf(0xfc00)), -1) {
		t.Fatal("infinity not preserved")
	}
}

func TestEveryHalfRoundTrips(t *testing.T) {
	tab := halfLookup()
	for i := 0; i < 1<<16; i++ {
		h := uint16(i)
		if tab[i] != halfBits(h) {
			t.Fatalf("table differs at %#04x", h)
		}
		if got := toHalf(fromHalf(h)); got != h {
			t.Fatalf("half %#04x came back as %#04x", h, got)
		}
	}
}

func TestToHalfRoundsToNearestEven(t *testing.T) {
	vals := halfValues()
	check := func(f float32) {
		t.Helper()
		if got, want := toHalf(f), refToHalf(vals, f); got != want {
			t.Fatalf("toHalf(%g, bits %#08x) = %#04x, want %#04x", f, math.Float32bits(f), got, want)
		}
	}
	// Every half, the midpoint to the next one, and the float32s on each
	// side of both. Midpoints are exact in float32.
	for i, v := range vals {
		next := 65536.0
		if i+1 < len(vals) {
			next = vals[i+1]
		}
		for _, x := range []float32{float32(v), float32((v + next) / 2)} {
			for _, f := range []float32{x, math.Nextafter32(x, 0), math.Nextafter32(x, float32(math.Inf(1)))} {
				check(f)
				check(-f)
			}
		}
	}
	for _, f := range []float32{
		0, float32(math.Copysign(0, -1)), math.SmallestNonzeroFloat32, math.MaxFloat32,
		65504, 65519.996, 65520, 65536, 1e-8, 2.9802322e-08, 2.9802326e-08,
		float32(math.Inf(1)), float32(math.Inf(-1)),
	} {
		check(f)
		check(-f)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < 4_000_000; i++ {
		check(math.Float32frombits(rng.Uint32()))
	}
}

func TestToHalfNaN(t *testing.T) {
	for _, b := range []uint32{0x7fc00000, 0xffc00000, 0x7f800001, 0xff800001, 0x7fffffff, 0x7fa00000, 0x7f802000} {
		h := toHalf(math.Float32frombits(b))
		if h&0x7c00 != 0x7c00 || h&0x3ff == 0 {
			t.Errorf("NaN %#08x became %#04x, not a NaN", b, h)
		}
		if h>>15 != uint16(b>>31) {
			t.Errorf("NaN %#08x lost its sign", b)
		}
		if p := uint16(b & 0x7fffff >> 13); p != 0 && h&0x3ff != p {
			t.Errorf("NaN %#08x payload %#x became %#x", b, p, h&0x3ff)
		}
	}
}

func TestToHalfSat(t *testing.T) {
	cases := []struct {
		in   float32
		want uint16
	}{
		{65519.996, 0x7bff},
		{65520, 0x7bff},
		{math.MaxFloat32, 0x7bff},
		{-1e30, 0xfbff},
		{float32(math.Inf(1)), 0x7c00},
		{float32(math.Inf(-1)), 0xfc00},
		{1, 0x3c00},
	}
	for _, c := range cases {
		if got := toHalfSat(c.in); got != c.want {
			t.Errorf("toHalfSat(%g) = %#04x, want %#04x", c.in, got, c.want)
		}
	}
	if h := toHalfSat(float32(math.NaN())); h&0x7c00 != 0x7c00 || h&0x3ff == 0 {
		t.Errorf("NaN became %#04x", h)
	}
}

func TestHalfDownAndUp(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for i := 0; i < 1_000_000; i++ {
		f := float32((rng.Float64()*2 - 1) * math.Pow(2, float64(rng.IntN(42)-26)))
		if i < 4 {
			f = []float32{0, halfLimit, -halfLimit, -1e-30}[i]
		}
		d := fromHalf(halfDown(f))
		if d > f {
			t.Fatalf("halfDown(%g) = %g", f, d)
		}
		// The next half up from d must be above f, or d is not the largest.
		if next := nextHalfUp(d); next <= f {
			t.Fatalf("halfDown(%g) = %g, but %g also fits", f, d, next)
		}
		x := math.Abs(float64(f)) * (1 + rng.Float64()*1e-9)
		if x > halfLimit {
			x = halfLimit
		}
		u := float64(fromHalf(halfUp64(x)))
		if u < x {
			t.Fatalf("halfUp64(%g) = %g", x, u)
		}
		if u > 0 && float64(-nextHalfUp(float32(-u))) >= x {
			t.Fatalf("halfUp64(%g) = %g is not the smallest", x, u)
		}
	}
}

// nextHalfUp returns the next half above the half-valued f.
func nextHalfUp(f float32) float32 {
	h := toHalf(f)
	switch {
	case h == 0x8000:
		return fromHalf(1)
	case h&0x8000 != 0:
		return fromHalf(h - 1)
	}
	return fromHalf(h + 1)
}
