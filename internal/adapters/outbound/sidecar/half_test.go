package sidecar

import (
	"math"
	"testing"
)

func TestHalfKnownValues(t *testing.T) {
	cases := []struct {
		f float32
		h uint16
	}{
		{0, 0x0000},
		{float32(math.Copysign(0, -1)), 0x8000},
		{1, 0x3c00},
		{-2, 0xc000},
		{0.5, 0x3800},
		{65504, 0x7bff},         // largest half
		{65520, 0x7c00},         // rounds up to infinity
		{1e6, 0x7c00},           // overflow
		{5.9604645e-08, 0x0001}, // smallest subnormal
		{2.9802322e-08, 0x0000}, // tie below it rounds to even
		{1 + 1.0/2048, 0x3c00},  // tie rounds to even (down)
		{1 + 3.0/2048, 0x3c02},  // tie rounds to even (up)
		{float32(math.Inf(1)), 0x7c00},
		{float32(math.Inf(-1)), 0xfc00},
	}
	for _, c := range cases {
		if got := halfFromFloat32(c.f); got != c.h {
			t.Errorf("halfFromFloat32(%v) = %#04x, want %#04x", c.f, got, c.h)
		}
	}
	if h := halfFromFloat32(float32(math.NaN())); h&0x7c00 != 0x7c00 || h&0x3ff == 0 {
		t.Errorf("NaN became %#04x", h)
	}
}

// Every half value survives a trip through float32.
func TestHalfRoundTripIsExact(t *testing.T) {
	for i := 0; i <= 0xffff; i++ {
		h := uint16(i)
		f := float32FromHalf(h)
		if h&0x7c00 == 0x7c00 && h&0x3ff != 0 {
			if !math.IsNaN(float64(f)) {
				t.Fatalf("%#04x should be NaN, got %v", h, f)
			}
			continue
		}
		if back := halfFromFloat32(f); back != h {
			t.Fatalf("%#04x -> %v -> %#04x", h, f, back)
		}
	}
}
