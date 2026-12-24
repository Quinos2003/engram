package kvcodec

import (
	"math"
	"math/bits"
	"sync"
)

const (
	// halfMax is the bit pattern of the largest finite half.
	halfMax = 0x7bff
	// halfLimit is its value.
	halfLimit = 65504
)

// toHalf converts a float32 to IEEE 754 binary16 bits, rounding to nearest
// with ties to even. Values too large for a half become infinity, values too
// small become a signed zero. A NaN stays a NaN and keeps its sign and the
// top ten bits of its payload.
func toHalf(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int(b>>23) & 0xff
	man := b & 0x7fffff

	if exp == 0xff {
		if man == 0 {
			return sign | 0x7c00
		}
		p := uint16(man >> 13)
		if p == 0 {
			// The payload lived only in the bits a half cannot hold.
			// Set the quiet bit so the result is still a NaN.
			p = 0x200
		}
		return sign | 0x7c00 | p
	}
	if exp == 0 {
		// Zero or a float32 subnormal, far below the smallest half.
		return sign
	}

	e := exp - 127 + 15 // half exponent field
	if e >= 31 {
		return sign | 0x7c00
	}
	if e <= 0 {
		// Half subnormal: the result is the 24-bit significand shifted
		// right, in units of 2^-24.
		shift := uint(14 - e)
		if shift > 24 {
			return sign
		}
		m := man | 0x800000
		r := m >> shift
		rem := m & (1<<shift - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || (rem == half && r&1 == 1) {
			r++ // may reach 0x400, which is the smallest normal half
		}
		return sign | uint16(r)
	}

	h := uint16(e)<<10 | uint16(man>>13)
	rem := man & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++ // a carry out of the mantissa moves to the next exponent, or to infinity
	}
	return sign | h
}

// toHalfSat is toHalf, except that a finite value too large for a half
// becomes the largest finite half instead of infinity.
func toHalfSat(f float32) uint16 {
	h := toHalf(f)
	if h&0x7fff == 0x7c00 && !math.IsInf(float64(f), 0) {
		return h&0x8000 | halfMax
	}
	return h
}

// halfDown returns the largest half that is not above f. f must be finite and
// within the half range.
func halfDown(f float32) uint16 {
	h := toHalf(f)
	if fromHalf(h) > f {
		// One step toward minus infinity: a larger magnitude if negative,
		// a smaller one if positive. A positive h is never zero here.
		if h&0x8000 != 0 {
			h++
		} else {
			h--
		}
	}
	return h
}

// halfUp64 returns the smallest half that is not below x. x must be zero or
// positive and within the half range.
func halfUp64(x float64) uint16 {
	f := float32(x)
	h := toHalf(f)
	if float64(fromHalf(h)) < x {
		h++
	}
	return h
}

// halfBits converts binary16 bits to a float32. Every half is exactly
// representable as a float32.
func halfBits(h uint16) uint32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	man := uint32(h & 0x3ff)
	switch {
	case exp == 0x1f:
		return sign | 0x7f800000 | man<<13
	case exp != 0:
		return sign | (exp+112)<<23 | man<<13
	case man == 0:
		return sign
	}
	// Subnormal: shift the leading one up to the implicit-bit position.
	s := uint32(bits.LeadingZeros32(man)) - 21
	return sign | (113-s)<<23 | (man<<s&0x3ff)<<13
}

func fromHalf(h uint16) float32 { return math.Float32frombits(halfBits(h)) }

var (
	halfTableOnce sync.Once
	halfTable     *[1 << 16]uint32
)

// halfLookup returns a table of the float32 bits of every half. It is 256 KB
// and built on first use.
func halfLookup() *[1 << 16]uint32 {
	halfTableOnce.Do(func() {
		t := new([1 << 16]uint32)
		for i := range t {
			t[i] = halfBits(uint16(i))
		}
		halfTable = t
	})
	return halfTable
}
