package kvcodec

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// reseal recomputes the checksum, so a test can reach the checks behind it.
func reseal(blob []byte) []byte {
	end := len(blob) - trailerLen
	binary.LittleEndian.PutUint32(blob[end:], crc32.Checksum(blob[:end], castagnoli))
	return blob
}

// fields locates each header field of a blob written for name and fp.
type fields struct {
	nameLen, name, model, dtype, positions, layers, heads, dim, tokens, basePos, bodyLen, body int
}

func locate(name string, fp domain.Fingerprint) fields {
	var f fields
	f.nameLen = 5
	f.name = 6
	f.model = f.name + len(name)
	f.dtype = f.model + 8 + len(fp.Model) + len(fp.Revision) + len(fp.Tokenizer) + len(fp.Prefix)
	f.positions = f.dtype + 2 + len(fp.DType)
	f.layers = f.positions + 2 + len(fp.Positions)
	f.heads = f.layers + 4
	f.dim = f.heads + 4
	f.tokens = f.dim + 4
	f.basePos = f.tokens + 4
	f.bodyLen = f.basePos + 8
	f.body = f.bodyLen + 8
	return f
}

func smallSegment() domain.Segment {
	return synth(rand.New(rand.NewPCG(21, 22)), testFP(2, 2, 3), 4, synthOpts{})
}

func mustEncode(t testing.TB, c *Codec, seg domain.Segment) []byte {
	t.Helper()
	blob, err := c.Encode(seg)
	if err != nil {
		t.Fatal(err)
	}
	return blob
}

func TestEveryTruncationIsCorrupt(t *testing.T) {
	for _, c := range codecs() {
		blob := mustEncode(t, c, smallSegment())
		for n := 0; n < len(blob); n++ {
			if _, err := c.Decode(blob[:n]); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: blob cut to %d of %d bytes: %v", c.Name(), n, len(blob), err)
			}
			// The same cut with a fresh checksum must fail on structure.
			if n >= trailerLen {
				cut := reseal(append(bytes.Clone(blob[:n-trailerLen]), 0, 0, 0, 0))
				if _, err := c.Decode(cut); !errors.Is(err, domain.ErrCorrupt) {
					t.Fatalf("%s: resealed blob cut to %d of %d bytes: %v", c.Name(), n, len(blob), err)
				}
			}
		}
		for _, extra := range []int{1, 4, 100} {
			long := append(bytes.Clone(blob), make([]byte, extra)...)
			if _, err := c.Decode(long); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: %d extra bytes: %v", c.Name(), extra, err)
			}
			if _, err := c.Decode(reseal(long)); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: %d extra bytes, resealed: %v", c.Name(), extra, err)
			}
		}
	}
}

func TestEveryBitFlipIsCorrupt(t *testing.T) {
	for _, c := range codecs() {
		blob := mustEncode(t, c, smallSegment())
		for i := 0; i < len(blob)*8; i++ {
			bad := bytes.Clone(blob)
			bad[i/8] ^= 1 << (i % 8)
			if _, err := c.Decode(bad); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: bit %d of byte %d flipped: %v", c.Name(), i%8, i/8, err)
			}
		}
	}
}

// Each header field is damaged and the checksum recomputed, so the checks
// on the field itself are what must catch it.
func TestDamagedHeaderFields(t *testing.T) {
	seg := smallSegment()
	put32 := func(b []byte, off int, v uint32) []byte { binary.LittleEndian.PutUint32(b[off:], v); return b }
	put64 := func(b []byte, off int, v uint64) []byte { binary.LittleEndian.PutUint64(b[off:], v); return b }
	cases := []struct {
		name   string
		damage func(b []byte, f fields) []byte
	}{
		{"magic", func(b []byte, f fields) []byte { b[0] = 'X'; return b }},
		{"version zero", func(b []byte, f fields) []byte { b[4] = 0; return b }},
		{"version from the future", func(b []byte, f fields) []byte { b[4] = formatVersion + 1; return b }},
		{"name length zero", func(b []byte, f fields) []byte { b[f.nameLen] = 0; return b }},
		{"name length long", func(b []byte, f fields) []byte { b[f.nameLen] = 200; return b }},
		{"name length off by one", func(b []byte, f fields) []byte { b[f.nameLen]++; return b }},
		{"name", func(b []byte, f fields) []byte { b[f.name] = 'z'; return b }},
		{"model length past the end", func(b []byte, f fields) []byte { b[f.model], b[f.model+1] = 0xff, 0xff; return b }},
		{"model length off by one", func(b []byte, f fields) []byte { b[f.model]++; return b }},
		{"dtype length past the end", func(b []byte, f fields) []byte { b[f.dtype+1] = 0xff; return b }},
		{"positions length off by one", func(b []byte, f fields) []byte { b[f.positions]--; return b }},
		{"layers zero", func(b []byte, f fields) []byte { return put32(b, f.layers, 0) }},
		{"layers one more", func(b []byte, f fields) []byte { return put32(b, f.layers, 3) }},
		{"layers one fewer", func(b []byte, f fields) []byte { return put32(b, f.layers, 1) }},
		{"layers huge", func(b []byte, f fields) []byte { return put32(b, f.layers, 0xffffffff) }},
		{"heads zero", func(b []byte, f fields) []byte { return put32(b, f.heads, 0) }},
		{"heads one more", func(b []byte, f fields) []byte { return put32(b, f.heads, 3) }},
		{"heads huge", func(b []byte, f fields) []byte { return put32(b, f.heads, 0xffffffff) }},
		{"dim zero", func(b []byte, f fields) []byte { return put32(b, f.dim, 0) }},
		{"dim one fewer", func(b []byte, f fields) []byte { return put32(b, f.dim, 2) }},
		{"dim huge", func(b []byte, f fields) []byte { return put32(b, f.dim, 0x80000000) }},
		{"tokens zero", func(b []byte, f fields) []byte { return put32(b, f.tokens, 0) }},
		{"tokens one more", func(b []byte, f fields) []byte { return put32(b, f.tokens, 5) }},
		{"tokens huge", func(b []byte, f fields) []byte { return put32(b, f.tokens, 0xffffffff) }},
		{"every size huge", func(b []byte, f fields) []byte {
			for _, off := range []int{f.layers, f.heads, f.dim, f.tokens} {
				put32(b, off, 0xffffffff)
			}
			return b
		}},
		{"sizes that multiply past 64 bits to a small number", func(b []byte, f fields) []byte {
			put32(b, f.layers, 1<<31)
			put32(b, f.heads, 1<<31)
			put32(b, f.dim, 1<<2)
			return put32(b, f.tokens, 3)
		}},
		{"body length one more", func(b []byte, f fields) []byte {
			return put64(b, f.bodyLen, binary.LittleEndian.Uint64(b[f.bodyLen:])+1)
		}},
		{"body length one fewer", func(b []byte, f fields) []byte {
			return put64(b, f.bodyLen, binary.LittleEndian.Uint64(b[f.bodyLen:])-1)
		}},
		{"body length huge", func(b []byte, f fields) []byte { return put64(b, f.bodyLen, 1<<63) }},
		{"body one byte short", func(b []byte, f fields) []byte {
			b = b[:len(b)-1]
			return put64(b, f.bodyLen, uint64(len(b)-trailerLen-f.body))
		}},
		{"body one byte long", func(b []byte, f fields) []byte {
			b = append(b, 0)
			return put64(b, f.bodyLen, uint64(len(b)-trailerLen-f.body))
		}},
		{"no body", func(b []byte, f fields) []byte {
			b = b[:f.body+trailerLen]
			return put64(b, f.bodyLen, 0)
		}},
	}
	for _, c := range codecs() {
		good := mustEncode(t, c, seg)
		f := locate(c.Name(), seg.Fingerprint)
		if int(binary.LittleEndian.Uint64(good[f.bodyLen:])) != len(good)-trailerLen-f.body {
			t.Fatalf("%s: test has the wrong header offsets", c.Name())
		}
		for _, tc := range cases {
			bad := reseal(tc.damage(bytes.Clone(good), f))
			_, err := c.Decode(bad)
			if !errors.Is(err, domain.ErrCorrupt) {
				t.Errorf("%s: %s: %v", c.Name(), tc.name, err)
			}
			if tc.name == "name" && !errors.Is(err, ErrWrongCodec) {
				t.Errorf("%s: wrong name not reported as ErrWrongCodec: %v", c.Name(), err)
			}
		}
		// Fields the container cannot judge still decode, to what they say.
		moved := reseal(put64(bytes.Clone(good), f.basePos, uint64(1<<40)))
		got, err := c.Decode(moved)
		if err != nil || got.BasePos != 1<<40 {
			t.Errorf("%s: new base position: %d, %v", c.Name(), got.BasePos, err)
		}
		renamed := bytes.Clone(good)
		renamed[f.model+2] ^= 0x20
		got, err = c.Decode(reseal(renamed))
		if err != nil || got.Fingerprint == seg.Fingerprint {
			t.Errorf("%s: edited model name: %v", c.Name(), err)
		}
	}
}

// A blob whose fingerprint could not be a real model's is refused even when
// its sizes and checksum are sound, so Decode never returns a segment that
// fails Validate.
func TestDecodeRefusesInvalidFingerprint(t *testing.T) {
	seg := smallSegment()
	for _, c := range codecs() {
		for _, field := range []string{"model", "dtype", "positions"} {
			h, err := describe(seg, c.max)
			if err != nil {
				t.Fatal(err)
			}
			switch field {
			case "model":
				h.fp.Model = ""
			case "dtype":
				h.fp.DType = ""
			case "positions":
				h.fp.Positions = ""
			}
			blob := appendHeader(nil, c.Name(), h)
			start := len(blob)
			blob, err = c.p.pack(blob, h, seg.Layers)
			if err != nil {
				t.Fatal(err)
			}
			blob = finish(blob, start)
			if _, err := c.Decode(blob); !errors.Is(err, domain.ErrCorrupt) {
				t.Errorf("%s: blob with empty %s: %v", c.Name(), field, err)
			}
		}
	}
}

func TestDamagedQ8Body(t *testing.T) {
	seg := smallSegment()
	seg.Layers[0].K[0] = float32(math.NaN()) // one escape in the first tensor
	c := Q8()
	good := mustEncode(t, c, seg)
	f := locate("q8", seg.Fingerprint)
	channels, n := 2*3, 2*4*3
	escapes := f.body + rangeLen*channels + n // escape count of the first tensor
	if good[escapes] != 1 || good[escapes+1] != 0 {
		t.Fatalf("expected one escape at index 0, found count %d index %d", good[escapes], good[escapes+1])
	}
	resize := func(b []byte) []byte {
		binary.LittleEndian.PutUint64(b[f.bodyLen:], uint64(len(b)-trailerLen-f.body))
		return reseal(b)
	}
	cases := map[string]func(b []byte) []byte{
		"count over the tensor size": func(b []byte) []byte { b[escapes] = byte(n + 1); return b },
		"count over what follows":    func(b []byte) []byte { b[escapes] = 2; return b },
		"index past the tensor":      func(b []byte) []byte { b[escapes+1] = byte(n); return b },
		"unterminated count": func(b []byte) []byte {
			return append(b[:escapes], 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0, 0, 0, 0)
		},
		"count dropped": func(b []byte) []byte { b[escapes] = 0; return b },
		"body ends after the ranges": func(b []byte) []byte {
			return append(b[:f.body+rangeLen*channels], 0, 0, 0, 0)
		},
	}
	for name, damage := range cases {
		if _, err := c.Decode(resize(damage(bytes.Clone(good)))); !errors.Is(err, domain.ErrCorrupt) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// The last escape index of a tensor is still valid.
	last := bytes.Clone(good)
	last[escapes+1] = byte(n - 1)
	if _, err := c.Decode(resize(last)); err != nil {
		t.Errorf("escape at the last index: %v", err)
	}
}

func TestDecodeGarbage(t *testing.T) {
	rng := rand.New(rand.NewPCG(23, 24))
	for _, c := range codecs() {
		for _, in := range [][]byte{nil, {}, []byte(magic), bytes.Repeat([]byte{0xff}, 4096), make([]byte, minBlobLen)} {
			if _, err := c.Decode(in); !errors.Is(err, domain.ErrCorrupt) {
				t.Errorf("%s: %d bytes of garbage: %v", c.Name(), len(in), err)
			}
		}
		for i := 0; i < 2000; i++ {
			in := make([]byte, rng.IntN(300))
			for j := range in {
				in[j] = byte(rng.Uint32())
			}
			copy(in, magic)
			if len(in) > 4 {
				in[4] = formatVersion
			}
			if len(in) >= minBlobLen {
				reseal(in)
			}
			if _, err := c.Decode(in); !errors.Is(err, domain.ErrCorrupt) {
				t.Fatalf("%s: random bytes decoded: %v", c.Name(), err)
			}
		}
	}
}

func TestQ8RefusesBadRanges(t *testing.T) {
	seg := smallSegment()
	c := Q8()
	good := mustEncode(t, c, seg)
	f := locate("q8", seg.Fingerprint)
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	// Each case overwrites the low bound and step of one channel.
	cases := []struct {
		name     string
		channel  int
		lo, step float32
	}{
		{"NaN low", 0, nan, 0.5},
		{"NaN step", 0, 1, nan},
		{"+Inf low", 1, inf, 0.5},
		{"-Inf low", 1, -inf, 0.5},
		{"+Inf step", 2, 1, inf},
		{"negative step", 3, 1, -0.5},
		{"range past the largest float32", 4, math.MaxFloat32, 1e30},
		{"last channel", 5, nan, nan},
	}
	for _, tc := range cases {
		bad := bytes.Clone(good)
		p := bad[f.body+rangeLen*tc.channel:]
		binary.LittleEndian.PutUint32(p, math.Float32bits(tc.lo))
		binary.LittleEndian.PutUint32(p[4:], math.Float32bits(tc.step))
		if _, err := c.Decode(reseal(bad)); !errors.Is(err, domain.ErrCorrupt) {
			t.Errorf("%s: %v", tc.name, err)
		}
	}
	// A later tensor is checked too.
	bad := bytes.Clone(good)
	second := f.body + rangeLen*6 + 24 + 1 // ranges, bytes and empty escape list of the first
	binary.LittleEndian.PutUint32(bad[second:], math.Float32bits(nan))
	if _, err := c.Decode(reseal(bad)); !errors.Is(err, domain.ErrCorrupt) {
		t.Errorf("NaN low in the second tensor: %v", err)
	}
}

// The widest ranges a float32 channel can have still encode to something
// Decode accepts, and decode to finite values.
func TestQ8ExtremeRanges(t *testing.T) {
	seg := synth(rand.New(rand.NewPCG(25, 26)), testFP(1, 1, 4), 3, synthOpts{})
	k := seg.Layers[0].K // [token][dim], 3 tokens of 4 dims
	set := func(d int, vals ...float32) {
		for tok, v := range vals {
			k[tok*4+d] = v
		}
	}
	set(0, -math.MaxFloat32, 0, math.MaxFloat32)
	set(1, math.MaxFloat32, math.MaxFloat32, 3e38)
	set(2, math.SmallestNonzeroFloat32, 0, -math.SmallestNonzeroFloat32)
	set(3, -math.MaxFloat32, -math.MaxFloat32, -math.MaxFloat32)
	got, err := Q8().Decode(mustEncode(t, Q8(), seg))
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got.Layers[0].K {
		if v-v != 0 {
			t.Errorf("value %d decoded to %g", i, v)
		}
	}
	checkQ8Bound(t, seg, got)
}
