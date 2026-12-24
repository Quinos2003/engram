package kvcodec

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// FuzzDecode feeds arbitrary bytes to every codec, with the default size
// limit. Each input is tried as it is and again with a correct checksum, so
// the fuzzer also reaches the parsing behind the checksum.
//
// It fails if Decode panics, returns an error that is not ErrCorrupt, returns
// a segment that is not valid, or allocates more than a fixed multiple of the
// input size.
func FuzzDecode(f *testing.F) {
	rng := rand.New(rand.NewPCG(31, 32))
	for _, c := range codecs() {
		for _, seg := range []domain.Segment{
			smallSegment(),
			synth(rng, testFP(1, 1, 1), 1, synthOpts{}),
			synth(rng, testFP(3, 2, 8), 40, synthOpts{outliers: 0.05}),
		} {
			blob, err := c.Encode(seg)
			if err != nil {
				f.Fatal(err)
			}
			f.Add(blob)
			f.Add(blob[:len(blob)/2])
		}
	}
	f.Add([]byte{})
	f.Add([]byte(magic))

	all := codecs()
	halfLookup() // built once, 256 KB; keep it out of the per-call measurement
	f.Fuzz(func(t *testing.T, data []byte) {
		sealed := data
		if len(data) >= minBlobLen {
			sealed = reseal(bytes.Clone(data))
		}
		for _, c := range all {
			for _, in := range [][]byte{data, sealed} {
				var before, after runtime.MemStats
				runtime.ReadMemStats(&before)
				seg, err := c.Decode(in)
				runtime.ReadMemStats(&after)

				// Decoded tensors are at most 4 bytes per input byte, and
				// the layer slices at most 24. The rest is slack for the
				// error value and the runtime.
				if got, limit := after.TotalAlloc-before.TotalAlloc, uint64(32*len(in)+64<<10); got > limit {
					t.Fatalf("%s: decoding %d bytes allocated %d, limit %d", c.Name(), len(in), got, limit)
				}
				if err != nil {
					if !errors.Is(err, domain.ErrCorrupt) {
						t.Fatalf("%s: error is not ErrCorrupt: %v", c.Name(), err)
					}
					continue
				}
				if err := seg.Validate(); err != nil {
					t.Fatalf("%s: decoded an invalid segment: %v", c.Name(), err)
				}
				again, err := c.Encode(seg)
				if err != nil {
					t.Fatalf("%s: decoded segment does not encode: %v", c.Name(), err)
				}
				// f32 and f16 have one blob per segment, so a blob that
				// decodes must encode back to itself.
				if c.Name() != "q8" && !bytes.Equal(again, in) {
					t.Fatalf("%s: blob changed on a decode and encode", c.Name())
				}
			}
		}
	})
}
