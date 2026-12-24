package domain

import "fmt"

// LayerKV holds one layer's keys and values for a segment. Each slice has
// KVHeads*Tokens*HeadDim values, laid out [head][token][dim].
type LayerKV struct {
	K []float32
	V []float32
}

// Segment is the KV cache for one record version, encoded on its own after
// the shared prefix. BasePos is the position of its first token when it was
// encoded. The runtime moves a segment to a new position at read time, so a
// segment never depends on which other records sit next to it.
//
// Values are float32 in memory whatever the model ran in. The codec chooses
// the stored width, and Fingerprint.DType records what the model used.
type Segment struct {
	Fingerprint Fingerprint
	Tokens      int
	BasePos     int
	Layers      []LayerKV
}

// Validate checks the tensor sizes against the fingerprint.
func (s Segment) Validate() error {
	f := s.Fingerprint
	if err := f.Validate(); err != nil {
		return err
	}
	if s.Tokens <= 0 {
		return fmt.Errorf("engram: segment has %d tokens", s.Tokens)
	}
	if len(s.Layers) != f.Layers {
		return fmt.Errorf("engram: segment has %d layers, fingerprint says %d", len(s.Layers), f.Layers)
	}
	want := f.KVHeads * s.Tokens * f.HeadDim
	for i, l := range s.Layers {
		if len(l.K) != want || len(l.V) != want {
			return fmt.Errorf("engram: layer %d has %d keys and %d values, want %d", i, len(l.K), len(l.V), want)
		}
	}
	return nil
}

// SegmentKey names a stored segment: one record version under one model.
type SegmentKey struct {
	ID          RecordID
	Seq         Seq
	Fingerprint string // Fingerprint.Key()
}
