package app

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// fakeRuntime is a ports.Runtime without a model. A segment holds the
// record's bytes as tensor values, so a segment that went through the codec
// and the segment store and came back still says which text it was built
// from. Generate answers with the context it was given, in order.
type fakeRuntime struct {
	mu      sync.Mutex
	held    map[domain.SegmentKey]string
	encodes int
	loads   int
	drops   int // held segments Drop removed
	// scale multiplies every tensor value. A large one makes values the
	// f16 codec cannot hold.
	scale float32
}

var _ ports.Runtime = (*fakeRuntime)(nil)

func newFakeRuntime() *fakeRuntime {
	return &fakeRuntime{held: map[domain.SegmentKey]string{}, scale: 1}
}

var fakeFP = domain.Fingerprint{
	Model: "fake", Revision: "1", Tokenizer: "bytes", Prefix: "none", DType: "float32", Positions: "rope:10000",
	Layers: 2, KVHeads: 1, HeadDim: 1,
}

// refuseMark in a text makes the fake refuse it, as the sidecar refuses a
// text holding a control token.
const refuseMark = "<|refuse|>"

func (f *fakeRuntime) Fingerprint(context.Context) (domain.Fingerprint, error) { return fakeFP, nil }

func (f *fakeRuntime) Encode(_ context.Context, key domain.SegmentKey, text string) (domain.Segment, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if strings.Contains(text, refuseMark) {
		return domain.Segment{}, &domain.RejectedError{Items: []domain.Rejection{{Index: -1, Reason: "holds a control token"}}}
	}
	f.encodes++
	vals := make([]float32, len(text))
	for i := 0; i < len(text); i++ {
		vals[i] = float32(text[i]) * f.scale
	}
	seg := domain.Segment{Fingerprint: fakeFP, Tokens: len(text), Layers: []domain.LayerKV{
		{K: vals, V: append([]float32(nil), vals...)}, {K: append([]float32(nil), vals...), V: append([]float32(nil), vals...)},
	}}
	f.held[key] = text
	return seg, nil
}

func (f *fakeRuntime) Missing(_ context.Context, keys []domain.SegmentKey) ([]domain.SegmentKey, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []domain.SegmentKey
	for _, k := range keys {
		if _, ok := f.held[k]; !ok {
			out = append(out, k)
		}
	}
	return out, nil
}

func (f *fakeRuntime) Load(_ context.Context, key domain.SegmentKey, seg domain.Segment) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if seg.Fingerprint != fakeFP {
		return domain.ErrFingerprint
	}
	b := make([]byte, seg.Tokens)
	for i, v := range seg.Layers[1].V {
		b[i] = byte(math.Round(float64(v / f.scale)))
	}
	f.loads++
	f.held[key] = string(b)
	return nil
}

func (f *fakeRuntime) Drop(_ context.Context, keys []domain.SegmentKey) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, k := range keys {
		if _, ok := f.held[k]; ok {
			f.drops++
		}
		delete(f.held, k)
	}
	return nil
}

func (f *fakeRuntime) Generate(_ context.Context, req ports.GenerateRequest) (ports.Generation, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var rej []domain.Rejection
	for i, t := range req.Texts {
		if strings.Contains(t, refuseMark) {
			rej = append(rej, domain.Rejection{Index: i, Reason: "holds a control token"})
		}
	}
	if len(rej) > 0 {
		return ports.Generation{}, &domain.RejectedError{Items: rej}
	}
	parts := append([]string(nil), req.Texts...)
	for _, k := range req.Segments {
		t, ok := f.held[k]
		if !ok {
			return ports.Generation{}, domain.ErrNotLoaded
		}
		parts = append(parts, t)
	}
	n := 0
	for _, p := range parts {
		n += len(p)
	}
	return ports.Generation{
		Text: fmt.Sprintf("[%s] %s", strings.Join(parts, " | "), req.Query), ContextTokens: n,
		FirstTokenNS: 1000, TotalNS: 2000,
	}, nil
}

func (f *fakeRuntime) counts() (encodes, loads int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.encodes, f.loads
}

// forget drops every held segment, as an eviction would.
func (f *fakeRuntime) forget() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.held = map[domain.SegmentKey]string{}
}
