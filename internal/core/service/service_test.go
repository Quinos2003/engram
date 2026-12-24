package service

import (
	"context"
	"encoding/json"
	"errors"
	"sort"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

type memLog struct{ recs []domain.Record }

func (m *memLog) Append(_ context.Context, id domain.RecordID, text string, del bool) (domain.Seq, error) {
	seq := domain.Seq(len(m.recs) + 1)
	m.recs = append(m.recs, domain.Record{ID: id, Seq: seq, Text: text, Deleted: del})
	return seq, nil
}

func (m *memLog) Get(_ context.Context, id domain.RecordID, asOf domain.Seq) (domain.Record, error) {
	for i := len(m.recs) - 1; i >= 0; i-- {
		r := m.recs[i]
		if r.ID == id && r.Seq <= asOf {
			if r.Deleted {
				break
			}
			return r, nil
		}
	}
	return domain.Record{}, domain.ErrNotFound
}

func (m *memLog) Scan(ctx context.Context, asOf domain.Seq) ([]domain.Record, error) {
	ids := map[domain.RecordID]bool{}
	for _, r := range m.recs {
		ids[r.ID] = true
	}
	var out []domain.Record
	for id := range ids {
		if r, err := m.Get(ctx, id, asOf); err == nil {
			out = append(out, r)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out, nil
}

func (m *memLog) LastSeq(context.Context) (domain.Seq, error) { return domain.Seq(len(m.recs)), nil }

type memSegs struct{ m map[domain.SegmentKey][]byte }

func (s *memSegs) Put(_ context.Context, k domain.SegmentKey, b []byte) error { s.m[k] = b; return nil }
func (s *memSegs) Get(_ context.Context, k domain.SegmentKey) ([]byte, error) {
	b, ok := s.m[k]
	if !ok {
		return nil, domain.ErrNotFound
	}
	return b, nil
}
func (s *memSegs) Delete(_ context.Context, k domain.SegmentKey) error { delete(s.m, k); return nil }

type jsonCodec struct{}

func (jsonCodec) Name() string                            { return "json" }
func (jsonCodec) Encode(s domain.Segment) ([]byte, error) { return json.Marshal(s) }
func (jsonCodec) Decode(b []byte) (domain.Segment, error) {
	var s domain.Segment
	if err := json.Unmarshal(b, &s); err != nil {
		return s, domain.ErrCorrupt
	}
	return s, nil
}

// fakeRT encodes a text as a one-layer segment whose first key is the text
// length, and answers with the context it was given, so tests can see
// exactly what reached the model.
type fakeRT struct {
	fp      domain.Fingerprint
	encodes []string
	last    ports.GenerateRequest
}

func (f *fakeRT) Fingerprint(context.Context) (domain.Fingerprint, error) { return f.fp, nil }
func (f *fakeRT) Encode(_ context.Context, text string) (domain.Segment, error) {
	f.encodes = append(f.encodes, text)
	return domain.Segment{Fingerprint: f.fp, Tokens: 1, Layers: []domain.LayerKV{{K: []float32{float32(len(text))}, V: []float32{0}}}}, nil
}
func (f *fakeRT) Generate(_ context.Context, req ports.GenerateRequest) (ports.Generation, error) {
	f.last = req
	var parts []string
	for _, s := range req.Segments {
		parts = append(parts, strings.Repeat("x", int(s.Layers[0].K[0])))
	}
	parts = append(parts, req.Texts...)
	return ports.Generation{Text: strings.Join(parts, "|"), ContextTokens: len(parts)}, nil
}

func newSvc() (*Service, *fakeRT, *memSegs) {
	rt := &fakeRT{fp: domain.Fingerprint{Model: "a", Layers: 1, KVHeads: 1, HeadDim: 1}}
	segs := &memSegs{m: map[domain.SegmentKey][]byte{}}
	return New(&memLog{}, segs, jsonCodec{}, rt), rt, segs
}

func ask(t *testing.T, s *Service, req domain.AskRequest) domain.Answer {
	t.Helper()
	req.Query = "q"
	a, err := s.Ask(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func TestUpdateIsSeenNowAndOldValueAsOf(t *testing.T) {
	s, _, _ := newSvc()
	ctx := context.Background()
	s1, _ := s.Put(ctx, "a", "old")
	s.Put(ctx, "a", "newer")
	if got := ask(t, s, domain.AskRequest{}).Text; got != "xxxxx" {
		t.Errorf("now: got %q", got)
	}
	if got := ask(t, s, domain.AskRequest{AsOf: s1}).Text; got != "xxx" {
		t.Errorf("as of %d: got %q", s1, got)
	}
}

func TestDeletedRecordNeverReachesTheModel(t *testing.T) {
	s, rt, _ := newSvc()
	ctx := context.Background()
	s.Put(ctx, "a", "keep")
	s2, _ := s.Put(ctx, "b", "secret")
	if _, err := s.Delete(ctx, "b"); err != nil {
		t.Fatal(err)
	}
	a := ask(t, s, domain.AskRequest{})
	if len(rt.last.Segments) != 1 || len(a.Records) != 1 || a.Records[0] != "a" {
		t.Fatalf("deleted record reached the model: %+v", a.Records)
	}
	if got := ask(t, s, domain.AskRequest{AsOf: s2}); len(got.Records) != 2 {
		t.Errorf("as-of before the delete lost the record: %+v", got.Records)
	}
	if _, err := s.Get(ctx, "b", 0); !errors.Is(err, domain.ErrNotFound) {
		t.Errorf("get after delete: %v", err)
	}
	if _, err := s.Delete(ctx, "b"); !errors.Is(err, domain.ErrNotFound) {
		t.Errorf("second delete: %v", err)
	}
}

func TestSegmentsAreBuiltOnceAndReused(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 1 {
		t.Fatalf("first read rebuilt %d", a.Rebuilt)
	}
	if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 0 || len(rt.encodes) != 1 {
		t.Fatalf("second read rebuilt %d, encodes %d", a.Rebuilt, len(rt.encodes))
	}
}

func TestModelChangeRebuildsFromText(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	ask(t, s, domain.AskRequest{})
	rt.fp.Revision = "v2"
	if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 1 {
		t.Fatalf("new model reused an old segment (rebuilt %d)", a.Rebuilt)
	}
}

func TestCorruptSegmentIsRebuilt(t *testing.T) {
	s, _, segs := newSvc()
	s.Put(context.Background(), "a", "one")
	ask(t, s, domain.AskRequest{})
	for k := range segs.m {
		segs.m[k] = []byte("{")
	}
	if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 1 || a.Text != "xxx" {
		t.Fatalf("corrupt segment: rebuilt %d text %q", a.Rebuilt, a.Text)
	}
}

func TestSegmentFromAnotherModelIsRefused(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	other := rt.fp
	other.Model = "b"
	s.rt = &wrongFP{fakeRT: rt, seg: other}
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"}); !errors.Is(err, domain.ErrFingerprint) {
		t.Fatalf("got %v", err)
	}
}

type wrongFP struct {
	*fakeRT
	seg domain.Fingerprint
}

func (w *wrongFP) Encode(ctx context.Context, text string) (domain.Segment, error) {
	s, err := w.fakeRT.Encode(ctx, text)
	s.Fingerprint = w.seg
	return s, err
}

func TestIDsKeepCallerOrderAndRejectMissing(t *testing.T) {
	s, _, _ := newSvc()
	ctx := context.Background()
	s.Put(ctx, "a", "1")
	s.Put(ctx, "b", "22")
	if got := ask(t, s, domain.AskRequest{IDs: []domain.RecordID{"b", "a", "b"}}).Text; got != "xx|x" {
		t.Errorf("got %q", got)
	}
	if _, err := s.Ask(ctx, domain.AskRequest{Query: "q", IDs: []domain.RecordID{"zz"}}); !errors.Is(err, domain.ErrNotFound) {
		t.Errorf("missing id: %v", err)
	}
}

func TestTextModeSendsTextAndBuildsNothing(t *testing.T) {
	s, rt, segs := newSvc()
	s.Put(context.Background(), "a", "one")
	a := ask(t, s, domain.AskRequest{Mode: domain.ModeText})
	if a.Text != "one" || len(rt.encodes) != 0 || len(segs.m) != 0 {
		t.Fatalf("text mode: %q encodes %d stored %d", a.Text, len(rt.encodes), len(segs.m))
	}
}

func TestRejectsBadInput(t *testing.T) {
	s, _, _ := newSvc()
	ctx := context.Background()
	if _, err := s.Put(ctx, "", "x"); !errors.Is(err, domain.ErrEmptyID) {
		t.Errorf("empty id: %v", err)
	}
	if _, err := s.Put(ctx, "a", ""); !errors.Is(err, domain.ErrEmptyText) {
		t.Errorf("empty text: %v", err)
	}
	s.Put(ctx, "a", "x")
	if _, err := s.Get(ctx, "a", 99); !errors.Is(err, domain.ErrFutureAsOf) {
		t.Errorf("future as-of: %v", err)
	}
	if _, err := s.Ask(ctx, domain.AskRequest{Query: "q", Mode: "nope"}); err == nil {
		t.Error("unknown mode accepted")
	}
	if _, err := s.Ask(ctx, domain.AskRequest{}); err == nil {
		t.Error("empty query accepted")
	}
}
