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
	held    map[domain.SegmentKey]domain.Segment
	encodes []string
	loads   int
	last    ports.GenerateRequest
	evict   int // drop everything before this many generates
	genErr  error
	gens    int
	stray   bool   // Missing also reports a key nobody asked for
	refuse  string // any text containing this is rejected
	badSeg  bool

	drops      []domain.SegmentKey // every key Drop was asked to forget
	dropErr    error               // Drop fails with this and forgets nothing
	dropCtxErr error               // the state of the context the last Drop was given
}

func (f *fakeRT) Fingerprint(context.Context) (domain.Fingerprint, error) { return f.fp, nil }
func (f *fakeRT) Encode(_ context.Context, key domain.SegmentKey, text string) (domain.Segment, error) {
	if f.refuse != "" && strings.Contains(text, f.refuse) {
		return domain.Segment{}, &domain.RejectedError{Items: []domain.Rejection{{Index: -1, Reason: "control token"}}}
	}
	f.encodes = append(f.encodes, text)
	seg := domain.Segment{Fingerprint: f.fp, Tokens: 1, Layers: []domain.LayerKV{{K: []float32{float32(len(text))}, V: []float32{0}}}}
	if f.badSeg {
		seg.Layers = nil
	}
	f.held[key] = seg
	return seg, nil
}
func (f *fakeRT) Missing(_ context.Context, keys []domain.SegmentKey) ([]domain.SegmentKey, error) {
	var out []domain.SegmentKey
	for _, k := range keys {
		if _, ok := f.held[k]; !ok {
			out = append(out, k)
		}
	}
	if f.stray {
		out = append(out, domain.SegmentKey{ID: "stray", Seq: 1})
	}
	return out, nil
}
func (f *fakeRT) Load(_ context.Context, key domain.SegmentKey, seg domain.Segment) error {
	if seg.Fingerprint != f.fp {
		return domain.ErrFingerprint
	}
	f.loads++
	f.held[key] = seg
	return nil
}
func (f *fakeRT) Drop(ctx context.Context, keys []domain.SegmentKey) error {
	f.drops = append(f.drops, keys...)
	f.dropCtxErr = ctx.Err()
	if f.dropErr != nil {
		return f.dropErr
	}
	for _, k := range keys {
		delete(f.held, k)
	}
	return nil
}
func (f *fakeRT) Generate(_ context.Context, req ports.GenerateRequest) (ports.Generation, error) {
	f.gens++
	if f.genErr != nil {
		return ports.Generation{}, f.genErr
	}
	if f.evict > 0 {
		f.evict--
		f.held = map[domain.SegmentKey]domain.Segment{}
		return ports.Generation{}, domain.ErrNotLoaded
	}
	if f.refuse != "" {
		var items []domain.Rejection
		for i, t := range req.Texts {
			if strings.Contains(t, f.refuse) {
				items = append(items, domain.Rejection{Index: i, Reason: "control token"})
			}
		}
		if len(items) > 0 {
			return ports.Generation{}, &domain.RejectedError{Items: items}
		}
	}
	f.last = req
	var parts []string
	for _, k := range req.Segments {
		seg, ok := f.held[k]
		if !ok {
			return ports.Generation{}, domain.ErrNotLoaded
		}
		parts = append(parts, strings.Repeat("x", int(seg.Layers[0].K[0])))
	}
	parts = append(parts, req.Texts...)
	return ports.Generation{Text: strings.Join(parts, "|"), ContextTokens: len(parts)}, nil
}

func newSvc() (*Service, *fakeRT, *memSegs) {
	rt := &fakeRT{fp: domain.Fingerprint{Model: "a", DType: "float16", Positions: "rope:1", Layers: 1, KVHeads: 1, HeadDim: 1}, held: map[domain.SegmentKey]domain.Segment{}}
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
	s, rt, segs := newSvc()
	s.Put(context.Background(), "a", "one")
	ask(t, s, domain.AskRequest{})
	for k := range segs.m {
		segs.m[k] = []byte("{")
	}
	rt.held = map[domain.SegmentKey]domain.Segment{}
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

func (w *wrongFP) Encode(ctx context.Context, key domain.SegmentKey, text string) (domain.Segment, error) {
	s, err := w.fakeRT.Encode(ctx, key, text)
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

func TestHeldSegmentsSkipTheStore(t *testing.T) {
	s, rt, segs := newSvc()
	s.Put(context.Background(), "a", "one")
	ask(t, s, domain.AskRequest{})
	segs.m = map[domain.SegmentKey][]byte{}
	if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 0 || rt.loads != 0 || len(rt.encodes) != 1 {
		t.Fatalf("a held segment was fetched again: rebuilt %d loads %d encodes %d", a.Rebuilt, rt.loads, len(rt.encodes))
	}
}

func TestEvictedSegmentIsLoadedFromTheStore(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	ask(t, s, domain.AskRequest{})
	rt.held = map[domain.SegmentKey]domain.Segment{}
	if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 0 || rt.loads != 1 || a.Text != "xxx" {
		t.Fatalf("rebuilt %d loads %d text %q", a.Rebuilt, rt.loads, a.Text)
	}
}

func TestEvictionDuringAskIsRetriedOnce(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	rt.evict = 1
	if a := ask(t, s, domain.AskRequest{}); a.Text != "xxx" {
		t.Fatalf("got %q", a.Text)
	}
	rt.evict = 2
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"}); !errors.Is(err, domain.ErrNotLoaded) {
		t.Fatalf("second eviction: %v", err)
	}
}

// A stored blob that decodes to another model's segment, or to the wrong
// shape, must be rebuilt and never loaded.
type lyingCodec struct {
	jsonCodec
	mut func(*domain.Segment)
}

func (c lyingCodec) Decode(b []byte) (domain.Segment, error) {
	s, err := c.jsonCodec.Decode(b)
	c.mut(&s)
	return s, err
}

func TestMislabelledStoredSegmentIsRebuilt(t *testing.T) {
	muts := map[string]func(*domain.Segment){
		"fingerprint": func(s *domain.Segment) { s.Fingerprint.Model = "other" },
		"shape":       func(s *domain.Segment) { s.Layers[0].K = nil },
	}
	for name, mut := range muts {
		s, rt, _ := newSvc()
		s.Put(context.Background(), "a", "one")
		ask(t, s, domain.AskRequest{})
		rt.held = map[domain.SegmentKey]domain.Segment{}
		s.codec = lyingCodec{mut: mut}
		if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 1 || rt.loads != 0 {
			t.Errorf("%s: rebuilt %d loads %d", name, a.Rebuilt, rt.loads)
		}
	}
}

func TestMalformedSegmentFromRuntimeIsNotStored(t *testing.T) {
	s, rt, segs := newSvc()
	s.Put(context.Background(), "a", "one")
	rt.badSeg = true
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"}); err == nil {
		t.Fatal("malformed segment accepted")
	}
	if len(segs.m) != 0 {
		t.Fatal("malformed segment was stored")
	}
}

func TestInvalidRuntimeFingerprintIsRefused(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	rt.fp.KVHeads = 0
	_, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"})
	if err == nil || !strings.Contains(err.Error(), "kv_heads=0") {
		t.Fatalf("got %v", err)
	}
	if len(rt.encodes) != 0 {
		t.Fatal("the runtime was asked to encode under an invalid fingerprint")
	}
}

// badLog breaks the log contract so the service's own check is what stops a
// tombstone or a future version.
type badLog struct {
	*memLog
	rec domain.Record
}

func (b badLog) Get(context.Context, domain.RecordID, domain.Seq) (domain.Record, error) {
	return b.rec, nil
}
func (b badLog) Scan(context.Context, domain.Seq) ([]domain.Record, error) {
	return []domain.Record{b.rec}, nil
}

func TestRecordsTheLogShouldNotReturnNeverReachTheModel(t *testing.T) {
	bad := map[string]domain.Record{
		"tombstone": {ID: "a", Seq: 1, Text: "secret", Deleted: true},
		"future":    {ID: "a", Seq: 9, Text: "later"},
		"wrong id":  {ID: "b", Seq: 1, Text: "other"},
		"zero seq":  {ID: "a", Seq: 0, Text: "x"},
		"no text":   {ID: "a", Seq: 1},
	}
	for name, rec := range bad {
		for _, ids := range [][]domain.RecordID{nil, {"a"}} {
			s, rt, _ := newSvc()
			ml := &memLog{}
			ml.Append(context.Background(), "a", "x", false)
			s.log = badLog{memLog: ml, rec: rec}
			_, err := s.Ask(context.Background(), domain.AskRequest{Query: "q", IDs: ids})
			if name == "wrong id" && ids == nil {
				continue // a scan has no asked-for id to compare with
			}
			if !errors.Is(err, domain.ErrCorrupt) || len(rt.encodes) != 0 {
				t.Errorf("%s ids=%v: err %v, encodes %d", name, ids, err, len(rt.encodes))
			}
		}
	}
}

type countLog struct {
	*memLog
	calls int
}

func (c *countLog) LastSeq(ctx context.Context) (domain.Seq, error) {
	c.calls++
	return c.memLog.LastSeq(ctx)
}

func TestUnknownModeFailsBeforeAnyRead(t *testing.T) {
	s, _, _ := newSvc()
	cl := &countLog{memLog: &memLog{}}
	s.log = cl
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q", Mode: "nope"}); err == nil || cl.calls != 0 {
		t.Fatalf("err %v, log calls %d", err, cl.calls)
	}
}

func TestOtherGenerateErrorsAreNotRetried(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	rt.genErr = domain.ErrContextSize
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"}); !errors.Is(err, domain.ErrContextSize) || rt.gens != 1 {
		t.Fatalf("err %v after %d generates", err, rt.gens)
	}
}

func TestStrayKeyFromRuntimeIsAnError(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	rt.stray = true
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"}); err == nil || rt.gens != 0 {
		t.Fatalf("err %v, generates %d", err, rt.gens)
	}
}

type dupLog struct{ *memLog }

func (d dupLog) Scan(ctx context.Context, at domain.Seq) ([]domain.Record, error) {
	recs, err := d.memLog.Scan(ctx, at)
	return append(recs, recs...), err
}

func TestScanReturningAnIDTwiceIsRefused(t *testing.T) {
	s, _, _ := newSvc()
	ml := &memLog{}
	ml.Append(context.Background(), "a", "x", false)
	s.log = dupLog{ml}
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v", err)
	}
}

func TestRefusedRecordIsSkippedAndReported(t *testing.T) {
	for _, mode := range []domain.Mode{domain.ModeSegments, domain.ModeText} {
		s, rt, segs := newSvc()
		ctx := context.Background()
		s.Put(ctx, "a", "one")
		bad, _ := s.Put(ctx, "b", "has <ctl> in it")
		s.Put(ctx, "c", "three")
		s.Put(ctx, "d", "also <ctl>")
		rt.refuse = "<ctl>"
		a := ask(t, s, domain.AskRequest{Mode: mode})
		if len(a.Records) != 2 || a.Records[0] != "a" || a.Records[1] != "c" {
			t.Fatalf("%s: used %v", mode, a.Records)
		}
		if len(a.Skipped) != 2 || a.Skipped[0].ID != "b" || a.Skipped[0].Seq != bad || a.Skipped[0].Reason != "control token" || a.Skipped[1].ID != "d" {
			t.Fatalf("%s: skipped %+v", mode, a.Skipped)
		}
		want := "xxx|xxxxx"
		if mode == domain.ModeText {
			want = "one|three"
		}
		if a.Text != want {
			t.Errorf("%s: text %q", mode, a.Text)
		}
		if mode == domain.ModeText && rt.gens != 2 {
			t.Errorf("text mode took %d generates to drop two records, want 2", rt.gens)
		}
		for k := range segs.m {
			if k.ID == "b" || k.ID == "d" {
				t.Errorf("%s: a refused record got a stored segment", mode)
			}
		}
	}
}

func TestRejectionWithABadIndexIsAnError(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	for _, idx := range []int{7, -1} {
		rt.gens = 0
		rt.genErr = &domain.RejectedError{Items: []domain.Rejection{{Index: idx, Reason: "x"}}}
		_, err := s.Ask(context.Background(), domain.AskRequest{Query: "q", Mode: domain.ModeText})
		var sk *domain.SkippedError
		if !errors.Is(err, domain.ErrRejected) || errors.As(err, &sk) || rt.gens != 1 {
			t.Fatalf("index %d: err %v after %d generates", idx, err, rt.gens)
		}
	}
}

func TestPutChecksText(t *testing.T) {
	s, _, _ := newSvc()
	ctx := context.Background()
	if _, err := s.Put(ctx, "a", "bad \xff byte"); !errors.Is(err, domain.ErrInvalidText) {
		t.Errorf("invalid utf-8: %v", err)
	}
	if _, err := s.Put(ctx, "a", " \n\t "); !errors.Is(err, domain.ErrEmptyText) {
		t.Errorf("whitespace only: %v", err)
	}
	if _, err := s.Put(ctx, "a", strings.Repeat("x", domain.MaxTextBytes+1)); !errors.Is(err, domain.ErrTextTooLong) {
		t.Errorf("too long: %v", err)
	}
	if _, err := s.Put(ctx, "a", strings.Repeat("x", domain.MaxTextBytes)); err != nil {
		t.Errorf("at the limit: %v", err)
	}
	if n, _ := s.log.LastSeq(ctx); n != 1 {
		t.Errorf("refused puts reached the log: last seq %d", n)
	}
}

func TestReadFailsWhenSkippingWouldHideWhatWasAskedFor(t *testing.T) {
	cases := map[string]struct {
		texts map[domain.RecordID]string
		req   domain.AskRequest
	}{
		"nothing left": {map[domain.RecordID]string{"a": "<ctl>", "b": "x <ctl>"}, domain.AskRequest{}},
		"named record": {map[domain.RecordID]string{"a": "<ctl>", "b": "fine"}, domain.AskRequest{IDs: []domain.RecordID{"a", "b"}}},
		"strict":       {map[domain.RecordID]string{"a": "<ctl>", "b": "fine"}, domain.AskRequest{Strict: true}},
	}
	for name, c := range cases {
		for _, mode := range []domain.Mode{domain.ModeSegments, domain.ModeText} {
			s, rt, _ := newSvc()
			for _, id := range []domain.RecordID{"a", "b"} {
				s.Put(context.Background(), id, c.texts[id])
			}
			rt.refuse = "<ctl>"
			req := c.req
			req.Query, req.Mode = "q", mode
			_, err := s.Ask(context.Background(), req)
			var sk *domain.SkippedError
			if !errors.As(err, &sk) || !errors.Is(err, domain.ErrRejected) || len(sk.Skipped) == 0 || sk.Skipped[0].ID != "a" {
				t.Errorf("%s/%s: err %v", name, mode, err)
			}
			if rt.last.Query != "" {
				t.Errorf("%s/%s: the model was still asked", name, mode)
			}
		}
	}
}

func TestEmptyStoreStillAnswers(t *testing.T) {
	s, _, _ := newSvc()
	s.Put(context.Background(), "a", "x")
	s.Delete(context.Background(), "a")
	if a := ask(t, s, domain.AskRequest{}); len(a.Records) != 0 || len(a.Skipped) != 0 {
		t.Fatalf("%+v", a)
	}
}

func TestRejectionWithNoItemsIsAnErrorAfterOneGenerate(t *testing.T) {
	s, rt, _ := newSvc()
	s.Put(context.Background(), "a", "one")
	rt.genErr = &domain.RejectedError{}
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q", Mode: domain.ModeText}); !errors.Is(err, domain.ErrRejected) || rt.gens != 1 {
		t.Fatalf("err %v after %d generates", err, rt.gens)
	}
}

// failCodec refuses to encode while err is set, as the f16 codec refuses a
// value outside the half range.
type failCodec struct {
	jsonCodec
	err error
}

func (c *failCodec) Encode(s domain.Segment) ([]byte, error) {
	if c.err != nil {
		return nil, c.err
	}
	return c.jsonCodec.Encode(s)
}

// failSegs fails every Put while err is set. It also fails a Put whose
// context is already cancelled, as a real store would.
type failSegs struct {
	*memSegs
	err error
}

func (s *failSegs) Put(ctx context.Context, k domain.SegmentKey, b []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if s.err != nil {
		return s.err
	}
	return s.memSegs.Put(ctx, k, b)
}

// A segment the runtime built but the service could not store must not stay
// in the runtime. If it did, the next read would find it held, skip the
// store and succeed, and the read after an eviction would fail again.
func TestUnstoredSegmentIsDroppedFromTheRuntime(t *testing.T) {
	errCodec, errStore := errors.New("codec: out of range"), errors.New("store: disk full")
	cases := []struct {
		name string
		// arm makes storing fail and returns how to make it work again.
		arm  func(s *Service, rt *fakeRT, codec *failCodec, segs *failSegs) (disarm func())
		want error
	}{
		{"codec refuses the segment", func(_ *Service, _ *fakeRT, c *failCodec, _ *failSegs) func() {
			c.err = errCodec
			return func() { c.err = nil }
		}, errCodec},
		{"store put fails", func(_ *Service, _ *fakeRT, _ *failCodec, st *failSegs) func() {
			st.err = errStore
			return func() { st.err = nil }
		}, errStore},
		{"segment carries another fingerprint", func(s *Service, rt *fakeRT, _ *failCodec, _ *failSegs) func() {
			other := rt.fp
			other.Model = "b"
			s.rt = &wrongFP{fakeRT: rt, seg: other}
			return func() { s.rt = rt }
		}, domain.ErrFingerprint},
		{"segment is malformed", func(_ *Service, rt *fakeRT, _ *failCodec, _ *failSegs) func() {
			rt.badSeg = true
			return func() { rt.badSeg = false }
		}, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, rt, mem := newSvc()
			codec, segs := &failCodec{}, &failSegs{memSegs: mem}
			s.codec, s.segs = codec, segs
			ctx := context.Background()
			seq, _ := s.Put(ctx, "a", "one")
			key := domain.SegmentKey{ID: "a", Seq: seq, Fingerprint: rt.fp.Key()}
			disarm := tc.arm(s, rt, codec, segs)

			var first string
			for read := 1; read <= 3; read++ {
				_, err := s.Ask(ctx, domain.AskRequest{Query: "q"})
				if err == nil {
					t.Fatalf("read %d succeeded with nothing stored", read)
				}
				if tc.want != nil && !errors.Is(err, tc.want) {
					t.Fatalf("read %d: got %v, want %v", read, err, tc.want)
				}
				if read == 1 {
					first = err.Error()
				} else if err.Error() != first {
					t.Fatalf("read %d failed differently:\n%s\n%s", read, first, err)
				}
				if len(rt.held) != 0 {
					t.Fatalf("read %d: the runtime still holds %v", read, rt.held)
				}
				if len(rt.drops) != read || rt.drops[read-1] != key {
					t.Fatalf("read %d: drops are %v, want one of %v per read", read, rt.drops, key)
				}
				// each read builds again: none is served from runtime memory
				if len(rt.encodes) != read {
					t.Fatalf("read %d: %d encodes", read, len(rt.encodes))
				}
			}
			if len(mem.m) != 0 || rt.gens != 0 {
				t.Fatalf("stored %d segments, generated %d times", len(mem.m), rt.gens)
			}

			// Once storing works the same read succeeds, stores, and drops nothing.
			disarm()
			if a := ask(t, s, domain.AskRequest{}); a.Rebuilt != 1 || a.Text != "xxx" {
				t.Fatalf("after the fault: %+v", a)
			}
			if len(mem.m) != 1 || len(rt.held) != 1 || len(rt.drops) != 3 {
				t.Fatalf("after the fault: stored %d held %d drops %d", len(mem.m), len(rt.held), len(rt.drops))
			}
		})
	}
}

func TestDropFailureSurfacesBothErrors(t *testing.T) {
	s, rt, _ := newSvc()
	errCodec, errDrop := errors.New("codec: out of range"), errors.New("runtime: gone away")
	s.codec = &failCodec{err: errCodec}
	rt.dropErr = errDrop
	s.Put(context.Background(), "a", "one")
	_, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"})
	if !errors.Is(err, errCodec) || !errors.Is(err, errDrop) {
		t.Fatalf("got %v, want both %v and %v", err, errCodec, errDrop)
	}
	for _, want := range []string{errCodec.Error(), errDrop.Error(), "may still hold"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("message lacks %q: %v", want, err)
		}
	}
	if len(rt.drops) != 1 || rt.gens != 0 {
		t.Fatalf("drops %d generates %d", len(rt.drops), rt.gens)
	}
}

// A rejected text was never built, so there is nothing to drop.
func TestRefusedEncodeDropsNothing(t *testing.T) {
	s, rt, _ := newSvc()
	rt.refuse = "<bad>"
	s.Put(context.Background(), "a", "ok")
	s.Put(context.Background(), "b", "has <bad> in it")
	if a := ask(t, s, domain.AskRequest{}); len(a.Skipped) != 1 {
		t.Fatalf("got %+v", a)
	}
	if len(rt.drops) != 0 {
		t.Fatalf("dropped %v", rt.drops)
	}
}

// cancelRT cancels the caller's context as soon as the segment is built, so
// the store write that follows fails with a cancelled context.
type cancelRT struct {
	*fakeRT
	cancel context.CancelFunc
}

func (c *cancelRT) Encode(ctx context.Context, key domain.SegmentKey, text string) (domain.Segment, error) {
	seg, err := c.fakeRT.Encode(ctx, key, text)
	c.cancel()
	return seg, err
}

func TestCancelledReadStillDropsTheUnstoredSegment(t *testing.T) {
	s, rt, mem := newSvc()
	s.segs = &failSegs{memSegs: mem}
	s.Put(context.Background(), "a", "one")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s.rt = &cancelRT{fakeRT: rt, cancel: cancel}
	_, err := s.Ask(ctx, domain.AskRequest{Query: "q"})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
	if len(rt.drops) != 1 || len(rt.held) != 0 {
		t.Fatalf("drops %v held %v", rt.drops, rt.held)
	}
	// the drop ran under a context that was still live
	if rt.dropCtxErr != nil {
		t.Fatalf("drop was given a dead context: %v", rt.dropCtxErr)
	}
	if strings.Contains(err.Error(), "may still hold") {
		t.Fatalf("drop was reported as failed: %v", err)
	}
	if len(mem.m) != 0 {
		t.Fatal("a segment was stored")
	}
}

// The drop does not inherit the caller's cancellation, so it needs a
// deadline of its own.
func TestDropHasItsOwnDeadline(t *testing.T) {
	s, rt, _ := newSvc()
	s.codec = &failCodec{err: errors.New("codec: out of range")}
	s.Put(context.Background(), "a", "one")
	probe := &deadlineRT{fakeRT: rt}
	s.rt = probe
	if _, err := s.Ask(context.Background(), domain.AskRequest{Query: "q"}); err == nil {
		t.Fatal("read succeeded")
	}
	if !probe.had {
		t.Fatal("drop ran without a deadline")
	}
}

type deadlineRT struct {
	*fakeRT
	had bool
}

func (d *deadlineRT) Drop(ctx context.Context, keys []domain.SegmentKey) error {
	_, d.had = ctx.Deadline()
	return d.fakeRT.Drop(ctx, keys)
}
