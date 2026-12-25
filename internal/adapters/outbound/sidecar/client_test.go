package sidecar

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

func testFP() domain.Fingerprint {
	return domain.Fingerprint{Model: "m", Revision: "r", Tokenizer: "t", Prefix: "p",
		DType: "float32", Positions: "rope:10000", Layers: 2, KVHeads: 2, HeadDim: 4}
}

func testSegment(fp domain.Fingerprint, tokens int, seed float32) domain.Segment {
	n := fp.KVHeads * tokens * fp.HeadDim
	seg := domain.Segment{Fingerprint: fp, Tokens: tokens, BasePos: 15}
	for l := 0; l < fp.Layers; l++ {
		k, v := make([]float32, n), make([]float32, n)
		for i := range k {
			k[i] = seed + float32(l) + float32(i)/8
			v[i] = -k[i]
		}
		seg.Layers = append(seg.Layers, domain.LayerKV{K: k, V: v})
	}
	return seg
}

func frame(t *testing.T, seg domain.Segment, dtype byte) []byte {
	t.Helper()
	key, err := keyBytes(seg.Fingerprint)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	var scratch []byte
	if err := writeSegment(&buf, seg, key, dtype, &scratch); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func fpJSON(fp domain.Fingerprint) map[string]any {
	return map[string]any{"model": fp.Model, "revision": fp.Revision, "tokenizer": fp.Tokenizer,
		"prefix": fp.Prefix, "dtype": fp.DType, "positions": fp.Positions, "layers": fp.Layers, "kv_heads": fp.KVHeads, "head_dim": fp.HeadDim, "key": fp.Key()}
}

// fake is a stand-in sidecar. Each field replaces one endpoint.
type fake struct {
	fingerprint http.HandlerFunc
	encode      http.HandlerFunc
	missing     http.HandlerFunc
	load        http.HandlerFunc
	generate    http.HandlerFunc
	calls       atomic.Int64
	mu          sync.Mutex
}

// reportAs makes the fingerprint endpoint answer with fp from now on.
func (f *fake) reportAs(fp domain.Fingerprint) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.fingerprint = func(w http.ResponseWriter, _ *http.Request) { json.NewEncoder(w).Encode(fpJSON(fp)) }
}

func (f *fake) start(t *testing.T, opts ...Option) *Client {
	t.Helper()
	if f.fingerprint == nil {
		f.fingerprint = func(w http.ResponseWriter, _ *http.Request) { json.NewEncoder(w).Encode(fpJSON(testFP())) }
	}
	mux := http.NewServeMux()
	route := func(method, path string, h *http.HandlerFunc) {
		mux.HandleFunc(path, func(w http.ResponseWriter, r *http.Request) {
			f.calls.Add(1)
			f.mu.Lock()
			fn := *h
			f.mu.Unlock()
			if r.Method != method || fn == nil {
				http.Error(w, "unexpected call", http.StatusTeapot)
				return
			}
			fn(w, r)
		})
	}
	route(http.MethodGet, "/v1/fingerprint", &f.fingerprint)
	route(http.MethodPost, "/v1/encode", &f.encode)
	route(http.MethodPost, "/v1/missing", &f.missing)
	route(http.MethodPost, "/v1/load", &f.load)
	route(http.MethodPost, "/v1/generate", &f.generate)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { io.WriteString(w, `{"status":"ok"}`) })
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	c, err := New(srv.URL, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func sidecarError(status int, code, msg string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(status)
		json.NewEncoder(w).Encode(map[string]any{"error": map[string]string{"code": code, "message": msg}})
	}
}

func reply(body []byte) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Write(body)
	}
}

var ctx = context.Background()

func TestNewRejectsBadURLs(t *testing.T) {
	for _, u := range []string{"", "127.0.0.1:8765", "ftp://x", "http://", "://x"} {
		if _, err := New(u); err == nil {
			t.Errorf("New(%q) accepted", u)
		}
	}
	if _, err := New(DefaultURL + "/"); err != nil {
		t.Fatal(err)
	}
}

func TestFingerprint(t *testing.T) {
	f := &fake{}
	c := f.start(t)
	got, err := c.Fingerprint(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if got != testFP() {
		t.Fatalf("got %+v", got)
	}
	// It asks every time, so a restarted sidecar is noticed.
	other := testFP()
	other.Model = "m2"
	f.reportAs(other)
	if got, err = c.Fingerprint(ctx); err != nil || got != other {
		t.Fatalf("got %+v, %v", got, err)
	}
}

func TestFingerprintRejectsBadReplies(t *testing.T) {
	wrongKey := fpJSON(testFP())
	wrongKey["key"] = strings.Repeat("0", 64)
	empty := fpJSON(testFP())
	empty["revision"] = ""
	noLayers := fpJSON(testFP())
	noLayers["layers"] = 0
	noDType := fpJSON(testFP())
	delete(noDType, "dtype")
	noPositions := fpJSON(testFP())
	noPositions["positions"] = ""
	enc := func(v any) []byte { b, _ := json.Marshal(v); return b }
	cases := map[string][]byte{
		"not json":      []byte("<html>"),
		"wrong key":     enc(wrongKey),
		"empty field":   enc(empty),
		"zero layers":   enc(noLayers),
		"no dtype":      enc(noDType),
		"no positions":  enc(noPositions),
		"wrong type":    []byte(`{"layers":"two"}`),
		"empty object":  []byte(`{}`),
		"oversized":     bytes.Repeat([]byte(" "), maxJSONResponse+1),
		"oversized obj": append(bytes.Repeat([]byte(" "), maxJSONResponse), enc(fpJSON(testFP()))...),
	}
	for name, body := range cases {
		c := (&fake{fingerprint: reply(body)}).start(t)
		if _, err := c.Fingerprint(ctx); err == nil {
			t.Errorf("%s: accepted", name)
		} else if strings.HasPrefix(name, "oversized") && !errors.Is(err, ErrTooLarge) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func testKey(id string, fp domain.Fingerprint) domain.SegmentKey {
	return domain.SegmentKey{ID: domain.RecordID(id), Seq: 7, Fingerprint: fp.Key()}
}

// readKey decodes a key the way the sidecar does and fails on anything else.
func readKey(t *testing.T, raw json.RawMessage) domain.SegmentKey {
	t.Helper()
	var w struct {
		ID          *string `json:"id"`
		Seq         *uint64 `json:"seq"`
		Fingerprint *string `json:"fingerprint"`
	}
	if err := json.Unmarshal(raw, &w); err != nil || w.ID == nil || w.Seq == nil || w.Fingerprint == nil {
		t.Fatalf("bad key %s", raw)
	}
	id, err := base64.StdEncoding.DecodeString(*w.ID)
	if err != nil {
		t.Fatalf("key id is not base64: %s", raw)
	}
	return domain.SegmentKey{ID: domain.RecordID(id), Seq: domain.Seq(*w.Seq), Fingerprint: *w.Fingerprint}
}

func TestKeysTravelAsOpaqueBytes(t *testing.T) {
	fp := testFP()
	keys := []domain.SegmentKey{
		{ID: "../../etc/passwd", Seq: 1, Fingerprint: fp.Key()},
		{ID: "a\x00b\xff", Seq: math.MaxUint64, Fingerprint: fp.Key()},
		{ID: "ключ / with spaces?&#", Seq: 0, Fingerprint: fp.Key()},
	}
	var got []domain.SegmentKey
	var path string
	f := &fake{missing: func(w http.ResponseWriter, r *http.Request) {
		path = r.URL.String()
		var req struct {
			Keys []json.RawMessage `json:"keys"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		for _, k := range req.Keys {
			got = append(got, readKey(t, k))
		}
		io.WriteString(w, `{"missing":[]}`)
	}}
	if _, err := f.start(t).Missing(ctx, keys); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, keys) {
		t.Errorf("got %+v", got)
	}
	if path != "/v1/missing" {
		t.Errorf("key leaked into the url: %q", path)
	}
}

func TestBadKeysNeverReachTheSidecar(t *testing.T) {
	fp := testFP()
	seg := testSegment(fp, 3, 1)
	for name, k := range map[string]domain.SegmentKey{
		"empty id":       {ID: "", Seq: 1, Fingerprint: fp.Key()},
		"no fingerprint": {ID: "a", Seq: 1},
	} {
		f := &fake{}
		c := f.start(t)
		if _, err := c.Encode(ctx, k, "x"); err == nil {
			t.Errorf("%s: encode accepted", name)
		}
		if _, err := c.Missing(ctx, []domain.SegmentKey{k}); err == nil {
			t.Errorf("%s: missing accepted", name)
		}
		if err := c.Load(ctx, k, seg); err == nil {
			t.Errorf("%s: load accepted", name)
		}
		if _, err := c.Generate(ctx, ports.GenerateRequest{Segments: []domain.SegmentKey{k}, Query: "q", MaxTokens: 4}); err == nil {
			t.Errorf("%s: generate accepted", name)
		}
		if n := f.calls.Load(); n != 0 {
			t.Errorf("%s: sidecar was called %d times", name, n)
		}
	}
}

func TestEncode(t *testing.T) {
	for _, tc := range []struct {
		name  string
		dtype byte
		opts  []Option
		wire  string
	}{
		{"float32", dtypeFloat32, nil, "float32"},
		{"float16", dtypeFloat16, []Option{WithFloat16()}, "float16"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			want := testSegment(testFP(), 3, 1)
			key := testKey("rec/1", testFP())
			var got struct {
				Key   json.RawMessage `json:"key"`
				Text  string          `json:"text"`
				DType string          `json:"dtype"`
			}
			f := &fake{encode: func(w http.ResponseWriter, r *http.Request) {
				json.NewDecoder(r.Body).Decode(&got)
				if r.Header.Get("Content-Type") != "application/json" {
					t.Errorf("content type %q", r.Header.Get("Content-Type"))
				}
				w.Write(frame(t, want, tc.dtype))
			}}
			seg, err := f.start(t, tc.opts...).Encode(ctx, key, "hello")
			if err != nil {
				t.Fatal(err)
			}
			if got.Text != "hello" || got.DType != tc.wire || readKey(t, got.Key) != key {
				t.Errorf("request was %+v", got)
			}
			// the test values are exact in float16 too
			if !reflect.DeepEqual(seg, want) {
				t.Errorf("segment differs:\n got %+v\nwant %+v", seg, want)
			}
			if err := seg.Validate(); err != nil {
				t.Error(err)
			}
		})
	}
}

func TestEncodeRejectsMalformedFrames(t *testing.T) {
	good := frame(t, testSegment(testFP(), 3, 1), dtypeFloat32)
	edit := func(fn func(b []byte) []byte) []byte { return fn(append([]byte(nil), good...)) }
	put := func(off int, v uint32) []byte {
		return edit(func(b []byte) []byte { binary.LittleEndian.PutUint32(b[off:], v); return b })
	}
	nan := edit(func(b []byte) []byte {
		binary.LittleEndian.PutUint32(b[len(b)-4:], math.Float32bits(float32(math.NaN())))
		return b
	})
	inf := edit(func(b []byte) []byte {
		binary.LittleEndian.PutUint32(b[headerSize:], math.Float32bits(float32(math.Inf(1))))
		return b
	})
	cases := map[string][]byte{
		"empty":          {},
		"short header":   good[:20],
		"bad magic":      edit(func(b []byte) []byte { copy(b, "NOPE"); return b }),
		"bad dtype":      edit(func(b []byte) []byte { b[4] = 9; return b }),
		"wrong layers":   put(8, 3),
		"wrong heads":    put(12, 1),
		"wrong dim":      put(16, 8),
		"zero tokens":    put(20, 0),
		"more tokens":    put(20, 4),
		"huge tokens":    put(20, math.MaxUint32),
		"huge base":      put(24, math.MaxUint32),
		"truncated":      good[:len(good)-1],
		"trailing bytes": append(append([]byte(nil), good...), 0),
		"nan":            nan,
		"inf":            inf,
		"json instead":   []byte(`{"text":"hi"}`),
	}
	for name, body := range cases {
		c := (&fake{encode: reply(body)}).start(t)
		_, err := c.Encode(ctx, testKey("a", testFP()), "x")
		if !errors.Is(err, ErrFrame) {
			t.Errorf("%s: got %v, want ErrFrame", name, err)
		}
	}
}

func TestEncodeBoundsTheReply(t *testing.T) {
	key := testKey("a", testFP())
	// 5 tokens when the adapter allows 4
	c := (&fake{encode: reply(frame(t, testSegment(testFP(), 5, 1), dtypeFloat32))}).start(t, WithMaxSegmentTokens(4))
	if _, err := c.Encode(ctx, key, "x"); !errors.Is(err, ErrTooLarge) {
		t.Errorf("declared length: got %v", err)
	}
	// no declared length: the read itself must stop
	endless := func(w http.ResponseWriter, r *http.Request) {
		w.(http.Flusher).Flush()
		chunk := make([]byte, 4096)
		for i := 0; i < 1024; i++ {
			if _, err := w.Write(chunk); err != nil {
				return
			}
		}
	}
	c = (&fake{encode: endless}).start(t, WithMaxSegmentTokens(4))
	if _, err := c.Encode(ctx, key, "x"); !errors.Is(err, ErrTooLarge) {
		t.Errorf("streamed: got %v", err)
	}
}

func TestEncodeWithAnotherModelsSegment(t *testing.T) {
	other := testFP()
	other.Revision = "r2"
	key := testKey("a", testFP())
	// The sidecar still reports the old fingerprint: the segment is foreign.
	c := (&fake{encode: reply(frame(t, testSegment(other, 3, 1), dtypeFloat32))}).start(t)
	if _, err := c.Encode(ctx, key, "x"); !errors.Is(err, domain.ErrFingerprint) {
		t.Errorf("got %v, want ErrFingerprint", err)
	}

	// The sidecar was restarted with another model after the adapter read
	// the first fingerprint: the segment comes back under the new one, and
	// the service's own comparison then rejects it.
	f := &fake{encode: reply(frame(t, testSegment(other, 3, 1), dtypeFloat32))}
	c = f.start(t)
	if _, err := c.Fingerprint(ctx); err != nil {
		t.Fatal(err)
	}
	f.reportAs(other)
	seg, err := c.Encode(ctx, key, "x")
	if err != nil {
		t.Fatal(err)
	}
	if seg.Fingerprint != other {
		t.Errorf("segment carries %+v", seg.Fingerprint)
	}
}

func TestMissing(t *testing.T) {
	fp := testFP()
	keys := []domain.SegmentKey{testKey("a", fp), testKey("b", fp), testKey("c", fp), testKey("a", fp)}
	f := &fake{missing: reply([]byte(`{"missing":[1,3]}`))}
	c := f.start(t)
	got, err := c.Missing(ctx, keys)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []domain.SegmentKey{keys[1], keys[3]}) {
		t.Errorf("got %v", got)
	}
	// nothing to ask about: no call
	before := f.calls.Load()
	if got, err := c.Missing(ctx, nil); err != nil || len(got) != 0 || f.calls.Load() != before {
		t.Errorf("empty input: %v, %v", got, err)
	}
	c = (&fake{missing: reply([]byte(`{"missing":[]}`))}).start(t)
	if got, err := c.Missing(ctx, keys); err != nil || len(got) != 0 {
		t.Errorf("none missing: %v, %v", got, err)
	}
}

func TestMissingRejectsBadReplies(t *testing.T) {
	keys := []domain.SegmentKey{testKey("a", testFP()), testKey("b", testFP())}
	for name, body := range map[string]string{
		"not json":     "nope",
		"no field":     `{}`,
		"null":         `{"missing":null}`,
		"out of range": `{"missing":[2]}`,
		"negative":     `{"missing":[-1]}`,
		"repeated":     `{"missing":[0,0]}`,
		"out of order": `{"missing":[1,0]}`,
		"wrong type":   `{"missing":["a"]}`,
		"oversized":    `{"missing":[` + strings.Repeat(" ", maxJSONResponse) + `]}`,
	} {
		c := (&fake{missing: reply([]byte(body))}).start(t)
		if got, err := c.Missing(ctx, keys); err == nil {
			t.Errorf("%s: accepted, got %v", name, got)
		}
	}
}

// parseLoad reads a load request the way the sidecar does.
func parseLoad(t *testing.T, r *http.Request) (domain.SegmentKey, []byte) {
	t.Helper()
	body, err := io.ReadAll(r.Body)
	if err != nil {
		t.Error(err)
	}
	if r.ContentLength != int64(len(body)) {
		t.Errorf("Content-Length %d, body %d", r.ContentLength, len(body))
	}
	if len(body) < 8 || string(body[:4]) != loadMagic {
		t.Fatalf("bad envelope %q", body[:min(8, len(body))])
	}
	n := int(binary.LittleEndian.Uint32(body[4:]))
	var head struct {
		Key json.RawMessage `json:"key"`
	}
	if err := json.Unmarshal(body[8:8+n], &head); err != nil {
		t.Fatal(err)
	}
	return readKey(t, head.Key), body[8+n:]
}

func TestLoad(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []Option
	}{{"float32", nil}, {"float16", []Option{WithFloat16()}}} {
		t.Run(tc.name, func(t *testing.T) {
			fp := testFP()
			seg := testSegment(fp, 5, 2)
			key := testKey("rec-1", fp)
			f := &fake{load: func(w http.ResponseWriter, r *http.Request) {
				k, rest := parseLoad(t, r)
				if k != key {
					t.Errorf("key %+v", k)
				}
				got, err := readSegment(rest, fp, 16)
				if err != nil || !reflect.DeepEqual(got, seg) {
					t.Errorf("segment did not survive: %v", err)
				}
				io.WriteString(w, `{"held":true}`)
			}}
			if err := f.start(t, tc.opts...).Load(ctx, key, seg); err != nil {
				t.Fatal(err)
			}
			if f.calls.Load() != 1 {
				t.Errorf("%d calls", f.calls.Load())
			}
		})
	}
}

func TestLoadRefusesBadSegmentsWithoutCalling(t *testing.T) {
	fp := testFP()
	other := fp
	other.Model = "m2"
	short := testSegment(fp, 3, 1)
	short.Layers = short.Layers[:1]
	nan := testSegment(fp, 3, 1)
	nan.Layers[1].V[2] = float32(math.NaN())
	inf := testSegment(fp, 3, 1)
	inf.Layers[0].K[0] = float32(math.Inf(-1))
	big := testSegment(fp, 3, 1)
	big.Layers[0].K[0] = 1e9
	noDType := testSegment(fp, 3, 1)
	noDType.Fingerprint.DType = ""
	cases := []struct {
		name string
		key  domain.SegmentKey
		seg  domain.Segment
		opts []Option
		is   error
	}{
		{"another model's segment", testKey("a", fp), testSegment(other, 3, 1), nil, domain.ErrFingerprint},
		{"another model's key", testKey("a", other), testSegment(fp, 3, 1), nil, domain.ErrFingerprint},
		{"missing layer", testKey("a", fp), short, nil, nil},
		{"invalid fingerprint", testKey("a", fp), noDType, nil, nil},
		{"nan", testKey("a", fp), nan, nil, nil},
		{"inf", testKey("a", fp), inf, nil, nil},
		{"float16 overflow", testKey("a", fp), big, []Option{WithFloat16()}, nil},
		{"over the request limit", testKey("a", fp), testSegment(fp, 3, 1), []Option{WithMaxRequestBytes(300)}, ErrTooLarge},
	}
	for _, tc := range cases {
		f := &fake{load: reply([]byte(`{"held":true}`))}
		err := f.start(t, tc.opts...).Load(ctx, tc.key, tc.seg)
		if err == nil || (tc.is != nil && !errors.Is(err, tc.is)) {
			t.Errorf("%s: got %v", tc.name, err)
		}
		if n := f.calls.Load(); n != 0 {
			t.Errorf("%s: sidecar was called %d times", tc.name, n)
		}
	}
}

const genReply = `{"text":"4200","context_tokens":74,"first_token_ns":11,"total_ns":22,"mode":"segments"}`

func TestGenerateWithSegmentKeys(t *testing.T) {
	fp := testFP()
	keys := []domain.SegmentKey{testKey("b", fp), testKey("a", fp)}
	var raw map[string]json.RawMessage
	f := &fake{generate: func(w http.ResponseWriter, r *http.Request) {
		json.NewDecoder(r.Body).Decode(&raw)
		io.WriteString(w, genReply)
	}}
	out, err := f.start(t).Generate(ctx, ports.GenerateRequest{Segments: keys, Query: "q?", MaxTokens: 8})
	if err != nil {
		t.Fatal(err)
	}
	if want := (ports.Generation{Text: "4200", ContextTokens: 74, FirstTokenNS: 11, TotalNS: 22}); out != want {
		t.Errorf("got %+v", out)
	}
	if string(raw["query"]) != `"q?"` || string(raw["max_tokens"]) != "8" {
		t.Errorf("request %s", raw)
	}
	if _, ok := raw["texts"]; ok {
		t.Error("texts sent with segments")
	}
	var sent []json.RawMessage
	json.Unmarshal(raw["segments"], &sent)
	if len(sent) != 2 || readKey(t, sent[0]) != keys[0] || readKey(t, sent[1]) != keys[1] {
		t.Errorf("segments %s", raw["segments"])
	}
}

func TestGenerateWithTextsAndWithNothing(t *testing.T) {
	var raw map[string]json.RawMessage
	f := &fake{generate: func(w http.ResponseWriter, r *http.Request) {
		raw = nil
		json.NewDecoder(r.Body).Decode(&raw)
		io.WriteString(w, genReply)
	}}
	c := f.start(t)
	if _, err := c.Generate(ctx, ports.GenerateRequest{Texts: []string{"a", "b"}, Query: "q", MaxTokens: 4}); err != nil {
		t.Fatal(err)
	}
	if string(raw["texts"]) != `["a","b"]` {
		t.Errorf("texts %s", raw["texts"])
	}
	if _, ok := raw["segments"]; ok {
		t.Error("segments sent with texts")
	}
	// no records at all: an empty segment list, never a null
	if _, err := c.Generate(ctx, ports.GenerateRequest{Query: "q", MaxTokens: 4}); err != nil {
		t.Fatal(err)
	}
	if string(raw["segments"]) != `[]` {
		t.Errorf("segments %s", raw["segments"])
	}
	if _, ok := raw["texts"]; ok {
		t.Error("texts sent with no records")
	}
}

func TestGenerateRejectsBadRequestsWithoutCalling(t *testing.T) {
	key := testKey("a", testFP())
	cases := []struct {
		name string
		req  ports.GenerateRequest
		opts []Option
		is   error
	}{
		{"both", ports.GenerateRequest{Segments: []domain.SegmentKey{key}, Texts: []string{"a"}, Query: "q", MaxTokens: 4}, nil, nil},
		{"no query", ports.GenerateRequest{Texts: []string{"a"}, MaxTokens: 4}, nil, nil},
		{"no max tokens", ports.GenerateRequest{Texts: []string{"a"}, Query: "q"}, nil, nil},
		{"negative max tokens", ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: -1}, nil, nil},
		{"texts over the limit", ports.GenerateRequest{Texts: []string{strings.Repeat("a", 700)}, Query: "q", MaxTokens: 4},
			[]Option{WithMaxRequestBytes(600)}, ErrTooLarge},
	}
	for _, tc := range cases {
		f := &fake{generate: reply([]byte(genReply))}
		_, err := f.start(t, tc.opts...).Generate(ctx, tc.req)
		if err == nil || (tc.is != nil && !errors.Is(err, tc.is)) {
			t.Errorf("%s: got %v", tc.name, err)
		}
		if n := f.calls.Load(); n != 0 {
			t.Errorf("%s: sidecar was called %d times", tc.name, n)
		}
	}
}

// Three statuses map to three core errors, and nothing else does.
func TestStatusesMapToCoreErrors(t *testing.T) {
	core := []error{domain.ErrFingerprint, domain.ErrNotLoaded, domain.ErrContextSize}
	cases := []struct {
		status int
		code   string
		want   error
	}{
		{409, "fingerprint_mismatch", domain.ErrFingerprint},
		{410, "not_loaded", domain.ErrNotLoaded},
		{422, "context_size", domain.ErrContextSize},
		{400, "bad_request", nil},
		{404, "not_found", nil},
		{413, "too_large", nil},
		{500, "internal", nil},
	}
	fp := testFP()
	key := testKey("a", fp)
	for _, tc := range cases {
		h := sidecarError(tc.status, tc.code, "detail here")
		c := (&fake{encode: h, missing: h, load: h, generate: h}).start(t)
		calls := map[string]func() error{
			"encode":  func() error { _, err := c.Encode(ctx, key, "x"); return err },
			"missing": func() error { _, err := c.Missing(ctx, []domain.SegmentKey{key}); return err },
			"load":    func() error { return c.Load(ctx, key, testSegment(fp, 3, 1)) },
			"generate segments": func() error {
				_, err := c.Generate(ctx, ports.GenerateRequest{Segments: []domain.SegmentKey{key}, Query: "q", MaxTokens: 4})
				return err
			},
			"generate texts": func() error {
				_, err := c.Generate(ctx, ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: 4})
				return err
			},
		}
		for name, call := range calls {
			err := call()
			var se *Error
			if !errors.As(err, &se) || se.Status != tc.status || se.Code != tc.code || !strings.Contains(se.Message, "detail here") {
				t.Errorf("%s %d: sidecar detail lost: %v", name, tc.status, err)
			}
			for _, ce := range core {
				if errors.Is(err, ce) != (ce == tc.want) {
					t.Errorf("%s %d: errors.Is(%v) = %v", name, tc.status, ce, errors.Is(err, ce))
				}
			}
		}
	}
}

func TestReplyThatIsNotASidecarError(t *testing.T) {
	c := (&fake{generate: func(w http.ResponseWriter, _ *http.Request) { http.Error(w, "<html>", 502) }}).start(t)
	_, err := c.Generate(ctx, ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: 4})
	var se *Error
	if !errors.As(err, &se) || se.Status != 502 || se.Code != "unknown" {
		t.Errorf("got %v", err)
	}
}

func TestGenerateRejectsBadReplies(t *testing.T) {
	cases := map[string][]byte{
		"not json":   []byte("EGS1"),
		"no text":    []byte(`{"context_tokens":3}`),
		"wrong type": []byte(`{"text":5}`),
		"oversized":  bytes.Repeat([]byte("x"), maxJSONResponse+1),
	}
	for name, body := range cases {
		c := (&fake{generate: reply(body)}).start(t)
		if _, err := c.Generate(ctx, ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: 4}); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// every call the port has, against whatever sidecar c points at
func allCalls(c *Client) map[string]func(context.Context) error {
	fp := testFP()
	key := testKey("a", fp)
	return map[string]func(context.Context) error{
		"health":      func(ctx context.Context) error { return c.Health(ctx) },
		"fingerprint": func(ctx context.Context) error { _, err := c.Fingerprint(ctx); return err },
		"encode":      func(ctx context.Context) error { _, err := c.Encode(ctx, key, "x"); return err },
		"missing": func(ctx context.Context) error {
			_, err := c.Missing(ctx, []domain.SegmentKey{key})
			return err
		},
		"load": func(ctx context.Context) error { return c.Load(ctx, key, testSegment(fp, 3, 1)) },
		"generate texts": func(ctx context.Context) error {
			_, err := c.Generate(ctx, ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: 4})
			return err
		},
		"generate segments": func(ctx context.Context) error {
			_, err := c.Generate(ctx, ports.GenerateRequest{Segments: []domain.SegmentKey{key}, Query: "q", MaxTokens: 4})
			return err
		},
	}
}

func TestSidecarDown(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close()
	c, err := New(url)
	if err != nil {
		t.Fatal(err)
	}
	for name, call := range allCalls(c) {
		err := call(ctx)
		if !errors.Is(err, ErrUnavailable) {
			t.Errorf("%s: got %v, want ErrUnavailable", name, err)
		} else if !strings.Contains(err.Error(), url) || !strings.Contains(err.Error(), "make runtime") {
			t.Errorf("%s: error does not say where or what to do: %v", name, err)
		}
	}
}

// hang reads the request and then never answers until the caller is gone.
func hang(t *testing.T) http.HandlerFunc {
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	return func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}
}

func TestSlowSidecarTimesOut(t *testing.T) {
	short := WithTimeouts(50*time.Millisecond, 50*time.Millisecond, 50*time.Millisecond)
	start := time.Now()
	h := hang(t)
	c := (&fake{fingerprint: h, missing: h, load: h, generate: h}).start(t, short)
	for name, call := range allCalls(c) {
		if name == "health" || name == "encode" {
			continue
		}
		if err := call(ctx); !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("%s: got %v", name, err)
		}
	}
	// encode needs a fingerprint first; give it one, then stall the encode
	c = (&fake{encode: hang(t)}).start(t, short)
	if _, err := c.Encode(ctx, testKey("a", testFP()), "x"); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("encode: got %v", err)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("took %v", d)
	}
}

func TestSidecarThatStallsMidReplyTimesOut(t *testing.T) {
	release := make(chan struct{})
	stall := func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Length", "100")
		w.Write([]byte(`{"text":`))
		w.(http.Flusher).Flush()
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}
	c := (&fake{generate: stall}).start(t, WithTimeouts(0, 0, 50*time.Millisecond))
	t.Cleanup(func() { close(release) }) // after start, so it runs before the server closes
	_, err := c.Generate(ctx, ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: 4})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("got %v", err)
	}
}

func TestCallerCancellationStopsTheCall(t *testing.T) {
	started := make(chan struct{})
	gone := make(chan struct{})
	f := &fake{generate: func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		close(started)
		<-r.Context().Done() // the sidecar sees the closed connection
		close(gone)
	}}
	c := f.start(t)
	cctx, cancel := context.WithCancel(ctx)
	go func() { <-started; cancel() }()
	_, err := c.Generate(cctx, ports.GenerateRequest{Segments: []domain.SegmentKey{testKey("a", testFP())}, Query: "q", MaxTokens: 4})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
	select {
	case <-gone:
	case <-time.After(5 * time.Second):
		t.Error("the sidecar never saw the connection close")
	}
}

func TestAlreadyCancelledContextMakesNoCall(t *testing.T) {
	f := &fake{}
	c := f.start(t)
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	for name, call := range allCalls(c) {
		if err := call(cctx); !errors.Is(err, context.Canceled) {
			t.Errorf("%s: got %v", name, err)
		}
	}
	if n := f.calls.Load(); n != 0 {
		t.Errorf("sidecar was called %d times", n)
	}
}
