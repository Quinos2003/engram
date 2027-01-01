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
	"net"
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

// testPrefix is the fake sidecar's prefix length.
const testPrefix = 15

func testSegment(fp domain.Fingerprint, tokens int, seed float32) domain.Segment {
	n := fp.KVHeads * tokens * fp.HeadDim
	seg := domain.Segment{Fingerprint: fp, Tokens: tokens, BasePos: testPrefix}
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
		"prefix": fp.Prefix, "dtype": fp.DType, "positions": fp.Positions, "layers": fp.Layers, "kv_heads": fp.KVHeads, "head_dim": fp.HeadDim, "key": fp.Key(), "prefix_tokens": testPrefix}
}

// fake is a stand-in sidecar. Each field replaces one endpoint.
type fake struct {
	fingerprint http.HandlerFunc
	encode      http.HandlerFunc
	missing     http.HandlerFunc
	load        http.HandlerFunc
	drop        http.HandlerFunc
	generate    http.HandlerFunc
	calls       atomic.Int64 // every call except fingerprint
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
			if path != "/v1/fingerprint" {
				f.calls.Add(1)
			}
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
	route(http.MethodPost, "/v1/drop", &f.drop)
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
	noPrefix := fpJSON(testFP())
	delete(noPrefix, "prefix_tokens")
	zeroPrefix := fpJSON(testFP())
	zeroPrefix["prefix_tokens"] = 0
	noModel := fpJSON(testFP())
	noModel["model"] = ""
	noHeads := fpJSON(testFP())
	noHeads["kv_heads"] = 0
	noDim := fpJSON(testFP())
	noDim["head_dim"] = -4
	enc := func(v any) []byte { b, _ := json.Marshal(v); return b }
	cases := map[string][]byte{
		"not json":      []byte("<html>"),
		"wrong key":     enc(wrongKey),
		"empty field":   enc(empty),
		"zero layers":   enc(noLayers),
		"no dtype":      enc(noDType),
		"no positions":  enc(noPositions),
		"no prefix len": enc(noPrefix),
		"zero prefix":   enc(zeroPrefix),
		"no model":      enc(noModel),
		"zero heads":    enc(noHeads),
		"negative dim":  enc(noDim),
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
		if err := c.Drop(ctx, []domain.SegmentKey{testKey("ok", fp), k}); err == nil {
			t.Errorf("%s: drop accepted", name)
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
		"base before":    put(24, testPrefix-1),
		"base after":     put(24, testPrefix+1),
		"base zero":      put(24, 0),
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

// dropNote is a drop endpoint that records the keys it was asked to forget.
func dropNote(t *testing.T, got *[]domain.SegmentKey, mu *sync.Mutex) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Keys []json.RawMessage `json:"keys"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		for _, k := range req.Keys {
			*got = append(*got, readKey(t, k))
		}
		mu.Unlock()
		io.WriteString(w, `{"dropped":1}`)
	}
}

// The sidecar keeps a segment before it replies. When the reply cannot be
// returned to the caller, the caller cannot store the segment, so the
// adapter must make the sidecar forget it.
func TestEncodeDropsASegmentItCouldNotReturn(t *testing.T) {
	fp := testFP()
	key := testKey("a", fp)
	good := frame(t, testSegment(fp, 3, 1), dtypeFloat32)
	other := fp
	other.Model = "other"
	cases := map[string]struct {
		encode http.HandlerFunc
		opts   []Option
		want   error
	}{
		"malformed frame":  {reply(good[:len(good)-1]), nil, ErrFrame},
		"over the limit":   {reply(frame(t, testSegment(fp, 5, 1), dtypeFloat32)), []Option{WithMaxSegmentTokens(4)}, ErrTooLarge},
		"another model":    {reply(frame(t, testSegment(other, 3, 1), dtypeFloat32)), nil, domain.ErrFingerprint},
		"no reply in time": {nil, []Option{WithTimeouts(0, 50*time.Millisecond, 0)}, context.DeadlineExceeded},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			var dropped []domain.SegmentKey
			var mu sync.Mutex
			if tc.encode == nil {
				tc.encode = hang(t)
			}
			c := (&fake{encode: tc.encode, drop: dropNote(t, &dropped, &mu)}).start(t, tc.opts...)
			_, err := c.Encode(ctx, key, "x")
			if !errors.Is(err, tc.want) {
				t.Fatalf("got %v, want %v", err, tc.want)
			}
			if strings.Contains(err.Error(), "may still hold") {
				t.Errorf("a drop that worked is reported as failed: %v", err)
			}
			mu.Lock()
			defer mu.Unlock()
			if !reflect.DeepEqual(dropped, []domain.SegmentKey{key}) {
				t.Errorf("dropped %v, want %v", dropped, key)
			}
		})
	}
}

func TestEncodeReportsADropThatFailed(t *testing.T) {
	good := frame(t, testSegment(testFP(), 3, 1), dtypeFloat32)
	c := (&fake{encode: reply(good[:20]), drop: sidecarError(500, "internal", "drop broke")}).start(t)
	_, err := c.Encode(ctx, testKey("a", testFP()), "x")
	var se *Error
	if !errors.Is(err, ErrFrame) || !errors.As(err, &se) || se.Status != 500 || !strings.Contains(err.Error(), "may still hold") {
		t.Fatalf("got %v, want the frame error and the drop error", err)
	}
}

// A request the sidecar refused, or that never reached it, left nothing
// behind, so there is nothing to drop.
func TestEncodeThatWasRefusedDropsNothing(t *testing.T) {
	key := testKey("a", testFP())
	refusals := map[string]http.HandlerFunc{
		"bad request": sidecarError(400, "bad_request", "no"),
		"mismatch":    sidecarError(409, "fingerprint_mismatch", "no"),
		"too large":   sidecarError(413, "too_large", "no"),
		"internal":    sidecarError(500, "internal", "no"),
		"rejected": func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusNotAcceptable)
			io.WriteString(w, `{"error":{"code":"text_rejected","message":"no","rejected":[{"index":-1,"reason":"control_token"}]}}`)
		},
	}
	for name, h := range refusals {
		var drops atomic.Int64
		f := &fake{encode: h, drop: func(w http.ResponseWriter, _ *http.Request) {
			drops.Add(1)
			io.WriteString(w, `{"dropped":0}`)
		}}
		if _, err := f.start(t).Encode(ctx, key, "x"); err == nil {
			t.Errorf("%s: encode succeeded", name)
		}
		if n := drops.Load(); n != 0 {
			t.Errorf("%s: dropped %d times", name, n)
		}
	}
}

// The sidecar answered the encode with a segment of another fingerprint, so
// the adapter asks for the fingerprint again. If that fails, the segment
// was still built and kept, and nothing of it reaches the caller.
func TestEncodeDropsWhenTheFingerprintRefreshFails(t *testing.T) {
	fp := testFP()
	key := testKey("a", fp)
	other := fp
	other.Model = "other"
	var dropped []domain.SegmentKey
	var mu sync.Mutex
	f := &fake{encode: reply(frame(t, testSegment(other, 3, 1), dtypeFloat32)), drop: dropNote(t, &dropped, &mu)}
	c := f.start(t)
	if _, err := c.Fingerprint(ctx); err != nil {
		t.Fatal(err)
	}
	f.mu.Lock()
	f.fingerprint = sidecarError(500, "internal", "fingerprint broke")
	f.mu.Unlock()
	_, err := c.Encode(ctx, key, "x")
	var se *Error
	if !errors.As(err, &se) || se.Status != 500 || !strings.Contains(se.Message, "fingerprint broke") {
		t.Fatalf("got %v, want the refresh failure", err)
	}
	if strings.Contains(err.Error(), "may still hold") {
		t.Errorf("a drop that worked is reported as failed: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if !reflect.DeepEqual(dropped, []domain.SegmentKey{key}) {
		t.Errorf("dropped %v, want %v", dropped, key)
	}
}

// refuseDial fails every request to one path the way a dial to a sidecar
// that is not running fails, and records every path asked for.
type refuseDial struct {
	path string
	mu   sync.Mutex
	seen []string
}

func (r *refuseDial) RoundTrip(req *http.Request) (*http.Response, error) {
	r.mu.Lock()
	r.seen = append(r.seen, req.URL.Path)
	r.mu.Unlock()
	if req.URL.Path == r.path {
		return nil, &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("connection refused")}
	}
	return http.DefaultTransport.RoundTrip(req)
}

// An encode that never reached the sidecar left nothing there. A drop
// would only fail the same way and bury the real error.
func TestEncodeThatCouldNotDialDropsNothing(t *testing.T) {
	rt := &refuseDial{path: "/v1/encode"}
	c := (&fake{}).start(t, WithHTTPClient(&http.Client{Transport: rt}))
	if _, err := c.Fingerprint(ctx); err != nil {
		t.Fatal(err)
	}
	_, err := c.Encode(ctx, testKey("a", testFP()), "x")
	if !errors.Is(err, ErrUnavailable) || strings.Contains(err.Error(), "may still hold") {
		t.Fatalf("got %v, want only ErrUnavailable", err)
	}
	rt.mu.Lock()
	defer rt.mu.Unlock()
	if !reflect.DeepEqual(rt.seen, []string{"/v1/fingerprint", "/v1/encode"}) {
		t.Errorf("requests were %v, want no drop", rt.seen)
	}
}

// A caller that gives up mid-encode still has the segment dropped: the drop
// does not run under the cancelled context.
func TestCancelledEncodeStillDrops(t *testing.T) {
	key := testKey("a", testFP())
	started := make(chan struct{})
	var dropped []domain.SegmentKey
	var mu sync.Mutex
	f := &fake{drop: dropNote(t, &dropped, &mu)}
	f.encode = func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		close(started)
		<-r.Context().Done()
	}
	c := f.start(t)
	cctx, cancel := context.WithCancel(ctx)
	go func() { <-started; cancel() }()
	_, err := c.Encode(cctx, key, "x")
	if !errors.Is(err, context.Canceled) || strings.Contains(err.Error(), "may still hold") {
		t.Fatalf("got %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if !reflect.DeepEqual(dropped, []domain.SegmentKey{key}) {
		t.Errorf("dropped %v", dropped)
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

func TestDrop(t *testing.T) {
	fp := testFP()
	keys := []domain.SegmentKey{
		testKey("a", fp),
		{ID: "../b\x00\xff", Seq: math.MaxUint64, Fingerprint: fp.Key()},
	}
	var got []domain.SegmentKey
	var path, ctype string
	f := &fake{drop: func(w http.ResponseWriter, r *http.Request) {
		path, ctype = r.URL.String(), r.Header.Get("Content-Type")
		var req struct {
			Keys []json.RawMessage `json:"keys"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		for _, k := range req.Keys {
			got = append(got, readKey(t, k))
		}
		io.WriteString(w, `{"dropped":1}`)
	}}
	c := f.start(t)
	if err := c.Drop(ctx, keys); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, keys) {
		t.Errorf("sidecar was asked to drop %+v", got)
	}
	if path != "/v1/drop" || ctype != "application/json" {
		t.Errorf("path %q content type %q", path, ctype)
	}
	// nothing to drop: no call
	before := f.calls.Load()
	if err := c.Drop(ctx, nil); err != nil || f.calls.Load() != before {
		t.Errorf("empty input: %v, calls %d", err, f.calls.Load()-before)
	}
	// a key the sidecar did not hold is not an error
	c = (&fake{drop: reply([]byte(`{"dropped":0}`))}).start(t)
	if err := c.Drop(ctx, keys); err != nil {
		t.Errorf("nothing held: %v", err)
	}
}

// A reply that is not the drop reply cannot be taken to mean the keys are
// gone.
func TestDropRejectsBadReplies(t *testing.T) {
	keys := []domain.SegmentKey{testKey("a", testFP()), testKey("b", testFP())}
	for name, body := range map[string]string{
		"not json":   "nope",
		"empty":      "",
		"no field":   `{}`,
		"null":       `{"dropped":null}`,
		"negative":   `{"dropped":-1}`,
		"too many":   `{"dropped":3}`,
		"wrong type": `{"dropped":"2"}`,
		"html":       "<html>ok</html>",
		"oversized":  `{"dropped":` + strings.Repeat(" ", maxJSONResponse) + `1}`,
	} {
		c := (&fake{drop: reply([]byte(body))}).start(t)
		if err := c.Drop(ctx, keys); err == nil {
			t.Errorf("%s: accepted", name)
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
				got, err := readSegment(rest, fp, 16, testPrefix)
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

// Three statuses map to three core errors by status alone. A 406 only
// becomes a rejection with a usable list (see TestRejections).
func TestStatusesMapToCoreErrors(t *testing.T) {
	core := []error{domain.ErrFingerprint, domain.ErrNotLoaded, domain.ErrContextSize, domain.ErrRejected}
	cases := []struct {
		status int
		code   string
		want   error
	}{
		{409, "fingerprint_mismatch", domain.ErrFingerprint},
		{410, "not_loaded", domain.ErrNotLoaded},
		{422, "context_size", domain.ErrContextSize},
		{400, "bad_request", nil},
		{401, "unauthorized", nil},
		{403, "forbidden", nil},
		{404, "not_found", nil},
		{406, "text_rejected", nil}, // no list of rejected texts: not a rejection
		{415, "unsupported_media_type", nil},
		{503, "busy", nil},
		{413, "too_large", nil},
		{500, "internal", nil},
	}
	fp := testFP()
	key := testKey("a", fp)
	for _, tc := range cases {
		h := sidecarError(tc.status, tc.code, "detail here")
		c := (&fake{encode: h, missing: h, load: h, drop: h, generate: h}).start(t)
		calls := map[string]func() error{
			"drop":    func() error { return c.Drop(ctx, []domain.SegmentKey{key}) },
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
		"drop": func(ctx context.Context) error { return c.Drop(ctx, []domain.SegmentKey{key}) },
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
	c := (&fake{fingerprint: h, missing: h, load: h, drop: h, generate: h}).start(t, short)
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

func rejection(items string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusNotAcceptable)
		io.WriteString(w, `{"error":{"code":"text_rejected","message":"refused","rejected":`+items+`}}`)
	}
}

func TestRejections(t *testing.T) {
	key := testKey("a", testFP())
	texts := ports.GenerateRequest{Texts: []string{"a", "b", "c", "d"}, Query: "q", MaxTokens: 4}
	segs := ports.GenerateRequest{Segments: []domain.SegmentKey{key}, Query: "q", MaxTokens: 4}
	item := func(i int, r string) domain.Rejection { return domain.Rejection{Index: i, Reason: r} }
	cases := []struct {
		name  string
		items string
		req   *ports.GenerateRequest // nil means Encode
		want  []domain.Rejection     // nil means it must not be a rejection
	}{
		{"encode", `[{"index":-1,"reason":"control_token"}]`, nil, []domain.Rejection{item(-1, "control_token")}},
		{"encode with a text index", `[{"index":0,"reason":"control_token"}]`, nil, nil},
		{"every refused text", `[{"index":1,"reason":"control_token"},{"index":3,"reason":"too_many_tokens"}]`, &texts,
			[]domain.Rejection{item(1, "control_token"), item(3, "too_many_tokens")}},
		{"query and a text", `[{"index":-1,"reason":"too_many_bytes"},{"index":0,"reason":"invalid_text"}]`, &texts,
			[]domain.Rejection{item(-1, "too_many_bytes"), item(0, "invalid_text")}},
		{"query of a segment request", `[{"index":-1,"reason":"control_token"}]`, &segs, []domain.Rejection{item(-1, "control_token")}},
		{"text index on a segment request", `[{"index":0,"reason":"control_token"}]`, &segs, nil},
		{"index past the texts", `[{"index":4,"reason":"control_token"}]`, &texts, nil},
		{"index below minus one", `[{"index":-2,"reason":"control_token"}]`, &texts, nil},
		{"repeated index", `[{"index":1,"reason":"x"},{"index":1,"reason":"y"}]`, &texts, nil},
		{"out of order", `[{"index":2,"reason":"x"},{"index":1,"reason":"y"}]`, &texts, nil},
		{"empty list", `[]`, &texts, nil},
		{"null list", `null`, &texts, nil},
		{"no index", `[{"reason":"x"}]`, &texts, nil},
		{"no reason", `[{"index":1}]`, &texts, nil},
		{"wrong type", `[{"index":"1","reason":"x"}]`, &texts, nil},
	}
	for _, tc := range cases {
		h := rejection(tc.items)
		c := (&fake{encode: h, generate: h}).start(t)
		var err error
		if tc.req == nil {
			_, err = c.Encode(ctx, key, "x")
		} else {
			_, err = c.Generate(ctx, *tc.req)
		}
		var rej *domain.RejectedError
		if tc.want == nil {
			if err == nil || errors.As(err, &rej) || errors.Is(err, domain.ErrRejected) {
				t.Errorf("%s: got %v, want a plain error", tc.name, err)
			}
			continue
		}
		if !errors.As(err, &rej) || !errors.Is(err, domain.ErrRejected) || !reflect.DeepEqual(rej.Items, tc.want) {
			t.Errorf("%s: got %v", tc.name, err)
		}
	}
}

// Text that is not valid UTF-8 never leaves the process: JSON would replace
// the bad bytes and the sidecar would encode different text.
func TestInvalidUTF8IsRejectedLocally(t *testing.T) {
	f := &fake{encode: reply(nil), generate: reply([]byte(genReply))}
	c := f.start(t)
	key := testKey("a", testFP())
	var rej *domain.RejectedError
	_, err := c.Encode(ctx, key, "bad \xff byte")
	if !errors.As(err, &rej) || !reflect.DeepEqual(rej.Items, []domain.Rejection{{Index: -1, Reason: "invalid_text"}}) {
		t.Errorf("encode: got %v", err)
	}
	_, err = c.Generate(ctx, ports.GenerateRequest{Texts: []string{"ok", "\xc3", "fine", "\xed\xa0\x80"}, Query: "q", MaxTokens: 4})
	if !errors.As(err, &rej) || !reflect.DeepEqual(rej.Items, []domain.Rejection{{Index: 1, Reason: "invalid_text"}, {Index: 3, Reason: "invalid_text"}}) {
		t.Errorf("texts: got %v", err)
	}
	_, err = c.Generate(ctx, ports.GenerateRequest{Texts: []string{"ok"}, Query: "q\xff", MaxTokens: 4})
	if !errors.As(err, &rej) || !reflect.DeepEqual(rej.Items, []domain.Rejection{{Index: -1, Reason: "invalid_text"}}) {
		t.Errorf("query: got %v", err)
	}
	if n := f.calls.Load(); n != 0 {
		t.Errorf("sidecar was called %d times", n)
	}
}

func TestTokenIsSentOnEveryCallAndNeverInErrors(t *testing.T) {
	const token = "0123456789abcdef-test-only"
	var seen []string
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen = append(seen, r.URL.Path+" "+r.Header.Get("Authorization"))
		mu.Unlock()
		if r.URL.Path == "/v1/fingerprint" {
			json.NewEncoder(w).Encode(fpJSON(testFP()))
			return
		}
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusUnauthorized)
		io.WriteString(w, `{"error":{"code":"unauthorized","message":"missing or wrong bearer token"}}`)
	}))
	t.Cleanup(srv.Close)
	c, err := New(srv.URL, WithToken(token))
	if err != nil {
		t.Fatal(err)
	}
	for name, call := range allCalls(c) {
		err := call(ctx)
		if name == "fingerprint" {
			continue
		}
		var se *Error
		if !errors.As(err, &se) || se.Status != 401 {
			t.Errorf("%s: got %v", name, err)
		}
		if err != nil && strings.Contains(err.Error(), token) {
			t.Errorf("%s: token leaked into the error", name)
		}
	}
	paths := map[string]bool{}
	for _, s := range seen {
		path, auth, _ := strings.Cut(s, " ")
		paths[path] = true
		if auth != "Bearer "+token {
			t.Errorf("%s was sent %q", path, auth)
		}
	}
	for _, p := range []string{"/healthz", "/v1/fingerprint", "/v1/encode", "/v1/missing", "/v1/load", "/v1/generate"} {
		if !paths[p] {
			t.Errorf("%s was never called", p)
		}
	}
	// without a token no header is sent, and a line break cannot smuggle one in
	seen = nil
	c, _ = New(srv.URL)
	c.Health(ctx)
	if len(seen) != 1 || seen[0] != "/healthz " {
		t.Errorf("without a token: %q", seen)
	}
	if _, err := New(srv.URL, WithToken("a\r\nX-Evil: 1")); err == nil {
		t.Error("token with a line break accepted")
	}
}

func TestRequestsCarryTheExactContentTypes(t *testing.T) {
	got := map[string]string{}
	var mu sync.Mutex
	note := func(body string) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			mu.Lock()
			got[r.URL.Path] = r.Header.Get("Content-Type")
			if r.Header.Get("Origin") != "" {
				t.Errorf("%s carried an Origin header", r.URL.Path)
			}
			mu.Unlock()
			io.WriteString(w, body)
		}
	}
	enc := func(w http.ResponseWriter, r *http.Request) {
		note("")(w, r)
		w.Write(frame(t, testSegment(testFP(), 3, 1), dtypeFloat32))
	}
	c := (&fake{encode: enc, missing: note(`{"missing":[]}`), load: note(`{}`), drop: note(`{"dropped":1}`), generate: note(genReply)}).start(t)
	for name, call := range allCalls(c) {
		if err := call(ctx); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	want := map[string]string{"/v1/encode": "application/json", "/v1/missing": "application/json",
		"/v1/drop": "application/json", "/v1/generate": "application/json", "/v1/load": "application/vnd.engram.load"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("got %v", got)
	}
}

func TestRedirectsAreRefused(t *testing.T) {
	var elsewhere atomic.Int64
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		elsewhere.Add(1)
		json.NewEncoder(w).Encode(fpJSON(testFP()))
	}))
	t.Cleanup(other.Close)
	for _, status := range []int{301, 302, 303, 307, 308} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			http.Redirect(w, r, other.URL+r.URL.Path, status)
		}))
		t.Cleanup(srv.Close)
		// a caller's client that would follow redirects is overridden too
		for _, opts := range [][]Option{{WithToken("0123456789abcdef")}, {WithToken("0123456789abcdef"), WithHTTPClient(&http.Client{})}} {
			c, err := New(srv.URL, opts...)
			if err != nil {
				t.Fatal(err)
			}
			for name, call := range allCalls(c) {
				err := call(ctx)
				var se *Error
				if !errors.As(err, &se) || se.Status != status {
					t.Errorf("%d %s: got %v", status, name, err)
				}
			}
		}
	}
	if n := elsewhere.Load(); n != 0 {
		t.Errorf("the redirect target was called %d times", n)
	}
}

func TestLoadChecksTheBasePosition(t *testing.T) {
	fp := testFP()
	for _, base := range []int{0, testPrefix - 1, testPrefix + 1, 4000} {
		seg := testSegment(fp, 3, 1)
		seg.BasePos = base
		f := &fake{load: reply([]byte(`{"held":true}`))}
		if err := f.start(t).Load(ctx, testKey("a", fp), seg); err == nil || !strings.Contains(err.Error(), "prefix ends at 15") {
			t.Errorf("base %d: got %v", base, err)
		}
		if n := f.calls.Load(); n != 0 {
			t.Errorf("base %d: sidecar was called %d times", base, n)
		}
	}
}

func TestLoadOfAModelTheSidecarDoesNotRun(t *testing.T) {
	other := testFP()
	other.Model = "m2"
	f := &fake{load: reply([]byte(`{"held":true}`))}
	c := f.start(t)
	// key and segment agree with each other, but not with the sidecar
	if err := c.Load(ctx, testKey("a", other), testSegment(other, 3, 1)); !errors.Is(err, domain.ErrFingerprint) {
		t.Errorf("got %v", err)
	}
	if n := f.calls.Load(); n != 0 {
		t.Errorf("sidecar was called %d times", n)
	}
	// once the sidecar does run it, the stale fingerprint is refreshed
	f.reportAs(other)
	if err := c.Load(ctx, testKey("a", other), testSegment(other, 3, 1)); err != nil {
		t.Errorf("after restart: %v", err)
	}
}

// readSegment edge cases, each on a frame that is valid in every other way.
func TestReadSegmentLimits(t *testing.T) {
	fp := testFP()
	read := func(seg domain.Segment, dtype byte, maxTokens int, edit func([]byte)) error {
		b := frame(t, seg, dtype)
		if edit != nil {
			edit(b)
		}
		_, err := readSegment(b, fp, maxTokens, testPrefix)
		return err
	}
	if err := read(testSegment(fp, 4, 1), dtypeFloat32, 4, nil); err != nil {
		t.Errorf("tokens at the limit: %v", err)
	}
	if err := read(testSegment(fp, 5, 1), dtypeFloat32, 4, nil); !errors.Is(err, ErrFrame) {
		t.Errorf("tokens over the limit: %v", err)
	}
	// zero tokens with a matching (empty) payload
	zero := frame(t, testSegment(fp, 1, 1), dtypeFloat32)[:headerSize]
	binary.LittleEndian.PutUint32(zero[20:], 0)
	if _, err := readSegment(zero, fp, 4, testPrefix); !errors.Is(err, ErrFrame) {
		t.Errorf("zero tokens: %v", err)
	}
	// float16 payloads holding infinity or NaN, first and last value
	for name, h := range map[string]uint16{"+inf": 0x7c00, "-inf": 0xfc00, "nan": 0x7e00, "signalling nan": 0x7c01} {
		for _, at := range []int{headerSize, -2} {
			err := read(testSegment(fp, 3, 1), dtypeFloat16, 4, func(b []byte) {
				off := at
				if off < 0 {
					off += len(b)
				}
				binary.LittleEndian.PutUint16(b[off:], h)
			})
			if !errors.Is(err, ErrFrame) {
				t.Errorf("float16 %s at %d: %v", name, at, err)
			}
		}
	}
	// the largest finite half is fine
	if err := read(testSegment(fp, 3, 1), dtypeFloat16, 4, func(b []byte) {
		binary.LittleEndian.PutUint16(b[headerSize:], 0x7bff)
	}); err != nil {
		t.Errorf("largest finite half: %v", err)
	}
}

func TestReplyAtTheLimitIsReadAndOneByteOverIsNot(t *testing.T) {
	pad := func(n int) []byte {
		b := []byte(genReply)
		return append(b, bytes.Repeat([]byte(" "), n-len(b))...)
	}
	for _, chunked := range []bool{false, true} {
		send := func(body []byte) http.HandlerFunc {
			return func(w http.ResponseWriter, r *http.Request) {
				io.Copy(io.Discard, r.Body)
				if chunked {
					w.(http.Flusher).Flush() // no Content-Length
				}
				w.Write(body)
			}
		}
		req := ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: 4}
		c := (&fake{generate: send(pad(maxJSONResponse))}).start(t)
		if out, err := c.Generate(ctx, req); err != nil || out.Text != "4200" {
			t.Errorf("chunked=%v at the limit: %v", chunked, err)
		}
		c = (&fake{generate: send(pad(maxJSONResponse + 1))}).start(t)
		if _, err := c.Generate(ctx, req); !errors.Is(err, ErrTooLarge) {
			t.Errorf("chunked=%v one over: %v", chunked, err)
		}
	}
}

func TestErrorBodyIsReadOnlyUpToItsLimit(t *testing.T) {
	// a sidecar error whose JSON ends exactly at the limit is understood
	head := `{"error":{"code":"too_large","message":"`
	tail := `"}}`
	fill := strings.Repeat("m", maxErrorResponse-len(head)-len(tail))
	c := (&fake{generate: func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(413)
		io.WriteString(w, head+fill+tail)
	}}).start(t)
	req := ports.GenerateRequest{Texts: []string{"a"}, Query: "q", MaxTokens: 4}
	_, err := c.Generate(ctx, req)
	var se *Error
	if !errors.As(err, &se) || se.Code != "too_large" {
		t.Errorf("at the limit: %v", err)
	}
	// one byte longer is cut, so it no longer parses; the read still ends
	var sent atomic.Int64
	c = (&fake{generate: func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.WriteHeader(413)
		io.WriteString(w, head+fill+"m"+tail)
		chunk := bytes.Repeat([]byte("x"), 64<<10)
		for i := 0; i < 2048; i++ { // 128 MiB if the client kept reading
			if _, err := w.Write(chunk); err != nil {
				return
			}
			sent.Add(int64(len(chunk)))
		}
	}}).start(t)
	_, err = c.Generate(ctx, req)
	if !errors.As(err, &se) || se.Status != 413 || se.Code != "unknown" {
		t.Errorf("over the limit: %v", err)
	}
	if len(se.Message) > 1024 {
		t.Errorf("error message is %d bytes", len(se.Message))
	}
	if n := sent.Load(); n > 16<<20 {
		t.Errorf("client read on for %d bytes of an error body", n)
	}
}
