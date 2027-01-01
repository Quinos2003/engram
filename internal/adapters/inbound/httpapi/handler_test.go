package httpapi

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// fakeStore is a ports.Store in memory. err, if set, is returned by every
// call, so a test can push any error through any route.
type fakeStore struct {
	mu       sync.Mutex
	seq      domain.Seq
	versions []domain.Record
	err      error
	asked    []domain.AskRequest
	skipped  []domain.Skip
	block    chan struct{} // if set, Ask waits for it or the context
}

var _ ports.Store = (*fakeStore)(nil)

func (f *fakeStore) Put(_ context.Context, id domain.RecordID, text string) (domain.Seq, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.err != nil {
		return 0, f.err
	}
	if text == "" {
		return 0, domain.ErrEmptyText
	}
	f.seq++
	f.versions = append(f.versions, domain.Record{ID: id, Seq: f.seq, Text: text})
	return f.seq, nil
}

func (f *fakeStore) at(asOf domain.Seq) (map[domain.RecordID]domain.Record, error) {
	if asOf > f.seq {
		return nil, domain.ErrFutureAsOf
	}
	if asOf == 0 {
		asOf = f.seq
	}
	live := map[domain.RecordID]domain.Record{}
	for _, v := range f.versions {
		if v.Seq > asOf {
			break
		}
		if v.Deleted {
			delete(live, v.ID)
		} else {
			live[v.ID] = v
		}
	}
	return live, nil
}

func (f *fakeStore) Delete(_ context.Context, id domain.RecordID) (domain.Seq, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.err != nil {
		return 0, f.err
	}
	live, _ := f.at(0)
	if _, ok := live[id]; !ok {
		return 0, domain.ErrNotFound
	}
	f.seq++
	f.versions = append(f.versions, domain.Record{ID: id, Seq: f.seq, Deleted: true})
	return f.seq, nil
}

func (f *fakeStore) Get(_ context.Context, id domain.RecordID, asOf domain.Seq) (domain.Record, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.err != nil {
		return domain.Record{}, f.err
	}
	live, err := f.at(asOf)
	if err != nil {
		return domain.Record{}, err
	}
	r, ok := live[id]
	if !ok {
		return domain.Record{}, domain.ErrNotFound
	}
	return r, nil
}

func (f *fakeStore) List(_ context.Context, asOf domain.Seq) ([]domain.Record, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.err != nil {
		return nil, f.err
	}
	live, err := f.at(asOf)
	if err != nil {
		return nil, err
	}
	out := make([]domain.Record, 0, len(live))
	for _, r := range live {
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out, nil
}

func (f *fakeStore) Ask(ctx context.Context, req domain.AskRequest) (domain.Answer, error) {
	f.mu.Lock()
	f.asked = append(f.asked, req)
	err, block := f.err, f.block
	f.mu.Unlock()
	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return domain.Answer{}, fmt.Errorf("fake: %w", ctx.Err())
		}
	}
	if err != nil {
		return domain.Answer{}, err
	}
	return domain.Answer{
		Text: "42", AsOf: 7, Records: []domain.RecordID{"a", "b/c"}, Rebuilt: 1, ContextTokens: 30,
		Skipped:    f.skipped,
		FirstToken: 5 * time.Millisecond, Total: 9 * time.Millisecond,
	}, nil
}

type reply struct {
	status int
	header http.Header
	body   string
}

func (r reply) problem(t *testing.T) ErrorBody {
	t.Helper()
	var e ErrorReply
	if err := json.Unmarshal([]byte(r.body), &e); err != nil || e.Error.Code == "" {
		t.Fatalf("status %d: body is not an error reply: %q", r.status, r.body)
	}
	return e.Error
}

func (r reply) into(t *testing.T, v any) {
	t.Helper()
	if r.status != http.StatusOK {
		t.Fatalf("status %d: %s", r.status, r.body)
	}
	if err := json.Unmarshal([]byte(r.body), v); err != nil {
		t.Fatalf("bad reply %q: %v", r.body, err)
	}
}

// call sends one request to the handler. target is used as written, so a
// test controls the exact bytes of the path.
const testToken = "test-token-0123456789abcdef"

func call(h http.Handler, method, target, body string, hdr ...string) reply {
	var rd io.Reader
	if body != "" {
		rd = strings.NewReader(body)
	}
	req := httptest.NewRequest(method, "http://127.0.0.1:8766"+target, rd)
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Authorization", "Bearer "+testToken)
	for i := 0; i+1 < len(hdr); i += 2 {
		if hdr[i] == "-" { // remove a header
			req.Header.Del(hdr[i+1])
			continue
		}
		if hdr[i] == "Host" {
			req.Host = hdr[i+1]
			continue
		}
		req.Header.Set(hdr[i], hdr[i+1])
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return reply{w.Code, w.Header(), w.Body.String()}
}

func newAPI(o Options) (http.Handler, *fakeStore) {
	f := &fakeStore{}
	return mustNew(f, o), f
}

func mustNew(s ports.Store, o Options) http.Handler {
	if o.Token == "" {
		o.Token = testToken
	}
	h, err := New(s, o)
	if err != nil {
		panic(err)
	}
	return h
}

func TestPutGetListDelete(t *testing.T) {
	h, _ := newAPI(Options{})

	var w WriteReply
	call(h, "PUT", "/v1/records/asha", `{"text":"limit 4200"}`).into(t, &w)
	if w != (WriteReply{ID: "asha", Seq: 1}) {
		t.Fatalf("put: %+v", w)
	}
	call(h, "PUT", "/v1/records/ravi", `{"text":"limit 9100"}`).into(t, &w)
	call(h, "PUT", "/v1/records/asha", `{"text":"limit 5000"}`).into(t, &w)
	if w.Seq != 3 {
		t.Fatalf("update: %+v", w)
	}

	var rec Record
	call(h, "GET", "/v1/records/asha", "").into(t, &rec)
	if rec != (Record{ID: "asha", Seq: 3, Text: "limit 5000"}) {
		t.Fatalf("get: %+v", rec)
	}
	call(h, "GET", "/v1/records/asha?as_of=2", "").into(t, &rec)
	if rec != (Record{ID: "asha", Seq: 1, Text: "limit 4200"}) {
		t.Fatalf("get as of 2: %+v", rec)
	}

	var list ListReply
	call(h, "GET", "/v1/records", "").into(t, &list)
	if len(list.Records) != 2 || list.Records[0].ID != "asha" || list.Records[1].ID != "ravi" {
		t.Fatalf("list: %+v", list)
	}
	call(h, "GET", "/v1/records?as_of=1", "").into(t, &list)
	if len(list.Records) != 1 || list.Records[0].Text != "limit 4200" {
		t.Fatalf("list as of 1: %+v", list)
	}

	call(h, "DELETE", "/v1/records/asha", "").into(t, &w)
	if w != (WriteReply{ID: "asha", Seq: 4}) {
		t.Fatalf("delete: %+v", w)
	}
	if r := call(h, "GET", "/v1/records/asha", ""); r.status != 404 || r.problem(t).Code != "not_found" {
		t.Fatalf("get after delete: %d %s", r.status, r.body)
	}
	call(h, "GET", "/v1/records/asha?as_of=3", "").into(t, &rec)
	if rec.Text != "limit 5000" {
		t.Fatalf("as-of read before the delete: %+v", rec)
	}
	if r := call(h, "DELETE", "/v1/records/asha", ""); r.status != 404 {
		t.Fatalf("second delete: %d %s", r.status, r.body)
	}
}

func TestEmptyListIsAnArrayNotNull(t *testing.T) {
	h, _ := newAPI(Options{})
	r := call(h, "GET", "/v1/records", "")
	if r.status != 200 || strings.TrimSpace(r.body) != `{"records":[]}` {
		t.Fatalf("%d %s", r.status, r.body)
	}
	if ct := r.header.Get("Content-Type"); ct != "application/json" {
		t.Fatalf("content type %q", ct)
	}
}

func TestAskPassesEveryField(t *testing.T) {
	h, f := newAPI(Options{})
	var a AskReply
	call(h, "POST", "/v1/ask",
		`{"query":"what?","as_of":7,"ids":["a","b/c"],"mode":"text","max_tokens":12,"strict":true}`).into(t, &a)
	want := AskReply{
		Text: "42", AsOf: 7, Records: []string{"a", "b/c"}, Rebuilt: 1, ContextTokens: 30,
		Skipped:      []Skipped{},
		FirstTokenNS: 5e6, TotalNS: 9e6,
	}
	if fmt.Sprint(a) != fmt.Sprint(want) {
		t.Fatalf("got %+v, want %+v", a, want)
	}
	got := f.asked[0]
	if got.Query != "what?" || !got.Strict || got.AsOf != 7 || got.Mode != domain.ModeText || got.MaxTokens != 12 ||
		len(got.IDs) != 2 || got.IDs[1] != "b/c" {
		t.Fatalf("store got %+v", got)
	}

	call(h, "POST", "/v1/ask", `{"query":"q"}`).into(t, &a)
	got = f.asked[1]
	if got.Strict || got.AsOf != 0 || got.IDs != nil || got.Mode != "" || got.MaxTokens != 0 {
		t.Fatalf("defaults: store got %+v", got)
	}
}

func TestAskRejectsBadRequests(t *testing.T) {
	h, f := newAPI(Options{})
	cases := []struct{ body, code string }{
		{`{"query":""}`, "empty_query"},
		{`{}`, "empty_query"},
		{`{"query":"q","mode":"fast"}`, "bad_mode"},
		{`{"query":"q","max_tokens":-1}`, "bad_max_tokens"},
		{`{"query":"q","as_of":-1}`, "bad_json"},
		{`{"query":"q","as_of":"3"}`, "bad_json"},
		{`{"query":"q","ids":"a"}`, "bad_json"},
		{`{"query":"q","ids":[""]}`, "empty_id"},
		{`{"query":"q","ids":["` + strings.Repeat("x", MaxIDBytes+1) + `"]}`, "bad_id"},
		{`{"query":"q","stream":true}`, "bad_json"},
		{`{"query":"q","strict":"yes"}`, "bad_json"},
	}
	for _, tc := range cases {
		r := call(h, "POST", "/v1/ask", tc.body)
		if r.status != 400 || r.problem(t).Code != tc.code {
			t.Errorf("%s: %d %s", tc.body, r.status, r.body)
		}
	}
	if len(f.asked) != 0 {
		t.Fatalf("a bad request reached the store: %+v", f.asked)
	}
}

func TestErrorMapping(t *testing.T) {
	errAdapter := errors.New("adapter: disk is on fire")
	classify := func(err error) (Problem, bool) {
		if errors.Is(err, errAdapter) {
			return Problem{Status: http.StatusInsufficientStorage, Code: "on_fire", Message: "put it out"}, true
		}
		return Problem{}, false
	}
	cases := []struct {
		err    error
		status int
		code   string
		says   string
	}{
		{domain.ErrNotFound, 404, "not_found", "not found"},
		{fmt.Errorf("record %q: %w", "x", domain.ErrNotFound), 404, "not_found", `record "x"`},
		{domain.ErrEmptyID, 400, "empty_id", ""},
		{domain.ErrEmptyText, 400, "empty_text", ""},
		{domain.ErrFutureAsOf, 400, "future_as_of", "ahead of the store"},
		{domain.ErrInvalidText, 400, "invalid_text", "not valid UTF-8"},
		{fmt.Errorf("%w: 70000 bytes, limit 65536", domain.ErrTextTooLong), 413, "text_too_long", "split it"},
		{&domain.RejectedError{Items: []domain.Rejection{{Index: -1, Reason: "holds a control token"}}}, 422, "rejected", "control token"},
		{&domain.SkippedError{Skipped: []domain.Skip{{ID: "a", Seq: 1, Reason: "r"}}}, 422, "records_refused", "refuses 1 record"},
		{fmt.Errorf("%w: sidecar says 9000 tokens", domain.ErrContextSize), 422, "context_too_large", "does not fit the model window"},
		{errAdapter, 507, "on_fire", "put it out"},
		{fmt.Errorf("wrapped: %w", errAdapter), 507, "on_fire", "put it out"},
		{context.DeadlineExceeded, 504, "timeout", "ran out of time"},
		{context.Canceled, 503, "canceled", ""},
		{domain.ErrNotLoaded, 503, "not_loaded", "try again"},
		{domain.ErrFingerprint, 500, "fingerprint_mismatch", "different model"},
		{fmt.Errorf("table 3: %w", domain.ErrCorrupt), 500, "corrupt", "table 3"},
		{errors.New("something else"), 500, "internal", "something else"},
	}
	routes := []struct{ method, target, body string }{
		{"PUT", "/v1/records/x", `{"text":"t"}`},
		{"GET", "/v1/records/x", ""},
		{"DELETE", "/v1/records/x", ""},
		{"GET", "/v1/records", ""},
		{"POST", "/v1/ask", `{"query":"q"}`},
	}
	for _, tc := range cases {
		for _, rt := range routes {
			h, f := newAPI(Options{Classify: classify})
			f.err = tc.err
			r := call(h, rt.method, rt.target, rt.body)
			p := r.problem(t)
			if r.status != tc.status || p.Code != tc.code || !strings.Contains(p.Message, tc.says) {
				t.Errorf("%s %s with %v: got %d %+v, want %d %s", rt.method, rt.target, tc.err, r.status, p, tc.status, tc.code)
			}
		}
	}
}

func TestContextSizeMessageSaysWhatToDo(t *testing.T) {
	h, f := newAPI(Options{})
	f.err = domain.ErrContextSize
	p := call(h, "POST", "/v1/ask", `{"query":"q"}`).problem(t)
	for _, want := range []string{"does not fit the model window", `"ids"`, `"max_tokens"`} {
		if !strings.Contains(p.Message, want) {
			t.Errorf("message %q lacks %q", p.Message, want)
		}
	}
}

func TestBadAsOf(t *testing.T) {
	h, f := newAPI(Options{})
	f.Put(context.Background(), "x", "t")
	for _, q := range []string{"as_of=abc", "as_of=-1", "as_of=1.5", "as_of=", "as_of=1&as_of=1", "as_of=99999999999999999999", "as_of=%zz"} {
		for _, path := range []string{"/v1/records/x", "/v1/records"} {
			r := call(h, "GET", path+"?"+q, "")
			if r.status != 400 {
				t.Errorf("%s?%s: %d %s", path, q, r.status, r.body)
			}
		}
	}
	if r := call(h, "GET", "/v1/records/x?as_of=5", ""); r.status != 400 || r.problem(t).Code != "future_as_of" {
		t.Errorf("future as_of: %d %s", r.status, r.body)
	}
}

func TestOversizedBody(t *testing.T) {
	h, f := newAPI(Options{MaxBodyBytes: 256})
	big := `{"text":"` + strings.Repeat("a", 300) + `"}`
	for _, rt := range []struct{ method, target, body string }{
		{"PUT", "/v1/records/x", big},
		{"POST", "/v1/ask", `{"query":"` + strings.Repeat("a", 300) + `"}`},
	} {
		r := call(h, rt.method, rt.target, rt.body)
		if r.status != 413 || r.problem(t).Code != "body_too_large" {
			t.Errorf("%s %s: %d %s", rt.method, rt.target, r.status, r.body)
		}
	}
	if len(f.versions) != 0 || len(f.asked) != 0 {
		t.Fatal("an oversized body reached the store")
	}
	// Just under the limit still works.
	ok := `{"text":"` + strings.Repeat("a", 200) + `"}`
	if r := call(h, "PUT", "/v1/records/x", ok); r.status != 200 {
		t.Fatalf("body under the limit: %d %s", r.status, r.body)
	}
}

func TestBadJSON(t *testing.T) {
	h, f := newAPI(Options{})
	for _, body := range []string{
		`{"text":`, `not json`, `[]`, `"text"`, `null x`, `{"text":"a"} {"text":"b"}`, `{"text":"a"}]`,
		`{"text":5}`, `{"text":"a","extra":1}`, `{"Text":"a","id":"other"}`, "\x00\x01",
	} {
		r := call(h, "PUT", "/v1/records/x", body)
		if r.status != 400 || r.problem(t).Code != "bad_json" {
			t.Errorf("%q: %d %s", body, r.status, r.body)
		}
	}
	// No body at all.
	req := httptest.NewRequest("PUT", "/v1/records/x", nil)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+testToken)
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 400 {
		t.Errorf("empty body: %d %s", w.Code, w.Body)
	}
	// JSON null decodes to an empty text, which the store refuses.
	if r := call(h, "PUT", "/v1/records/x", `null`); r.status != 400 || r.problem(t).Code != "empty_text" {
		t.Errorf("null: %d %s", r.status, r.body)
	}
	if len(f.versions) != 0 {
		t.Fatalf("bad JSON reached the store: %+v", f.versions)
	}
}

func TestBodyMustBeDeclaredJSON(t *testing.T) {
	h, f := newAPI(Options{})
	for _, ct := range []string{"", "text/plain", "application/x-www-form-urlencoded", "application/jsonx", ";;"} {
		req := httptest.NewRequest("PUT", "/v1/records/x", strings.NewReader(`{"text":"a"}`))
		req.Header.Set("Authorization", "Bearer "+testToken)
		if ct != "" {
			req.Header.Set("Content-Type", ct)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, req)
		if w.Code != http.StatusUnsupportedMediaType {
			t.Errorf("content type %q: %d %s", ct, w.Code, w.Body)
		}
	}
	if r := call(h, "PUT", "/v1/records/x", `{"text":"a"}`, "Content-Type", "application/json; charset=utf-8"); r.status != 200 {
		t.Errorf("json with charset: %d %s", r.status, r.body)
	}
	if len(f.versions) != 1 {
		t.Fatalf("store has %d versions", len(f.versions))
	}
}

// Hostile IDs must round-trip as opaque strings when escaped, and must not
// reach the store in any other shape when they are not.
func TestHostileRecordIDs(t *testing.T) {
	ids := []string{
		"../../etc/passwd", "..", ".", "a/b", "/", "//", "a/../b", `..\..\windows`, "%2e%2e", "%2F", "%",
		"a?b=c", "a#b", "a b", "a+b", "a&as_of=1", "?as_of=1", "id\nwith\nnewlines", "tab\there", "nul\x00byte",
		"\r\nSet-Cookie: x=1", "<script>alert(1)</script>", `"quoted"`, "héllo ✓ 日本", "v1", "records", "ask",
		"healthz", "-", "_", strings.Repeat("x", MaxIDBytes),
	}
	h, f := newAPI(Options{})
	for i, id := range ids {
		target := "/v1/records/" + EscapeID(id)
		var w WriteReply
		if r := call(h, "PUT", target, `{"text":"t"}`); r.status != 200 {
			t.Errorf("put %q as %s: %d %s", id, target, r.status, r.body)
			continue
		} else {
			r.into(t, &w)
		}
		if strings.ContainsAny(EscapeID(id), "/.") {
			t.Fatalf("EscapeID(%q) left a slash or a dot", id)
		}
		if w.ID != id {
			t.Fatalf("put %q came back as %q", id, w.ID)
		}
		if got := f.versions[len(f.versions)-1].ID; string(got) != id {
			t.Fatalf("store got %q for %q", got, id)
		}
		var rec Record
		call(h, "GET", target, "").into(t, &rec)
		if rec.ID != id || rec.Seq != uint64(i+1) {
			t.Fatalf("get %q: %+v", id, rec)
		}
	}
	var list ListReply
	call(h, "GET", "/v1/records", "").into(t, &list)
	if len(list.Records) != len(ids) {
		t.Fatalf("list has %d records, want %d", len(list.Records), len(ids))
	}
	for _, id := range ids {
		call(h, "DELETE", "/v1/records/"+EscapeID(id), "").into(t, &WriteReply{})
	}
	call(h, "GET", "/v1/records", "").into(t, &list)
	if len(list.Records) != 0 {
		t.Fatalf("after deleting all: %+v", list)
	}
}

func TestUnescapedOrInvalidIDsDoNotReachTheStore(t *testing.T) {
	h, f := newAPI(Options{})
	for _, target := range []string{
		"/v1/records/a/b",        // two segments
		"/v1/records/../healthz", // cleaned by the mux to another route
		"/v1/records/..",         // cleaned to /v1
		"/v1/records/.",          // cleaned to /v1/records/
		"/v1/records/",           // empty id
		"/v1/records//",          // empty segments
		"/v1/records/a/",         // trailing slash
		"/v1/records/%ff%fe",     // not UTF-8
		"/v1/records/%c3%28",     // not UTF-8
		"/v1/records/" + strings.Repeat("x", MaxIDBytes+1), // too long
		"/v1/records/" + strings.Repeat("%2F", MaxIDBytes+1),
		"/v2/records/x",
		"/v1/record/x",
	} {
		r := call(h, "PUT", target, `{"text":"t"}`)
		if r.status == 200 {
			t.Errorf("%s: accepted: %s", target, r.body)
		}
		if r.status >= 500 {
			t.Errorf("%s: status %d %s", target, r.status, r.body)
		}
	}
	if len(f.versions) != 0 {
		t.Fatalf("store got %+v", f.versions)
	}
	if r := call(h, "PUT", "/v1/records/%ff", `{"text":"t"}`); r.status != 400 || r.problem(t).Code != "bad_id" {
		t.Errorf("invalid UTF-8 id: %d %s", r.status, r.body)
	}
}

func TestEscapeID(t *testing.T) {
	for in, want := range map[string]string{
		"abc-XYZ_09": "abc-XYZ_09", "..": "%2E%2E", "a/b": "a%2Fb", "a b": "a%20b", "%": "%25",
		"é": "%C3%A9", "": "", "a.b": "a%2Eb", "~": "%7E",
	} {
		if got := EscapeID(in); got != want {
			t.Errorf("EscapeID(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestUnknownRoutesAndMethods(t *testing.T) {
	h, _ := newAPI(Options{})
	for _, target := range []string{"/", "/v1", "/v1/", "/favicon.ico", "/v1/ask/x", "/healthz/x"} {
		if r := call(h, "GET", target, ""); r.status != 404 || r.problem(t).Code != "no_route" {
			t.Errorf("GET %s: %d %s", target, r.status, r.body)
		}
	}
	for _, c := range []struct{ method, target, allow string }{
		{"POST", "/v1/records/x", "DELETE, GET, PUT"},
		{"PATCH", "/v1/records/x", "DELETE, GET, PUT"},
		{"POST", "/v1/records", "GET"},
		{"DELETE", "/v1/records", "GET"},
		{"GET", "/v1/ask", "POST"},
		{"POST", "/healthz", "GET"},
		{"POST", "/v1/stats", "GET"},
		{"GET", "/v1/verify", "POST"},
	} {
		r := call(h, c.method, c.target, "")
		if r.status != 405 || r.problem(t).Code != "method_not_allowed" {
			t.Errorf("%s %s: %d %s", c.method, c.target, r.status, r.body)
		}
		got := strings.Split(r.header.Get("Allow"), ", ")
		sort.Strings(got)
		if strings.Join(got, ", ") != c.allow {
			t.Errorf("%s %s: Allow %q, want %q", c.method, c.target, r.header.Get("Allow"), c.allow)
		}
	}
}

type fakeAdmin struct {
	verifyErr error
	statsErr  error
}

func (a *fakeAdmin) Health(context.Context) Health {
	return Health{Status: "degraded", Codec: "f16", LastSeq: 9, Runtime: "not reachable",
		BackgroundError: "merge failed", BackgroundFailures: 2,
		TailRecovery: &TailRecovery{File: "000001.wal", Offset: 10, Bytes: 20, ZeroTail: true, Cause: "zeros"}}
}
func (a *fakeAdmin) Stats(context.Context) (Stats, error) {
	return Stats{Records: 2, Versions: 5, TextBytes: 40, SegmentBytes: 4096, Tables: 1, LastSeq: 5, Codec: "f16"}, a.statsErr
}
func (a *fakeAdmin) Verify(context.Context) error { return a.verifyErr }

func TestHealthStatsVerify(t *testing.T) {
	admin := &fakeAdmin{}
	h, _ := newAPI(Options{Admin: admin})

	var hl Health
	call(h, "GET", "/healthz", "").into(t, &hl)
	if hl.Status != "degraded" || hl.BackgroundError != "merge failed" || hl.BackgroundFailures != 2 ||
		hl.TailRecovery == nil || !hl.TailRecovery.ZeroTail || hl.Runtime != "not reachable" || hl.LastSeq != 9 {
		t.Fatalf("health: %+v", hl)
	}
	var st Stats
	call(h, "GET", "/v1/stats", "").into(t, &st)
	if st != (Stats{Records: 2, Versions: 5, TextBytes: 40, SegmentBytes: 4096, Tables: 1, LastSeq: 5, Codec: "f16"}) {
		t.Fatalf("stats: %+v", st)
	}
	var v VerifyReply
	call(h, "POST", "/v1/verify", "").into(t, &v)
	if !v.OK {
		t.Fatal("verify did not say ok")
	}

	admin.verifyErr = fmt.Errorf("table 2 block 7: %w", domain.ErrCorrupt)
	if r := call(h, "POST", "/v1/verify", ""); r.status != 500 || r.problem(t).Code != "corrupt" ||
		!strings.Contains(r.body, "table 2 block 7") {
		t.Fatalf("verify with damage: %d %s", r.status, r.body)
	}
	admin.statsErr = errors.New("cannot read the segment directory")
	if r := call(h, "GET", "/v1/stats", ""); r.status != 500 {
		t.Fatalf("stats failing: %d %s", r.status, r.body)
	}
}

func TestWithoutAdmin(t *testing.T) {
	h, _ := newAPI(Options{})
	r := call(h, "GET", "/healthz", "")
	if r.status != 200 || !strings.Contains(r.body, `"status":"ok"`) {
		t.Fatalf("health: %d %s", r.status, r.body)
	}
	if r := call(h, "GET", "/v1/stats", ""); r.status != 404 {
		t.Fatalf("stats: %d", r.status)
	}
	if r := call(h, "POST", "/v1/verify", ""); r.status != 404 {
		t.Fatalf("verify: %d", r.status)
	}
}

func TestLoopbackOnlyRefusesOtherHosts(t *testing.T) {
	h, f := newAPI(Options{LoopbackOnly: true})
	put := func(hdr ...string) reply { return call(h, "PUT", "/v1/records/x", `{"text":"t"}`, hdr...) }

	for _, host := range []string{"127.0.0.1:8766", "localhost:8766", "localhost", "[::1]:8766", "127.0.0.1"} {
		if r := put("Host", host); r.status != 200 {
			t.Errorf("Host %q: %d %s", host, r.status, r.body)
		}
	}
	n := len(f.versions)
	for _, host := range []string{"evil.example:8766", "192.168.1.5:8766", "127.0.0.1.evil.example", "", "localhost.evil.example"} {
		if r := put("Host", host); r.status != 403 || r.problem(t).Code != "forbidden_host" {
			t.Errorf("Host %q: %d %s", host, r.status, r.body)
		}
		if r := call(h, "GET", "/healthz", "", "Host", host); r.status != 403 {
			t.Errorf("health with Host %q: %d", host, r.status)
		}
	}
	if len(f.versions) != n {
		t.Fatal("a refused request reached the store")
	}
	// Without the switch another host name is served.
	open, _ := newAPI(Options{})
	if r := call(open, "PUT", "/v1/records/x", `{"text":"t"}`, "Host", "engram.internal:80"); r.status != 200 {
		t.Errorf("LoopbackOnly off: %d %s", r.status, r.body)
	}
}

func TestAnyOriginIsRefused(t *testing.T) {
	h, f := newAPI(Options{})
	for _, origin := range []string{
		"https://evil.example", "http://evil.example:8766", "null", "http://127.0.0.1:8766", "http://localhost:3000", "",
	} {
		for _, rt := range allRoutes {
			r := call(h, rt.method, rt.target, rt.body, "Origin", origin)
			if r.status != 403 || r.problem(t).Code != "forbidden_origin" {
				t.Errorf("%s %s with Origin %q: %d %s", rt.method, rt.target, origin, r.status, r.body)
			}
		}
	}
	if len(f.versions) != 0 || len(f.asked) != 0 {
		t.Fatal("a request with an Origin reached the store")
	}
}

var allRoutes = []struct{ method, target, body string }{
	{"GET", "/healthz", ""},
	{"PUT", "/v1/records/x", `{"text":"t"}`},
	{"GET", "/v1/records/x", ""},
	{"DELETE", "/v1/records/x", ""},
	{"GET", "/v1/records", ""},
	{"POST", "/v1/ask", `{"query":"q"}`},
	{"GET", "/v1/stats", ""},
	{"POST", "/v1/verify", ""},
	{"GET", "/nothing/here", ""},
}

func TestEveryRouteNeedsTheToken(t *testing.T) {
	f := &fakeStore{}
	h := mustNew(f, Options{Admin: &fakeAdmin{}})
	f.Put(context.Background(), "x", "t")
	bad := [][]string{
		{"-", "Authorization"},
		{"Authorization", ""},
		{"Authorization", "Bearer"},
		{"Authorization", "Bearer "},
		{"Authorization", "Bearer wrong-token-0123456789abcdef"},
		{"Authorization", "Bearer " + testToken + "x"},
		{"Authorization", "Bearer " + testToken[:len(testToken)-1]},
		{"Authorization", "Bearer  " + testToken},
		{"Authorization", testToken},
		{"Authorization", "Basic " + testToken},
		{"Authorization", "Bearer " + strings.ToUpper(testToken)},
	}
	for _, rt := range allRoutes {
		for _, hdr := range bad {
			r := call(h, rt.method, rt.target, rt.body, hdr...)
			if r.status != 401 || r.problem(t).Code != "unauthorized" {
				t.Errorf("%s %s with %q: %d %s", rt.method, rt.target, hdr, r.status, r.body)
			}
			if r.header.Get("WWW-Authenticate") != "Bearer" {
				t.Errorf("%s %s: no WWW-Authenticate", rt.method, rt.target)
			}
			if strings.Contains(r.body, testToken) {
				t.Errorf("%s %s: the reply holds the token", rt.method, rt.target)
			}
		}
		// The token in the URL does not count.
		if r := call(h, rt.method, rt.target+"?token="+testToken, rt.body, "-", "Authorization"); r.status != 401 {
			t.Errorf("%s %s with the token in the query: %d", rt.method, rt.target, r.status)
		}
	}
	if len(f.versions) != 1 || len(f.asked) != 0 {
		t.Fatal("an unauthorized request reached the store")
	}
	// Two Authorization headers are refused even if one is right.
	req := httptest.NewRequest("GET", "/v1/records", nil)
	req.Header.Add("Authorization", "Bearer "+testToken)
	req.Header.Add("Authorization", "Bearer other")
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	if w.Code != 401 {
		t.Errorf("two Authorization headers: %d", w.Code)
	}
	// The scheme name is case-insensitive, as RFC 7235 says.
	if r := call(h, "GET", "/v1/records", "", "Authorization", "bearer "+testToken); r.status != 200 {
		t.Errorf("lower-case scheme: %d %s", r.status, r.body)
	}
}

func TestNewNeedsAToken(t *testing.T) {
	if _, err := New(&fakeStore{}, Options{}); err == nil {
		t.Fatal("New accepted an empty token")
	}
}

func TestTokenIsNotLogged(t *testing.T) {
	var buf strings.Builder
	f := &fakeStore{err: errors.New("boom")}
	h := mustNew(f, Options{Logger: slog.New(slog.NewTextHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))})
	call(h, "GET", "/v1/records", "")
	call(h, "GET", "/v1/records", "", "Authorization", "Bearer nope")
	call(h, "PUT", "/v1/records/secret-id", `{"text":"secret text"}`)
	logged := buf.String()
	if logged == "" {
		t.Fatal("nothing was logged")
	}
	for _, s := range []string{testToken, "nope", "secret-id", "secret text"} {
		if strings.Contains(logged, s) {
			t.Errorf("log holds %q:\n%s", s, logged)
		}
	}
}

func TestAskReportsSkippedRecords(t *testing.T) {
	h, f := newAPI(Options{})
	f.skipped = []domain.Skip{{ID: "bad/one", Seq: 4, Reason: "holds a control token"}}
	r := call(h, "POST", "/v1/ask", `{"query":"q"}`)
	var a AskReply
	r.into(t, &a)
	if len(a.Skipped) != 1 || a.Skipped[0] != (Skipped{ID: "bad/one", Seq: 4, Reason: "holds a control token"}) {
		t.Fatalf("skipped: %+v", a.Skipped)
	}
	// With nothing skipped the field is still there, as an empty array.
	f.skipped = nil
	if r := call(h, "POST", "/v1/ask", `{"query":"q"}`); !strings.Contains(r.body, `"skipped":[]`) {
		t.Fatalf("no empty skipped array in %s", r.body)
	}
}

func TestRequestTimeout(t *testing.T) {
	f := &fakeStore{block: make(chan struct{})}
	h := mustNew(f, Options{AskTimeout: 30 * time.Millisecond})
	start := time.Now()
	r := call(h, "POST", "/v1/ask", `{"query":"q"}`)
	if r.status != 504 || r.problem(t).Code != "timeout" {
		t.Fatalf("%d %s", r.status, r.body)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Fatalf("took %s", d)
	}
}

type panicStore struct{ fakeStore }

func (p *panicStore) List(context.Context, domain.Seq) ([]domain.Record, error) { panic("boom") }

func TestPanicBecomesA500(t *testing.T) {
	h := mustNew(&panicStore{}, Options{})
	r := call(h, "GET", "/v1/records", "")
	if r.status != 500 || r.problem(t).Code != "internal" || strings.Contains(r.body, "boom") {
		t.Fatalf("%d %s", r.status, r.body)
	}
}

func TestRefusedRecordsAreListedInTheError(t *testing.T) {
	h, f := newAPI(Options{})
	f.err = fmt.Errorf("ask: %w", &domain.SkippedError{Skipped: []domain.Skip{
		{ID: "bad/one", Seq: 4, Reason: "holds a control token"},
		{ID: "long", Seq: 9, Reason: "is 2000 tokens, limit 1024"},
	}})
	r := call(h, "POST", "/v1/ask", `{"query":"q","ids":["bad/one","long"]}`)
	p := r.problem(t)
	if r.status != 422 || p.Code != "records_refused" {
		t.Fatalf("%d %s", r.status, r.body)
	}
	want := []Skipped{
		{ID: "bad/one", Seq: 4, Reason: "holds a control token"},
		{ID: "long", Seq: 9, Reason: "is 2000 tokens, limit 1024"},
	}
	if fmt.Sprint(p.Skipped) != fmt.Sprint(want) {
		t.Fatalf("skipped %+v, want %+v", p.Skipped, want)
	}
	// Other errors carry no skipped list.
	f.err = domain.ErrNotFound
	if r := call(h, "POST", "/v1/ask", `{"query":"q"}`); strings.Contains(r.body, "skipped") {
		t.Fatalf("unexpected skipped in %s", r.body)
	}
}

// ServeMux redirects a path that is not clean before any route runs. A
// caller without the token must get the 401 and not that redirect.
func TestUncleanPathsAreNotAnsweredBeforeTheToken(t *testing.T) {
	h, _ := newAPI(Options{})
	for _, target := range []string{"//healthz", "/v1/x/../healthz", "/v1/records/./x"} {
		for _, hdr := range [][]string{{"-", "Authorization"}, {"Authorization", "Bearer wrong"}} {
			r := call(h, "GET", target, "", hdr...)
			if r.status != 401 || r.problem(t).Code != "unauthorized" {
				t.Errorf("GET %s with %q: %d %s", target, hdr, r.status, r.body)
			}
			if loc := r.header.Get("Location"); loc != "" {
				t.Errorf("GET %s with %q: redirected to %q", target, hdr, loc)
			}
		}
		if r := call(h, "GET", target, "", "Origin", "https://evil.example"); r.status != 403 {
			t.Errorf("GET %s with an Origin: %d", target, r.status)
		}
		// With the token the mux's own handling is untouched.
		if r := call(h, "GET", target, ""); r.status == 401 || r.status == 403 {
			t.Errorf("GET %s with the token: %d", target, r.status)
		}
	}
}

type slowAdmin struct{ fakeAdmin }

func (a *slowAdmin) Stats(ctx context.Context) (Stats, error) {
	select {
	case <-time.After(150 * time.Millisecond):
		return Stats{Records: 1}, nil
	case <-ctx.Done():
		return Stats{}, ctx.Err()
	}
}

// Stats scans the whole store, so it runs under the long limit.
func TestStatsUsesTheAskTimeout(t *testing.T) {
	h := mustNew(&fakeStore{}, Options{Admin: &slowAdmin{}, RequestTimeout: 20 * time.Millisecond, AskTimeout: 10 * time.Second})
	if r := call(h, "GET", "/v1/stats", ""); r.status != 200 {
		t.Fatalf("stats under the ask timeout: %d %s", r.status, r.body)
	}
	h = mustNew(&fakeStore{}, Options{Admin: &slowAdmin{}, RequestTimeout: 10 * time.Second, AskTimeout: 20 * time.Millisecond})
	if r := call(h, "GET", "/v1/stats", ""); r.status != 504 {
		t.Fatalf("stats past the ask timeout: %d %s", r.status, r.body)
	}
}
