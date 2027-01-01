package app

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
	"github.com/Quinos2003/engram/internal/adapters/outbound/kvcodec"
	"github.com/Quinos2003/engram/internal/adapters/outbound/lsm"
	"github.com/Quinos2003/engram/internal/adapters/outbound/sidecar"
	"github.com/Quinos2003/engram/internal/config"
	"github.com/Quinos2003/engram/internal/core/domain"
)

const (
	apiToken     = "api-token-0123456789abcdef0123456789abcdef"
	sidecarToken = "sidecar-token-0123456789abcdef0123456789"
)

func testConfig(t *testing.T) config.Config {
	t.Helper()
	c := config.Default()
	c.DataDir = filepath.Join(t.TempDir(), "data")
	c.APIToken = config.NewSecret(apiToken)
	c.Sidecar.Token = config.NewSecret(sidecarToken)
	c.LSM.MemtableBytes = 4096
	return c
}

func open(t *testing.T, c config.Config, o Options) *App {
	t.Helper()
	if o.Runtime == nil {
		o.Runtime = newFakeRuntime()
	}
	a, err := Open(c, o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { a.Close() })
	return a
}

func mustPut(t *testing.T, a *App, id, text string) domain.Seq {
	t.Helper()
	seq, err := a.Store().Put(context.Background(), domain.RecordID(id), text)
	if err != nil {
		t.Fatal(err)
	}
	return seq
}

func mustAsk(t *testing.T, a *App, req domain.AskRequest) domain.Answer {
	t.Helper()
	req.Query = "q"
	ans, err := a.Store().Ask(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	return ans
}

func TestPutUpdateDeleteAsOfAndRestart(t *testing.T) {
	ctx := context.Background()
	cfg := testConfig(t)
	rt := newFakeRuntime()
	a := open(t, cfg, Options{Runtime: rt})

	s1 := mustPut(t, a, "asha", "Asha's limit is 4200.")
	s2 := mustPut(t, a, "ravi", "Ravi's limit is 9100.")
	if s1 != 1 || s2 != 2 {
		t.Fatalf("sequences %d %d", s1, s2)
	}
	ans := mustAsk(t, a, domain.AskRequest{})
	if ans.Text != "[Asha's limit is 4200. | Ravi's limit is 9100.] q" || ans.Rebuilt != 2 || ans.AsOf != 2 {
		t.Fatalf("first ask: %+v", ans)
	}
	if ans = mustAsk(t, a, domain.AskRequest{}); ans.Rebuilt != 0 {
		t.Fatalf("second ask rebuilt %d segments", ans.Rebuilt)
	}

	// Update one record: only its segment is built.
	s3 := mustPut(t, a, "asha", "Asha's limit is 5000.")
	ans = mustAsk(t, a, domain.AskRequest{})
	if ans.Text != "[Asha's limit is 5000. | Ravi's limit is 9100.] q" || ans.Rebuilt != 1 || ans.AsOf != s3 {
		t.Fatalf("after update: %+v", ans)
	}
	// As of the earlier sequence the old text answers, from segments
	// already built.
	ans = mustAsk(t, a, domain.AskRequest{AsOf: s2})
	if ans.Text != "[Asha's limit is 4200. | Ravi's limit is 9100.] q" || ans.Rebuilt != 0 || ans.AsOf != s2 {
		t.Fatalf("as of %d: %+v", s2, ans)
	}
	// The text path gives the same context.
	if txt := mustAsk(t, a, domain.AskRequest{Mode: domain.ModeText}); txt.Text != "[Asha's limit is 5000. | Ravi's limit is 9100.] q" {
		t.Fatalf("text mode: %+v", txt)
	}

	s4, err := a.Store().Delete(ctx, "ravi")
	if err != nil || s4 != 4 {
		t.Fatalf("delete: %d %v", s4, err)
	}
	if ans = mustAsk(t, a, domain.AskRequest{}); ans.Text != "[Asha's limit is 5000.] q" {
		t.Fatalf("after delete: %+v", ans)
	}
	if _, err := a.Store().Get(ctx, "ravi", 0); !errors.Is(err, domain.ErrNotFound) {
		t.Fatalf("get a deleted record: %v", err)
	}
	if r, err := a.Store().Get(ctx, "ravi", s3); err != nil || r.Text != "Ravi's limit is 9100." {
		t.Fatalf("get before the delete: %+v %v", r, err)
	}
	if _, err := a.Store().Ask(ctx, domain.AskRequest{Query: "q", AsOf: 99}); !errors.Is(err, domain.ErrFutureAsOf) {
		t.Fatalf("future as-of: %v", err)
	}

	st, err := a.Stats(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if st.Records != 1 || st.Versions != 4 || st.LastSeq != 4 || st.TextBytes != int64(len("Asha's limit is 5000.")) ||
		st.SegmentBytes <= 0 || st.Codec != "f16" || st.BackgroundError != "" {
		t.Fatalf("stats: %+v", st)
	}
	if err := a.Verify(ctx); err != nil {
		t.Fatalf("verify: %v", err)
	}
	if encodes, _ := rt.counts(); encodes != 3 {
		t.Fatalf("%d segments were built, want 3", encodes)
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if err := a.Close(); err != nil {
		t.Fatalf("second close: %v", err)
	}

	// Restart with a runtime that holds nothing: records are read back from
	// the log, and segments come from the segment store through the codec
	// instead of being built again.
	rt2 := newFakeRuntime()
	b := open(t, cfg, Options{Runtime: rt2})
	list, err := b.Store().List(ctx, 0)
	if err != nil || len(list) != 1 || list[0].ID != "asha" || list[0].Seq != 3 || list[0].Text != "Asha's limit is 5000." {
		t.Fatalf("list after restart: %+v %v", list, err)
	}
	ans = mustAsk(t, b, domain.AskRequest{AsOf: s2})
	if ans.Text != "[Asha's limit is 4200. | Ravi's limit is 9100.] q" || ans.Rebuilt != 0 {
		t.Fatalf("as-of ask after restart: %+v", ans)
	}
	ans = mustAsk(t, b, domain.AskRequest{})
	if ans.Text != "[Asha's limit is 5000.] q" || ans.Rebuilt != 0 {
		t.Fatalf("ask after restart: %+v", ans)
	}
	if encodes, loads := rt2.counts(); encodes != 0 || loads != 3 {
		t.Fatalf("after restart: %d built, %d loaded; want 0 and 3", encodes, loads)
	}
	if s5 := mustPut(t, b, "meera", "Meera works in Pune."); s5 != 5 {
		t.Fatalf("sequence after restart: %d", s5)
	}
}

func TestEachCodecRoundTripsThroughTheStore(t *testing.T) {
	for _, name := range []string{config.CodecF16, config.CodecF32, config.CodecQ8} {
		cfg := testConfig(t)
		cfg.Codec = name
		a := open(t, cfg, Options{})
		mustPut(t, a, "x", "hello segment")
		if ans := mustAsk(t, a, domain.AskRequest{}); ans.Rebuilt != 1 {
			t.Fatalf("%s: %+v", name, ans)
		}
		a.Close()
		rt := newFakeRuntime()
		b := open(t, cfg, Options{Runtime: rt})
		ans := mustAsk(t, b, domain.AskRequest{})
		if ans.Text != "[hello segment] q" || ans.Rebuilt != 0 || b.Codec() != name {
			t.Fatalf("%s after restart: %+v", name, ans)
		}
		raw, err := os.ReadFile(filepath.Join(cfg.DataDir, "CODEC"))
		if err != nil || string(raw) != name+"\n" {
			t.Fatalf("%s: CODEC file is %q, %v", name, raw, err)
		}
	}
}

func TestCodecMismatchIsRefused(t *testing.T) {
	cfg := testConfig(t)
	a := open(t, cfg, Options{})
	mustPut(t, a, "x", "some text")
	mustAsk(t, a, domain.AskRequest{})
	a.Close()

	other := cfg
	other.Codec = config.CodecQ8
	_, err := Open(other, Options{Runtime: newFakeRuntime()})
	if !errors.Is(err, ErrCodecMismatch) {
		t.Fatalf("got %v", err)
	}
	segDir := filepath.Join(cfg.DataDir, "segments")
	for _, want := range []string{
		`created with codec "f16"`, `ENGRAM_CODEC is "q8"`, "ENGRAM_CODEC=f16",
		"rm -r " + segDir + " " + filepath.Join(cfg.DataDir, "CODEC"), "ENGRAM_CODEC=q8", "records are not touched", "rebuilt",
	} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error lacks %q:\n%v", want, err)
		}
	}

	// The refusal let go of the directory and changed nothing.
	raw, _ := os.ReadFile(filepath.Join(cfg.DataDir, "CODEC"))
	if string(raw) != "f16\n" {
		t.Fatalf("CODEC is now %q", raw)
	}
	// The offline commands take the recorded codec.
	off := open(t, other, Options{UseRecordedCodec: true})
	if off.Codec() != "f16" {
		t.Fatalf("offline open uses %q", off.Codec())
	}
	off.Close()

	// Following the error's steps switches the codec and keeps the records.
	if err := os.RemoveAll(segDir); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(cfg.DataDir, "CODEC")); err != nil {
		t.Fatal(err)
	}
	rt := newFakeRuntime()
	b := open(t, other, Options{Runtime: rt})
	ans := mustAsk(t, b, domain.AskRequest{})
	if ans.Text != "[some text] q" || ans.Rebuilt != 1 || b.Codec() != "q8" {
		t.Fatalf("after switching: %+v", ans)
	}
}

func TestDamagedCodecFileIsRefused(t *testing.T) {
	cfg := testConfig(t)
	open(t, cfg, Options{}).Close()
	if err := os.WriteFile(filepath.Join(cfg.DataDir, "CODEC"), []byte("zstd\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, adopt := range []bool{false, true} {
		_, err := Open(cfg, Options{Runtime: newFakeRuntime(), UseRecordedCodec: adopt})
		if err == nil || !strings.Contains(err.Error(), "not a codec name") {
			t.Fatalf("adopt=%v: got %v", adopt, err)
		}
	}
}

func TestSecondOpenOfADataDirectoryIsRefused(t *testing.T) {
	cfg := testConfig(t)
	a := open(t, cfg, Options{})
	_, err := Open(cfg, Options{Runtime: newFakeRuntime()})
	if !errors.Is(err, lsm.ErrLocked) || !strings.Contains(err.Error(), "in use by another engram process") {
		t.Fatalf("got %v", err)
	}
	a.Close()
	open(t, cfg, Options{}) // free again
}

func TestBadConfigIsRefused(t *testing.T) {
	cfg := testConfig(t)
	cfg.Codec = "f64"
	if _, err := Open(cfg, Options{Runtime: newFakeRuntime()}); err == nil {
		t.Fatal("accepted codec f64")
	}
	if _, err := os.Stat(cfg.DataDir); err == nil {
		t.Fatal("a refused config still created the data directory")
	}
}

// A value past the half range must fail the ask with a message that names
// the other codecs, and must not be stored in some other form.
func TestHalfRangeIsReportedNotWorkedAround(t *testing.T) {
	ctx := context.Background()
	cfg := testConfig(t)
	rt := newFakeRuntime()
	rt.scale = 1e6
	a := open(t, cfg, Options{Runtime: rt})
	mustPut(t, a, "x", "big values")

	_, err := a.Store().Ask(ctx, domain.AskRequest{Query: "q"})
	if !errors.Is(err, kvcodec.ErrHalfRange) {
		t.Fatalf("got %v", err)
	}
	p, ok := Classify(err)
	if !ok || p.Code != "codec_range" || p.Status != 500 {
		t.Fatalf("classified as %+v %v", p, ok)
	}
	for _, want := range []string{"f16", "ENGRAM_CODEC=f32", "ENGRAM_CODEC=q8", "was not stored", "did not fall back",
		"told to drop it", "fails the same way every time", `mode "text"`} {
		if !strings.Contains(p.Message, want) {
			t.Errorf("message lacks %q: %s", want, p.Message)
		}
	}
	if st, err := a.Stats(ctx); err != nil || st.SegmentBytes != 0 {
		t.Fatalf("something was stored: %+v %v", st, err)
	}
	if strings.Contains(p.Message, "may still hold") {
		t.Errorf("message still says the sidecar may hold the segment: %s", p.Message)
	}
	// The runtime was told to drop the segment it built, so the next ask
	// does not find it held: over HTTP the caller gets the same message.
	r := do(t, a, "POST", "/v1/ask", `{"query":"q"}`, apiToken)
	if r.status != 500 || !strings.Contains(r.body, "codec_range") || !strings.Contains(r.body, "ENGRAM_CODEC=f32") {
		t.Fatalf("%d %s", r.status, r.body)
	}
	// The text path does not need a segment.
	if ans := mustAsk(t, a, domain.AskRequest{Mode: domain.ModeText}); ans.Text != "[big values] q" {
		t.Fatalf("text mode: %+v", ans)
	}
	a.Close()

	// The same values are fine under f32.
	cfg2 := testConfig(t)
	cfg2.Codec = config.CodecF32
	rt2 := newFakeRuntime()
	rt2.scale = 1e6
	b := open(t, cfg2, Options{Runtime: rt2})
	mustPut(t, b, "x", "big values")
	if ans := mustAsk(t, b, domain.AskRequest{}); ans.Text != "[big values] q" || ans.Rebuilt != 1 {
		t.Fatalf("f32: %+v", ans)
	}
}

// With the real f16 codec and a runtime that returns a value above the
// largest half (65504), the segment cannot be stored. The runtime must not
// keep it: two reads in a row fail identically, and neither is answered
// from the runtime's memory.
func TestReadThatCannotStoreItsSegmentFailsTheSameWayEveryTime(t *testing.T) {
	ctx := context.Background()
	cfg := testConfig(t)
	cfg.Codec = config.CodecF16
	rt := newFakeRuntime()
	rt.scale = 1000 // 'b' is 98, so the segment holds 98000 > 65504
	a := open(t, cfg, Options{Runtime: rt})
	mustPut(t, a, "x", "big")

	var first string
	for read := 1; read <= 2; read++ {
		ans, err := a.Store().Ask(ctx, domain.AskRequest{Query: "q"})
		if !errors.Is(err, kvcodec.ErrHalfRange) {
			t.Fatalf("read %d: got %+v, %v", read, ans, err)
		}
		if p, ok := Classify(err); !ok || p.Code != "codec_range" {
			t.Fatalf("read %d: classified as %+v %v", read, p, ok)
		}
		if read == 1 {
			first = err.Error()
		} else if err.Error() != first {
			t.Fatalf("read %d failed differently:\n%s\n%s", read, first, err)
		}
		rt.mu.Lock()
		held, drops := len(rt.held), rt.drops
		rt.mu.Unlock()
		if held != 0 || drops != read {
			t.Fatalf("read %d: runtime holds %d segments after %d drops", read, held, drops)
		}
		if encodes, loads := rt.counts(); encodes != read || loads != 0 {
			t.Fatalf("read %d: %d encodes, %d loads", read, encodes, loads)
		}
		if st, err := a.Stats(ctx); err != nil || st.SegmentBytes != 0 {
			t.Fatalf("read %d: something was stored: %+v %v", read, st, err)
		}
	}
	// Over HTTP both reads are the same reply too.
	r1 := do(t, a, "POST", "/v1/ask", `{"query":"q"}`, apiToken)
	r2 := do(t, a, "POST", "/v1/ask", `{"query":"q"}`, apiToken)
	if r1.status != 500 || !strings.Contains(r1.body, "codec_range") || r1.status != r2.status || r1.body != r2.body {
		t.Fatalf("http replies differ or are not codec_range:\n%d %s\n%d %s", r1.status, r1.body, r2.status, r2.body)
	}
	// A value inside the range is stored and kept as before.
	rt.scale = 1
	if ans := mustAsk(t, a, domain.AskRequest{}); ans.Text != "[big] q" || ans.Rebuilt != 1 {
		t.Fatalf("in range: %+v", ans)
	}
}

func TestSkippedRecordsAreReported(t *testing.T) {
	ctx := context.Background()
	a := open(t, testConfig(t), Options{})
	mustPut(t, a, "good", "a fine record")
	bad := mustPut(t, a, "bad", "text with "+refuseMark+" in it")

	for _, mode := range []domain.Mode{domain.ModeSegments, domain.ModeText} {
		ans := mustAsk(t, a, domain.AskRequest{Mode: mode})
		if ans.Text != "[a fine record] q" || len(ans.Skipped) != 1 || ans.Skipped[0].ID != "bad" || ans.Skipped[0].Seq != bad ||
			ans.Skipped[0].Reason == "" || len(ans.Records) != 1 {
			t.Fatalf("%s: %+v", mode, ans)
		}
		var skipped *domain.SkippedError
		_, err := a.Store().Ask(ctx, domain.AskRequest{Query: "q", Mode: mode, Strict: true})
		if !errors.As(err, &skipped) || len(skipped.Skipped) != 1 {
			t.Fatalf("%s strict: %v", mode, err)
		}
		_, err = a.Store().Ask(ctx, domain.AskRequest{Query: "q", Mode: mode, IDs: []domain.RecordID{"bad"}})
		if !errors.As(err, &skipped) {
			t.Fatalf("%s named: %v", mode, err)
		}
	}

	r := do(t, a, "POST", "/v1/ask", `{"query":"q"}`, apiToken)
	var reply httpapi.AskReply
	if err := json.Unmarshal([]byte(r.body), &reply); err != nil || r.status != 200 {
		t.Fatalf("%d %s", r.status, r.body)
	}
	if len(reply.Skipped) != 1 || reply.Skipped[0].ID != "bad" || reply.Skipped[0].Seq != uint64(bad) {
		t.Fatalf("ask reply: %s", r.body)
	}
	r = do(t, a, "POST", "/v1/ask", `{"query":"q","strict":true}`, apiToken)
	var e httpapi.ErrorReply
	json.Unmarshal([]byte(r.body), &e)
	if r.status != 422 || e.Error.Code != "records_refused" || len(e.Error.Skipped) != 1 || e.Error.Skipped[0].ID != "bad" {
		t.Fatalf("strict over HTTP: %d %s", r.status, r.body)
	}
}

func TestPutChecksText(t *testing.T) {
	ctx := context.Background()
	a := open(t, testConfig(t), Options{})
	for text, want := range map[string]error{
		"": domain.ErrEmptyText, "  \n\t": domain.ErrEmptyText, "bad \xff utf8": domain.ErrInvalidText,
		strings.Repeat("a", domain.MaxTextBytes+1): domain.ErrTextTooLong,
	} {
		if _, err := a.Store().Put(ctx, "x", text); !errors.Is(err, want) {
			t.Errorf("put %.10q: got %v, want %v", text, err, want)
		}
	}
	if r := do(t, a, "PUT", "/v1/records/x", `{"text":"   "}`, apiToken); r.status != 400 || !strings.Contains(r.body, "empty_text") {
		t.Errorf("whitespace text over HTTP: %d %s", r.status, r.body)
	}
	big, _ := json.Marshal(httpapi.PutRequest{Text: strings.Repeat("a", domain.MaxTextBytes+1)})
	if r := do(t, a, "PUT", "/v1/records/x", string(big), apiToken); r.status != 413 || !strings.Contains(r.body, "text_too_long") {
		t.Errorf("long text over HTTP: %d %.200s", r.status, r.body)
	}
	if st, _ := a.Stats(ctx); st.Versions != 0 {
		t.Fatalf("a refused put was written: %+v", st)
	}
}

type reply struct {
	status int
	body   string
}

func do(t *testing.T, a *App, method, target, body, token string) reply {
	t.Helper()
	h, err := a.Handler()
	if err != nil {
		t.Fatal(err)
	}
	var rd io.Reader
	if body != "" {
		rd = strings.NewReader(body)
	}
	req := httptest.NewRequest(method, "http://127.0.0.1:8766"+target, rd)
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, req)
	return reply{w.Code, w.Body.String()}
}

func TestHTTPOverTheWiredStore(t *testing.T) {
	a := open(t, testConfig(t), Options{})
	id := httpapi.EscapeID("../etc/passwd")
	if r := do(t, a, "PUT", "/v1/records/"+id, `{"text":"hostile id, plain record"}`, apiToken); r.status != 200 {
		t.Fatalf("put: %d %s", r.status, r.body)
	}
	if r := do(t, a, "GET", "/v1/records/"+id, "", apiToken); r.status != 200 || !strings.Contains(r.body, `"id":"../etc/passwd"`) {
		t.Fatalf("get: %d %s", r.status, r.body)
	}
	r := do(t, a, "POST", "/v1/ask", `{"query":"q","ids":["../etc/passwd"]}`, apiToken)
	if r.status != 200 || !strings.Contains(r.body, "[hostile id, plain record] q") {
		t.Fatalf("ask: %d %s", r.status, r.body)
	}
	// The id never became a path: the data directory holds only what the
	// adapters put there.
	entries, _ := os.ReadDir(a.cfg.DataDir)
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	if strings.Join(names, ",") != "CODEC,records,segments" {
		t.Fatalf("data directory holds %v", names)
	}

	// No token, wrong token, and the sidecar's token are all refused.
	for _, tok := range []string{"", "wrong", sidecarToken} {
		for _, rt := range [][2]string{{"GET", "/healthz"}, {"GET", "/v1/records"}, {"GET", "/v1/stats"}, {"POST", "/v1/verify"}} {
			if r := do(t, a, rt[0], rt[1], "", tok); r.status != 401 {
				t.Errorf("%s %s with token %q: %d", rt[0], rt[1], tok, r.status)
			}
		}
	}

	var h httpapi.Health
	r = do(t, a, "GET", "/healthz", "", apiToken)
	if err := json.Unmarshal([]byte(r.body), &h); err != nil || h.Status != "ok" || h.Codec != "f16" || h.LastSeq != 1 || h.TailRecovery != nil {
		t.Fatalf("health: %d %s", r.status, r.body)
	}
	var st httpapi.Stats
	r = do(t, a, "GET", "/v1/stats", "", apiToken)
	if err := json.Unmarshal([]byte(r.body), &st); err != nil || st.Records != 1 || st.Versions != 1 || st.SegmentBytes <= 0 {
		t.Fatalf("stats: %d %s", r.status, r.body)
	}
	if strings.Contains(r.body, apiToken) || strings.Contains(r.body, sidecarToken) {
		t.Fatal("stats holds a token")
	}
	if r := do(t, a, "POST", "/v1/verify", "", apiToken); r.status != 200 || !strings.Contains(r.body, `"ok":true`) {
		t.Fatalf("verify: %d %s", r.status, r.body)
	}
}

func TestStatsCountsTables(t *testing.T) {
	cfg := testConfig(t)
	cfg.LSM.CompactAt = -1 // keep every flushed table
	a := open(t, cfg, Options{})
	text := strings.Repeat("x", 1500)
	for i := 0; i < 12; i++ {
		mustPut(t, a, fmt.Sprintf("r%02d", i), text)
	}
	st, err := a.Stats(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if st.Tables < 2 || st.Records != 12 || st.TextBytes != 12*1500 {
		t.Fatalf("stats: %+v", st)
	}
}

// A write-ahead log that ends in zero bytes is cut on open. That must be
// loud in the log and visible in health, and refused under StrictZeroTail.
func TestTailRecoveryIsLoggedAndInHealth(t *testing.T) {
	cfg := testConfig(t)
	cfg.LSM.MemtableBytes = 0 // default size, so the records stay in the WAL
	a := open(t, cfg, Options{})
	mustPut(t, a, "x", "one")
	mustPut(t, a, "y", "two")
	a.Close()

	wals, _ := filepath.Glob(filepath.Join(cfg.DataDir, "records", "*.wal"))
	if len(wals) != 1 {
		t.Fatalf("wal files: %v", wals)
	}
	f, err := os.OpenFile(wals[0], os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	f.Write(make([]byte, 512))
	f.Close()

	strict := cfg
	strict.LSM.StrictZeroTail = true
	if _, err := Open(strict, Options{Runtime: newFakeRuntime()}); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("strict open: %v", err)
	}

	var log bytes.Buffer
	b := open(t, cfg, Options{Logger: slog.New(slog.NewTextHandler(&log, nil))})
	out := log.String()
	for _, want := range []string{"level=ERROR", "RECORD LOG RECOVERY", "zero_tail=true", "bytes=512", filepath.Base(wals[0])} {
		if !strings.Contains(out, want) {
			t.Errorf("log lacks %q:\n%s", want, out)
		}
	}
	h := b.Health(context.Background())
	if h.TailRecovery == nil || !h.TailRecovery.ZeroTail || h.TailRecovery.Bytes != 512 || h.LastSeq != 2 {
		t.Fatalf("health: %+v", h)
	}
	if list, err := b.Store().List(context.Background(), 0); err != nil || len(list) != 2 {
		t.Fatalf("records after recovery: %+v %v", list, err)
	}
}

func TestClassify(t *testing.T) {
	cases := []struct {
		err    error
		status int
		code   string
	}{
		{fmt.Errorf("segment: %w", kvcodec.ErrHalfRange), 500, "codec_range"},
		{fmt.Errorf("%w at http://127.0.0.1:1", sidecar.ErrUnavailable), 503, "runtime_unavailable"},
		{fmt.Errorf("x: %w", sidecar.ErrTooLarge), 413, "runtime_too_large"},
		{&sidecar.Error{Status: 400, Code: "bad_text", Message: "m"}, 400, "runtime_refused"},
		{&sidecar.Error{Status: 413, Code: "too_large", Message: "m"}, 413, "runtime_refused"},
		{&sidecar.Error{Status: 401, Code: "unauthorized", Message: "m"}, 502, "runtime_auth"},
		{&sidecar.Error{Status: 403, Code: "forbidden", Message: "m"}, 502, "runtime_forbidden"},
		{&sidecar.Error{Status: 500, Code: "unknown", Message: "m"}, 502, "runtime_error"},
		{fmt.Errorf("%w: last merge failed", lsm.ErrTooManyTables), 503, "too_many_tables"},
		{lsm.ErrTooLarge, 413, "record_too_large"},
		{lsm.ErrClosed, 503, "shutting_down"},
	}
	for _, tc := range cases {
		p, ok := Classify(tc.err)
		if !ok || p.Status != tc.status || p.Code != tc.code || p.Message == "" {
			t.Errorf("%v: got %+v %v", tc.err, p, ok)
		}
	}
	for _, err := range []error{domain.ErrNotFound, errors.New("other"), context.Canceled} {
		if p, ok := Classify(err); ok {
			t.Errorf("%v: classified as %+v", err, p)
		}
	}
}

func TestServeAndShutDown(t *testing.T) {
	a := open(t, testConfig(t), Options{})
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- a.Serve(ctx, ln) }()

	base := "http://" + ln.Addr().String()
	call := func(method, path, body string) (int, string) {
		req, _ := http.NewRequest(method, base+path, strings.NewReader(body))
		req.Header.Set("Authorization", "Bearer "+apiToken)
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		raw, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(raw)
	}
	if code, body := call("PUT", "/v1/records/a", `{"text":"over tcp"}`); code != 200 {
		t.Fatalf("put: %d %s", code, body)
	}
	if code, body := call("POST", "/v1/ask", `{"query":"q"}`); code != 200 || !strings.Contains(body, "[over tcp] q") {
		t.Fatalf("ask: %d %s", code, body)
	}
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("Serve did not return")
	}
	if err := a.Close(); err != nil {
		t.Fatal(err)
	}
	if c, err := net.DialTimeout("tcp", ln.Addr().String(), time.Second); err == nil {
		c.Close()
		t.Fatal("still listening")
	}
}
