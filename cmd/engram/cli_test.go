package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
)

const (
	testAPIToken     = "cli-api-token-0123456789abcdef0123456789abcdef"
	testSidecarToken = "cli-sidecar-token-0123456789abcdef0123456789"
)

type result struct {
	code   int
	stdout string
	stderr string
}

// engram runs one command in this process.
func engram(environ []string, stdin string, args ...string) result {
	var out, errb bytes.Buffer
	code := run(context.Background(), args, strings.NewReader(stdin), &out, &errb, environ)
	return result{code, out.String(), errb.String()}
}

func freeAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	return ln.Addr().String()
}

// syncBuffer is a bytes.Buffer safe to write from the server goroutine and
// read from the test.
type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}
func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// startServer runs `engram serve` in this process on a free port, with the
// sidecar pointed at an address where nothing listens. It returns the
// environment for client commands, the server's log, and a stop function
// that returns the exit code.
func startServer(t *testing.T, extra ...string) (environ []string, log *syncBuffer, stop func() int) {
	t.Helper()
	addr := freeAddr(t)
	environ = append([]string{
		"ENGRAM_DATA_DIR=" + filepath.Join(t.TempDir(), "data"),
		"ENGRAM_ADDR=" + addr,
		"ENGRAM_API_TOKEN=" + testAPIToken,
		"ENGRAM_SIDECAR_TOKEN=" + testSidecarToken,
		"ENGRAM_SIDECAR_URL=http://" + freeAddr(t),
		"ENGRAM_SHUTDOWN_TIMEOUT=2s",
	}, extra...)
	ctx, cancel := context.WithCancel(context.Background())
	log = &syncBuffer{}
	done := make(chan int, 1)
	go func() { done <- run(ctx, []string{"serve"}, strings.NewReader(""), io.Discard, log, environ) }()
	stopped := false
	stop = func() int {
		if stopped {
			return 0
		}
		stopped = true
		cancel()
		select {
		case code := <-done:
			return code
		case <-time.After(20 * time.Second):
			t.Fatal("serve did not stop")
			return -1
		}
	}
	t.Cleanup(func() { stop() })
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(20 * time.Millisecond) {
		if r := engram(environ, "", "health", "--json"); r.code == 0 {
			break
		}
		select {
		case code := <-done:
			t.Fatalf("serve exited with %d:\n%s", code, log.String())
		default:
		}
		if time.Now().After(deadline) {
			t.Fatalf("server did not come up:\n%s", log.String())
		}
	}
	return environ, log, stop
}

func TestRecordCommandsAgainstARunningServer(t *testing.T) {
	env, log, stop := startServer(t)

	r := engram(env, "", "put", "asha", "Asha's limit is 4200.")
	if r.code != 0 || r.stdout != "put asha at seq 1\n" {
		t.Fatalf("put: %+v", r)
	}
	r = engram(env, "Ravi's limit is 9100.\n", "put", "ravi", "-")
	if r.code != 0 || r.stdout != "put ravi at seq 2\n" {
		t.Fatalf("put from stdin: %+v", r)
	}
	r = engram(env, "", "put", "--json", "asha", "Asha's limit is 5000.")
	if r.code != 0 || !strings.Contains(r.stdout, `"seq": 3`) {
		t.Fatalf("put --json: %+v", r)
	}

	r = engram(env, "", "get", "asha")
	if r.code != 0 || r.stdout != "asha (seq 3)\nAsha's limit is 5000.\n" {
		t.Fatalf("get: %+v", r)
	}
	r = engram(env, "", "get", "asha", "--as-of", "2")
	if r.code != 0 || r.stdout != "asha (seq 1)\nAsha's limit is 4200.\n" {
		t.Fatalf("get --as-of after the id: %+v", r)
	}
	r = engram(env, "", "get", "--as-of=2", "--json", "ravi")
	var rec httpapi.Record
	if json.Unmarshal([]byte(r.stdout), &rec) != nil || rec != (httpapi.Record{ID: "ravi", Seq: 2, Text: "Ravi's limit is 9100."}) {
		t.Fatalf("get --json: %+v", r)
	}

	r = engram(env, "", "list")
	if r.code != 0 || r.stdout != "asha (seq 3): Asha's limit is 5000.\nravi (seq 2): Ravi's limit is 9100.\n" {
		t.Fatalf("list: %+v", r)
	}
	r = engram(env, "", "list", "--as-of", "1")
	if r.stdout != "asha (seq 1): Asha's limit is 4200.\n" {
		t.Fatalf("list --as-of: %+v", r)
	}

	r = engram(env, "", "delete", "ravi")
	if r.code != 0 || r.stdout != "deleted ravi at seq 4\n" {
		t.Fatalf("delete: %+v", r)
	}
	r = engram(env, "", "get", "ravi")
	if r.code != 1 || r.stdout != "" || !strings.Contains(r.stderr, "not_found") || !strings.Contains(r.stderr, "http 404") {
		t.Fatalf("get a deleted record: %+v", r)
	}
	if r = engram(env, "", "delete", "ravi"); r.code != 1 || !strings.Contains(r.stderr, "not_found") {
		t.Fatalf("delete twice: %+v", r)
	}
	if r = engram(env, "", "get", "asha", "--as-of", "99"); r.code != 1 || !strings.Contains(r.stderr, "future_as_of") {
		t.Fatalf("future as-of: %+v", r)
	}
	if r = engram(env, "", "put", "x", "   "); r.code != 1 || !strings.Contains(r.stderr, "empty_text") {
		t.Fatalf("blank text: %+v", r)
	}

	// Ask needs the sidecar, which is not there: the error says so.
	r = engram(env, "", "ask", "What is Asha's limit?")
	if r.code != 1 || r.stdout != "" || !strings.Contains(r.stderr, "runtime_unavailable") || !strings.Contains(r.stderr, "make runtime") {
		t.Fatalf("ask without a sidecar: %+v", r)
	}

	r = engram(env, "", "health")
	if r.code != 0 || !strings.Contains(r.stdout, "status:              degraded") || !strings.Contains(r.stdout, "codec:               f16") ||
		!strings.Contains(r.stdout, "last sequence:       4") || !strings.Contains(r.stdout, "background merges:   ok") ||
		!strings.Contains(r.stdout, "not reachable") {
		t.Fatalf("health: %+v", r)
	}
	r = engram(env, "", "stats", "--server")
	for _, want := range []string{"records:             1\n", "versions:            4\n", "text bytes:          21\n", "segment bytes:       0\n", "codec:               f16\n"} {
		if r.code != 0 || !strings.Contains(r.stdout, want) {
			t.Fatalf("stats --server lacks %q: %+v", want, r)
		}
	}
	if r = engram(env, "", "verify", "--server"); r.code != 0 || !strings.HasPrefix(r.stdout, "ok:") {
		t.Fatalf("verify --server: %+v", r)
	}

	// While the server holds the data directory the offline forms say so.
	for _, cmd := range []string{"stats", "verify"} {
		r = engram(env, "", cmd)
		if r.code != 1 || !strings.Contains(r.stderr, "in use by another engram process") || !strings.Contains(r.stderr, "--server") {
			t.Fatalf("%s while serving: %+v", cmd, r)
		}
	}

	if code := stop(); code != 0 {
		t.Fatalf("serve exited with %d:\n%s", code, log.String())
	}
	logged := log.String()
	for _, want := range []string{"listening", "stopped", "does not answer"} {
		if !strings.Contains(logged, want) {
			t.Errorf("server log lacks %q:\n%s", want, logged)
		}
	}
	for _, secret := range []string{testAPIToken, testSidecarToken, "Asha's limit"} {
		if strings.Contains(logged, secret) {
			t.Errorf("server log holds %q:\n%s", secret, logged)
		}
	}

	// With the server stopped, the offline forms work and nothing listens.
	r = engram(env, "", "stats", "--json")
	var st httpapi.Stats
	if r.code != 0 || json.Unmarshal([]byte(r.stdout), &st) != nil || st.Records != 1 || st.Versions != 4 || st.TextBytes != 21 || st.Codec != "f16" {
		t.Fatalf("offline stats: %+v", r)
	}
	if r = engram(env, "", "verify"); r.code != 0 || !strings.HasPrefix(r.stdout, "ok:") {
		t.Fatalf("offline verify: %+v", r)
	}
	if r = engram(env, "", "list"); r.code != 1 || !strings.Contains(r.stderr, "no engram server at") {
		t.Fatalf("list with no server: %+v", r)
	}
}

func TestHostileIDsThroughTheCLI(t *testing.T) {
	env, _, _ := startServer(t)
	ids := []string{"../../etc/passwd", "..", ".", "a/b", "/", "a?b#c", "a b", "%2e%2e", "tab\there", "日本", "-", "--json"}
	for i, id := range ids {
		r := engram(env, "", "put", "--", id, fmt.Sprintf("record %d", i))
		if r.code != 0 {
			t.Fatalf("put %q: %+v", id, r)
		}
		r = engram(env, "", "get", "--json", "--", id)
		var rec httpapi.Record
		if r.code != 0 || json.Unmarshal([]byte(r.stdout), &rec) != nil || rec.ID != id || rec.Text != fmt.Sprintf("record %d", i) {
			t.Fatalf("get %q: %+v", id, r)
		}
	}
	r := engram(env, "", "list", "--json")
	var list httpapi.ListReply
	if json.Unmarshal([]byte(r.stdout), &list) != nil || len(list.Records) != len(ids) {
		t.Fatalf("list: %+v", r)
	}
	// In plain output an id with a control character is quoted.
	if r = engram(env, "", "list"); !strings.Contains(r.stdout, `"tab\there" (seq 9): record 8`) {
		t.Fatalf("plain list: %+v", r)
	}
	for _, id := range ids {
		if r := engram(env, "", "delete", "--", id); r.code != 0 {
			t.Fatalf("delete %q: %+v", id, r)
		}
	}
	if r = engram(env, "", "list"); r.stdout != "no records\n" {
		t.Fatalf("after deleting all: %+v", r)
	}
}

func TestClientNeedsTheRightToken(t *testing.T) {
	env, _, _ := startServer(t)
	without := func(drop string, add ...string) []string {
		var out []string
		for _, kv := range env {
			if !strings.HasPrefix(kv, drop+"=") {
				out = append(out, kv)
			}
		}
		return append(out, add...)
	}
	r := engram(without("ENGRAM_API_TOKEN"), "", "list")
	if r.code != 1 || !strings.Contains(r.stderr, "no API token") {
		t.Fatalf("no token: %+v", r)
	}
	wrong := "wrong-token-0123456789abcdef0123456789abcdef"
	r = engram(without("ENGRAM_API_TOKEN", "ENGRAM_API_TOKEN="+wrong), "", "list")
	if r.code != 1 || !strings.Contains(r.stderr, "unauthorized") || !strings.Contains(r.stderr, "http 401") || strings.Contains(r.stderr, wrong) {
		t.Fatalf("wrong token: %+v", r)
	}
	// The sidecar's token does not open the API.
	r = engram(without("ENGRAM_API_TOKEN", "ENGRAM_API_TOKEN="+testSidecarToken), "", "health")
	if r.code != 1 || !strings.Contains(r.stderr, "unauthorized") {
		t.Fatalf("sidecar token on the API: %+v", r)
	}
}

func TestServeRefusesToStartWithoutTokens(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "data")
	base := []string{"ENGRAM_DATA_DIR=" + dir, "ENGRAM_ADDR=" + freeAddr(t)}
	for _, tc := range []struct {
		env  []string
		want string
	}{
		{nil, "no API token"},
		{[]string{"ENGRAM_API_TOKEN=" + testAPIToken}, "no sidecar token"},
		{[]string{"ENGRAM_SIDECAR_TOKEN=" + testSidecarToken}, "no API token"},
		{[]string{"ENGRAM_API_TOKEN=" + testAPIToken, "ENGRAM_SIDECAR_TOKEN=" + testAPIToken}, "are the same"},
	} {
		r := engram(append(base, tc.env...), "", "serve")
		if r.code != 1 || !strings.Contains(r.stderr, tc.want) || strings.Contains(r.stderr, testAPIToken) {
			t.Errorf("%q: %+v", tc.env, r)
		}
	}
	if r := engram(base, "", "stats"); r.code != 1 || !strings.Contains(r.stderr, "no engram store in") {
		t.Fatalf("a refused serve left a data directory, or stats made one: %+v", r)
	}
}

func TestServeRefusesAnotherCodec(t *testing.T) {
	env, _, stop := startServer(t)
	stop()
	r := engram(append(env, "ENGRAM_CODEC=q8"), "", "serve")
	if r.code != 1 || !strings.Contains(r.stderr, `created with codec "f16"`) || !strings.Contains(r.stderr, "rm -r") {
		t.Fatalf("%+v", r)
	}
	// stats and verify do not care which codec is configured.
	if r = engram(append(env, "ENGRAM_CODEC=q8"), "", "stats"); r.code != 0 || !strings.Contains(r.stdout, "codec:               f16") {
		t.Fatalf("offline stats under another codec: %+v", r)
	}
}

func TestUsageAndConfigErrors(t *testing.T) {
	env := []string{"ENGRAM_API_TOKEN=" + testAPIToken}
	for _, tc := range []struct {
		args []string
		code int
		want string
	}{
		{nil, 2, "usage: engram"},
		{[]string{"frobnicate"}, 2, `unknown command "frobnicate"`},
		{[]string{"put", "only-id"}, 2, "usage: engram put"},
		{[]string{"put", "a", "b", "c"}, 2, "usage: engram put"},
		{[]string{"get"}, 2, "usage: engram get"},
		{[]string{"get", "x", "--as-of", "minus"}, 2, "invalid value"},
		{[]string{"delete"}, 2, "usage: engram delete"},
		{[]string{"list", "extra"}, 2, "usage: engram list"},
		{[]string{"ask"}, 2, "usage: engram ask"},
		{[]string{"ask", "two", "questions"}, 2, "usage: engram ask"},
		{[]string{"ask", "--nope", "q"}, 2, "flag provided but not defined"},
		{[]string{"stats", "extra"}, 2, "usage: engram stats"},
		{[]string{"serve", "extra"}, 2, "serve takes no arguments"},
		{[]string{"list", "--addr", "nonsense"}, 2, "--addr"},
	} {
		r := engram(env, "", tc.args...)
		if r.code != tc.code || !strings.Contains(r.stderr, tc.want) {
			t.Errorf("%q: %+v", tc.args, r)
		}
	}
	if r := engram(nil, "", "help"); r.code != 0 || !strings.Contains(r.stdout, "usage: engram") {
		t.Errorf("help: %+v", r)
	}
	if r := engram(nil, "", "ask", "-h"); r.code != 0 || !strings.Contains(r.stderr, "-strict") {
		t.Errorf("ask -h: %+v", r)
	}
	r := engram([]string{"ENGRAM_CODEC=zip", "ENGRAM_ASK_TIMEOUT=never"}, "", "list")
	if r.code != 2 || !strings.Contains(r.stderr, "ENGRAM_CODEC") || !strings.Contains(r.stderr, "ENGRAM_ASK_TIMEOUT") {
		t.Errorf("bad config: %+v", r)
	}
}

// fakeAPI answers /v1/ask with a fixed reply, so the ask command's output
// can be checked without a model.
func fakeAPI(t *testing.T, status int, reply any) (environ []string, got *httpapi.AskRequest) {
	t.Helper()
	got = &httpapi.AskRequest{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+testAPIToken || r.Header.Get("Content-Type") != "application/json" || r.Header.Get("Origin") != "" {
			t.Errorf("request headers: %v", r.Header)
		}
		*got = httpapi.AskRequest{}
		json.NewDecoder(r.Body).Decode(got)
		w.WriteHeader(status)
		json.NewEncoder(w).Encode(reply)
	}))
	t.Cleanup(srv.Close)
	return []string{"ENGRAM_API_TOKEN=" + testAPIToken, "ENGRAM_ADDR=" + strings.TrimPrefix(srv.URL, "http://")}, got
}

func TestAskOutput(t *testing.T) {
	env, got := fakeAPI(t, 200, httpapi.AskReply{
		Text: "4200", AsOf: 7, Records: []string{"asha", "ravi"}, Rebuilt: 2, ContextTokens: 57,
		FirstTokenNS: 123_400_000, TotalNS: 456_700_000, Skipped: []httpapi.Skipped{},
	})
	r := engram(env, "", "ask", "--as-of", "7", "--id", "asha", "--id", "ravi", "--mode", "text", "--max-tokens", "12", "--strict", "What is Asha's limit?")
	want := "4200\n(as of seq 7; records used: asha, ravi; segments built: 2; context tokens: 57; first token 123ms, total 457ms)\n"
	if r.code != 0 || r.stdout != want || r.stderr != "" {
		t.Fatalf("ask: %+v", r)
	}
	if got.Query != "What is Asha's limit?" || got.AsOf != 7 || strings.Join(got.IDs, ",") != "asha,ravi" ||
		got.Mode != "text" || got.MaxTokens != 12 || !got.Strict {
		t.Fatalf("server got %+v", got)
	}
	r = engram(env, "", "ask", "q")
	if got.AsOf != 0 || got.IDs != nil || got.Mode != "" || got.MaxTokens != 0 || got.Strict {
		t.Fatalf("defaults: server got %+v", got)
	}
	r = engram(env, "", "ask", "--json", "q")
	var a httpapi.AskReply
	if r.code != 0 || json.Unmarshal([]byte(r.stdout), &a) != nil || a.Text != "4200" || a.Skipped == nil {
		t.Fatalf("ask --json: %+v", r)
	}
}

// An answer that left a record out must say so, right next to the answer.
func TestAskWarnsAboutSkippedRecords(t *testing.T) {
	skipped := []httpapi.Skipped{
		{ID: "notes/draft", Seq: 4, Reason: "holds the control token <|im_end|>"},
		{ID: "long\nid", Seq: 9, Reason: "is 2000 tokens, limit 1024"},
	}
	env, _ := fakeAPI(t, 200, httpapi.AskReply{Text: "4200", AsOf: 9, Records: []string{"asha"}, Skipped: skipped})
	r := engram(env, "", "ask", "q")
	want := "4200\n" +
		"WARNING: this answer did not use 2 live record(s) that the runtime refused:\n" +
		"  notes/draft (seq 4): holds the control token <|im_end|>\n" +
		"  \"long\\nid\" (seq 9): is 2000 tokens, limit 1024\n" +
		"(as of seq 9; records used: asha; segments built: 0; context tokens: 0; first token 0s, total 0s)\n"
	if r.code != 0 || r.stdout != want {
		t.Fatalf("ask:\n%s\nwant:\n%s", r.stdout, want)
	}
	r = engram(env, "", "ask", "--json", "q")
	var a httpapi.AskReply
	if json.Unmarshal([]byte(r.stdout), &a) != nil || len(a.Skipped) != 2 || a.Skipped[0] != skipped[0] {
		t.Fatalf("ask --json: %+v", r)
	}
}

func TestAskListsRefusedRecordsOnFailure(t *testing.T) {
	env, _ := fakeAPI(t, 422, httpapi.ErrorReply{Error: httpapi.ErrorBody{
		Code: "records_refused", Message: "the runtime refuses 1 record(s)",
		Skipped: []httpapi.Skipped{{ID: "notes/draft", Seq: 4, Reason: "holds a control token"}},
	}})
	r := engram(env, "", "ask", "--strict", "q")
	if r.code != 1 || r.stdout != "" || !strings.Contains(r.stderr, "records_refused") ||
		!strings.Contains(r.stderr, "  refused: notes/draft (seq 4): holds a control token\n") {
		t.Fatalf("%+v", r)
	}
}

func TestClientDoesNotFollowRedirectsOrTrustOtherServers(t *testing.T) {
	hits := 0
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits++ }))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+r.URL.Path, http.StatusTemporaryRedirect)
	}))
	defer srv.Close()
	env := []string{"ENGRAM_API_TOKEN=" + testAPIToken, "ENGRAM_ADDR=" + strings.TrimPrefix(srv.URL, "http://")}
	r := engram(env, "", "list")
	if r.code != 1 || hits != 0 || !strings.Contains(r.stderr, "not an engram error") {
		t.Fatalf("hits=%d %+v", hits, r)
	}
}

func TestTimeoutFlag(t *testing.T) {
	block := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { <-block }))
	defer srv.Close()
	defer close(block)
	env := []string{"ENGRAM_API_TOKEN=" + testAPIToken, "ENGRAM_ADDR=" + strings.TrimPrefix(srv.URL, "http://")}
	r := engram(env, "", "ask", "--timeout", "50ms", "q")
	if r.code != 1 || !strings.Contains(r.stderr, "deadline exceeded") {
		t.Fatalf("%+v", r)
	}
}
