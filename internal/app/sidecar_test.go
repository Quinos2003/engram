package app

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/adapters/outbound/sidecar"
	"github.com/Quinos2003/engram/internal/config"
	"github.com/Quinos2003/engram/internal/core/domain"
)

func sidecarConfig(url string) config.Sidecar {
	c := config.Default().Sidecar
	c.URL = url
	c.Token = config.NewSecret(sidecarToken)
	c.ShortTimeout = 2 * time.Second
	return c
}

func TestSidecarClientSendsTheToken(t *testing.T) {
	var mu sync.Mutex
	var got []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		got = append(got, r.Header.Get("Authorization"))
		mu.Unlock()
		w.Write([]byte(`{"status":"ok"}`))
	}))
	defer srv.Close()
	c, err := newSidecar(sidecarConfig(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Health(context.Background()); err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0] != "Bearer "+sidecarToken {
		t.Fatalf("sidecar saw Authorization %q", got)
	}
}

// A redirect must not carry the token to another address.
func TestSidecarClientDoesNotFollowRedirects(t *testing.T) {
	elsewhere := 0
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { elsewhere++ }))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, other.URL+"/healthz", http.StatusTemporaryRedirect)
	}))
	defer srv.Close()
	c, err := newSidecar(sidecarConfig(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Health(context.Background()); err == nil {
		t.Fatal("a redirect counted as healthy")
	}
	if elsewhere != 0 {
		t.Fatal("the redirect was followed")
	}
}

func TestSidecarErrorsDoNotHoldTheToken(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close() // nothing listens there now
	c, err := newSidecar(sidecarConfig(url))
	if err != nil {
		t.Fatal(err)
	}
	err = c.Health(context.Background())
	if err == nil {
		t.Fatal("no error from a dead address")
	}
	if strings.Contains(err.Error(), sidecarToken) {
		t.Fatalf("the error holds the token: %v", err)
	}
	if p, ok := Classify(err); !ok || p.Code != "runtime_unavailable" || strings.Contains(p.Message, sidecarToken) {
		t.Fatalf("classified as %+v %v", p, ok)
	}
}

// authSidecar is a stand-in for the sidecar that checks the bearer token
// the way the real one does: 401 and {"error": {"code": "unauthorized"}}.
func authSidecar(t *testing.T, token string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+token {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			w.Write([]byte(`{"error":{"code":"unauthorized","message":"missing or wrong bearer token"}}`))
			return
		}
		w.Write([]byte(`{"status":"ok"}`))
	}))
	t.Cleanup(srv.Close)
	return srv
}

// A wrong or missing sidecar token must fail as an auth error that names
// the setting, at start-up, in health and on an ask, and must never show
// the token.
func TestWrongOrMissingSidecarTokenFailsClearly(t *testing.T) {
	const right = "the-right-sidecar-token-0123456789abcdef"
	srv := authSidecar(t, right)
	for name, tok := range map[string]string{"wrong": sidecarToken, "missing": ""} {
		cfg := testConfig(t)
		cfg.Sidecar.URL = srv.URL
		cfg.Sidecar.Token = config.NewSecret(tok)
		cfg.Sidecar.ShortTimeout = 2 * time.Second
		a, err := Open(cfg, Options{}) // the real sidecar client
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { a.Close() })
		clean := func(where, s string) {
			t.Helper()
			for _, secret := range []string{right, sidecarToken, apiToken} {
				if strings.Contains(s, secret) {
					t.Errorf("%s token, %s: the message holds a token: %s", name, where, s)
				}
			}
			if !strings.Contains(s, "refused engram's token") || !strings.Contains(s, "ENGRAM_SIDECAR_TOKEN") {
				t.Errorf("%s token, %s: not a clear auth error: %s", name, where, s)
			}
		}

		// Serve refuses to start.
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		err = a.Serve(context.Background(), ln)
		if !errors.Is(err, ErrSidecarAuth) {
			t.Fatalf("%s token: Serve returned %v", name, err)
		}
		clean("serve", err.Error())
		if c, err := net.DialTimeout("tcp", ln.Addr().String(), time.Second); err == nil {
			c.Close()
			t.Fatalf("%s token: still listening after the refusal", name)
		}

		// Health says why.
		h := a.Health(context.Background())
		if h.Status != "degraded" {
			t.Errorf("%s token: health status %q", name, h.Status)
		}
		clean("health", h.Runtime)

		// An ask is a 502 with the auth code, not a generic failure.
		mustPut(t, a, "x", "some text")
		_, err = a.Store().Ask(context.Background(), domain.AskRequest{Query: "q"})
		if err == nil {
			t.Fatalf("%s token: the ask succeeded", name)
		}
		if strings.Contains(err.Error(), right) || (tok != "" && strings.Contains(err.Error(), tok)) {
			t.Errorf("%s token: the ask error holds a token: %v", name, err)
		}
		r := do(t, a, "POST", "/v1/ask", `{"query":"q"}`, apiToken)
		if r.status != http.StatusBadGateway || !strings.Contains(r.body, `"runtime_auth"`) {
			t.Fatalf("%s token: ask over HTTP: %d %s", name, r.status, r.body)
		}
		clean("ask", r.body)
		// Records do not need the sidecar.
		if r := do(t, a, "GET", "/v1/records/x", "", apiToken); r.status != 200 {
			t.Errorf("%s token: get: %d %s", name, r.status, r.body)
		}
	}

	// With the right token the same app serves.
	cfg := testConfig(t)
	cfg.Sidecar.URL = srv.URL
	cfg.Sidecar.Token = config.NewSecret(right)
	a, err := Open(cfg, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	if h := a.Health(context.Background()); h.Status != "ok" || h.Runtime != "ok" {
		t.Fatalf("right token: health %+v", h)
	}
}

// A 403 from the sidecar is about the Host or Origin, not the token. It
// must not be reported as a bad token.
func TestSidecarForbiddenIsNotCalledABadToken(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusForbidden)
		w.Write([]byte(`{"error":{"code":"forbidden","message":"host is not a loopback name"}}`))
	}))
	defer srv.Close()
	cfg := testConfig(t)
	cfg.Sidecar.URL = srv.URL
	cfg.Sidecar.ShortTimeout = 2 * time.Second
	a, err := Open(cfg, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	check := func(where, s string) {
		t.Helper()
		if strings.Contains(s, "refused engram's token") {
			t.Errorf("%s: a 403 was reported as a bad token: %s", where, s)
		}
		if !strings.Contains(s, "before checking the token") || !strings.Contains(s, "ENGRAM_SIDECAR_URL") || !strings.Contains(s, "loopback") {
			t.Errorf("%s: not a clear forbidden error: %s", where, s)
		}
		if strings.Contains(s, sidecarToken) {
			t.Errorf("%s: the message holds the token: %s", where, s)
		}
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	err = a.Serve(context.Background(), ln)
	if !errors.Is(err, ErrSidecarForbidden) || errors.Is(err, ErrSidecarAuth) {
		t.Fatalf("Serve returned %v", err)
	}
	check("serve", err.Error())
	check("health", a.Health(context.Background()).Runtime)

	mustPut(t, a, "x", "some text")
	r := do(t, a, "POST", "/v1/ask", `{"query":"q"}`, apiToken)
	if r.status != http.StatusBadGateway || !strings.Contains(r.body, `"runtime_forbidden"`) {
		t.Fatalf("ask over HTTP: %d %s", r.status, r.body)
	}
	check("ask", r.body)
}

func TestSidecarRefusal(t *testing.T) {
	for status, want := range map[int]error{401: ErrSidecarAuth, 403: ErrSidecarForbidden, 400: nil, 500: nil} {
		got := sidecarRefusal(fmt.Errorf("wrapped: %w", &sidecar.Error{Status: status, Code: "c", Message: "m"}))
		if got != want {
			t.Errorf("status %d: got %v, want %v", status, got, want)
		}
	}
	if sidecarRefusal(errors.New("other")) != nil || sidecarRefusal(nil) != nil {
		t.Error("an unrelated error counted as a refusal")
	}
}
