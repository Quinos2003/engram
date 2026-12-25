package app

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/config"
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
