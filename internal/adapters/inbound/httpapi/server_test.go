package httpapi

import (
	"context"
	"io"
	"net"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"
)

func listen(t *testing.T) net.Listener {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	return ln
}

func TestServeAnswersAndStopsWhenCancelled(t *testing.T) {
	ln := listen(t)
	h, _ := newAPI(Options{LoopbackOnly: true})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- Serve(ctx, ln, h, time.Second, time.Second) }()

	url := "http://" + ln.Addr().String()
	req, _ := http.NewRequest("PUT", url+"/v1/records/"+EscapeID("a/b"), strings.NewReader(`{"text":"t"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+testToken)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 200 || !strings.Contains(string(body), `"id":"a/b"`) {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("clean shutdown returned %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Serve did not return")
	}
	if c, err := net.DialTimeout("tcp", ln.Addr().String(), time.Second); err == nil {
		c.Close()
		t.Fatal("still listening after shutdown")
	}
}

func TestServeWaitsForARequestInFlight(t *testing.T) {
	ln := listen(t)
	f := &fakeStore{block: make(chan struct{})}
	h := mustNew(f, Options{})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- Serve(ctx, ln, h, time.Minute, 30*time.Second) }()

	got := make(chan int, 1)
	go func() {
		resp, err := postAsk(ln)
		if err != nil {
			got <- 0
			return
		}
		resp.Body.Close()
		got <- resp.StatusCode
	}()
	waitAsked(t, f)
	cancel()
	select {
	case err := <-done:
		t.Fatalf("Serve returned (%v) while a request was running", err)
	case <-time.After(100 * time.Millisecond):
	}
	close(f.block)
	if code := <-got; code != 200 {
		t.Fatalf("request in flight got %d", code)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func TestServeCancelsRequestsThatOutliveTheShutdownTimeout(t *testing.T) {
	ln := listen(t)
	f := &fakeStore{block: make(chan struct{})} // never closed: only the context ends the ask
	h := mustNew(f, Options{})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- Serve(ctx, ln, h, time.Minute, 50*time.Millisecond) }()

	go func() {
		resp, err := postAsk(ln)
		if err == nil {
			resp.Body.Close()
		}
	}()
	waitAsked(t, f)
	cancel()
	select {
	case err := <-done:
		if err == nil || !strings.Contains(err.Error(), "cancelled") {
			t.Fatalf("got %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Serve did not return")
	}
}

func TestServeReportsAListenerFailure(t *testing.T) {
	ln := listen(t)
	ln.Close()
	h, _ := newAPI(Options{})
	if err := Serve(context.Background(), ln, h, time.Second, time.Second); err == nil {
		t.Fatal("no error from a closed listener")
	}
}

func waitAsked(t *testing.T, f *fakeStore) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		f.mu.Lock()
		n := len(f.asked)
		f.mu.Unlock()
		if n > 0 {
			return
		}
	}
	t.Fatal("the request never reached the store")
}

func postAsk(ln net.Listener) (*http.Response, error) {
	req, _ := http.NewRequest("POST", "http://"+ln.Addr().String()+"/v1/ask", strings.NewReader(`{"query":"q"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+testToken)
	return http.DefaultClient.Do(req)
}

func TestInflightDrainWaitsForHandlersAndRefusesNewOnes(t *testing.T) {
	f := newInflight()
	if !f.enter() || !f.enter() {
		t.Fatal("enter refused before drain")
	}
	idle := f.drain()
	if f.enter() {
		t.Fatal("a handler started after drain")
	}
	select {
	case <-idle:
		t.Fatal("idle with two handlers running")
	default:
	}
	f.leave()
	select {
	case <-idle:
		t.Fatal("idle with one handler running")
	default:
	}
	f.leave()
	select {
	case <-idle:
	case <-time.After(time.Second):
		t.Fatal("not idle after the last handler left")
	}
	<-f.drain() // a second drain returns the same closed channel

	select {
	case <-newInflight().drain():
	case <-time.After(time.Second):
		t.Fatal("draining with nothing running did not finish")
	}
}

// Handlers entering and leaving while drain runs must not race: run with
// -race.
func TestInflightUnderConcurrentEnterAndDrain(t *testing.T) {
	for round := 0; round < 200; round++ {
		f := newInflight()
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for j := 0; j < 20; j++ {
					if f.enter() {
						f.leave()
					}
				}
			}()
		}
		idle := f.drain()
		wg.Wait()
		select {
		case <-idle:
		case <-time.After(5 * time.Second):
			t.Fatal("never idle")
		}
	}
}
