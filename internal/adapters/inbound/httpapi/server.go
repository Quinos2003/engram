package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"sync"
	"time"
)

// Serve answers requests on ln with h until ctx is cancelled, then shuts
// down: it stops accepting, gives requests in flight up to shutdownTimeout
// to finish, and after that cancels their contexts and closes their
// connections. It returns once no handler is running, so the caller can
// close the store. longest is the longest any request may take; the write
// timeout is set just past it.
func Serve(ctx context.Context, ln net.Listener, h http.Handler, longest, shutdownTimeout time.Duration) error {
	base, cancelBase := context.WithCancel(context.Background())
	defer cancelBase()
	running := newInflight()
	srv := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !running.enter() {
				// The server is past its shutdown timeout and the store
				// is about to close.
				writeProblem(w, Problem{Status: http.StatusServiceUnavailable, Code: "shutting_down", Message: "the server is shutting down"})
				return
			}
			defer running.leave()
			h.ServeHTTP(w, r)
		}),
		BaseContext:       func(net.Listener) context.Context { return base },
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       time.Minute,
		WriteTimeout:      longest + 30*time.Second,
		IdleTimeout:       2 * time.Minute,
		MaxHeaderBytes:    64 << 10,
	}
	failed := make(chan error, 1)
	go func() { failed <- srv.Serve(ln) }()

	select {
	case err := <-failed:
		return fmt.Errorf("httpapi: %w", err)
	case <-ctx.Done():
	}
	sctx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
	defer cancel()
	err := srv.Shutdown(sctx)
	if err != nil {
		// Requests are still running. Cancel them and drop the connections.
		cancelBase()
		srv.Close()
		err = fmt.Errorf("httpapi: requests still running after %s were cancelled", shutdownTimeout)
	}
	<-failed // Serve has returned http.ErrServerClosed
	select {
	case <-running.drain():
	case <-time.After(10 * time.Second):
		err = errors.Join(err, errors.New("httpapi: a handler did not stop after it was cancelled"))
	}
	return err
}

// inflight counts running handlers. Once drain is called no handler may
// start, so the count can only fall, and the channel drain returns is
// closed when it reaches zero. A sync.WaitGroup does not fit here: a
// handler calling Add while the shutdown path calls Wait at a count of
// zero is a misuse the WaitGroup does not allow.
type inflight struct {
	mu      sync.Mutex
	n       int
	closing bool
	idle    chan struct{}
}

func newInflight() *inflight { return &inflight{idle: make(chan struct{})} }

// enter reports whether a handler may start.
func (f *inflight) enter() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closing {
		return false
	}
	f.n++
	return true
}

func (f *inflight) leave() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.n--
	if f.closing && f.n == 0 {
		close(f.idle)
	}
}

// drain stops new handlers from starting and returns a channel that is
// closed when none is running.
func (f *inflight) drain() <-chan struct{} {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.closing {
		f.closing = true
		if f.n == 0 {
			close(f.idle)
		}
	}
	return f.idle
}
