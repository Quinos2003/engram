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
	var running sync.WaitGroup
	srv := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			running.Add(1)
			defer running.Done()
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
	done := make(chan struct{})
	go func() { running.Wait(); close(done) }()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		err = errors.Join(err, errors.New("httpapi: a handler did not stop after it was cancelled"))
	}
	return err
}
