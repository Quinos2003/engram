// Command engram runs the store and talks to it.
//
//	engram serve                         run the HTTP API
//	engram put ID TEXT                   write a record version ("-" reads the text from stdin)
//	engram get ID                        print a record
//	engram delete ID                     delete a record
//	engram list                          list live records
//	engram ask QUESTION                  answer from the records
//	engram health                        ask the server how it is
//	engram stats                         counts and sizes
//	engram verify                        check every block of the record log
//
// Settings come from ENGRAM_ environment variables; see the README. The
// client commands talk to the server at ENGRAM_ADDR and send
// ENGRAM_API_TOKEN. stats and verify open the data directory themselves,
// which needs the server to be stopped; with --server they ask a running
// server instead.
package main

import (
	"context"
	"os"
	"os/signal"
	"syscall"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	code := run(ctx, os.Args[1:], os.Stdin, os.Stdout, os.Stderr, os.Environ())
	stop()
	os.Exit(code)
}
