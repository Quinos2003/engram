package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/Quinos2003/engram/internal/config"
)

const (
	exitOK    = 0
	exitError = 1
	exitUsage = 2
)

const usage = `usage: engram <command> [flags] [arguments]

  serve                     run the HTTP API in the foreground
  put ID TEXT               write a new version of a record; TEXT "-" reads stdin
  get ID                    print a record                      [--as-of N]
  delete ID                 delete a record
  list                      list live records                   [--as-of N]
  ask QUESTION              answer from the records             [--as-of N] [--id ID]... [--mode segments|text]
                                                                [--max-tokens N] [--strict]
  health                    ask the server how it is
  stats                     records, versions, bytes, tables    [--server]
  verify                    check the whole record log          [--server]

Every command but serve takes --json. Commands that call the server take
--addr HOST:PORT (default ENGRAM_ADDR) and --timeout. Put "--" before an
argument that starts with "-".

Settings are ENGRAM_ environment variables. The ones most used:
  ENGRAM_DATA_DIR            data directory (default "data")
  ENGRAM_CODEC               f16 (default), f32 or q8
  ENGRAM_ADDR                API address (default 127.0.0.1:8766)
  ENGRAM_API_TOKEN[_FILE]    token the API requires and the CLI sends
  ENGRAM_SIDECAR_URL         model sidecar (default http://127.0.0.1:8765)
  ENGRAM_SIDECAR_TOKEN[_FILE]  token the sidecar requires
The README lists the rest.
`

// env is what a command gets to work with.
type env struct {
	ctx    context.Context
	stdin  io.Reader
	stdout io.Writer
	stderr io.Writer
	cfg    config.Config
	// environ is the raw environment, for the unknown-variable warning.
	environ []string
	// tty is true when stdout is a terminal. Record text and model output
	// are then escaped; see termSafe.
	tty bool
}

// printText prints record text or model output on its own line, escaped if
// stdout is a terminal and exact otherwise.
func (e *env) printText(s string) {
	fmt.Fprintln(e.stdout, e.safe(s))
}

func (e *env) safe(s string) string {
	if e.tty {
		return termSafe(s)
	}
	return s
}

type command struct {
	run func(e *env, args []string) error
}

var commands = map[string]command{
	"serve":  {cmdServe},
	"put":    {cmdPut},
	"get":    {cmdGet},
	"delete": {cmdDelete},
	"list":   {cmdList},
	"ask":    {cmdAsk},
	"health": {cmdHealth},
	"stats":  {cmdStats},
	"verify": {cmdVerify},
}

// usageError is a mistake in how the command was called.
type usageError struct{ msg string }

func (e *usageError) Error() string { return e.msg }

func usagef(format string, a ...any) error { return &usageError{fmt.Sprintf(format, a...)} }

// run is main without the process: it returns the exit code.
func run(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer, environ []string) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return exitUsage
	}
	name := args[0]
	if name == "help" || name == "-h" || name == "--help" {
		fmt.Fprint(stdout, usage)
		return exitOK
	}
	cmd, ok := commands[name]
	if !ok {
		fmt.Fprintf(stderr, "engram: unknown command %q\n\n%s", name, usage)
		return exitUsage
	}
	cfg, err := config.FromEnv(environ)
	if err != nil {
		fmt.Fprintf(stderr, "engram: %v\n", err)
		return exitUsage
	}
	e := &env{ctx: ctx, stdin: stdin, stdout: stdout, stderr: stderr, cfg: cfg, environ: environ, tty: isTerminal(stdout)}
	err = cmd.run(e, args[1:])
	var ue *usageError
	switch {
	case err == nil:
		return exitOK
	case errors.Is(err, flag.ErrHelp):
		return exitOK
	case errors.As(err, &ue):
		fmt.Fprintf(stderr, "engram %s: %s\n", name, ue.msg)
		return exitUsage
	}
	msg := err.Error()
	if isTerminal(stderr) {
		// A server message can quote a record id or a refusal reason.
		msg = termSafe(msg)
	}
	printError(stderr, name, msg, err)
	return exitError
}

// flags is a flag set with the options every command shares.
type flags struct {
	*flag.FlagSet
	json    bool
	addr    string
	timeout time.Duration
}

// newFlags makes the flag set for a command. client adds --addr and
// --timeout.
func newFlags(e *env, name string, client bool) *flags {
	f := &flags{FlagSet: flag.NewFlagSet("engram "+name, flag.ContinueOnError)}
	f.SetOutput(e.stderr)
	f.BoolVar(&f.json, "json", false, "print JSON")
	if client {
		f.StringVar(&f.addr, "addr", e.cfg.Addr, "server address, host:port")
		f.DurationVar(&f.timeout, "timeout", 0, "give up after this long (default: the server's own limits)")
	}
	return f
}

// parse reads flags that may come before, between or after the positional
// arguments, and returns the positionals. Everything after "--" is
// positional.
func (f *flags) parse(args []string) ([]string, error) {
	var rest []string
	for i, a := range args {
		if a == "--" {
			args, rest = args[:i], args[i+1:]
			break
		}
	}
	var pos []string
	for {
		if err := f.Parse(args); err != nil {
			if errors.Is(err, flag.ErrHelp) {
				return nil, err
			}
			return nil, &usageError{err.Error()}
		}
		if f.NArg() == 0 {
			break
		}
		pos = append(pos, f.Arg(0))
		args = f.Args()[1:]
	}
	return append(pos, rest...), nil
}

// idList collects a repeated --id flag.
type idList []string

func (l *idList) String() string     { return strings.Join(*l, ",") }
func (l *idList) Set(v string) error { *l = append(*l, v); return nil }
