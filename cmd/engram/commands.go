package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
	"github.com/Quinos2003/engram/internal/app"
	"github.com/Quinos2003/engram/internal/config"
	"github.com/Quinos2003/engram/internal/core/domain"
)

func printJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

// printError writes a failure to stderr. A refused-records error lists the
// records, because the message alone does not say which they are. IDs and
// reasons go through show, which quotes anything with a control character.
func printError(w io.Writer, name, msg string, err error) {
	fmt.Fprintf(w, "engram %s: %s\n", name, msg)
	var ae *apiError
	if errors.As(err, &ae) {
		for _, s := range ae.Body.Skipped {
			fmt.Fprintf(w, "  refused: %s (seq %d): %s\n", show(s.ID), s.Seq, show(s.Reason))
		}
	}
}

// show prints an ID or a text on one line. A string with a control
// character, or one that would be confused with its neighbours, is quoted.
func show(s string) string {
	if s == "" || strings.TrimSpace(s) != s {
		return strconv.Quote(s)
	}
	for _, r := range s {
		if !unicode.IsPrint(r) {
			return strconv.Quote(s)
		}
	}
	return s
}

func cmdServe(e *env, args []string) error {
	f := newFlags(e, "serve", false)
	pos, err := f.parse(args)
	if err != nil {
		return err
	}
	if len(pos) > 0 || f.json {
		return usagef("serve takes no arguments and no --json")
	}
	if err := e.cfg.RequireServe(); err != nil {
		return err
	}
	logger := slog.New(slog.NewTextHandler(e.stderr, nil))
	for _, name := range config.Unknown(e.environ) {
		logger.Warn("unknown ENGRAM_ variable; nothing reads it, check the spelling", "name", name)
	}
	// The config prints its tokens as "[redacted]".
	logger.Info("starting", "config", fmt.Sprintf("%+v", e.cfg))

	a, err := app.Open(e.cfg, app.Options{Logger: logger})
	if err != nil {
		return err
	}
	ln, err := net.Listen("tcp", e.cfg.Addr)
	if err != nil {
		a.Close()
		return fmt.Errorf("listen on %s: %w", e.cfg.Addr, err)
	}
	serveErr := a.Serve(e.ctx, ln)
	logger.Info("stopping")
	closeErr := a.Close()
	if closeErr != nil {
		logger.Error("closing the store failed", "error", closeErr)
	}
	logger.Info("stopped")
	return errors.Join(serveErr, closeErr)
}

func cmdPut(e *env, args []string) error {
	f := newFlags(e, "put", true)
	pos, err := f.parse(args)
	if err != nil {
		return err
	}
	if len(pos) != 2 {
		return usagef("usage: engram put ID TEXT (TEXT \"-\" reads stdin)")
	}
	id, text := pos[0], pos[1]
	if text == "-" {
		raw, err := io.ReadAll(io.LimitReader(e.stdin, domain.MaxTextBytes+1))
		if err != nil {
			return fmt.Errorf("reading stdin: %w", err)
		}
		// A trailing newline is the shell's, not the record's.
		text = strings.TrimRight(string(raw), "\r\n")
	}
	c, ctx, cancel, err := newClient(e, f)
	if err != nil {
		return err
	}
	defer cancel()
	var out httpapi.WriteReply
	if err := c.do(ctx, "PUT", recordPath(id, 0), httpapi.PutRequest{Text: text}, &out); err != nil {
		return err
	}
	if f.json {
		return printJSON(e.stdout, out)
	}
	fmt.Fprintf(e.stdout, "put %s at seq %d\n", show(out.ID), out.Seq)
	return nil
}

func cmdDelete(e *env, args []string) error {
	f := newFlags(e, "delete", true)
	pos, err := f.parse(args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return usagef("usage: engram delete ID")
	}
	c, ctx, cancel, err := newClient(e, f)
	if err != nil {
		return err
	}
	defer cancel()
	var out httpapi.WriteReply
	if err := c.do(ctx, "DELETE", recordPath(pos[0], 0), nil, &out); err != nil {
		return err
	}
	if f.json {
		return printJSON(e.stdout, out)
	}
	fmt.Fprintf(e.stdout, "deleted %s at seq %d\n", show(out.ID), out.Seq)
	return nil
}

func cmdGet(e *env, args []string) error {
	f := newFlags(e, "get", true)
	asOf := f.Uint64("as-of", 0, "read as of this sequence (0 means now)")
	pos, err := f.parse(args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return usagef("usage: engram get [--as-of N] ID")
	}
	c, ctx, cancel, err := newClient(e, f)
	if err != nil {
		return err
	}
	defer cancel()
	var out httpapi.Record
	if err := c.do(ctx, "GET", recordPath(pos[0], *asOf), nil, &out); err != nil {
		return err
	}
	if f.json {
		return printJSON(e.stdout, out)
	}
	fmt.Fprintf(e.stdout, "%s (seq %d)\n", show(out.ID), out.Seq)
	e.printText(out.Text)
	return nil
}

func cmdList(e *env, args []string) error {
	f := newFlags(e, "list", true)
	asOf := f.Uint64("as-of", 0, "list as of this sequence (0 means now)")
	pos, err := f.parse(args)
	if err != nil {
		return err
	}
	if len(pos) != 0 {
		return usagef("usage: engram list [--as-of N]")
	}
	c, ctx, cancel, err := newClient(e, f)
	if err != nil {
		return err
	}
	defer cancel()
	path := "/v1/records"
	if *asOf > 0 {
		path += "?as_of=" + strconv.FormatUint(*asOf, 10)
	}
	var out httpapi.ListReply
	if err := c.do(ctx, "GET", path, nil, &out); err != nil {
		return err
	}
	if f.json {
		return printJSON(e.stdout, out)
	}
	if len(out.Records) == 0 {
		fmt.Fprintln(e.stdout, "no records")
		return nil
	}
	for _, r := range out.Records {
		fmt.Fprintf(e.stdout, "%s (seq %d): %s\n", show(r.ID), r.Seq, show(r.Text))
	}
	return nil
}

func cmdAsk(e *env, args []string) error {
	f := newFlags(e, "ask", true)
	var req httpapi.AskRequest
	var ids idList
	f.Uint64Var(&req.AsOf, "as-of", 0, "answer from the records as of this sequence (0 means now)")
	f.Var(&ids, "id", "use only this record; repeat for more (default: every live record)")
	f.StringVar(&req.Mode, "mode", "", `"segments" (default) composes stored segments; "text" puts the record text in the prompt`)
	f.IntVar(&req.MaxTokens, "max-tokens", 0, "longest answer in tokens (0 means the server default)")
	f.BoolVar(&req.Strict, "strict", false, "fail if the runtime refuses any record, instead of answering without it")
	pos, err := f.parse(args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return usagef("usage: engram ask [flags] QUESTION (quote the question)")
	}
	req.Query, req.IDs = pos[0], ids
	c, ctx, cancel, err := newClient(e, f)
	if err != nil {
		return err
	}
	defer cancel()
	var out httpapi.AskReply
	if err := c.do(ctx, "POST", "/v1/ask", req, &out); err != nil {
		return err
	}
	if f.json {
		return printJSON(e.stdout, out)
	}
	e.printText(out.Text)
	// The warning goes to stdout, right under the answer, so it is seen
	// wherever the answer is.
	if n := len(out.Skipped); n > 0 {
		fmt.Fprintf(e.stdout, "WARNING: this answer did not use %d live record(s) that the runtime refused:\n", n)
		for _, s := range out.Skipped {
			fmt.Fprintf(e.stdout, "  %s (seq %d): %s\n", show(s.ID), s.Seq, show(s.Reason))
		}
	}
	shown := make([]string, len(out.Records))
	for i, id := range out.Records {
		shown[i] = show(id)
	}
	fmt.Fprintf(e.stdout, "(as of seq %d; records used: %s; segments built: %d; context tokens: %d; first token %s, total %s)\n",
		out.AsOf, strings.Join(shown, ", "), out.Rebuilt, out.ContextTokens,
		time.Duration(out.FirstTokenNS).Round(time.Millisecond), time.Duration(out.TotalNS).Round(time.Millisecond))
	return nil
}

func cmdHealth(e *env, args []string) error {
	f := newFlags(e, "health", true)
	pos, err := f.parse(args)
	if err != nil {
		return err
	}
	if len(pos) != 0 {
		return usagef("usage: engram health")
	}
	c, ctx, cancel, err := newClient(e, f)
	if err != nil {
		return err
	}
	defer cancel()
	var h httpapi.Health
	if err := c.do(ctx, "GET", "/healthz", nil, &h); err != nil {
		return err
	}
	if f.json {
		return printJSON(e.stdout, h)
	}
	printHealth(e.stdout, h)
	return nil
}

func printHealth(w io.Writer, h httpapi.Health) {
	fmt.Fprintf(w, "status:              %s\n", h.Status)
	fmt.Fprintf(w, "codec:               %s\n", h.Codec)
	fmt.Fprintf(w, "last sequence:       %d\n", h.LastSeq)
	if h.Runtime != "" {
		fmt.Fprintf(w, "runtime:             %s\n", h.Runtime)
	}
	printBackground(w, h.BackgroundError, h.BackgroundFailures)
	if t := h.TailRecovery; t != nil {
		kind := "a damaged tail"
		if t.ZeroTail {
			kind = "a tail of zero bytes"
		}
		fmt.Fprintf(w, "tail recovery:       %s of %d bytes was cut off %s at offset %d when the store was opened (%s)\n",
			kind, t.Bytes, t.File, t.Offset, t.Cause)
		if t.ExceedsOneEntry {
			fmt.Fprintf(w, "                     more than one torn write explains; acknowledged writes may be lost\n")
		}
		if t.SavedTo != "" {
			fmt.Fprintf(w, "                     the bytes were saved to %s\n", t.SavedTo)
		}
	}
}

func printBackground(w io.Writer, msg string, failures int) {
	if msg == "" {
		fmt.Fprintf(w, "background merges:   ok\n")
		return
	}
	fmt.Fprintf(w, "background merges:   FAILING, %d in a row; last error: %s\n", failures, msg)
}

func printStats(w io.Writer, s httpapi.Stats) {
	fmt.Fprintf(w, "records:             %d\n", s.Records)
	fmt.Fprintf(w, "versions:            %d\n", s.Versions)
	fmt.Fprintf(w, "text bytes:          %d\n", s.TextBytes)
	fmt.Fprintf(w, "segment bytes:       %d\n", s.SegmentBytes)
	fmt.Fprintf(w, "tables:              %d\n", s.Tables)
	fmt.Fprintf(w, "last sequence:       %d\n", s.LastSeq)
	fmt.Fprintf(w, "codec:               %s\n", s.Codec)
	printBackground(w, s.BackgroundError, s.BackgroundFailures)
}

// openOffline opens the data directory in this process, for stats and
// verify. It does not create one, and it takes the codec the directory was
// created with, since neither command writes a segment.
func openOffline(e *env) (*app.App, error) {
	if _, err := os.Stat(filepath.Join(e.cfg.DataDir, "records")); err != nil {
		return nil, fmt.Errorf("no engram store in %s (ENGRAM_DATA_DIR)", e.cfg.DataDir)
	}
	// Warnings and errors only: a cut write-ahead log tail must be seen
	// here too.
	logger := slog.New(slog.NewTextHandler(e.stderr, &slog.HandlerOptions{Level: slog.LevelWarn}))
	a, err := app.Open(e.cfg, app.Options{UseRecordedCodec: true, Logger: logger})
	if err != nil {
		return nil, fmt.Errorf("%w\nIf the server is running, use --server to ask it instead", err)
	}
	return a, nil
}

// adminFlags parses the flags stats and verify share.
func adminFlags(e *env, name string, args []string) (*flags, bool, error) {
	f := newFlags(e, name, true)
	server := f.Bool("server", false, "ask the running server instead of opening the data directory")
	pos, err := f.parse(args)
	if err != nil {
		return nil, false, err
	}
	if len(pos) != 0 {
		return nil, false, usagef("usage: engram %s [--server]", name)
	}
	return f, *server, nil
}

func cmdStats(e *env, args []string) error {
	f, server, err := adminFlags(e, "stats", args)
	if err != nil {
		return err
	}
	var s httpapi.Stats
	if server {
		c, ctx, cancel, err := newClient(e, f)
		if err != nil {
			return err
		}
		defer cancel()
		if err := c.do(ctx, "GET", "/v1/stats", nil, &s); err != nil {
			return err
		}
	} else {
		a, err := openOffline(e)
		if err != nil {
			return err
		}
		s, err = a.Stats(e.ctx)
		if cerr := a.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
	}
	if f.json {
		return printJSON(e.stdout, s)
	}
	printStats(e.stdout, s)
	return nil
}

func cmdVerify(e *env, args []string) error {
	f, server, err := adminFlags(e, "verify", args)
	if err != nil {
		return err
	}
	if server {
		c, ctx, cancel, err := newClient(e, f)
		if err != nil {
			return err
		}
		defer cancel()
		var v httpapi.VerifyReply
		if err := c.do(ctx, "POST", "/v1/verify", nil, &v); err != nil {
			return err
		}
	} else {
		a, err := openOffline(e)
		if err != nil {
			return err
		}
		err = a.Verify(e.ctx)
		if cerr := a.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return fmt.Errorf("the record log failed verification: %w", err)
		}
	}
	if f.json {
		return printJSON(e.stdout, httpapi.VerifyReply{OK: true})
	}
	fmt.Fprintln(e.stdout, "ok: every block of the record log passed its checks")
	return nil
}
