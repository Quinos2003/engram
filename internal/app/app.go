// Package app is the composition root: it builds the record log, the
// segment store, the codec and the runtime client, wires them into the
// service, and closes them.
//
// # Data directory
//
//	<data>/records/    the LSM record log, the source of truth
//	<data>/segments/   encoded segments, rebuildable from the records
//	<data>/CODEC       the name of the codec the segments were written with
//
// The record log and the segment store each lock their own directory, so
// one data directory has one running engram.
//
// # One codec per data directory
//
// A segment's key does not name the codec that wrote it, so a segment
// directory must be read and written with one codec. The first open writes
// the codec name to CODEC; a later open with another codec is refused with
// an error that says how to switch. Switching loses nothing: the records
// are untouched and segments are rebuilt from them.
package app

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
	"github.com/Quinos2003/engram/internal/adapters/outbound/kvcodec"
	"github.com/Quinos2003/engram/internal/adapters/outbound/lsm"
	"github.com/Quinos2003/engram/internal/adapters/outbound/segfs"
	"github.com/Quinos2003/engram/internal/config"
	"github.com/Quinos2003/engram/internal/core/ports"
	"github.com/Quinos2003/engram/internal/core/service"
)

const (
	recordsDir  = "records"
	segmentsDir = "segments"
	codecFile   = "CODEC"
)

// Options changes how an App is built.
type Options struct {
	// Logger gets start-up reports and background failures. Default
	// discards.
	Logger *slog.Logger
	// Runtime replaces the sidecar client. Tests use it.
	Runtime ports.Runtime
	// UseRecordedCodec opens the data directory with the codec it was
	// created with, whatever the configuration says. The offline commands
	// set it: they never write a segment, so the configured codec does not
	// matter to them.
	UseRecordedCodec bool
}

// App is a wired store. Close it when done.
type App struct {
	cfg    config.Config
	logger *slog.Logger
	log    *lsm.DB
	segs   *segfs.Store
	codec  ports.Codec
	rt     ports.Runtime
	svc    *service.Service

	closeOnce sync.Once
	closeErr  error
}

// Open builds the store in cfg.DataDir, creating it if needed.
func Open(cfg config.Config, o Options) (_ *App, err error) {
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("app: %w", err)
	}
	logger := o.Logger
	if logger == nil {
		logger = slog.New(slog.DiscardHandler)
	}
	if err := os.MkdirAll(cfg.DataDir, 0o700); err != nil {
		return nil, fmt.Errorf("app: data directory: %w", err)
	}
	a := &App{cfg: cfg, logger: logger}

	// The record log first: it holds the lock that makes this process the
	// only one in the data directory, so the codec marker below cannot race
	// with another first open.
	recDir := filepath.Join(cfg.DataDir, recordsDir)
	a.log, err = lsm.Open(recDir, lsm.Options{
		MemtableBytes:   cfg.LSM.MemtableBytes,
		CompactAt:       cfg.LSM.CompactAt,
		MaxTables:       cfg.LSM.MaxTables,
		RecoverTornTail: cfg.LSM.RecoverTornTail,
		StrictZeroTail:  cfg.LSM.StrictZeroTail,
		VerifyOnOpen:    cfg.LSM.VerifyOnOpen,
		OnBackgroundError: func(err error) {
			logger.Error("record log: background merge failed; writes continue, tables pile up until one succeeds", "error", err)
		},
	})
	if err != nil {
		if errors.Is(err, lsm.ErrLocked) {
			return nil, fmt.Errorf("app: %s is in use by another engram process (is the server running?): %w", cfg.DataDir, err)
		}
		return nil, fmt.Errorf("app: open record log in %s: %w", recDir, err)
	}
	defer func() {
		if err != nil {
			a.Close()
		}
	}()
	a.reportTail()

	name, err := settleCodec(cfg.DataDir, cfg.Codec, o.UseRecordedCodec)
	if err != nil {
		return nil, err
	}
	a.cfg.Codec = name
	if a.codec, err = newCodec(name); err != nil {
		return nil, err
	}

	segDir := filepath.Join(cfg.DataDir, segmentsDir)
	var segOpts []segfs.Option
	if cfg.SegmentMaxFileBytes > 0 {
		segOpts = append(segOpts, segfs.WithMaxFileBytes(cfg.SegmentMaxFileBytes))
	}
	if a.segs, err = segfs.Open(segDir, segOpts...); err != nil {
		return nil, fmt.Errorf("app: open segment store in %s: %w", segDir, err)
	}

	a.rt = o.Runtime
	if a.rt == nil {
		if a.rt, err = newSidecar(cfg.Sidecar); err != nil {
			return nil, fmt.Errorf("app: %w", err)
		}
	}
	a.svc = service.New(a.log, a.segs, a.codec, a.rt)
	return a, nil
}

// reportTail logs what the record log cut off its write-ahead log on open.
// A cut tail can mean lost writes, so it is logged as an error even though
// the store opened.
func (a *App) reportTail() {
	r := a.log.TailRecovery()
	if r == nil {
		return
	}
	what := "RECORD LOG RECOVERY: a damaged tail was cut off the write-ahead log and saved; a write that was acknowledged may be gone"
	if r.ZeroTail {
		what = "RECORD LOG RECOVERY: zero bytes were cut off the end of the write-ahead log; this is either a write torn by a crash or storage that lost acknowledged writes, and the two cannot be told apart"
	}
	if r.ExceedsOneEntry {
		what += "; MORE WAS CUT THAN ONE TORN WRITE EXPLAINS, so lost writes are the likely cause"
	}
	a.logger.Error(what, "file", r.File, "offset", r.Offset, "bytes", r.Bytes, "zero_tail", r.ZeroTail,
		"exceeds_one_entry", r.ExceedsOneEntry, "saved_to", r.SavedTo, "dropped_seq", r.DroppedSeq, "cause", r.Cause)
}

// Store is the wired service.
func (a *App) Store() ports.Store { return a.svc }

// Codec is the name of the codec in use, which is the recorded one.
func (a *App) Codec() string { return a.cfg.Codec }

// Close releases the segment store and then the record log. The log goes
// last: it is the source of truth and its lock is what keeps a second
// process out of the data directory, so it is held until everything else
// is down. Close may be called more than once.
func (a *App) Close() error {
	a.closeOnce.Do(func() {
		var errs []error
		if a.segs != nil {
			errs = append(errs, a.segs.Close())
		}
		if a.log != nil {
			errs = append(errs, a.log.Close())
		}
		a.closeErr = errors.Join(errs...)
	})
	return a.closeErr
}

// Handler returns the HTTP API over this store.
func (a *App) Handler() (http.Handler, error) {
	host, _, _ := net.SplitHostPort(a.cfg.Addr)
	return httpapi.New(a.svc, httpapi.Options{
		MaxBodyBytes:   a.cfg.MaxBodyBytes,
		RequestTimeout: a.cfg.RequestTimeout,
		AskTimeout:     a.cfg.AskTimeout,
		Token:          a.cfg.APIToken.Reveal(),
		LoopbackOnly:   config.IsLoopbackHost(host),
		Admin:          a,
		Classify:       Classify,
		Logger:         a.logger,
	})
}

// Serve answers the HTTP API on ln until ctx is cancelled and requests in
// flight have finished or been cancelled. It does not close the App. It
// returns ErrSidecarAuth or ErrSidecarForbidden, without serving, if the
// sidecar answers and refuses the configured token or the request's Host.
func (a *App) Serve(ctx context.Context, ln net.Listener) error {
	h, err := a.Handler()
	if err != nil {
		return err
	}
	// A sidecar that is down may come up later, and records work without
	// it, so that is a warning. A sidecar that is up and refuses the token
	// is a wrong setting that will not fix itself: refuse to serve.
	if p, ok := a.rt.(interface{ Health(context.Context) error }); ok {
		hctx, cancel := context.WithTimeout(ctx, 3*time.Second)
		err := p.Health(hctx)
		cancel()
		refusal := sidecarRefusal(err)
		switch {
		case refusal != nil:
			ln.Close()
			return fmt.Errorf("app: %w", refusal)
		case err != nil:
			a.logger.Warn("the model sidecar does not answer; records can be written and read, asks will fail until it is up", "error", err)
		}
	}
	a.logger.Info("listening", "addr", ln.Addr().String(), "data_dir", a.cfg.DataDir, "codec", a.cfg.Codec)
	return httpapi.Serve(ctx, ln, h, max(a.cfg.AskTimeout, a.cfg.RequestTimeout), a.cfg.ShutdownTimeout)
}

func newCodec(name string) (ports.Codec, error) {
	switch name {
	case config.CodecF16:
		return kvcodec.F16(), nil
	case config.CodecF32:
		return kvcodec.F32(), nil
	case config.CodecQ8:
		return kvcodec.Q8(), nil
	}
	return nil, fmt.Errorf("app: unknown codec %q; use f16, f32 or q8", name)
}

// settleCodec returns the codec to use in dataDir. On first open it
// records want. Later it returns the recorded name if that is want, or if
// adopt is set; otherwise it refuses.
func settleCodec(dataDir, want string, adopt bool) (string, error) {
	path := filepath.Join(dataDir, codecFile)
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		if err := writeFileAtomic(path, []byte(want+"\n")); err != nil {
			return "", fmt.Errorf("app: record the codec in %s: %w", path, err)
		}
		return want, nil
	}
	if err != nil {
		return "", fmt.Errorf("app: read %s: %w", path, err)
	}
	have := strings.TrimSpace(string(raw))
	if _, err := newCodec(have); err != nil {
		return "", fmt.Errorf("app: %s holds %q, which is not a codec name; it should hold f16, f32 or q8. "+
			"If the file is damaged, delete it and the %s directory next to it; segments are rebuilt from the records",
			path, have, segmentsDir)
	}
	if have == want || adopt {
		return have, nil
	}
	segDir := filepath.Join(dataDir, segmentsDir)
	return "", fmt.Errorf("app: %w: %s was created with codec %q and ENGRAM_CODEC is %q. "+
		"A segment directory holds one codec. Either start with ENGRAM_CODEC=%s, or switch codecs: "+
		"stop engram, run `rm -r %s %s`, and start again with ENGRAM_CODEC=%s. "+
		"That deletes only segments; the records are not touched, and each segment is rebuilt from its record the next time an ask needs it",
		ErrCodecMismatch, dataDir, have, want, have, segDir, path, want)
}

// ErrCodecMismatch is returned by Open when the data directory was created
// with another codec than the configured one.
var ErrCodecMismatch = errors.New("codec mismatch")

// writeFileAtomic writes data to path so that a crash leaves either no
// file or the whole file.
func writeFileAtomic(path string, data []byte) (err error) {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			tmp.Close()
			os.Remove(tmp.Name())
		}
	}()
	if _, err = tmp.Write(data); err != nil {
		return err
	}
	if err = tmp.Sync(); err != nil {
		return err
	}
	if err = tmp.Close(); err != nil {
		return err
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return err
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	err = d.Sync()
	if cerr := d.Close(); err == nil {
		err = cerr
	}
	return err
}
