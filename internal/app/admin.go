package app

import (
	"context"
	"time"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
)

var _ httpapi.Admin = (*App)(nil)

// Health reports what an operator should know without reading the log: the
// last failed background merge, what was cut off the write-ahead log at
// start-up, and whether the sidecar answers. Status is "degraded" while a
// background merge is failing or the sidecar is down.
func (a *App) Health(ctx context.Context) httpapi.Health {
	h := httpapi.Health{Status: "ok", Codec: a.cfg.Codec, BackgroundFailures: a.log.BackgroundFailures()}
	if seq, err := a.log.LastSeq(ctx); err == nil {
		h.LastSeq = uint64(seq)
	} else {
		h.Status = "degraded"
	}
	if err := a.log.BackgroundError(); err != nil {
		h.BackgroundError = err.Error()
		h.Status = "degraded"
	}
	if r := a.log.TailRecovery(); r != nil {
		h.TailRecovery = &httpapi.TailRecovery{
			File: r.File, Offset: r.Offset, Bytes: r.Bytes, ZeroTail: r.ZeroTail,
			ExceedsOneEntry: r.ExceedsOneEntry, SavedTo: r.SavedTo, DroppedSeq: r.DroppedSeq, Cause: r.Cause,
		}
	}
	if p, ok := a.rt.(interface{ Health(context.Context) error }); ok {
		hctx, cancel := context.WithTimeout(ctx, 3*time.Second)
		defer cancel()
		if err := p.Health(hctx); err != nil {
			h.Runtime = err.Error()
			if refusal := sidecarRefusal(err); refusal != nil {
				h.Runtime = refusal.Error()
			}
			h.Status = "degraded"
		} else {
			h.Runtime = "ok"
		}
	}
	return h
}

// Stats counts what is stored. It scans every live record and lists the
// segment directory, so it costs time in proportion to the store.
func (a *App) Stats(ctx context.Context) (httpapi.Stats, error) {
	last, err := a.log.LastSeq(ctx)
	if err != nil {
		return httpapi.Stats{}, err
	}
	recs, err := a.log.Scan(ctx, last)
	if err != nil {
		return httpapi.Stats{}, err
	}
	// Every put and every delete takes one sequence and nothing is ever
	// dropped, so the last sequence is the number of versions.
	s := httpapi.Stats{Records: len(recs), Versions: uint64(last), LastSeq: uint64(last), Codec: a.cfg.Codec,
		BackgroundFailures: a.log.BackgroundFailures()}
	for _, r := range recs {
		s.TextBytes += int64(len(r.Text))
	}
	if s.SegmentBytes, err = a.segs.TotalBytes(); err != nil {
		return httpapi.Stats{}, err
	}
	s.Tables = a.log.Tables()
	if err := a.log.BackgroundError(); err != nil {
		s.BackgroundError = err.Error()
	}
	return s, nil
}

// Verify reads and checks every block of the record log.
func (a *App) Verify(ctx context.Context) error { return a.log.Verify(ctx) }
