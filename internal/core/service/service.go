// Package service implements the store on top of the outbound ports.
package service

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// DefaultMaxTokens caps an answer when the request does not.
const DefaultMaxTokens = 64

// dropTimeout bounds the drop of an unstored segment, which runs without
// the caller's deadline.
const dropTimeout = 10 * time.Second

// Service is the store. Record versions are immutable, and so is the
// segment built for each one, so an update or delete never edits a segment:
// it changes which segments a read composes.
type Service struct {
	log   ports.RecordLog
	segs  ports.SegmentStore
	codec ports.Codec
	rt    ports.Runtime
}

var _ ports.Store = (*Service)(nil)

func New(log ports.RecordLog, segs ports.SegmentStore, codec ports.Codec, rt ports.Runtime) *Service {
	return &Service{log: log, segs: segs, codec: codec, rt: rt}
}

func (s *Service) Put(ctx context.Context, id domain.RecordID, text string) (domain.Seq, error) {
	if id == "" {
		return 0, domain.ErrEmptyID
	}
	if err := domain.CheckText(text); err != nil {
		return 0, err
	}
	return s.log.Append(ctx, id, text, false)
}

func (s *Service) Delete(ctx context.Context, id domain.RecordID) (domain.Seq, error) {
	if id == "" {
		return 0, domain.ErrEmptyID
	}
	last, err := s.log.LastSeq(ctx)
	if err != nil {
		return 0, err
	}
	if _, err := s.log.Get(ctx, id, last); err != nil {
		return 0, err
	}
	return s.log.Append(ctx, id, "", true)
}

func (s *Service) Get(ctx context.Context, id domain.RecordID, asOf domain.Seq) (domain.Record, error) {
	if id == "" {
		return domain.Record{}, domain.ErrEmptyID
	}
	at, err := s.resolve(ctx, asOf)
	if err != nil {
		return domain.Record{}, err
	}
	return s.log.Get(ctx, id, at)
}

func (s *Service) List(ctx context.Context, asOf domain.Seq) ([]domain.Record, error) {
	at, err := s.resolve(ctx, asOf)
	if err != nil {
		return nil, err
	}
	return s.log.Scan(ctx, at)
}

func (s *Service) Ask(ctx context.Context, req domain.AskRequest) (domain.Answer, error) {
	if req.Query == "" {
		return domain.Answer{}, errors.New("engram: query is empty")
	}
	switch req.Mode {
	case domain.ModeText, domain.ModeSegments, "":
	default:
		return domain.Answer{}, fmt.Errorf("engram: unknown mode %q", req.Mode)
	}
	at, err := s.resolve(ctx, req.AsOf)
	if err != nil {
		return domain.Answer{}, err
	}
	recs, err := s.pick(ctx, at, req.IDs)
	if err != nil {
		return domain.Answer{}, err
	}
	max := req.MaxTokens
	if max <= 0 {
		max = DefaultMaxTokens
	}
	gen := ports.GenerateRequest{Query: req.Query, MaxTokens: max}
	ans := domain.Answer{AsOf: at}
	if req.Mode == domain.ModeText {
		out, used, skipped, err := s.generateText(ctx, gen, recs, req)
		if err != nil {
			return domain.Answer{}, err
		}
		ans.Records, ans.Skipped = ids(used), skipped
		return fill(ans, out), nil
	}
	fp, err := s.rt.Fingerprint(ctx)
	if err != nil {
		return domain.Answer{}, err
	}
	if err := fp.Validate(); err != nil {
		return domain.Answer{}, err
	}
	fpKey := fp.Key()
	byKey := make(map[domain.SegmentKey]domain.Record, len(recs))
	for _, r := range recs {
		k := domain.SegmentKey{ID: r.ID, Seq: r.Seq, Fingerprint: fpKey}
		byKey[k] = r
		gen.Segments = append(gen.Segments, k)
	}
	// The runtime may evict between the load and the generate, so a
	// not-loaded answer gets one more pass before it is an error.
	var out ports.Generation
	for attempt := 0; ; attempt++ {
		n, refused, err := s.ensure(ctx, gen.Segments, byKey, fp)
		if err != nil {
			return domain.Answer{}, err
		}
		ans.Rebuilt += n
		if len(refused) > 0 {
			ans.Skipped = append(ans.Skipped, refused...)
			gen.Segments = without(gen.Segments, refused)
			if err := mayContinue(req, ans.Skipped, len(gen.Segments)); err != nil {
				return domain.Answer{}, err
			}
		}
		out, err = s.rt.Generate(ctx, gen)
		if err == nil {
			break
		}
		if !errors.Is(err, domain.ErrNotLoaded) || attempt == 1 {
			return domain.Answer{}, err
		}
	}
	for _, k := range gen.Segments {
		ans.Records = append(ans.Records, k.ID)
	}
	return fill(ans, out), nil
}

func ids(recs []domain.Record) []domain.RecordID {
	out := make([]domain.RecordID, 0, len(recs))
	for _, r := range recs {
		out = append(out, r.ID)
	}
	return out
}

// without drops the keys of skipped records, keeping order.
func without(keys []domain.SegmentKey, skipped []domain.Skip) []domain.SegmentKey {
	drop := make(map[domain.RecordID]bool, len(skipped))
	for _, sk := range skipped {
		drop[sk.ID] = true
	}
	out := keys[:0:0]
	for _, k := range keys {
		if !drop[k.ID] {
			out = append(out, k)
		}
	}
	return out
}

// mayContinue decides whether a read can go on without the records the
// runtime refused. It cannot when the caller named records, asked for a
// strict read, or nothing is left to answer from.
func mayContinue(req domain.AskRequest, skipped []domain.Skip, left int) error {
	if len(skipped) == 0 {
		return nil
	}
	if req.Strict || len(req.IDs) > 0 || left == 0 {
		return &domain.SkippedError{Skipped: skipped}
	}
	return nil
}

// generateText runs the text baseline. Texts the runtime refuses are left
// out and the request is sent again, so one bad record cannot fail a read
// over all live records. Each pass removes at least one record, so it ends.
func (s *Service) generateText(ctx context.Context, gen ports.GenerateRequest, recs []domain.Record, req domain.AskRequest) (ports.Generation, []domain.Record, []domain.Skip, error) {
	used := append([]domain.Record(nil), recs...)
	var skipped []domain.Skip
	for {
		gen.Texts = gen.Texts[:0]
		for _, r := range used {
			gen.Texts = append(gen.Texts, r.Text)
		}
		out, err := s.rt.Generate(ctx, gen)
		if err == nil {
			return out, used, skipped, nil
		}
		var rej *domain.RejectedError
		if !errors.As(err, &rej) || len(rej.Items) == 0 {
			return ports.Generation{}, nil, nil, err
		}
		drop := make(map[int]string, len(rej.Items))
		for _, it := range rej.Items {
			if it.Index < 0 || it.Index >= len(used) {
				return ports.Generation{}, nil, nil, err
			}
			drop[it.Index] = it.Reason
		}
		kept := used[:0:0]
		for i, r := range used {
			if reason, bad := drop[i]; bad {
				skipped = append(skipped, domain.Skip{ID: r.ID, Seq: r.Seq, Reason: reason})
				continue
			}
			kept = append(kept, r)
		}
		used = kept
		if err := mayContinue(req, skipped, len(used)); err != nil {
			return ports.Generation{}, nil, nil, err
		}
	}
}

func fill(ans domain.Answer, out ports.Generation) domain.Answer {
	ans.Text = out.Text
	ans.ContextTokens = out.ContextTokens
	ans.FirstToken = time.Duration(out.FirstTokenNS)
	ans.Total = time.Duration(out.TotalNS)
	return ans
}

// ensure makes the runtime hold every named segment. One it lacks is loaded
// from the store, or built from text when the stored copy is missing,
// unreadable or from another model. It returns how many it built and the
// records the runtime refused to encode.
func (s *Service) ensure(ctx context.Context, keys []domain.SegmentKey, recs map[domain.SegmentKey]domain.Record, fp domain.Fingerprint) (int, []domain.Skip, error) {
	missing, err := s.rt.Missing(ctx, keys)
	if err != nil {
		return 0, nil, err
	}
	built := 0
	var refused []domain.Skip
	for _, k := range missing {
		r, ok := recs[k]
		if !ok {
			return built, nil, fmt.Errorf("engram: runtime reported an unknown segment %q at %d", k.ID, k.Seq)
		}
		rebuilt, err := s.provide(ctx, k, r, fp)
		var rej *domain.RejectedError
		if errors.As(err, &rej) {
			reason := "refused"
			if len(rej.Items) > 0 {
				reason = rej.Items[0].Reason
			}
			refused = append(refused, domain.Skip{ID: r.ID, Seq: r.Seq, Reason: reason})
			continue
		}
		if err != nil {
			return built, nil, fmt.Errorf("segment for %q at %d: %w", r.ID, r.Seq, err)
		}
		if rebuilt {
			built++
		}
	}
	return built, refused, nil
}

// resolve turns an as-of of zero into the latest sequence and rejects one
// the store has not reached.
func (s *Service) resolve(ctx context.Context, asOf domain.Seq) (domain.Seq, error) {
	last, err := s.log.LastSeq(ctx)
	if err != nil {
		return 0, err
	}
	if asOf == 0 {
		return last, nil
	}
	if asOf > last {
		return 0, domain.ErrFutureAsOf
	}
	return asOf, nil
}

// pick returns the records to use. With ids it keeps the caller's order and
// fails on one that is not live; without, it returns every live record.
func (s *Service) pick(ctx context.Context, at domain.Seq, ids []domain.RecordID) ([]domain.Record, error) {
	if len(ids) == 0 {
		recs, err := s.log.Scan(ctx, at)
		if err != nil {
			return nil, err
		}
		seen := make(map[domain.RecordID]bool, len(recs))
		for _, r := range recs {
			if err := live(r, r.ID, at); err != nil {
				return nil, err
			}
			if seen[r.ID] {
				return nil, fmt.Errorf("engram: log returned %q twice in one scan: %w", r.ID, domain.ErrCorrupt)
			}
			seen[r.ID] = true
		}
		return recs, nil
	}
	recs := make([]domain.Record, 0, len(ids))
	seen := make(map[domain.RecordID]bool, len(ids))
	for _, id := range ids {
		if seen[id] {
			continue
		}
		seen[id] = true
		r, err := s.log.Get(ctx, id, at)
		if err != nil {
			return nil, fmt.Errorf("record %q: %w", id, err)
		}
		if err := live(r, id, at); err != nil {
			return nil, err
		}
		recs = append(recs, r)
	}
	return recs, nil
}

// live checks a record the log returned before it can reach the model. The
// log contract already promises this; the check keeps a log bug from putting
// a deleted or future version in a prompt.
func live(r domain.Record, id domain.RecordID, at domain.Seq) error {
	if r.Deleted || r.ID != id || r.Seq == 0 || r.Seq > at || r.Text == "" {
		return fmt.Errorf("engram: log returned a record that is not live at %d (id %q seq %d deleted %v): %w", at, r.ID, r.Seq, r.Deleted, domain.ErrCorrupt)
	}
	return nil
}

// provide gives the runtime one segment and reports whether it was built.
func (s *Service) provide(ctx context.Context, key domain.SegmentKey, r domain.Record, fp domain.Fingerprint) (bool, error) {
	blob, err := s.segs.Get(ctx, key)
	switch {
	case err == nil:
		seg, derr := s.codec.Decode(blob)
		if derr == nil && seg.Fingerprint == fp && seg.Validate() == nil {
			return false, s.rt.Load(ctx, key, seg)
		}
	case !errors.Is(err, domain.ErrNotFound):
		return false, err
	}
	seg, err := s.rt.Encode(ctx, key, r.Text)
	if err != nil {
		return false, err
	}
	if err := s.keep(ctx, key, seg, fp); err != nil {
		return false, s.forget(ctx, key, err)
	}
	return true, nil
}

// keep checks a segment the runtime just built and stores it.
func (s *Service) keep(ctx context.Context, key domain.SegmentKey, seg domain.Segment, fp domain.Fingerprint) error {
	if seg.Fingerprint != fp {
		return domain.ErrFingerprint
	}
	if err := seg.Validate(); err != nil {
		return err
	}
	blob, err := s.codec.Encode(seg)
	if err != nil {
		return err
	}
	return s.segs.Put(ctx, key, blob)
}

// forget makes the runtime drop a segment it built that was then not
// stored, and returns cause. Left in the runtime's memory, the segment
// would make the next read succeed without a stored copy, and the read
// after an eviction fail again. The drop runs even if ctx is already
// cancelled, since that is one of the ways storing fails. If the drop fails
// the error carries both causes.
func (s *Service) forget(ctx context.Context, key domain.SegmentKey, cause error) error {
	dctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), dropTimeout)
	defer cancel()
	if err := s.rt.Drop(dctx, []domain.SegmentKey{key}); err != nil {
		return fmt.Errorf("%w; and the runtime may still hold the unstored segment, dropping it failed: %w", cause, err)
	}
	return cause
}
