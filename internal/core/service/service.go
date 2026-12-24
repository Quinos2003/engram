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
	if text == "" {
		return 0, domain.ErrEmptyText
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
	for _, r := range recs {
		ans.Records = append(ans.Records, r.ID)
	}
	switch req.Mode {
	case domain.ModeText:
		for _, r := range recs {
			gen.Texts = append(gen.Texts, r.Text)
		}
	case domain.ModeSegments, "":
		fp, err := s.rt.Fingerprint(ctx)
		if err != nil {
			return domain.Answer{}, err
		}
		for _, r := range recs {
			seg, rebuilt, err := s.segment(ctx, r, fp)
			if err != nil {
				return domain.Answer{}, fmt.Errorf("segment for %q at %d: %w", r.ID, r.Seq, err)
			}
			if rebuilt {
				ans.Rebuilt++
			}
			gen.Segments = append(gen.Segments, seg)
		}
	default:
		return domain.Answer{}, fmt.Errorf("engram: unknown mode %q", req.Mode)
	}
	out, err := s.rt.Generate(ctx, gen)
	if err != nil {
		return domain.Answer{}, err
	}
	ans.Text = out.Text
	ans.ContextTokens = out.ContextTokens
	ans.FirstToken = time.Duration(out.FirstTokenNS)
	ans.Total = time.Duration(out.TotalNS)
	return ans, nil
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
		return s.log.Scan(ctx, at)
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
		recs = append(recs, r)
	}
	return recs, nil
}

// segment returns the stored segment for a record version, or builds and
// stores it when it is missing, unreadable or from another model.
func (s *Service) segment(ctx context.Context, r domain.Record, fp domain.Fingerprint) (domain.Segment, bool, error) {
	key := domain.SegmentKey{ID: r.ID, Seq: r.Seq, Fingerprint: fp.Key()}
	blob, err := s.segs.Get(ctx, key)
	switch {
	case err == nil:
		seg, derr := s.codec.Decode(blob)
		if derr == nil && seg.Fingerprint == fp && seg.Validate() == nil {
			return seg, false, nil
		}
	case !errors.Is(err, domain.ErrNotFound):
		return domain.Segment{}, false, err
	}
	seg, err := s.rt.Encode(ctx, r.Text)
	if err != nil {
		return domain.Segment{}, false, err
	}
	if seg.Fingerprint != fp {
		return domain.Segment{}, false, domain.ErrFingerprint
	}
	if err := seg.Validate(); err != nil {
		return domain.Segment{}, false, err
	}
	blob, err = s.codec.Encode(seg)
	if err != nil {
		return domain.Segment{}, false, err
	}
	if err := s.segs.Put(ctx, key, blob); err != nil {
		return domain.Segment{}, false, err
	}
	return seg, true, nil
}
