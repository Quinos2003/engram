package ports

import (
	"context"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// RecordLog stores record versions. It is the source of truth.
type RecordLog interface {
	// Append assigns the next sequence to the record, stores it durably and
	// returns the sequence.
	Append(ctx context.Context, id domain.RecordID, text string, deleted bool) (domain.Seq, error)
	// Get returns the newest version of id with Seq <= asOf. It returns
	// domain.ErrNotFound if there is none or that version is a tombstone.
	Get(ctx context.Context, id domain.RecordID, asOf domain.Seq) (domain.Record, error)
	// Scan returns the live records at asOf, ordered by ID.
	Scan(ctx context.Context, asOf domain.Seq) ([]domain.Record, error)
	// LastSeq returns the sequence of the latest write, zero if none.
	LastSeq(ctx context.Context) (domain.Seq, error)
}

// SegmentStore stores encoded segments. Everything in it can be rebuilt from
// the record log, so losing it costs time and not data.
type SegmentStore interface {
	Put(ctx context.Context, key domain.SegmentKey, blob []byte) error
	// Get returns domain.ErrNotFound if the segment is not stored.
	Get(ctx context.Context, key domain.SegmentKey) ([]byte, error)
	Delete(ctx context.Context, key domain.SegmentKey) error
}

// Codec turns a segment into bytes and back. Decode must reject a blob whose
// checksum does not match with domain.ErrCorrupt.
type Codec interface {
	Name() string
	Encode(seg domain.Segment) ([]byte, error)
	Decode(blob []byte) (domain.Segment, error)
}

// Runtime is the model. Segments it returns and accepts carry its
// fingerprint; it must refuse any other with domain.ErrFingerprint.
type Runtime interface {
	Fingerprint(ctx context.Context) (domain.Fingerprint, error)
	// Encode builds the segment for one record's text.
	Encode(ctx context.Context, text string) (domain.Segment, error)
	// Generate answers the query from the context in order.
	Generate(ctx context.Context, req GenerateRequest) (Generation, error)
}

// GenerateRequest carries the context either as segments or as text, never
// both.
type GenerateRequest struct {
	Segments  []domain.Segment
	Texts     []string
	Query     string
	MaxTokens int
}

// Generation is the runtime's reply. Durations are measured by the runtime.
type Generation struct {
	Text          string
	ContextTokens int
	FirstTokenNS  int64
	TotalNS       int64
}
