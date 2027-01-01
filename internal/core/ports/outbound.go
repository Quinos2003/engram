package ports

import (
	"context"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// RecordLog stores record versions. It is the source of truth.
//
// Every version is kept. As-of reads can name any past sequence, so there is
// no retention rule yet and the log and the segment store grow without
// bound. A retention horizon is planned; until then compaction may merge
// files but must not drop versions.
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

// Runtime is the model. It keeps decoded segments in its own memory, named
// by key, so tensors cross the process boundary once and not on every read.
// It may evict a segment at any time.
type Runtime interface {
	Fingerprint(ctx context.Context) (domain.Fingerprint, error)
	// Encode builds the segment for one record's text, keeps it under key
	// and returns it so the caller can store it. It returns a
	// *domain.RejectedError for a text it will not take.
	Encode(ctx context.Context, key domain.SegmentKey, text string) (domain.Segment, error)
	// Missing returns the keys the runtime does not hold, in input order.
	Missing(ctx context.Context, keys []domain.SegmentKey) ([]domain.SegmentKey, error)
	// Load hands the runtime a stored segment. It must refuse one whose
	// fingerprint is not its own with domain.ErrFingerprint.
	Load(ctx context.Context, key domain.SegmentKey, seg domain.Segment) error
	// Drop makes the runtime forget the keys, so a segment that was built
	// but could not be stored is not served from its memory. A key it does
	// not hold is not an error.
	Drop(ctx context.Context, keys []domain.SegmentKey) error
	// Generate answers the query from the context in order. It returns
	// domain.ErrNotLoaded if a named segment was evicted, and
	// domain.ErrContextSize if the context does not fit the model window.
	// For a text context it returns a *domain.RejectedError listing every
	// text it will not take, and one with index -1 for a refused query.
	Generate(ctx context.Context, req GenerateRequest) (Generation, error)
}

// GenerateRequest carries the context either as segment keys or as text,
// never both.
type GenerateRequest struct {
	Segments  []domain.SegmentKey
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
