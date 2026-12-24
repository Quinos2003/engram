// Package ports declares what the core offers and what it needs.
package ports

import (
	"context"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// Store is the API inbound adapters call.
type Store interface {
	// Put writes a new version of a record and returns its sequence.
	Put(ctx context.Context, id domain.RecordID, text string) (domain.Seq, error)
	// Delete writes a tombstone. Later reads do not see the record; as-of
	// reads before the delete still do.
	Delete(ctx context.Context, id domain.RecordID) (domain.Seq, error)
	// Get returns the version of a record live at asOf (zero means now).
	Get(ctx context.Context, id domain.RecordID, asOf domain.Seq) (domain.Record, error)
	// List returns the records live at asOf, ordered by ID.
	List(ctx context.Context, asOf domain.Seq) ([]domain.Record, error)
	// Ask answers a question from the records live at the request's AsOf.
	Ask(ctx context.Context, req domain.AskRequest) (domain.Answer, error)
}
