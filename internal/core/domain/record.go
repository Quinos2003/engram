// Package domain holds the types the store is built on. It imports only the
// standard library.
package domain

import "errors"

// RecordID names one record. Callers choose it.
type RecordID string

// Seq is the store-wide write sequence. Every put and delete gets the next
// one, so a Seq also names a point in time for as-of reads.
type Seq uint64

// Record is one version of a record. Text is the source of truth; every
// model-native view is derived from it and can be rebuilt.
type Record struct {
	ID      RecordID
	Seq     Seq
	Text    string
	Deleted bool
}

var (
	ErrNotFound    = errors.New("engram: record not found")
	ErrEmptyID     = errors.New("engram: record id is empty")
	ErrEmptyText   = errors.New("engram: record text is empty")
	ErrFutureAsOf  = errors.New("engram: as-of sequence is ahead of the store")
	ErrFingerprint = errors.New("engram: segment was built by a different model")
	ErrCorrupt     = errors.New("engram: stored data failed its checksum")
	ErrNotLoaded   = errors.New("engram: runtime does not hold that segment")
	ErrContextSize = errors.New("engram: context does not fit the model window")
)
