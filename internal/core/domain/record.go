// Package domain holds the types the store is built on. It imports only the
// standard library.
package domain

import (
	"errors"
	"fmt"
	"unicode/utf8"
)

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
	ErrRejected    = errors.New("engram: runtime refuses this text")
	ErrInvalidText = errors.New("engram: record text is not valid UTF-8")
	ErrTextTooLong = errors.New("engram: record text is too long")
)

// MaxTextBytes caps one record's text. A record is meant to be one fact or a
// short passage; larger text should be split by the caller.
const MaxTextBytes = 64 << 10

// CheckText is what the store requires of record text before it is written.
// The runtime may refuse more (see RejectedError); this is only what can be
// checked without a model.
func CheckText(text string) error {
	if text == "" {
		return ErrEmptyText
	}
	if len(text) > MaxTextBytes {
		return fmt.Errorf("%w: %d bytes, limit %d", ErrTextTooLong, len(text), MaxTextBytes)
	}
	if !utf8.ValidString(text) {
		return ErrInvalidText
	}
	return nil
}

// RejectedError is how a runtime says it will not take one text, for example
// because it holds a control token or is too long for the model. Index is
// the position of the text in a GenerateRequest.Texts, or -1 for an Encode.
type RejectedError struct {
	Index  int
	Reason string
}

func (e *RejectedError) Error() string {
	return fmt.Sprintf("engram: runtime refuses this text: %s", e.Reason)
}

func (e *RejectedError) Is(target error) bool { return target == ErrRejected }
