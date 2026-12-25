package domain

import "time"

// Mode says how the context for a question is handed to the model.
type Mode string

const (
	// ModeSegments composes stored KV segments. This is the default.
	ModeSegments Mode = "segments"
	// ModeText puts the record text in the prompt. It is the baseline.
	ModeText Mode = "text"
)

// AskRequest asks a question over the records live at AsOf. AsOf zero means
// now. IDs limits the records used; empty means all live records.
//
// A record the runtime refuses is skipped and reported when the read is over
// all live records. The read fails with a SkippedError instead when the
// caller named the record in IDs, when no record is left, or when Strict is
// set.
type AskRequest struct {
	Query     string
	AsOf      Seq
	IDs       []RecordID
	Mode      Mode
	MaxTokens int
	Strict    bool // fail on any refused record
}

// Answer is the model's reply and what it cost.
type Answer struct {
	Text          string
	AsOf          Seq
	Records       []RecordID // records used, in context order
	Skipped       []Skip     // live records left out because the runtime refused them
	Rebuilt       int        // segments that had to be built for this read
	ContextTokens int
	FirstToken    time.Duration
	Total         time.Duration
}

// Skip names a record a read left out and why.
type Skip struct {
	ID     RecordID
	Seq    Seq
	Reason string
}
