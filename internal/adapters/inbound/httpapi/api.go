// Package httpapi is the inbound HTTP adapter: a small JSON API over
// ports.Store.
//
// Routes:
//
//	GET    /healthz                    process and store health
//	PUT    /v1/records/{id}            body {"text"}; writes a new version
//	GET    /v1/records/{id}[?as_of=N]  one record
//	DELETE /v1/records/{id}            writes a tombstone
//	GET    /v1/records[?as_of=N]       live records, ordered by ID
//	POST   /v1/ask                     body {"query","as_of","ids","mode","max_tokens","strict"}
//	GET    /v1/stats                   counts and sizes
//	POST   /v1/verify                  checks every block of the record log
//
// Every reply is JSON. An error is {"error": {"code", "message"}} with a
// status that says whose fault it was.
//
// # Record IDs
//
// A record ID is an opaque string the caller chooses. In a URL it is one
// path segment and must be percent-encoded: "/" as %2F, and "." as %2E when
// the ID is "." or "..", which a URL would otherwise treat as a directory.
// EscapeID does this. The server never uses an ID in a file path. Over this
// API an ID is 1 to MaxIDBytes bytes of valid UTF-8, because JSON cannot
// carry anything else back unchanged.
//
// # Who may call
//
// Every route, health included, needs "Authorization: Bearer <token>" with
// the token the server was started with. A loopback port is reachable by
// every program on the machine and by any web page open in a browser on
// it, so listening on 127.0.0.1 is not enough on its own. On top of the
// token the server refuses:
//
//   - any request with an Origin header, which is how a browser marks a
//     request made by a page;
//   - a body not declared as application/json, which a page cannot send
//     cross-origin without a preflight this server never answers;
//   - with Options.LoopbackOnly, a Host header that does not name a
//     loopback address (DNS rebinding).
//
// The token is compared in constant time and is never logged or echoed.
package httpapi

import (
	"context"
	"strings"
)

// MaxIDBytes is the longest record ID the API accepts. It is the model
// sidecar's limit; a longer ID could be stored but never asked about.
const MaxIDBytes = 1024

// PutRequest is the body of PUT /v1/records/{id}.
type PutRequest struct {
	Text string `json:"text"`
}

// WriteReply answers a put or a delete.
type WriteReply struct {
	ID  string `json:"id"`
	Seq uint64 `json:"seq"`
}

// Record is one record version.
type Record struct {
	ID   string `json:"id"`
	Seq  uint64 `json:"seq"`
	Text string `json:"text"`
}

// ListReply answers GET /v1/records.
type ListReply struct {
	Records []Record `json:"records"`
}

// AskRequest is the body of POST /v1/ask. AsOf zero means now. IDs empty
// means every live record. Mode is "segments" (the default) or "text".
// MaxTokens zero means the service default.
type AskRequest struct {
	Query     string   `json:"query"`
	AsOf      uint64   `json:"as_of,omitempty"`
	IDs       []string `json:"ids,omitempty"`
	Mode      string   `json:"mode,omitempty"`
	MaxTokens int      `json:"max_tokens,omitempty"`
	// Strict makes the ask fail when the runtime refuses any record,
	// instead of answering without it.
	Strict bool `json:"strict,omitempty"`
}

// AskReply is the answer and what it cost.
type AskReply struct {
	Text    string   `json:"text"`
	AsOf    uint64   `json:"as_of"`
	Records []string `json:"records"`
	Rebuilt int      `json:"rebuilt"`
	// Skipped lists live records the answer did not use because the runtime
	// refused their text. Always present; empty when nothing was left out.
	Skipped       []Skipped `json:"skipped"`
	ContextTokens int       `json:"context_tokens"`
	FirstTokenNS  int64     `json:"first_token_ns"`
	TotalNS       int64     `json:"total_ns"`
}

// Skipped is one record an ask left out, and why.
type Skipped struct {
	ID     string `json:"id"`
	Seq    uint64 `json:"seq"`
	Reason string `json:"reason"`
}

// Health answers GET /healthz. Status is "ok" or "degraded"; a degraded
// store still answers, and the other fields say what is wrong.
type Health struct {
	Status  string `json:"status"`
	Codec   string `json:"codec,omitempty"`
	LastSeq uint64 `json:"last_seq"`
	// Runtime is "ok" or the reason the model sidecar did not answer.
	Runtime string `json:"runtime,omitempty"`
	// BackgroundError is the last failed background merge of the record
	// log, empty once a merge has succeeded again.
	BackgroundError    string        `json:"background_error,omitempty"`
	BackgroundFailures int           `json:"background_failures"`
	TailRecovery       *TailRecovery `json:"tail_recovery,omitempty"`
}

// TailRecovery describes bytes the record log cut off its write-ahead log
// when it was opened.
type TailRecovery struct {
	File            string `json:"file"`
	Offset          int64  `json:"offset"`
	Bytes           int64  `json:"bytes"`
	ZeroTail        bool   `json:"zero_tail"`
	ExceedsOneEntry bool   `json:"exceeds_one_entry"`
	SavedTo         string `json:"saved_to,omitempty"`
	DroppedSeq      uint64 `json:"dropped_seq,omitempty"`
	Cause           string `json:"cause"`
}

// Stats answers GET /v1/stats.
type Stats struct {
	Records            int    `json:"records"`  // live now
	Versions           uint64 `json:"versions"` // every put and delete ever written
	TextBytes          int64  `json:"text_bytes"`
	SegmentBytes       int64  `json:"segment_bytes"`
	Tables             int    `json:"tables"`
	LastSeq            uint64 `json:"last_seq"`
	Codec              string `json:"codec"`
	BackgroundError    string `json:"background_error,omitempty"`
	BackgroundFailures int    `json:"background_failures"`
}

// VerifyReply answers POST /v1/verify when nothing is wrong.
type VerifyReply struct {
	OK bool `json:"ok"`
}

// ErrorReply is the body of every error.
type ErrorReply struct {
	Error ErrorBody `json:"error"`
}

type ErrorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	// Skipped is set with code "records_refused": the records the runtime
	// would not take, which is why the ask failed.
	Skipped []Skipped `json:"skipped,omitempty"`
}

// Admin is what the process knows beyond ports.Store. The composition root
// implements it. Without one, /healthz says only that the server is up and
// the stats and verify routes answer 404.
type Admin interface {
	Health(ctx context.Context) Health
	Stats(ctx context.Context) (Stats, error)
	Verify(ctx context.Context) error
}

// Problem is an error as the API reports it.
type Problem struct {
	Status  int
	Code    string
	Message string
	Skipped []Skipped
}

// EscapeID encodes a record ID as one URL path segment. Every byte that is
// not a letter, a digit, "-" or "_" is percent-encoded, including "." and
// "/", so no ID can change the shape of a path.
func EscapeID(id string) string {
	const hex = "0123456789ABCDEF"
	var b strings.Builder
	for i := 0; i < len(id); i++ {
		c := id[i]
		if c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '-' || c == '_' {
			b.WriteByte(c)
			continue
		}
		b.WriteByte('%')
		b.WriteByte(hex[c>>4])
		b.WriteByte(hex[c&15])
	}
	return b.String()
}
