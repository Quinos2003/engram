package httpapi

import (
	"context"
	"errors"
	"fmt"
	"net/http"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// problemFor maps an error from the store to a status, a code and a
// message. Domain errors are mapped here. classify, if set, gets the errors
// this package cannot name because they belong to outbound adapters.
func problemFor(err error, classify func(error) (Problem, bool)) Problem {
	var tooBig *http.MaxBytesError
	var skipped *domain.SkippedError
	switch {
	case errors.As(err, &tooBig):
		return Problem{Status: http.StatusRequestEntityTooLarge, Code: "body_too_large", Message: "the request body is over the server's limit (ENGRAM_MAX_BODY_BYTES)"}
	case errors.Is(err, domain.ErrNotFound):
		return Problem{Status: http.StatusNotFound, Code: "not_found", Message: err.Error()}
	case errors.Is(err, domain.ErrEmptyID):
		return Problem{Status: http.StatusBadRequest, Code: "empty_id", Message: err.Error()}
	case errors.Is(err, domain.ErrEmptyText):
		return Problem{Status: http.StatusBadRequest, Code: "empty_text", Message: err.Error()}
	case errors.Is(err, domain.ErrInvalidText):
		return Problem{Status: http.StatusBadRequest, Code: "invalid_text", Message: "the record text is not valid UTF-8"}
	case errors.Is(err, domain.ErrTextTooLong):
		return Problem{Status: http.StatusRequestEntityTooLarge, Code: "text_too_long", Message: "the record text is too long; split it into smaller records (" + err.Error() + ")"}
	case errors.As(err, &skipped):
		p := Problem{Status: http.StatusUnprocessableEntity, Code: "records_refused",
			Message: fmt.Sprintf("the runtime refuses %d record(s), listed in \"skipped\"; "+
				"the ask named them, was strict, or had no other record to answer from", len(skipped.Skipped)),
			Skipped: make([]Skipped, 0, len(skipped.Skipped))}
		for _, sk := range skipped.Skipped {
			p.Skipped = append(p.Skipped, Skipped{ID: string(sk.ID), Seq: uint64(sk.Seq), Reason: sk.Reason})
		}
		return p
	case errors.Is(err, domain.ErrRejected):
		return Problem{Status: http.StatusUnprocessableEntity, Code: "rejected", Message: err.Error()}
	case errors.Is(err, domain.ErrFutureAsOf):
		return Problem{Status: http.StatusBadRequest, Code: "future_as_of", Message: err.Error()}
	case errors.Is(err, domain.ErrContextSize):
		return Problem{Status: http.StatusUnprocessableEntity, Code: "context_too_large", Message: "the context does not fit the model window: ask over fewer records with \"ids\", or lower \"max_tokens\" (" + err.Error() + ")"}
	}
	if classify != nil {
		if p, ok := classify(err); ok {
			return p
		}
	}
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return Problem{Status: http.StatusGatewayTimeout, Code: "timeout", Message: "the request ran out of time: " + err.Error()}
	case errors.Is(err, context.Canceled):
		return Problem{Status: http.StatusServiceUnavailable, Code: "canceled", Message: "the request was cancelled: " + err.Error()}
	case errors.Is(err, domain.ErrNotLoaded):
		return Problem{Status: http.StatusServiceUnavailable, Code: "not_loaded", Message: "the runtime dropped a segment twice while answering; try again (" + err.Error() + ")"}
	case errors.Is(err, domain.ErrFingerprint):
		return Problem{Status: http.StatusInternalServerError, Code: "fingerprint_mismatch", Message: err.Error()}
	case errors.Is(err, domain.ErrCorrupt):
		return Problem{Status: http.StatusInternalServerError, Code: "corrupt", Message: err.Error()}
	}
	return Problem{Status: http.StatusInternalServerError, Code: "internal", Message: err.Error()}
}
