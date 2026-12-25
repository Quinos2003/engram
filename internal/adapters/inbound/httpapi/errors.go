package httpapi

import (
	"context"
	"errors"
	"net/http"

	"github.com/Quinos2003/engram/internal/core/domain"
)

// problemFor maps an error from the store to a status, a code and a
// message. Domain errors are mapped here. classify, if set, gets the errors
// this package cannot name because they belong to outbound adapters.
func problemFor(err error, classify func(error) (Problem, bool)) Problem {
	var tooBig *http.MaxBytesError
	switch {
	case errors.As(err, &tooBig):
		return Problem{http.StatusRequestEntityTooLarge, "body_too_large",
			"the request body is over the server's limit (ENGRAM_MAX_BODY_BYTES)"}
	case errors.Is(err, domain.ErrNotFound):
		return Problem{http.StatusNotFound, "not_found", err.Error()}
	case errors.Is(err, domain.ErrEmptyID):
		return Problem{http.StatusBadRequest, "empty_id", err.Error()}
	case errors.Is(err, domain.ErrEmptyText):
		return Problem{http.StatusBadRequest, "empty_text", err.Error()}
	case errors.Is(err, domain.ErrInvalidText):
		return Problem{http.StatusBadRequest, "invalid_text", "the record text is not valid UTF-8"}
	case errors.Is(err, domain.ErrTextTooLong):
		return Problem{http.StatusRequestEntityTooLarge, "text_too_long",
			"the record text is too long; split it into smaller records (" + err.Error() + ")"}
	case errors.Is(err, domain.ErrRejected):
		return Problem{http.StatusUnprocessableEntity, "rejected", err.Error()}
	case errors.Is(err, domain.ErrFutureAsOf):
		return Problem{http.StatusBadRequest, "future_as_of", err.Error()}
	case errors.Is(err, domain.ErrContextSize):
		return Problem{http.StatusUnprocessableEntity, "context_too_large",
			"the context does not fit the model window: ask over fewer records with \"ids\", or lower \"max_tokens\" (" + err.Error() + ")"}
	}
	if classify != nil {
		if p, ok := classify(err); ok {
			return p
		}
	}
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return Problem{http.StatusGatewayTimeout, "timeout", "the request ran out of time: " + err.Error()}
	case errors.Is(err, context.Canceled):
		return Problem{http.StatusServiceUnavailable, "canceled", "the request was cancelled: " + err.Error()}
	case errors.Is(err, domain.ErrNotLoaded):
		return Problem{http.StatusServiceUnavailable, "not_loaded",
			"the runtime dropped a segment twice while answering; try again (" + err.Error() + ")"}
	case errors.Is(err, domain.ErrFingerprint):
		return Problem{http.StatusInternalServerError, "fingerprint_mismatch", err.Error()}
	case errors.Is(err, domain.ErrCorrupt):
		return Problem{http.StatusInternalServerError, "corrupt", err.Error()}
	}
	return Problem{http.StatusInternalServerError, "internal", err.Error()}
}
