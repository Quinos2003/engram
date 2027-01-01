package app

import (
	"errors"
	"net/http"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
	"github.com/Quinos2003/engram/internal/adapters/outbound/kvcodec"
	"github.com/Quinos2003/engram/internal/adapters/outbound/lsm"
	"github.com/Quinos2003/engram/internal/adapters/outbound/sidecar"
)

// Classify maps the errors of the outbound adapters to API problems. The
// HTTP adapter cannot import those adapters, so the mapping lives here.
func Classify(err error) (httpapi.Problem, bool) {
	var se *sidecar.Error
	switch {
	case errors.Is(err, kvcodec.ErrHalfRange):
		return httpapi.Problem{Status: http.StatusInternalServerError, Code: "codec_range",
			Message: "a segment holds a value too large for the f16 codec, so it was not stored and engram did not fall back to another codec. " +
				"The sidecar may still hold the segment in memory, so later asks can succeed until it is evicted or the sidecar restarts, and then fail like this again. " +
				"Run engram with ENGRAM_CODEC=f32 (exact) or ENGRAM_CODEC=q8; " +
				"the README section \"Changing the codec\" has the steps. Asks with mode \"text\" do not use segments. (" + err.Error() + ")"}, true
	case errors.Is(err, sidecar.ErrUnavailable):
		return httpapi.Problem{Status: http.StatusServiceUnavailable, Code: "runtime_unavailable", Message: err.Error()}, true
	case errors.Is(err, sidecar.ErrTooLarge):
		return httpapi.Problem{Status: http.StatusRequestEntityTooLarge, Code: "runtime_too_large", Message: err.Error()}, true
	case errors.As(err, &se):
		switch se.Status {
		case http.StatusBadRequest, http.StatusRequestEntityTooLarge:
			return httpapi.Problem{Status: se.Status, Code: "runtime_refused", Message: err.Error()}, true
		case http.StatusUnauthorized:
			return httpapi.Problem{Status: http.StatusBadGateway, Code: "runtime_auth", Message: sidecarAuthMessage}, true
		case http.StatusForbidden:
			return httpapi.Problem{Status: http.StatusBadGateway, Code: "runtime_forbidden", Message: sidecarForbiddenMessage}, true
		}
		return httpapi.Problem{Status: http.StatusBadGateway, Code: "runtime_error", Message: err.Error()}, true
	case errors.Is(err, lsm.ErrTooManyTables):
		return httpapi.Problem{Status: http.StatusServiceUnavailable, Code: "too_many_tables",
			Message: "the record log refuses writes because background merges keep failing; see background_error in /healthz (" + err.Error() + ")"}, true
	case errors.Is(err, lsm.ErrTooLarge):
		return httpapi.Problem{Status: http.StatusRequestEntityTooLarge, Code: "record_too_large", Message: err.Error()}, true
	case errors.Is(err, lsm.ErrClosed):
		return httpapi.Problem{Status: http.StatusServiceUnavailable, Code: "shutting_down", Message: "the store is closed"}, true
	}
	return httpapi.Problem{}, false
}
