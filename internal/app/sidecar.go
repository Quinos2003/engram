package app

import (
	"errors"
	"net/http"

	"github.com/Quinos2003/engram/internal/adapters/outbound/sidecar"
	"github.com/Quinos2003/engram/internal/config"
)

// newSidecar builds the runtime client. The adapter sends the token and
// refuses redirects itself. The service already retries once when the
// sidecar evicts a segment between the check and the generate, so nothing
// here retries.
func newSidecar(c config.Sidecar) (*sidecar.Client, error) {
	return sidecar.New(c.URL,
		sidecar.WithToken(c.Token.Reveal()),
		sidecar.WithTimeouts(c.ShortTimeout, c.SegmentTimeout, c.GenerateTimeout),
		sidecar.WithMaxSegmentTokens(c.MaxRecordTokens),
	)
}

// sidecarAuthMessage is what an operator is told when the sidecar turns
// the token down (401). It names the setting and never the token.
const sidecarAuthMessage = "the sidecar refused engram's token: ENGRAM_SIDECAR_TOKEN (or the file ENGRAM_SIDECAR_TOKEN_FILE names) " +
	"must hold the token the sidecar was started with; `make runtime` and `make serve` both use .tokens/sidecar"

// sidecarForbiddenMessage is for a 403. The sidecar answers that for a
// Host or Origin it does not accept, before it looks at the token, so the
// token is not what is wrong.
const sidecarForbiddenMessage = "the sidecar refused the request before checking the token (403): it accepts only requests addressed to a loopback name, " +
	"so ENGRAM_SIDECAR_URL must use one it accepts, such as http://127.0.0.1:8765 or http://localhost:8765"

var (
	// ErrSidecarAuth is returned by Serve when the sidecar answers but
	// refuses the configured token.
	ErrSidecarAuth = errors.New(sidecarAuthMessage)
	// ErrSidecarForbidden is returned by Serve when the sidecar answers but
	// refuses the request for its Host or Origin.
	ErrSidecarForbidden = errors.New(sidecarForbiddenMessage)
)

// sidecarRefusal returns ErrSidecarAuth or ErrSidecarForbidden if err is
// the sidecar turning engram away, and nil otherwise. Both are settings
// that will not fix themselves, unlike a sidecar that is down.
func sidecarRefusal(err error) error {
	var se *sidecar.Error
	if !errors.As(err, &se) {
		return nil
	}
	switch se.Status {
	case http.StatusUnauthorized:
		return ErrSidecarAuth
	case http.StatusForbidden:
		return ErrSidecarForbidden
	}
	return nil
}
