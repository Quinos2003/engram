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
// the token down. It names the setting and never the token.
const sidecarAuthMessage = "the sidecar refused engram's token: ENGRAM_SIDECAR_TOKEN (or the file ENGRAM_SIDECAR_TOKEN_FILE names) " +
	"must hold the token the sidecar was started with; `make runtime` and `make serve` both use .tokens/sidecar"

// ErrSidecarAuth is returned by Serve when the sidecar answers but refuses
// the configured token.
var ErrSidecarAuth = errors.New(sidecarAuthMessage)

// sidecarAuthError reports whether err is the sidecar refusing the token.
func sidecarAuthError(err error) bool {
	var se *sidecar.Error
	return errors.As(err, &se) && (se.Status == http.StatusUnauthorized || se.Status == http.StatusForbidden)
}
