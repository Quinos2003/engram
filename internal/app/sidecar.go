package app

import (
	"net/http"

	"github.com/Quinos2003/engram/internal/adapters/outbound/sidecar"
	"github.com/Quinos2003/engram/internal/config"
)

// newSidecar builds the runtime client. The service already retries once
// when the sidecar evicts a segment between the check and the generate, so
// nothing here retries.
func newSidecar(c config.Sidecar) (*sidecar.Client, error) {
	hc := &http.Client{
		Transport: &bearer{token: c.Token, next: http.DefaultTransport},
		// The token goes to the configured address only. A redirect would
		// carry it somewhere else, so none is followed.
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	return sidecar.New(c.URL,
		sidecar.WithHTTPClient(hc),
		sidecar.WithTimeouts(c.ShortTimeout, c.SegmentTimeout, c.GenerateTimeout),
		sidecar.WithMaxSegmentTokens(c.MaxRecordTokens),
	)
}

// bearer adds the sidecar token to every request.
type bearer struct {
	token config.Secret
	next  http.RoundTripper
}

func (b *bearer) RoundTrip(r *http.Request) (*http.Response, error) {
	if !b.token.IsSet() {
		return b.next.RoundTrip(r)
	}
	r = r.Clone(r.Context())
	r.Header.Set("Authorization", "Bearer "+b.token.Reveal())
	return b.next.RoundTrip(r)
}
