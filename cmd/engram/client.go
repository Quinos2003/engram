package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strconv"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
)

// client calls the HTTP API.
type client struct {
	base  string
	token string
	hc    *http.Client
}

// apiError is an error reply from the server.
type apiError struct {
	Status int
	Body   httpapi.ErrorBody
}

func (e *apiError) Error() string {
	return fmt.Sprintf("%s (%s, http %d)", e.Body.Message, e.Body.Code, e.Status)
}

// newClient builds a client for a client command. It fails without an API
// token, before anything is sent.
func newClient(e *env, f *flags) (*client, context.Context, context.CancelFunc, error) {
	if err := e.cfg.RequireClient(); err != nil {
		return nil, nil, nil, err
	}
	host, port, err := net.SplitHostPort(f.addr)
	if err != nil {
		return nil, nil, nil, usagef("--addr is %q; use host:port", f.addr)
	}
	if host == "" {
		host = "127.0.0.1"
	}
	c := &client{
		base:  "http://" + net.JoinHostPort(host, port),
		token: e.cfg.APIToken.Reveal(),
		hc: &http.Client{
			// The token goes to the address given and nowhere else.
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
	}
	ctx, cancel := e.ctx, context.CancelFunc(func() {})
	if f.timeout > 0 {
		ctx, cancel = context.WithTimeout(e.ctx, f.timeout)
	}
	return c, ctx, cancel, nil
}

// maxReply bounds what the client reads back. A list of every record can
// be large; this is far above any reply the server sends in practice.
const maxReply = 1 << 30

// do sends one request and decodes a 200 reply into out.
func (c *client) do(ctx context.Context, method, path string, in, out any) error {
	var body io.Reader
	if in != nil {
		raw, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = bytes.NewReader(raw)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, body)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+c.token)
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.hc.Do(req)
	if err != nil {
		if cerr := ctx.Err(); cerr != nil {
			return fmt.Errorf("no reply from %s: %w", c.base, cerr)
		}
		var ne *net.OpError
		if errors.As(err, &ne) && ne.Op == "dial" {
			return fmt.Errorf("no engram server at %s (start one with `make serve`): %v", c.base, ne.Err)
		}
		return fmt.Errorf("request to %s failed: %w", c.base, err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxReply))
	if err != nil {
		return fmt.Errorf("reading the reply from %s: %w", c.base, err)
	}
	if resp.StatusCode != http.StatusOK {
		var er httpapi.ErrorReply
		if json.Unmarshal(raw, &er) != nil || er.Error.Code == "" {
			return fmt.Errorf("%s answered http %d and it is not an engram error; is something else listening there?", c.base, resp.StatusCode)
		}
		return &apiError{Status: resp.StatusCode, Body: er.Error}
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return fmt.Errorf("%s sent a reply that is not the expected JSON: %w", c.base, err)
	}
	return nil
}

// recordPath is the URL path of one record. The ID is escaped so that no
// ID, "../x" included, can name anything but a record.
func recordPath(id string, asOf uint64) string {
	p := "/v1/records/" + httpapi.EscapeID(id)
	if asOf > 0 {
		p += "?as_of=" + strconv.FormatUint(asOf, 10)
	}
	return p
}
