// Package sidecar implements ports.Runtime over HTTP against the Python
// model sidecar in runtime/.
package sidecar

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// DefaultURL is where `make runtime` listens.
const DefaultURL = "http://127.0.0.1:8765"

const (
	maxJSONResponse  = 1 << 20
	maxErrorResponse = 64 << 10
)

var (
	// ErrUnavailable means no sidecar answered at the configured address.
	ErrUnavailable = errors.New("sidecar: not reachable")
	// ErrTooLarge means a request or response is over the adapter's limit.
	ErrTooLarge = errors.New("sidecar: over the size limit")
)

// Error is a failure the sidecar reported.
type Error struct {
	Status  int
	Code    string
	Message string
}

func (e *Error) Error() string {
	return fmt.Sprintf("sidecar: %s (%s, http %d)", e.Message, e.Code, e.Status)
}

// Client talks to one sidecar. It is safe for concurrent use.
type Client struct {
	base string
	hc   *http.Client

	shortTimeout     time.Duration // fingerprint, missing, drop, health
	segmentTimeout   time.Duration // encode, load
	generateTimeout  time.Duration
	maxSegmentTokens int
	maxRequestBytes  int64
	dtype            byte
	token            string

	mu     sync.Mutex
	fp     *domain.Fingerprint
	prefix int // prefix length in tokens for fp: every segment's base position
}

var _ ports.Runtime = (*Client)(nil)

type Option func(*Client)

// WithHTTPClient replaces the HTTP client. Timeouts still come from the
// per-call contexts, and redirects are refused whatever the client says.
func WithHTTPClient(hc *http.Client) Option { return func(c *Client) { c.hc = hc } }

// WithToken sets the bearer token the sidecar requires
// (ENGRAM_SIDECAR_TOKEN on its side). It is sent on every request and never
// appears in an error.
func WithToken(token string) Option { return func(c *Client) { c.token = token } }

// WithTimeouts sets the limit for the short calls (fingerprint, missing,
// drop, health), for the calls that move one segment (encode, load) and for
// generate. Zero keeps the default.
func WithTimeouts(short, segment, generate time.Duration) Option {
	return func(c *Client) {
		if short > 0 {
			c.shortTimeout = short
		}
		if segment > 0 {
			c.segmentTimeout = segment
		}
		if generate > 0 {
			c.generateTimeout = generate
		}
	}
}

// WithMaxSegmentTokens bounds the segment the adapter will read back from
// an encode call. It should match the sidecar's record limit.
func WithMaxSegmentTokens(n int) Option { return func(c *Client) { c.maxSegmentTokens = n } }

// WithMaxRequestBytes bounds any request body the adapter sends.
func WithMaxRequestBytes(n int64) Option { return func(c *Client) { c.maxRequestBytes = n } }

// WithFloat16 moves tensors as float16. It halves the bytes on the wire and
// rounds every value; the default float32 is exact.
func WithFloat16() Option { return func(c *Client) { c.dtype = dtypeFloat16 } }

// New returns a client for the sidecar at baseURL, e.g. DefaultURL.
func New(baseURL string, opts ...Option) (*Client, error) {
	u, err := url.Parse(baseURL)
	if err != nil {
		return nil, fmt.Errorf("sidecar: bad url %q: %w", baseURL, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("sidecar: url %q must be http://host:port", baseURL)
	}
	c := &Client{
		base:             strings.TrimRight(u.Scheme+"://"+u.Host+u.Path, "/"),
		hc:               &http.Client{},
		shortTimeout:     10 * time.Second,
		segmentTimeout:   2 * time.Minute,
		generateTimeout:  15 * time.Minute,
		maxSegmentTokens: 1024,
		maxRequestBytes:  64 << 20,
		dtype:            dtypeFloat32,
	}
	for _, o := range opts {
		o(c)
	}
	if strings.ContainsAny(c.token, "\r\n") {
		return nil, errors.New("sidecar: token holds a line break")
	}
	// The sidecar never redirects. Following one would send the token and
	// the segments somewhere else.
	hc := *c.hc
	hc.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	c.hc = &hc
	return c, nil
}

// wireKey is a segment key in JSON. The record ID is caller-chosen bytes, so
// it travels as base64 and is never part of a URL or path.
type wireKey struct {
	ID          []byte `json:"id"`
	Seq         uint64 `json:"seq"`
	Fingerprint string `json:"fingerprint"`
}

func toWire(k domain.SegmentKey) wireKey {
	return wireKey{ID: []byte(k.ID), Seq: uint64(k.Seq), Fingerprint: k.Fingerprint}
}

func checkKey(k domain.SegmentKey) error {
	if k.ID == "" {
		return domain.ErrEmptyID
	}
	if len(k.Fingerprint) != 2*keySize {
		return fmt.Errorf("sidecar: segment key for %q has no fingerprint key", k.ID)
	}
	return nil
}

// Fingerprint asks the sidecar for its fingerprint. It asks every time, so
// a sidecar restarted with another model is noticed on the next read.
func (c *Client) Fingerprint(ctx context.Context) (domain.Fingerprint, error) {
	ctx, cancel := context.WithTimeout(ctx, c.shortTimeout)
	defer cancel()
	body, err := c.do(ctx, "fingerprint", http.MethodGet, "/v1/fingerprint", "", nil, maxJSONResponse)
	if err != nil {
		return domain.Fingerprint{}, err
	}
	var w struct {
		Model     string `json:"model"`
		Revision  string `json:"revision"`
		Tokenizer string `json:"tokenizer"`
		PrefixSum string `json:"prefix"`
		DType     string `json:"dtype"`
		Positions string `json:"positions"`
		Layers    int    `json:"layers"`
		KVHeads   int    `json:"kv_heads"`
		HeadDim   int    `json:"head_dim"`
		Key       string `json:"key"`
		Prefix    *int   `json:"prefix_tokens"`
	}
	if err := json.Unmarshal(body, &w); err != nil {
		return domain.Fingerprint{}, fmt.Errorf("sidecar: fingerprint: bad reply: %w", err)
	}
	if w.Prefix == nil || *w.Prefix <= 0 {
		return domain.Fingerprint{}, errors.New("sidecar: fingerprint: reply has no prefix length")
	}
	fp := domain.Fingerprint{Model: w.Model, Revision: w.Revision, Tokenizer: w.Tokenizer,
		Prefix: w.PrefixSum, DType: w.DType, Positions: w.Positions,
		Layers: w.Layers, KVHeads: w.KVHeads, HeadDim: w.HeadDim}
	if err := fp.Validate(); err != nil {
		return domain.Fingerprint{}, fmt.Errorf("sidecar: fingerprint: %w", err)
	}
	if fp.Revision == "" || fp.Tokenizer == "" || fp.Prefix == "" {
		return domain.Fingerprint{}, errors.New("sidecar: fingerprint: reply is missing revision, tokenizer or prefix")
	}
	// The sidecar stamps segments with its own digest of these fields. If
	// the two sides disagree on it, no segment would ever match.
	if w.Key != fp.Key() {
		return domain.Fingerprint{}, fmt.Errorf("sidecar: fingerprint: sidecar key %q is not the core's key %q for the same fields", w.Key, fp.Key())
	}
	c.mu.Lock()
	c.fp, c.prefix = &fp, *w.Prefix
	c.mu.Unlock()
	return fp, nil
}

// lastFingerprint is the last fingerprint seen and its prefix length. Encode
// and Load use it to check a segment without a second round trip per record.
func (c *Client) lastFingerprint(ctx context.Context) (domain.Fingerprint, int, error) {
	c.mu.Lock()
	cached, prefix := c.fp, c.prefix
	c.mu.Unlock()
	if cached != nil {
		return *cached, prefix, nil
	}
	return c.refresh(ctx)
}

func (c *Client) refresh(ctx context.Context) (domain.Fingerprint, int, error) {
	if _, err := c.Fingerprint(ctx); err != nil {
		return domain.Fingerprint{}, 0, err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return *c.fp, c.prefix, nil
}

func invalidText() *domain.RejectedError {
	return &domain.RejectedError{Items: []domain.Rejection{{Index: -1, Reason: "invalid_text"}}}
}

// Encode builds the segment for one record's text. The sidecar keeps it
// under key and returns it.
func (c *Client) Encode(ctx context.Context, key domain.SegmentKey, text string) (domain.Segment, error) {
	if err := checkKey(key); err != nil {
		return domain.Segment{}, err
	}
	if !utf8.ValidString(text) {
		// JSON would silently replace the bad bytes and encode other text
		return domain.Segment{}, invalidText()
	}
	fp, prefix, err := c.lastFingerprint(ctx)
	if err != nil {
		return domain.Segment{}, err
	}
	limit, ok := frameSize(fp.Layers, fp.KVHeads, fp.HeadDim, c.maxSegmentTokens, c.dtype)
	if !ok {
		return domain.Segment{}, fmt.Errorf("%w: segment limit overflows", ErrTooLarge)
	}
	dtype := "float32"
	if c.dtype == dtypeFloat16 {
		dtype = "float16"
	}
	ctx, cancel := context.WithTimeout(ctx, c.segmentTimeout)
	defer cancel()
	body, err := c.postJSON(ctx, "encode", "/v1/encode",
		map[string]any{"key": toWire(key), "text": text, "dtype": dtype}, limit)
	if err != nil {
		var se *Error
		var rej *domain.RejectedError
		if !errors.As(err, &se) && !errors.As(err, &rej) && !errors.Is(err, ErrUnavailable) {
			// The sidecar did not refuse the request, so it may have built
			// and kept the segment even though no usable reply came back.
			err = c.discard(ctx, key, err)
		}
		return domain.Segment{}, checkRejection(err, -1)
	}
	seg, err := readSegment(body, fp, c.maxSegmentTokens, prefix)
	if errors.Is(err, domain.ErrFingerprint) {
		// The sidecar may have been restarted with another model since the
		// fingerprint was read. Ask again; if the segment is the new
		// model's, return it under that fingerprint and let the caller
		// compare.
		fresh, freshPrefix, ferr := c.refresh(ctx)
		if ferr != nil {
			return domain.Segment{}, c.discard(ctx, key, ferr)
		}
		seg, err = readSegment(body, fresh, c.maxSegmentTokens, freshPrefix)
	}
	if err != nil {
		return domain.Segment{}, c.discard(ctx, key, fmt.Errorf("sidecar: encode: %w", err))
	}
	return seg, nil
}

// discard drops a segment the sidecar kept for an encode whose reply the
// adapter could not return, and returns cause. The caller never got the
// segment, so it cannot store it, and a held copy would be served anyway.
// The drop runs even if ctx is cancelled; if it fails the error carries
// both causes.
func (c *Client) discard(ctx context.Context, key domain.SegmentKey, cause error) error {
	if err := c.Drop(context.WithoutCancel(ctx), []domain.SegmentKey{key}); err != nil {
		return fmt.Errorf("%w; and the sidecar may still hold the segment, dropping it failed: %w", cause, err)
	}
	return cause
}

// Missing returns the keys the sidecar does not hold, in input order.
func (c *Client) Missing(ctx context.Context, keys []domain.SegmentKey) ([]domain.SegmentKey, error) {
	if len(keys) == 0 {
		return nil, nil
	}
	wk := make([]wireKey, len(keys))
	for i, k := range keys {
		if err := checkKey(k); err != nil {
			return nil, err
		}
		wk[i] = toWire(k)
	}
	ctx, cancel := context.WithTimeout(ctx, c.shortTimeout)
	defer cancel()
	body, err := c.postJSON(ctx, "missing", "/v1/missing", map[string]any{"keys": wk}, maxJSONResponse)
	if err != nil {
		return nil, err
	}
	var w struct {
		Missing *[]int `json:"missing"`
	}
	if err := json.Unmarshal(body, &w); err != nil || w.Missing == nil {
		return nil, fmt.Errorf("sidecar: missing: bad reply")
	}
	out := make([]domain.SegmentKey, 0, len(*w.Missing))
	last := -1
	for _, i := range *w.Missing {
		if i <= last || i >= len(keys) {
			return nil, fmt.Errorf("sidecar: missing: reply names index %d of %d out of order or range", i, len(keys))
		}
		last = i
		out = append(out, keys[i])
	}
	return out, nil
}

// Drop makes the sidecar forget the keys. One it does not hold, or that
// names another model, is not an error.
func (c *Client) Drop(ctx context.Context, keys []domain.SegmentKey) error {
	if len(keys) == 0 {
		return nil
	}
	wk := make([]wireKey, len(keys))
	for i, k := range keys {
		if err := checkKey(k); err != nil {
			return err
		}
		wk[i] = toWire(k)
	}
	ctx, cancel := context.WithTimeout(ctx, c.shortTimeout)
	defer cancel()
	body, err := c.postJSON(ctx, "drop", "/v1/drop", map[string]any{"keys": wk}, maxJSONResponse)
	if err != nil {
		return err
	}
	// A reply that is not the drop reply means something else answered, so
	// the keys cannot be taken as gone.
	var w struct {
		Dropped *int `json:"dropped"`
	}
	if err := json.Unmarshal(body, &w); err != nil || w.Dropped == nil || *w.Dropped < 0 || *w.Dropped > len(keys) {
		return errors.New("sidecar: drop: bad reply")
	}
	return nil
}

// Load hands the sidecar a stored segment to keep under key. A segment or
// key from another model is refused with domain.ErrFingerprint.
func (c *Client) Load(ctx context.Context, key domain.SegmentKey, seg domain.Segment) error {
	if err := checkKey(key); err != nil {
		return err
	}
	if err := seg.Validate(); err != nil {
		return fmt.Errorf("sidecar: load: %w", err)
	}
	if seg.Fingerprint.Key() != key.Fingerprint {
		return fmt.Errorf("%w: segment does not belong under the key for %q", domain.ErrFingerprint, key.ID)
	}
	// A segment that does not start where the prefix ends would be moved by
	// the wrong amount at read time.
	fp, prefix, err := c.lastFingerprint(ctx)
	if err == nil && fp != seg.Fingerprint {
		fp, prefix, err = c.refresh(ctx)
	}
	if err != nil {
		return err
	}
	if fp != seg.Fingerprint {
		return fmt.Errorf("%w: the sidecar runs %s", domain.ErrFingerprint, fp.Model)
	}
	if seg.BasePos != prefix {
		return fmt.Errorf("sidecar: load: segment for %q was encoded at position %d, the prefix ends at %d", key.ID, seg.BasePos, prefix)
	}
	fkey, err := keyBytes(seg.Fingerprint)
	if err != nil {
		return err
	}
	head, err := json.Marshal(map[string]any{"key": toWire(key)})
	if err != nil {
		return err
	}
	f := seg.Fingerprint
	size, ok := frameSize(f.Layers, f.KVHeads, f.HeadDim, seg.Tokens, c.dtype)
	if !ok || size > c.maxRequestBytes-int64(8+len(head)) {
		return fmt.Errorf("%w: load request is over %d bytes", ErrTooLarge, c.maxRequestBytes)
	}
	buf := bytes.NewBuffer(make([]byte, 0, int(size)+8+len(head)))
	buf.WriteString(loadMagic)
	var n [4]byte
	binary.LittleEndian.PutUint32(n[:], uint32(len(head)))
	buf.Write(n[:])
	buf.Write(head)
	var scratch []byte
	if err := writeSegment(buf, seg, fkey, c.dtype, &scratch); err != nil {
		return fmt.Errorf("sidecar: load: %w", err)
	}
	ctx, cancel := context.WithTimeout(ctx, c.segmentTimeout)
	defer cancel()
	_, err = c.do(ctx, "load", http.MethodPost, "/v1/load", "application/vnd.engram.load", buf.Bytes(), maxJSONResponse)
	return err
}

// Generate answers the query from held segments or from texts, never both.
func (c *Client) Generate(ctx context.Context, req ports.GenerateRequest) (ports.Generation, error) {
	if len(req.Segments) > 0 && len(req.Texts) > 0 {
		return ports.Generation{}, errors.New("sidecar: generate: both segments and texts given")
	}
	if req.Query == "" {
		return ports.Generation{}, errors.New("sidecar: generate: query is empty")
	}
	if req.MaxTokens <= 0 {
		return ports.Generation{}, errors.New("sidecar: generate: max tokens must be positive")
	}
	body := map[string]any{"query": req.Query, "max_tokens": req.MaxTokens}
	if !utf8.ValidString(req.Query) {
		return ports.Generation{}, invalidText()
	}
	texts := -1 // how many texts were sent, or -1 for a segment request
	if len(req.Texts) > 0 {
		var bad []domain.Rejection
		for i, t := range req.Texts {
			if !utf8.ValidString(t) {
				bad = append(bad, domain.Rejection{Index: i, Reason: "invalid_text"})
			}
		}
		if len(bad) > 0 {
			return ports.Generation{}, &domain.RejectedError{Items: bad}
		}
		body["texts"] = req.Texts
		texts = len(req.Texts)
	} else {
		wk := make([]wireKey, len(req.Segments))
		for i, k := range req.Segments {
			if err := checkKey(k); err != nil {
				return ports.Generation{}, err
			}
			wk[i] = toWire(k)
		}
		body["segments"] = wk
	}
	ctx, cancel := context.WithTimeout(ctx, c.generateTimeout)
	defer cancel()
	raw, err := c.postJSON(ctx, "generate", "/v1/generate", body, maxJSONResponse)
	if err != nil {
		return ports.Generation{}, checkRejection(err, texts)
	}
	var w struct {
		Text          *string `json:"text"`
		ContextTokens int     `json:"context_tokens"`
		FirstTokenNS  int64   `json:"first_token_ns"`
		TotalNS       int64   `json:"total_ns"`
	}
	if err := json.Unmarshal(raw, &w); err != nil {
		return ports.Generation{}, fmt.Errorf("sidecar: generate: bad reply: %w", err)
	}
	if w.Text == nil {
		return ports.Generation{}, errors.New("sidecar: generate: reply has no text")
	}
	return ports.Generation{Text: *w.Text, ContextTokens: w.ContextTokens,
		FirstTokenNS: w.FirstTokenNS, TotalNS: w.TotalNS}, nil
}

// Health reports whether the sidecar answers.
func (c *Client) Health(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, c.shortTimeout)
	defer cancel()
	_, err := c.do(ctx, "health", http.MethodGet, "/healthz", "", nil, maxJSONResponse)
	return err
}

func (c *Client) postJSON(ctx context.Context, op, path string, v any, limit int64) ([]byte, error) {
	body, err := json.Marshal(v)
	if err != nil {
		return nil, fmt.Errorf("sidecar: %s: %w", op, err)
	}
	return c.do(ctx, op, http.MethodPost, path, "application/json", body, limit)
}

// do sends one request and returns the body of a 200 reply, reading at most
// limit bytes of it.
func (c *Client) do(ctx context.Context, op, method, path, ctype string, body []byte, limit int64) ([]byte, error) {
	if int64(len(body)) > c.maxRequestBytes {
		return nil, fmt.Errorf("%w: %s request is %d bytes, limit is %d", ErrTooLarge, op, len(body), c.maxRequestBytes)
	}
	var rd io.Reader
	if body != nil {
		rd = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, rd)
	if err != nil {
		return nil, fmt.Errorf("sidecar: %s: %w", op, err)
	}
	if body != nil {
		req.Header.Set("Content-Type", ctype)
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	resp, err := c.hc.Do(req)
	if err != nil {
		return nil, c.transportError(ctx, op, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorResponse))
		return nil, replyError(op, resp.StatusCode, raw)
	}
	if resp.ContentLength > limit {
		return nil, fmt.Errorf("sidecar: %s: %w: reply is %d bytes, limit is %d", op, ErrTooLarge, resp.ContentLength, limit)
	}
	out, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return nil, c.transportError(ctx, op, err)
	}
	if int64(len(out)) > limit {
		return nil, fmt.Errorf("sidecar: %s: %w: reply is over %d bytes", op, ErrTooLarge, limit)
	}
	return out, nil
}

func (c *Client) transportError(ctx context.Context, op string, err error) error {
	if cerr := ctx.Err(); cerr != nil {
		// Cancelled or timed out; say which instead of the transport's wording.
		return fmt.Errorf("sidecar: %s: %w", op, cerr)
	}
	var ne *net.OpError
	if errors.As(err, &ne) && ne.Op == "dial" {
		return fmt.Errorf("%w at %s (start it with `make runtime`): %v", ErrUnavailable, c.base, ne.Err)
	}
	return fmt.Errorf("sidecar: %s: %w", op, err)
}

// replyError turns an error reply into an error. Four statuses carry a
// meaning the core acts on; the sidecar uses each for nothing else.
func replyError(op string, status int, raw []byte) error {
	var w struct {
		Error struct {
			Code     string `json:"code"`
			Message  string `json:"message"`
			Rejected []struct {
				Index  *int   `json:"index"`
				Reason string `json:"reason"`
			} `json:"rejected"`
		} `json:"error"`
	}
	e := &Error{Status: status, Code: "unknown", Message: op + ": reply was not a sidecar error"}
	parsed := json.Unmarshal(raw, &w) == nil
	if parsed && w.Error.Code != "" {
		e.Code, e.Message = w.Error.Code, op+": "+w.Error.Message
	}
	if !parsed {
		w.Error.Rejected = nil
	}
	switch status {
	case http.StatusConflict:
		return fmt.Errorf("%w: %w", domain.ErrFingerprint, e)
	case http.StatusGone:
		return fmt.Errorf("%w: %w", domain.ErrNotLoaded, e)
	case http.StatusUnprocessableEntity:
		return fmt.Errorf("%w: %w", domain.ErrContextSize, e)
	case http.StatusNotAcceptable:
		rej := &domain.RejectedError{}
		for _, it := range w.Error.Rejected {
			if it.Index == nil || it.Reason == "" {
				return e // not a rejection the core can act on
			}
			rej.Items = append(rej.Items, domain.Rejection{Index: *it.Index, Reason: it.Reason})
		}
		if len(rej.Items) == 0 {
			return e
		}
		return rej
	}
	return e
}

// checkRejection makes sure a rejection refers to the request as sent:
// index -1 for a single record or the query, or the place of a text among
// the texts that were sent, each at most once and in order. Anything else
// is reported as a plain error, since the caller would drop the wrong
// records.
func checkRejection(err error, texts int) error {
	var rej *domain.RejectedError
	if !errors.As(err, &rej) {
		return err
	}
	last := -2
	for _, it := range rej.Items {
		if it.Index < -1 || it.Index >= max(texts, 0) || it.Index <= last {
			return fmt.Errorf("sidecar: rejection names text %d of %d, out of range or order", it.Index, max(texts, 0))
		}
		last = it.Index
	}
	return rej
}
