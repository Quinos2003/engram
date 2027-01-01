package httpapi

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// Options configures a handler. Zero values get the defaults noted.
type Options struct {
	// MaxBodyBytes bounds a request body. Default 1 MiB.
	MaxBodyBytes int64
	// RequestTimeout bounds every route but ask, stats and verify. Default
	// 30s.
	RequestTimeout time.Duration
	// AskTimeout bounds ask, stats and verify. Default 10 minutes.
	AskTimeout time.Duration
	// Token is the bearer token every request must carry. Required.
	Token string
	// LoopbackOnly refuses requests whose Host is not a loopback name. Set
	// it when the listener is on a loopback address.
	LoopbackOnly bool
	// Admin serves health details, stats and verify. May be nil.
	Admin Admin
	// Classify maps errors this package cannot name. May be nil.
	Classify func(error) (Problem, bool)
	// Logger gets one line per request and the detail of every 5xx.
	// Default discards.
	Logger *slog.Logger
}

type handler struct {
	store ports.Store
	o     Options
	token [sha256.Size]byte
}

// New returns the API as a handler. It fails without a token: there is no
// unauthenticated mode.
func New(store ports.Store, o Options) (http.Handler, error) {
	if o.Token == "" {
		return nil, errors.New("httpapi: no API token given")
	}
	if o.MaxBodyBytes <= 0 {
		o.MaxBodyBytes = 1 << 20
	}
	if o.RequestTimeout <= 0 {
		o.RequestTimeout = 30 * time.Second
	}
	if o.AskTimeout <= 0 {
		o.AskTimeout = 10 * time.Minute
	}
	if o.Logger == nil {
		o.Logger = slog.New(slog.DiscardHandler)
	}
	h := &handler{store: store, o: o, token: sha256.Sum256([]byte(o.Token))}
	h.o.Token = ""
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", h.route(o.RequestTimeout, map[string]handlerFunc{http.MethodGet: h.health}))
	mux.HandleFunc("/v1/records", h.route(o.RequestTimeout, map[string]handlerFunc{http.MethodGet: h.list}))
	// A subtree, not "{id}": ServeMux does not match a wildcard against the
	// one-segment id "/" (%2F), so the handler takes the segment itself.
	mux.HandleFunc("/v1/records/", h.route(o.RequestTimeout, map[string]handlerFunc{
		http.MethodPut: h.put, http.MethodGet: h.get, http.MethodDelete: h.delete,
	}))
	mux.HandleFunc("/v1/ask", h.route(o.AskTimeout, map[string]handlerFunc{http.MethodPost: h.ask}))
	// Stats scans every live record, so it gets the long limit, like verify.
	mux.HandleFunc("/v1/stats", h.route(o.AskTimeout, map[string]handlerFunc{http.MethodGet: h.stats}))
	mux.HandleFunc("/v1/verify", h.route(o.AskTimeout, map[string]handlerFunc{http.MethodPost: h.verify}))
	mux.HandleFunc("/", h.route(o.RequestTimeout, nil))
	return h.guard(mux), nil
}

// guard checks the caller before the mux sees the request. ServeMux
// answers a path that is not clean ("//healthz", "/v1/x/../healthz") with
// a redirect on its own, before any route runs; with the check in front,
// nothing at all is answered to a caller without the token.
func (h *handler) guard(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		p, ok := h.checkCaller(r)
		if ok {
			next.ServeHTTP(w, r)
			return
		}
		if p.Status == http.StatusUnauthorized {
			w.Header().Set("WWW-Authenticate", "Bearer")
		}
		// Neither the path nor any header is logged.
		h.o.Logger.Info("request refused", "method", r.Method, "status", p.Status, "code", p.Code)
		writeProblem(w, p)
	})
}

// handlerFunc returns the reply to encode, or an error to map.
type handlerFunc func(ctx context.Context, r *http.Request) (any, error)

// problemError is an error the handler already knows the status of.
type problemError struct{ p Problem }

func (e *problemError) Error() string { return e.p.Message }

func badRequest(code, format string, a ...any) error {
	return &problemError{Problem{Status: http.StatusBadRequest, Code: code, Message: fmt.Sprintf(format, a...)}}
}

// route wraps the handlers of one path: it picks the handler by method, sets the deadline, turns a panic into a 500 and writes
// the reply.
func (h *handler) route(timeout time.Duration, methods map[string]handlerFunc) http.HandlerFunc {
	allow := make([]string, 0, len(methods))
	for m := range methods {
		allow = append(allow, m)
	}
	return func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		status := http.StatusOK
		defer func() {
			if v := recover(); v != nil {
				status = http.StatusInternalServerError
				h.o.Logger.Error("panic in handler", "route", r.Pattern, "panic", fmt.Sprint(v))
				writeProblem(w, Problem{Status: status, Code: "internal", Message: "internal error"})
			}
			// The pattern is logged, not the URL: a URL holds a record ID.
			h.o.Logger.Info("request", "method", r.Method, "route", r.Pattern, "status", status,
				"ms", time.Since(start).Milliseconds())
		}()
		// Nothing reads a body past the limit, whatever the route does.
		r.Body = http.MaxBytesReader(w, r.Body, h.o.MaxBodyBytes)

		fail := func(p Problem) {
			status = p.Status
			if status >= 500 {
				h.o.Logger.Error("request failed", "method", r.Method, "route", r.Pattern, "code", p.Code, "error", p.Message)
			}
			writeProblem(w, p)
		}
		if methods == nil {
			fail(Problem{Status: http.StatusNotFound, Code: "no_route", Message: "no such route"})
			return
		}
		fn, ok := methods[r.Method]
		if !ok {
			w.Header().Set("Allow", strings.Join(allow, ", "))
			fail(Problem{Status: http.StatusMethodNotAllowed, Code: "method_not_allowed", Message: r.Method + " is not supported on this route"})
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), timeout)
		defer cancel()
		out, err := fn(ctx, r)
		if err != nil {
			var pe *problemError
			if errors.As(err, &pe) {
				fail(pe.p)
			} else {
				fail(problemFor(err, h.o.Classify))
			}
			return
		}
		writeJSON(w, http.StatusOK, out)
	}
}

// checkCaller decides whether a request may use the API at all. guard runs
// it before the mux, so a caller without the token learns nothing about
// what exists.
func (h *handler) checkCaller(r *http.Request) (Problem, bool) {
	if h.o.LoopbackOnly && !loopbackHostPort(r.Host) {
		return Problem{Status: http.StatusForbidden, Code: "forbidden_host", Message: "the Host header does not name a loopback address"}, false
	}
	// Browsers set Origin on requests made by a page. No client of this API
	// is a page, so any Origin is refused, same-origin included.
	if _, ok := r.Header["Origin"]; ok {
		return Problem{Status: http.StatusForbidden, Code: "forbidden_origin", Message: "requests with an Origin header are refused"}, false
	}
	if !h.authorized(r) {
		return Problem{Status: http.StatusUnauthorized, Code: "unauthorized", Message: "send the API token as \"Authorization: Bearer <token>\" (ENGRAM_API_TOKEN)"}, false
	}
	return Problem{}, true
}

// authorized checks the bearer token. Both sides are hashed first, so the
// comparison takes the same time whatever the length or content of what
// was sent.
func (h *handler) authorized(r *http.Request) bool {
	vals := r.Header.Values("Authorization")
	if len(vals) != 1 {
		return false
	}
	scheme, tok, ok := strings.Cut(vals[0], " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return false
	}
	got := sha256.Sum256([]byte(tok))
	return subtle.ConstantTimeCompare(got[:], h.token[:]) == 1
}

func loopbackHostPort(hostport string) bool {
	host := hostport
	if h, _, err := net.SplitHostPort(hostport); err == nil {
		host = h
	}
	host = strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	body, err := json.Marshal(v)
	if err != nil {
		status, body = http.StatusInternalServerError, []byte(`{"error":{"code":"internal","message":"reply could not be encoded"}}`)
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	w.Write(append(body, '\n'))
}

func writeProblem(w http.ResponseWriter, p Problem) {
	writeJSON(w, p.Status, ErrorReply{Error: ErrorBody{Code: p.Code, Message: p.Message, Skipped: p.Skipped}})
}

// decode reads a JSON body into v. It refuses a body that is not declared
// as JSON, is over the limit, has fields v does not, or has anything after
// the first value.
func (h *handler) decode(r *http.Request, v any) error {
	if mt, _, err := mime.ParseMediaType(r.Header.Get("Content-Type")); err != nil || mt != "application/json" {
		return &problemError{Problem{Status: http.StatusUnsupportedMediaType, Code: "bad_content_type", Message: "send the body with Content-Type: application/json"}}
	}
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return jsonProblem(err)
	}
	if _, err := dec.Token(); err != io.EOF {
		if err != nil {
			return jsonProblem(err)
		}
		return badRequest("bad_json", "the body has more than one JSON value")
	}
	return nil
}

func jsonProblem(err error) error {
	var tooBig *http.MaxBytesError
	if errors.As(err, &tooBig) {
		return err
	}
	if errors.Is(err, io.EOF) {
		return badRequest("bad_json", "the body is empty; a JSON object is expected")
	}
	return badRequest("bad_json", "the body is not the JSON this route expects: %v", err)
}

// checkID applies the API's limits to a record ID from a path or a body.
func checkID(id string) error {
	switch {
	case id == "":
		return badRequest("empty_id", "the record id is empty")
	case len(id) > MaxIDBytes:
		return badRequest("bad_id", "the record id is %d bytes; the limit is %d", len(id), MaxIDBytes)
	case !utf8.ValidString(id):
		return badRequest("bad_id", "the record id is not valid UTF-8")
	}
	return nil
}

// pathID returns the record ID in a /v1/records/<id> path. It reads the
// path as the client escaped it, so an encoded "/" stays part of the ID,
// and takes exactly one segment.
func pathID(r *http.Request) (domain.RecordID, error) {
	seg := strings.TrimPrefix(r.URL.EscapedPath(), "/v1/records/")
	if seg == "" || strings.Contains(seg, "/") {
		return "", &problemError{Problem{Status: http.StatusNotFound, Code: "no_route", Message: "no such route; a record id is one path segment, with \"/\" sent as %2F"}}
	}
	id, err := url.PathUnescape(seg)
	if err != nil {
		return "", badRequest("bad_id", "the record id in the path is not valid percent-encoding")
	}
	if err := checkID(id); err != nil {
		return "", err
	}
	return domain.RecordID(id), nil
}

// asOf reads the as_of query parameter. Absent means zero, which is now.
func asOf(r *http.Request) (domain.Seq, error) {
	q, err := url.ParseQuery(r.URL.RawQuery)
	if err != nil {
		return 0, badRequest("bad_query", "the query string cannot be parsed")
	}
	vals, ok := q["as_of"]
	if !ok {
		return 0, nil
	}
	if len(vals) != 1 {
		return 0, badRequest("bad_as_of", "as_of is given %d times", len(vals))
	}
	n, err := strconv.ParseUint(vals[0], 10, 64)
	if err != nil {
		return 0, badRequest("bad_as_of", "as_of is %q; use a sequence number", vals[0])
	}
	return domain.Seq(n), nil
}

func (h *handler) put(ctx context.Context, r *http.Request) (any, error) {
	id, err := pathID(r)
	if err != nil {
		return nil, err
	}
	var req PutRequest
	if err := h.decode(r, &req); err != nil {
		return nil, err
	}
	seq, err := h.store.Put(ctx, id, req.Text)
	if err != nil {
		return nil, err
	}
	return WriteReply{ID: string(id), Seq: uint64(seq)}, nil
}

func (h *handler) delete(ctx context.Context, r *http.Request) (any, error) {
	id, err := pathID(r)
	if err != nil {
		return nil, err
	}
	seq, err := h.store.Delete(ctx, id)
	if err != nil {
		return nil, err
	}
	return WriteReply{ID: string(id), Seq: uint64(seq)}, nil
}

func (h *handler) get(ctx context.Context, r *http.Request) (any, error) {
	id, err := pathID(r)
	if err != nil {
		return nil, err
	}
	at, err := asOf(r)
	if err != nil {
		return nil, err
	}
	rec, err := h.store.Get(ctx, id, at)
	if err != nil {
		return nil, err
	}
	return Record{ID: string(rec.ID), Seq: uint64(rec.Seq), Text: rec.Text}, nil
}

func (h *handler) list(ctx context.Context, r *http.Request) (any, error) {
	at, err := asOf(r)
	if err != nil {
		return nil, err
	}
	recs, err := h.store.List(ctx, at)
	if err != nil {
		return nil, err
	}
	out := ListReply{Records: make([]Record, 0, len(recs))}
	for _, rec := range recs {
		out.Records = append(out.Records, Record{ID: string(rec.ID), Seq: uint64(rec.Seq), Text: rec.Text})
	}
	return out, nil
}

func (h *handler) ask(ctx context.Context, r *http.Request) (any, error) {
	var req AskRequest
	if err := h.decode(r, &req); err != nil {
		return nil, err
	}
	if req.Query == "" {
		return nil, badRequest("empty_query", "the query is empty")
	}
	switch domain.Mode(req.Mode) {
	case "", domain.ModeSegments, domain.ModeText:
	default:
		return nil, badRequest("bad_mode", "mode is %q; use \"segments\" or \"text\"", req.Mode)
	}
	if req.MaxTokens < 0 {
		return nil, badRequest("bad_max_tokens", "max_tokens is %d; it must not be negative", req.MaxTokens)
	}
	ask := domain.AskRequest{
		Query: req.Query, AsOf: domain.Seq(req.AsOf), Mode: domain.Mode(req.Mode), MaxTokens: req.MaxTokens,
		Strict: req.Strict,
	}
	for _, id := range req.IDs {
		if err := checkID(id); err != nil {
			return nil, err
		}
		ask.IDs = append(ask.IDs, domain.RecordID(id))
	}
	ans, err := h.store.Ask(ctx, ask)
	if err != nil {
		return nil, err
	}
	out := AskReply{
		Text: ans.Text, AsOf: uint64(ans.AsOf), Records: make([]string, 0, len(ans.Records)),
		Rebuilt: ans.Rebuilt, ContextTokens: ans.ContextTokens, Skipped: make([]Skipped, 0, len(ans.Skipped)),
		FirstTokenNS: ans.FirstToken.Nanoseconds(), TotalNS: ans.Total.Nanoseconds(),
	}
	for _, id := range ans.Records {
		out.Records = append(out.Records, string(id))
	}
	for _, sk := range ans.Skipped {
		out.Skipped = append(out.Skipped, Skipped{ID: string(sk.ID), Seq: uint64(sk.Seq), Reason: sk.Reason})
	}
	return out, nil
}

func (h *handler) health(ctx context.Context, r *http.Request) (any, error) {
	if h.o.Admin == nil {
		return Health{Status: "ok"}, nil
	}
	return h.o.Admin.Health(ctx), nil
}

var errNoAdmin = &problemError{Problem{Status: http.StatusNotFound, Code: "no_route", Message: "this server was started without the admin routes"}}

func (h *handler) stats(ctx context.Context, r *http.Request) (any, error) {
	if h.o.Admin == nil {
		return nil, errNoAdmin
	}
	return h.o.Admin.Stats(ctx)
}

func (h *handler) verify(ctx context.Context, r *http.Request) (any, error) {
	if h.o.Admin == nil {
		return nil, errNoAdmin
	}
	if err := h.o.Admin.Verify(ctx); err != nil {
		return nil, err
	}
	return VerifyReply{OK: true}, nil
}
