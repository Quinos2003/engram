// Package config reads engram's settings from environment variables.
//
// Every variable starts with ENGRAM_. The model sidecar in runtime/ reads
// its own ENGRAM_ variables (ENGRAM_MODEL, ENGRAM_PORT and so on), so a
// name this package does not know is not an error; Unknown lists the ones
// that belong to neither, which are most likely typos.
package config

import (
	"errors"
	"fmt"
	"net"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Codec names accepted in ENGRAM_CODEC.
const (
	CodecF16 = "f16"
	CodecF32 = "f32"
	CodecQ8  = "q8"
)

// Defaults.
const (
	DefaultDataDir    = "data"
	DefaultAddr       = "127.0.0.1:8766"
	DefaultSidecarURL = "http://127.0.0.1:8765"
)

// Config is everything the program can be told. The zero value is not
// usable; start from Default or FromEnv.
type Config struct {
	// DataDir holds the record log, the segments and the codec marker.
	DataDir string
	// Codec is the stored form of segments: f16, f32 or q8.
	Codec string

	// Addr is where the HTTP API listens.
	Addr string
	// AllowRemote permits an Addr that is not a loopback address. The API
	// token then crosses the network in clear text.
	AllowRemote bool
	// APIToken is the bearer token the HTTP API requires and the CLI sends.
	// From ENGRAM_API_TOKEN or the file ENGRAM_API_TOKEN_FILE names.
	APIToken Secret
	// MaxBodyBytes bounds a request body, and so the text of one record.
	MaxBodyBytes int64
	// RequestTimeout bounds every route but ask, stats and verify.
	RequestTimeout time.Duration
	// AskTimeout bounds one ask, including any segments it has to build,
	// and stats and verify, which read the whole store.
	AskTimeout time.Duration
	// ShutdownTimeout is how long serve waits for requests in flight.
	ShutdownTimeout time.Duration

	Sidecar Sidecar
	LSM     LSM
	// SegmentMaxFileBytes is the largest segment file read or written.
	// Zero keeps the segment store's default.
	SegmentMaxFileBytes int64
}

// Sidecar is how to reach the model runtime.
type Sidecar struct {
	URL string
	// Token is the bearer token the sidecar requires. From
	// ENGRAM_SIDECAR_TOKEN, the variable the sidecar itself reads, or the
	// file ENGRAM_SIDECAR_TOKEN_FILE names.
	Token Secret
	// Timeouts for the short calls (fingerprint, missing, health), the
	// calls that move one segment (encode, load) and generate.
	ShortTimeout    time.Duration
	SegmentTimeout  time.Duration
	GenerateTimeout time.Duration
	// MaxRecordTokens is the largest record the sidecar accepts. It is read
	// from ENGRAM_MAX_RECORD_TOKENS, the variable the sidecar itself reads,
	// so one setting covers both.
	MaxRecordTokens int
}

// LSM holds the record log options worth setting from outside. Zero values
// keep the log's own defaults.
type LSM struct {
	MemtableBytes   int
	CompactAt       int
	MaxTables       int
	RecoverTornTail bool
	StrictZeroTail  bool
	VerifyOnOpen    bool
}

// Default returns the configuration used when no variable is set.
func Default() Config {
	return Config{
		DataDir:         DefaultDataDir,
		Codec:           CodecF16,
		Addr:            DefaultAddr,
		MaxBodyBytes:    1 << 20,
		RequestTimeout:  30 * time.Second,
		AskTimeout:      10 * time.Minute,
		ShutdownTimeout: 15 * time.Second,
		Sidecar: Sidecar{
			URL:             DefaultSidecarURL,
			ShortTimeout:    10 * time.Second,
			SegmentTimeout:  2 * time.Minute,
			GenerateTimeout: 10 * time.Minute,
			MaxRecordTokens: 1024,
		},
	}
}

// otherVars are read by runtime/ or by the tests, not by this package.
var otherVars = map[string]bool{
	"ENGRAM_MODEL": true, "ENGRAM_PORT": true, "ENGRAM_CACHE_BYTES": true,
	"ENGRAM_HOLD_SECONDS": true, "ENGRAM_MAX_CONTEXT_TOKENS": true,
	"ENGRAM_MAX_NEW_TOKENS": true, "ENGRAM_ALLOW_DOWNLOAD": true,
	"ENGRAM_VERBOSE": true, "ENGRAM_TEST_MODEL": true,
	"ENGRAM_INSECURE_NO_TOKEN": true,
	"ENGRAM_E2E":               true, "ENGRAM_E2E_PYTHON": true,
}

// FromEnv builds a Config from environment entries in "NAME=value" form, as
// os.Environ returns them. A variable that is unset or empty keeps its
// default. It reads the token files the _FILE variables name. It reports
// every bad value at once, and never puts a token in an error.
//
// The tokens may be unset here: which ones a command needs is its own
// business. See RequireServe and RequireClient.
func FromEnv(environ []string) (Config, error) {
	env := make(map[string]string)
	for _, kv := range environ {
		name, value, ok := strings.Cut(kv, "=")
		if ok && strings.HasPrefix(name, "ENGRAM_") && value != "" {
			env[name] = value
		}
	}
	p := &parser{env: env}
	c := read(p)
	if err := c.Validate(); err != nil {
		p.errs = append(p.errs, err)
	}
	if len(p.errs) > 0 {
		return Config{}, fmt.Errorf("config: %w", errors.Join(p.errs...))
	}
	return c, nil
}

// read applies every variable to the defaults. It is the one list of names
// this package knows.
func read(p *parser) Config {
	c := Default()

	p.str("ENGRAM_DATA_DIR", &c.DataDir)
	p.str("ENGRAM_CODEC", &c.Codec)
	p.str("ENGRAM_ADDR", &c.Addr)
	p.boolean("ENGRAM_ALLOW_REMOTE", &c.AllowRemote)
	p.bytes("ENGRAM_MAX_BODY_BYTES", &c.MaxBodyBytes)
	p.duration("ENGRAM_REQUEST_TIMEOUT", &c.RequestTimeout)
	p.duration("ENGRAM_ASK_TIMEOUT", &c.AskTimeout)
	p.duration("ENGRAM_SHUTDOWN_TIMEOUT", &c.ShutdownTimeout)

	p.token("ENGRAM_API_TOKEN", &c.APIToken)
	p.token("ENGRAM_SIDECAR_TOKEN", &c.Sidecar.Token)

	p.str("ENGRAM_SIDECAR_URL", &c.Sidecar.URL)
	p.duration("ENGRAM_SIDECAR_SHORT_TIMEOUT", &c.Sidecar.ShortTimeout)
	p.duration("ENGRAM_SIDECAR_SEGMENT_TIMEOUT", &c.Sidecar.SegmentTimeout)
	p.duration("ENGRAM_SIDECAR_GENERATE_TIMEOUT", &c.Sidecar.GenerateTimeout)
	p.integer("ENGRAM_MAX_RECORD_TOKENS", &c.Sidecar.MaxRecordTokens)

	var mem int64
	p.bytes("ENGRAM_LSM_MEMTABLE_BYTES", &mem)
	c.LSM.MemtableBytes = int(mem)
	p.integer("ENGRAM_LSM_COMPACT_AT", &c.LSM.CompactAt)
	p.integer("ENGRAM_LSM_MAX_TABLES", &c.LSM.MaxTables)
	p.boolean("ENGRAM_LSM_RECOVER_TORN_TAIL", &c.LSM.RecoverTornTail)
	p.boolean("ENGRAM_LSM_STRICT_ZERO_TAIL", &c.LSM.StrictZeroTail)
	p.boolean("ENGRAM_LSM_VERIFY_ON_OPEN", &c.LSM.VerifyOnOpen)
	p.bytes("ENGRAM_SEGMENT_MAX_FILE_BYTES", &c.SegmentMaxFileBytes)
	return c
}

// known is the set of names read reads.
var known = func() map[string]bool {
	p := &parser{env: map[string]string{}}
	read(p)
	return p.names
}()

// Unknown returns the ENGRAM_ variables in environ that nothing in this
// repository reads, sorted. They are not errors; the caller
// should warn about them.
func Unknown(environ []string) []string {
	var out []string
	for _, kv := range environ {
		name, _, ok := strings.Cut(kv, "=")
		if !ok || !strings.HasPrefix(name, "ENGRAM_") || otherVars[name] || known[name] {
			continue
		}
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

// Validate checks the values against each other and against what the
// adapters accept. It reports every problem at once.
func (c Config) Validate() error {
	var errs []error
	bad := func(format string, a ...any) { errs = append(errs, fmt.Errorf(format, a...)) }

	if strings.TrimSpace(c.DataDir) == "" {
		bad("ENGRAM_DATA_DIR is empty")
	}
	switch c.Codec {
	case CodecF16, CodecF32, CodecQ8:
	default:
		bad("ENGRAM_CODEC is %q; use f16, f32 or q8", c.Codec)
	}

	host, port, err := net.SplitHostPort(c.Addr)
	switch {
	case err != nil:
		bad("ENGRAM_ADDR is %q; use host:port, for example %s", c.Addr, DefaultAddr)
	case !validPort(port):
		bad("ENGRAM_ADDR has port %q; use a number from 0 to 65535", port)
	case !IsLoopbackHost(host) && !c.AllowRemote:
		bad("ENGRAM_ADDR %q is not a loopback address, and the API token would cross the network in clear text; "+
			"use 127.0.0.1, or set ENGRAM_ALLOW_REMOTE=1 if you mean it", c.Addr)
	}

	if u, err := url.Parse(c.Sidecar.URL); err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		bad("ENGRAM_SIDECAR_URL is %q; use http://host:port", c.Sidecar.URL)
	}

	positive := func(name string, d time.Duration) {
		if d <= 0 {
			bad("%s is %s; it must be more than zero", name, d)
		}
	}
	positive("ENGRAM_REQUEST_TIMEOUT", c.RequestTimeout)
	positive("ENGRAM_ASK_TIMEOUT", c.AskTimeout)
	positive("ENGRAM_SHUTDOWN_TIMEOUT", c.ShutdownTimeout)
	positive("ENGRAM_SIDECAR_SHORT_TIMEOUT", c.Sidecar.ShortTimeout)
	positive("ENGRAM_SIDECAR_SEGMENT_TIMEOUT", c.Sidecar.SegmentTimeout)
	positive("ENGRAM_SIDECAR_GENERATE_TIMEOUT", c.Sidecar.GenerateTimeout)

	if c.MaxBodyBytes < 1024 || c.MaxBodyBytes > 256<<20 {
		bad("ENGRAM_MAX_BODY_BYTES is %d; use 1KiB to 256MiB", c.MaxBodyBytes)
	}
	if c.Sidecar.MaxRecordTokens <= 0 {
		bad("ENGRAM_MAX_RECORD_TOKENS is %d; it must be more than zero", c.Sidecar.MaxRecordTokens)
	}
	if c.LSM.MemtableBytes < 0 || (c.LSM.MemtableBytes > 0 && c.LSM.MemtableBytes < 4096) || c.LSM.MemtableBytes > 1<<30 {
		bad("ENGRAM_LSM_MEMTABLE_BYTES is %d; use 4KiB to 1GiB", c.LSM.MemtableBytes)
	}
	// One and zero have no use: zero means the default and a merge needs
	// at least two tables. Negative turns background merges off.
	if c.LSM.CompactAt == 1 {
		bad("ENGRAM_LSM_COMPACT_AT is 1; use 2 or more, or a negative number to turn background merges off")
	}
	if c.SegmentMaxFileBytes < 0 {
		bad("ENGRAM_SEGMENT_MAX_FILE_BYTES is %d; it must not be negative", c.SegmentMaxFileBytes)
	}
	return errors.Join(errs...)
}

// RequireServe checks what only `serve` needs: both tokens.
func (c Config) RequireServe() error {
	var errs []error
	if !c.APIToken.IsSet() {
		errs = append(errs, errors.New("no API token: set ENGRAM_API_TOKEN, or ENGRAM_API_TOKEN_FILE to a file holding one (`make serve` creates one)"))
	}
	if !c.Sidecar.Token.IsSet() {
		errs = append(errs, errors.New("no sidecar token: set ENGRAM_SIDECAR_TOKEN, or ENGRAM_SIDECAR_TOKEN_FILE to the file `make runtime` writes"))
	}
	if c.APIToken.IsSet() && c.APIToken.Reveal() == c.Sidecar.Token.Reveal() {
		errs = append(errs, errors.New("ENGRAM_API_TOKEN and ENGRAM_SIDECAR_TOKEN are the same; use two tokens, so a client of the API cannot drive the sidecar directly"))
	}
	if len(errs) > 0 {
		return fmt.Errorf("config: %w", errors.Join(errs...))
	}
	return nil
}

// RequireClient checks what a command that calls the HTTP API needs.
func (c Config) RequireClient() error {
	if !c.APIToken.IsSet() {
		return errors.New("config: no API token: set ENGRAM_API_TOKEN, or ENGRAM_API_TOKEN_FILE to the file the server was started with")
	}
	return nil
}

// IsLoopbackHost reports whether host names this machine only: "localhost"
// or a loopback IP address. An empty host means every interface and is not
// loopback.
func IsLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func validPort(s string) bool {
	n, err := strconv.Atoi(s)
	return err == nil && n >= 0 && n <= 65535
}
