package config

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDefaultsAreValid(t *testing.T) {
	c, err := FromEnv(nil)
	if err != nil {
		t.Fatal(err)
	}
	if c != Default() {
		t.Fatalf("empty environment gave %+v", c)
	}
	if c.Codec != CodecF16 || c.Addr != "127.0.0.1:8766" || c.DataDir != "data" {
		t.Fatalf("defaults changed: %+v", c)
	}
}

func TestFromEnvReadsEveryVariable(t *testing.T) {
	c, err := FromEnv([]string{
		"ENGRAM_DATA_DIR=/var/lib/engram",
		"ENGRAM_CODEC=q8",
		"ENGRAM_ADDR=[::1]:9000",
		"ENGRAM_MAX_BODY_BYTES=4MiB",
		"ENGRAM_REQUEST_TIMEOUT=5s",
		"ENGRAM_ASK_TIMEOUT=2m",
		"ENGRAM_SHUTDOWN_TIMEOUT=1s",
		"ENGRAM_SIDECAR_URL=http://localhost:9999",
		"ENGRAM_SIDECAR_SHORT_TIMEOUT=3s",
		"ENGRAM_SIDECAR_SEGMENT_TIMEOUT=4s",
		"ENGRAM_SIDECAR_GENERATE_TIMEOUT=6s",
		"ENGRAM_MAX_RECORD_TOKENS=256",
		"ENGRAM_LSM_MEMTABLE_BYTES=64K",
		"ENGRAM_LSM_COMPACT_AT=-1",
		"ENGRAM_LSM_MAX_TABLES=50",
		"ENGRAM_LSM_RECOVER_TORN_TAIL=1",
		"ENGRAM_LSM_STRICT_ZERO_TAIL=true",
		"ENGRAM_LSM_VERIFY_ON_OPEN=yes",
		"ENGRAM_SEGMENT_MAX_FILE_BYTES=1G",
		"HOME=/nowhere",
	})
	if err != nil {
		t.Fatal(err)
	}
	want := Config{
		DataDir: "/var/lib/engram", Codec: CodecQ8, Addr: "[::1]:9000",
		MaxBodyBytes: 4 << 20, RequestTimeout: 5 * time.Second, AskTimeout: 2 * time.Minute,
		ShutdownTimeout: time.Second,
		Sidecar: Sidecar{
			URL: "http://localhost:9999", ShortTimeout: 3 * time.Second,
			SegmentTimeout: 4 * time.Second, GenerateTimeout: 6 * time.Second, MaxRecordTokens: 256,
		},
		LSM: LSM{
			MemtableBytes: 64 << 10, CompactAt: -1, MaxTables: 50,
			RecoverTornTail: true, StrictZeroTail: true, VerifyOnOpen: true,
		},
		SegmentMaxFileBytes: 1 << 30,
	}
	if c != want {
		t.Fatalf("got  %+v\nwant %+v", c, want)
	}
}

func TestEmptyValueKeepsTheDefault(t *testing.T) {
	c, err := FromEnv([]string{"ENGRAM_CODEC=", "ENGRAM_ADDR="})
	if err != nil {
		t.Fatal(err)
	}
	if c != Default() {
		t.Fatalf("got %+v", c)
	}
}

func TestBadValuesAreNamed(t *testing.T) {
	cases := []struct{ env, want string }{
		{"ENGRAM_CODEC=f64", `ENGRAM_CODEC is "f64"; use f16, f32 or q8`},
		{"ENGRAM_CODEC=F16", "ENGRAM_CODEC"},
		{"ENGRAM_DATA_DIR=   ", "ENGRAM_DATA_DIR is empty"},
		{"ENGRAM_ADDR=8766", "ENGRAM_ADDR"},
		{"ENGRAM_ADDR=127.0.0.1:http", "port"},
		{"ENGRAM_ADDR=127.0.0.1:70000", "port"},
		{"ENGRAM_ADDR=0.0.0.0:8766", "ENGRAM_ALLOW_REMOTE=1"},
		{"ENGRAM_ADDR=:8766", "not a loopback address"},
		{"ENGRAM_ADDR=192.168.1.4:8766", "clear text"},
		{"ENGRAM_ALLOW_REMOTE=maybe", "ENGRAM_ALLOW_REMOTE"},
		{"ENGRAM_SIDECAR_URL=127.0.0.1:8765", "ENGRAM_SIDECAR_URL"},
		{"ENGRAM_SIDECAR_URL=ftp://x", "ENGRAM_SIDECAR_URL"},
		{"ENGRAM_REQUEST_TIMEOUT=30", "duration with a unit"},
		{"ENGRAM_ASK_TIMEOUT=0s", "more than zero"},
		{"ENGRAM_SHUTDOWN_TIMEOUT=-1s", "more than zero"},
		{"ENGRAM_SIDECAR_GENERATE_TIMEOUT=soon", "ENGRAM_SIDECAR_GENERATE_TIMEOUT"},
		{"ENGRAM_MAX_BODY_BYTES=12", "1KiB to 256MiB"},
		{"ENGRAM_MAX_BODY_BYTES=1T", "byte count"},
		{"ENGRAM_MAX_BODY_BYTES=-4K", "byte count"},
		{"ENGRAM_MAX_BODY_BYTES=99999999999G", "byte count"},
		{"ENGRAM_MAX_RECORD_TOKENS=0", "more than zero"},
		{"ENGRAM_MAX_RECORD_TOKENS=many", "whole number"},
		{"ENGRAM_LSM_MEMTABLE_BYTES=100", "4KiB to 1GiB"},
		{"ENGRAM_LSM_COMPACT_AT=1", "2 or more"},
		{"ENGRAM_LSM_VERIFY_ON_OPEN=2", "use 1 or 0"},
	}
	for _, tc := range cases {
		_, err := FromEnv([]string{tc.env})
		if err == nil {
			t.Errorf("%s: accepted", tc.env)
			continue
		}
		if !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: error %q does not mention %q", tc.env, err, tc.want)
		}
	}
}

func TestEveryBadValueIsReportedAtOnce(t *testing.T) {
	_, err := FromEnv([]string{"ENGRAM_CODEC=zip", "ENGRAM_ASK_TIMEOUT=later", "ENGRAM_ADDR=nope"})
	if err == nil {
		t.Fatal("accepted")
	}
	for _, name := range []string{"ENGRAM_CODEC", "ENGRAM_ASK_TIMEOUT", "ENGRAM_ADDR"} {
		if !strings.Contains(err.Error(), name) {
			t.Errorf("error does not mention %s: %v", name, err)
		}
	}
}

func TestRemoteAddressNeedsTheSwitch(t *testing.T) {
	c, err := FromEnv([]string{"ENGRAM_ADDR=0.0.0.0:8766", "ENGRAM_ALLOW_REMOTE=1"})
	if err != nil {
		t.Fatal(err)
	}
	if !c.AllowRemote || c.Addr != "0.0.0.0:8766" {
		t.Fatalf("got %+v", c)
	}
}

func TestIsLoopbackHost(t *testing.T) {
	for host, want := range map[string]bool{
		"127.0.0.1": true, "127.8.9.1": true, "::1": true, "localhost": true, "LOCALHOST": true,
		"": false, "0.0.0.0": false, "::": false, "10.0.0.1": false, "example.com": false,
		"localhost.example.com": false, "127.0.0.1.example.com": false,
	} {
		if got := IsLoopbackHost(host); got != want {
			t.Errorf("IsLoopbackHost(%q) = %v", host, got)
		}
	}
}

func TestUnknownListsTyposAndSkipsSidecarVariables(t *testing.T) {
	got := Unknown([]string{
		"ENGRAM_CODEC=f16", "ENGRAM_MODEL=x", "ENGRAM_PORT=1", "ENGRAM_MAX_RECORD_TOKENS=5",
		"ENGRAM_CODEK=f32", "ENGRAM_ADDRESS=x", "PATH=/bin", "ENGRAM_E2E=1",
		"ENGRAM_API_TOKEN=x", "ENGRAM_API_TOKEN_FILE=x", "ENGRAM_SIDECAR_TOKEN=x", "ENGRAM_SIDECAR_TOKEN_FILE=x",
	})
	want := []string{"ENGRAM_ADDRESS", "ENGRAM_CODEK"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestParseBytes(t *testing.T) {
	for in, want := range map[string]int64{
		"0": 0, "1024": 1024, "4K": 4096, "4k": 4096, "4KiB": 4096, "4KB": 4096,
		"2M": 2 << 20, "2 MiB": 2 << 20, "1G": 1 << 30, "512B": 512,
	} {
		got, err := parseBytes(in)
		if err != nil || got != want {
			t.Errorf("parseBytes(%q) = %d, %v; want %d", in, got, err, want)
		}
	}
	for _, in := range []string{"", "K", "1.5M", "ten", "-1", "1KK"} {
		if _, err := parseBytes(in); err == nil {
			t.Errorf("parseBytes(%q) accepted", in)
		}
	}
}

const (
	tokA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	tokB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)

func writeToken(t *testing.T, content string, mode os.FileMode) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(path, []byte(content), mode); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, mode); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestTokensFromVariables(t *testing.T) {
	c, err := FromEnv([]string{"ENGRAM_API_TOKEN=" + tokA, "ENGRAM_SIDECAR_TOKEN=" + tokB})
	if err != nil {
		t.Fatal(err)
	}
	if c.APIToken.Reveal() != tokA || c.Sidecar.Token.Reveal() != tokB {
		t.Fatal("tokens were not read")
	}
	if err := c.RequireServe(); err != nil {
		t.Fatal(err)
	}
	if err := c.RequireClient(); err != nil {
		t.Fatal(err)
	}
}

func TestTokensFromFiles(t *testing.T) {
	api := writeToken(t, tokA+"\n", 0o600)
	side := writeToken(t, "  "+tokB+"  \n\n", 0o400)
	c, err := FromEnv([]string{"ENGRAM_API_TOKEN_FILE=" + api, "ENGRAM_SIDECAR_TOKEN_FILE=" + side})
	if err != nil {
		t.Fatal(err)
	}
	if c.APIToken.Reveal() != tokA || c.Sidecar.Token.Reveal() != tokB {
		t.Fatal("tokens were not read from the files")
	}
}

func TestBadTokens(t *testing.T) {
	loose := writeToken(t, tokA, 0o644)
	short := writeToken(t, "short", 0o600)
	empty := writeToken(t, "\n", 0o600)
	huge := writeToken(t, strings.Repeat("a", 5000), 0o600)
	good := writeToken(t, tokA, 0o600)
	dir := t.TempDir()
	cases := []struct {
		env  []string
		want string
	}{
		{[]string{"ENGRAM_API_TOKEN=tooshort"}, "at least 32"},
		{[]string{"ENGRAM_API_TOKEN=" + tokA[:31] + " " + tokA}, "holds a space"},
		{[]string{"ENGRAM_API_TOKEN=" + tokA + "\x01"}, "control character"},
		{[]string{"ENGRAM_API_TOKEN=" + tokA + "é"}, "non-ASCII"},
		{[]string{"ENGRAM_API_TOKEN=" + tokA, "ENGRAM_API_TOKEN_FILE=" + good}, "both set"},
		{[]string{"ENGRAM_API_TOKEN_FILE=" + filepath.Join(dir, "missing")}, "does not exist"},
		{[]string{"ENGRAM_API_TOKEN_FILE=" + dir}, "not a regular file"},
		{[]string{"ENGRAM_API_TOKEN_FILE=" + loose}, "chmod 600"},
		{[]string{"ENGRAM_API_TOKEN_FILE=" + short}, "at least 32"},
		{[]string{"ENGRAM_API_TOKEN_FILE=" + empty}, "at least 32"},
		{[]string{"ENGRAM_API_TOKEN_FILE=" + huge}, "too large"},
		{[]string{"ENGRAM_SIDECAR_TOKEN=nope"}, "ENGRAM_SIDECAR_TOKEN"},
		{[]string{"ENGRAM_SIDECAR_TOKEN_FILE=" + loose}, "ENGRAM_SIDECAR_TOKEN_FILE"},
	}
	for _, tc := range cases {
		_, err := FromEnv(tc.env)
		if err == nil {
			t.Errorf("%q: accepted", tc.env)
			continue
		}
		if !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%q: error %q does not mention %q", tc.env, err, tc.want)
		}
		if strings.Contains(err.Error(), tokA[:16]) || strings.Contains(err.Error(), "tooshort") || strings.Contains(err.Error(), "nope") {
			t.Errorf("%q: the error holds the token: %v", tc.env, err)
		}
	}
}

func TestServeNeedsBothTokensAndTheyMustDiffer(t *testing.T) {
	for _, tc := range []struct {
		env  []string
		want string
	}{
		{nil, "no API token"},
		{nil, "no sidecar token"},
		{[]string{"ENGRAM_API_TOKEN=" + tokA}, "no sidecar token"},
		{[]string{"ENGRAM_SIDECAR_TOKEN=" + tokB}, "no API token"},
		{[]string{"ENGRAM_API_TOKEN=" + tokA, "ENGRAM_SIDECAR_TOKEN=" + tokA}, "are the same"},
	} {
		c, err := FromEnv(tc.env)
		if err != nil {
			t.Fatal(err)
		}
		err = c.RequireServe()
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%q: got %v, want %q", tc.env, err, tc.want)
		}
		if err != nil && strings.Contains(err.Error(), tokA) {
			t.Errorf("the error holds the token: %v", err)
		}
	}
	c, _ := FromEnv(nil)
	if err := c.RequireClient(); err == nil || !strings.Contains(err.Error(), "ENGRAM_API_TOKEN") {
		t.Errorf("client without a token: %v", err)
	}
}

func TestSecretsDoNotPrint(t *testing.T) {
	c, err := FromEnv([]string{"ENGRAM_API_TOKEN=" + tokA, "ENGRAM_SIDECAR_TOKEN=" + tokB})
	if err != nil {
		t.Fatal(err)
	}
	var log strings.Builder
	slog.New(slog.NewJSONHandler(&log, nil)).Info("config", "cfg", c, "token", c.APIToken, "sidecar", c.Sidecar)
	slog.New(slog.NewTextHandler(&log, nil)).Info("config", "cfg", c, "token", c.APIToken, "ptr", &c)
	js, _ := json.Marshal(c)
	out := strings.Join([]string{
		fmt.Sprint(c), fmt.Sprintf("%v %+v %#v %s %q %x %d", c, c, c, c.APIToken, c.APIToken, c.APIToken, c.APIToken),
		fmt.Sprintf("%+v %#v", &c, c.Sidecar), fmt.Sprint(c.Sidecar.Token), fmt.Sprintf("%v", []Secret{c.APIToken}),
		log.String(), string(js),
	}, "\n")
	for _, tok := range []string{tokA, tokB, tokA[:8], fmt.Sprintf("%x", tokA)[:16]} {
		if strings.Contains(out, tok) {
			t.Fatalf("a token was printed:\n%s", out)
		}
	}
	if !strings.Contains(out, "[redacted]") {
		t.Fatalf("no redaction marker in:\n%s", out)
	}
	if got := fmt.Sprint(Secret{}); got != "" {
		t.Fatalf("an unset secret prints as %q", got)
	}
}
