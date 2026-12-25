package config

import (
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
		{"ENGRAM_ADDR=192.168.1.4:8766", "no authentication"},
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
