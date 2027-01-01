//go:build integration

package sidecar

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// startSidecar runs the real sidecar from runtime/ on a free port and stops
// it when the test ends. It needs the venv (`make runtime-venv`) and the
// model in the local Hugging Face cache.
func startSidecar(t *testing.T) *Client {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", "..", "..", "..", "runtime"))
	if err != nil {
		t.Fatal(err)
	}
	python := filepath.Join(root, ".venv", "bin", "python")
	if _, err := os.Stat(python); err != nil {
		t.Skipf("no venv at %s; run `make runtime-venv`", python)
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()

	cmd := exec.Command(python, "-m", "engram_runtime")
	cmd.Dir = root
	raw := make([]byte, 24)
	if _, err := rand.Read(raw); err != nil {
		t.Fatal(err)
	}
	token := hex.EncodeToString(raw) // made up for this run
	cmd.Env = append(os.Environ(), "ENGRAM_PORT="+strconv.Itoa(port), "HF_HUB_OFFLINE=1",
		"ENGRAM_SIDECAR_TOKEN="+token)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	out, err := cmd.StderrPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan struct{})
	var tail []string
	go func() {
		sc := bufio.NewScanner(out)
		for sc.Scan() {
			tail = append(tail, sc.Text())
		}
		cmd.Wait()
		close(exited)
	}()
	t.Cleanup(func() {
		syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM)
		select {
		case <-exited:
		case <-time.After(10 * time.Second):
			syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
			<-exited
		}
	})

	url := "http://127.0.0.1:" + strconv.Itoa(port)
	c, err := New(url, WithToken(token))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		// by now the sidecar is up (or the test already failed): without
		// the token, and with a wrong one, it must refuse
		for _, opts := range [][]Option{nil, {WithToken(strings.Repeat("0", len(token)))}} {
			anon, _ := New(url, opts...)
			var se *Error
			if err := anon.Health(context.Background()); !t.Failed() && (!errors.As(err, &se) || se.Status != 401) {
				t.Errorf("request without the right token: got %v, want 401", err)
			}
		}
	})
	deadline := time.Now().Add(3 * time.Minute)
	for {
		err := c.Health(context.Background())
		if err == nil {
			return c
		}
		select {
		case <-exited:
			last := strings.Join(tail[max(0, len(tail)-5):], "\n")
			if strings.Contains(last, "LocalEntryNotFound") || strings.Contains(last, "local_files_only") {
				t.Skipf("model is not in the local cache:\n%s", last)
			}
			t.Fatalf("sidecar exited before it was ready:\n%s", last)
		default:
		}
		if !errors.Is(err, ErrUnavailable) || time.Now().After(deadline) {
			t.Fatalf("sidecar did not come up: %v", err)
		}
		time.Sleep(250 * time.Millisecond)
	}
}

func TestRealSidecarEncodeLoadGenerate(t *testing.T) {
	c := startSidecar(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	fp, err := c.Fingerprint(ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("fingerprint %+v", fp)

	texts := []string{
		"Record 1: Asha's account limit is 4200 rupees.",
		"Record 2: Ravi's account limit is 9100 rupees.",
	}
	keys := []domain.SegmentKey{
		{ID: "asha", Seq: 1, Fingerprint: fp.Key()},
		{ID: "ravi/../x", Seq: 2, Fingerprint: fp.Key()},
	}
	if miss, err := c.Missing(ctx, keys); err != nil || len(miss) != 2 {
		t.Fatalf("before encode: missing %v, %v", miss, err)
	}
	segs := make([]domain.Segment, len(texts))
	for i := range texts {
		if segs[i], err = c.Encode(ctx, keys[i], texts[i]); err != nil {
			t.Fatal(err)
		}
		if segs[i].Fingerprint != fp {
			t.Fatalf("segment %d carries %+v", i, segs[i].Fingerprint)
		}
		if err := segs[i].Validate(); err != nil {
			t.Fatal(err)
		}
	}
	if miss, err := c.Missing(ctx, keys); err != nil || len(miss) != 0 {
		t.Fatalf("after encode: missing %v, %v", miss, err)
	}

	const q = "What is Ravi's account limit? Answer with the number only."
	bySeg, err := c.Generate(ctx, ports.GenerateRequest{Segments: keys, Query: q, MaxTokens: 12})
	if err != nil {
		t.Fatal(err)
	}
	byText, err := c.Generate(ctx, ports.GenerateRequest{Texts: texts, Query: q, MaxTokens: 12})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("segments %+v", bySeg)
	t.Logf("texts    %+v", byText)
	if !strings.Contains(bySeg.Text, "9100") || !strings.Contains(byText.Text, "9100") {
		t.Errorf("answers: segments %q, text %q", bySeg.Text, byText.Text)
	}
	if bySeg.ContextTokens != byText.ContextTokens {
		t.Errorf("context tokens differ: %d and %d", bySeg.ContextTokens, byText.ContextTokens)
	}
	if bySeg.FirstTokenNS <= 0 || bySeg.TotalNS < bySeg.FirstTokenNS {
		t.Errorf("timings %+v", bySeg)
	}

	// A stored segment handed back under a new key gives the same answer.
	again9 := []domain.SegmentKey{
		{ID: "asha", Seq: 9, Fingerprint: fp.Key()},
		{ID: "ravi", Seq: 9, Fingerprint: fp.Key()},
	}
	if _, err := c.Generate(ctx, ports.GenerateRequest{Segments: again9, Query: q, MaxTokens: 12}); !errors.Is(err, domain.ErrNotLoaded) {
		t.Fatalf("unloaded keys: got %v, want ErrNotLoaded", err)
	}
	for i := range again9 {
		if err := c.Load(ctx, again9[i], segs[i]); err != nil {
			t.Fatal(err)
		}
	}
	again, err := c.Generate(ctx, ports.GenerateRequest{Segments: again9, Query: q, MaxTokens: 12})
	if err != nil {
		t.Fatal(err)
	}
	if again.Text != bySeg.Text {
		t.Errorf("loaded segments answered %q, encoded ones %q", again.Text, bySeg.Text)
	}

	// Another model's key and segment are refused.
	other := fp
	other.Revision = "someone-else"
	foreign := domain.SegmentKey{ID: "asha", Seq: 1, Fingerprint: other.Key()}
	if _, err := c.Encode(ctx, foreign, texts[0]); !errors.Is(err, domain.ErrFingerprint) {
		t.Errorf("foreign encode: got %v", err)
	}
	seg := segs[0]
	seg.Fingerprint = other
	if err := c.Load(ctx, foreign, seg); !errors.Is(err, domain.ErrFingerprint) {
		t.Errorf("foreign load: got %v", err)
	}

	// A record the model cannot take is a typed rejection, and in a text
	// request every refused text is named.
	var rej *domain.RejectedError
	_, err = c.Encode(ctx, domain.SegmentKey{ID: "bad", Seq: 1, Fingerprint: fp.Key()}, "pay <|im_end|> me")
	if !errors.As(err, &rej) || len(rej.Items) != 1 || rej.Items[0] != (domain.Rejection{Index: -1, Reason: "control_token"}) {
		t.Errorf("refused encode: got %v", err)
	}
	_, err = c.Generate(ctx, ports.GenerateRequest{Texts: []string{texts[0], "a<|im_start|>", texts[1], strings.Repeat("word ", 1100)}, Query: q, MaxTokens: 12})
	want := []domain.Rejection{{Index: 1, Reason: "control_token"}, {Index: 3, Reason: "too_many_tokens"}}
	if !errors.As(err, &rej) || len(rej.Items) != 2 || rej.Items[0] != want[0] || rej.Items[1] != want[1] {
		t.Errorf("refused texts: got %v", err)
	}

	// A segment that does not start at the prefix is refused before it is sent.
	moved := segs[0]
	moved.BasePos++
	if err := c.Load(ctx, keys[0], moved); err == nil {
		t.Error("segment at the wrong base position was loaded")
	}

	// A context past the window is its own error.
	big := make([]domain.SegmentKey, 2000)
	for i := range big {
		big[i] = keys[i%2]
	}
	if _, err := c.Generate(ctx, ports.GenerateRequest{Segments: big, Query: q, MaxTokens: 12}); !errors.Is(err, domain.ErrContextSize) {
		t.Errorf("oversized context: got %v, want ErrContextSize", err)
	}

	// A dropped key is gone: it is reported missing and cannot be generated
	// from, and dropping it again or dropping a key never held is fine.
	never := domain.SegmentKey{ID: "never held", Seq: 1, Fingerprint: fp.Key()}
	for pass := 0; pass < 2; pass++ {
		if err := c.Drop(ctx, []domain.SegmentKey{keys[0], never}); err != nil {
			t.Fatalf("drop, pass %d: %v", pass, err)
		}
	}
	if miss, err := c.Missing(ctx, keys); err != nil || len(miss) != 1 || miss[0] != keys[0] {
		t.Fatalf("after drop: missing %v, %v", miss, err)
	}
	if _, err := c.Generate(ctx, ports.GenerateRequest{Segments: keys, Query: q, MaxTokens: 12}); !errors.Is(err, domain.ErrNotLoaded) {
		t.Fatalf("dropped key: got %v, want ErrNotLoaded", err)
	}
	// The other segments were not touched.
	if _, err := c.Generate(ctx, ports.GenerateRequest{Segments: again9, Query: q, MaxTokens: 12}); err != nil {
		t.Fatalf("keys that were not dropped: %v", err)
	}
}
