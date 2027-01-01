package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/Quinos2003/engram/internal/adapters/inbound/httpapi"
)

// TestEndToEnd runs the loop from the README with nothing faked: the real
// sidecar with the real model, the engram binary serving, and the engram
// binary as the client. It runs only with ENGRAM_E2E=1.
//
// It needs the sidecar's Python environment (`make runtime-venv`, or
// ENGRAM_E2E_PYTHON pointing at a python that has the packages) and the
// model in the local Hugging Face cache. It downloads nothing.
//
// The test checks that every step works and that the bookkeeping is right:
// which records an answer used, the as-of sequence, how many segments were
// built. It logs the model's answers and does not judge them; segment
// answers are known to be less accurate than text answers.
func TestEndToEnd(t *testing.T) {
	if os.Getenv("ENGRAM_E2E") != "1" {
		t.Skip("set ENGRAM_E2E=1 to run against the real sidecar")
	}
	repo, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	python := os.Getenv("ENGRAM_E2E_PYTHON")
	if python == "" {
		python = filepath.Join(repo, "runtime", ".venv", "bin", "python")
	}
	if _, err := os.Stat(python); err != nil {
		t.Fatalf("no python at %s; run `make runtime-venv` or set ENGRAM_E2E_PYTHON", python)
	}
	tmp := t.TempDir()
	bin := filepath.Join(tmp, "engram")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}

	sidecarAddr, apiAddr := freeAddr(t), freeAddr(t)
	_, sidecarPort, _ := strings.Cut(sidecarAddr, ":")
	apiTokenFile := filepath.Join(tmp, "api.token")
	sidecarTokenFile := filepath.Join(tmp, "sidecar.token")
	for file, tok := range map[string]string{apiTokenFile: testAPIToken, sidecarTokenFile: testSidecarToken} {
		if err := os.WriteFile(file, []byte(tok+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	// Only what each process needs: no ENGRAM_ variable leaks in from the
	// shell that runs the test.
	var base []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "ENGRAM_") {
			base = append(base, kv)
		}
	}
	sidecarLog := start(t, "sidecar", filepath.Join(repo, "runtime"),
		append(base, "ENGRAM_PORT="+sidecarPort, "ENGRAM_SIDECAR_TOKEN="+testSidecarToken, "HF_HUB_OFFLINE=1"),
		python, "-m", "engram_runtime")
	env := append(base,
		"ENGRAM_DATA_DIR="+filepath.Join(tmp, "data"),
		"ENGRAM_ADDR="+apiAddr,
		"ENGRAM_SIDECAR_URL=http://"+sidecarAddr,
		"ENGRAM_API_TOKEN_FILE="+apiTokenFile,
		"ENGRAM_SIDECAR_TOKEN_FILE="+sidecarTokenFile,
	)
	serverLog := start(t, "server", tmp, env, bin, "serve")

	// cli runs the binary and returns stdout. It logs the command and all
	// of its output, which is the transcript this test exists to produce.
	cli := func(wantCode int, args ...string) string {
		t.Helper()
		cmd := exec.Command(bin, args...)
		cmd.Env = env
		var out, errb bytes.Buffer
		cmd.Stdout, cmd.Stderr = &out, &errb
		err := cmd.Run()
		code := 0
		if ee, ok := err.(*exec.ExitError); ok {
			code = ee.ExitCode()
		} else if err != nil {
			t.Fatalf("engram %q: %v", args, err)
		}
		shown := "$ engram"
		for _, a := range args {
			if strings.ContainsAny(a, " '?") {
				a = `"` + a + `"`
			}
			shown += " " + a
		}
		t.Logf("%s\n%s%s", shown, out.String(), errb.String())
		if code != wantCode {
			t.Fatalf("engram %q exited with %d, want %d\nserver log:\n%s\nsidecar log:\n%s",
				args, code, wantCode, serverLog.String(), sidecarLog.String())
		}
		return out.String()
	}
	health := func() (h httpapi.Health, ok bool) {
		cmd := exec.Command(bin, "health", "--json")
		cmd.Env = env
		out, err := cmd.Output()
		return h, err == nil && json.Unmarshal(out, &h) == nil
	}
	// The model takes a while to load.
	for deadline := time.Now().Add(4 * time.Minute); ; time.Sleep(500 * time.Millisecond) {
		if h, ok := health(); ok && h.Runtime == "ok" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("not ready in time\nserver log:\n%s\nsidecar log:\n%s", serverLog.String(), sidecarLog.String())
		}
	}

	// The sidecar checks its token. A server started with another one must
	// refuse to serve and say it is the token, without printing either.
	wrongFile := filepath.Join(tmp, "wrong.token")
	const wrongToken = "not-the-sidecar-token-0123456789abcdef0123"
	if err := os.WriteFile(wrongFile, []byte(wrongToken+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	wrongEnv := append(append([]string{}, base...),
		"ENGRAM_DATA_DIR="+filepath.Join(tmp, "data-wrong-token"),
		"ENGRAM_ADDR="+freeAddr(t),
		"ENGRAM_SIDECAR_URL=http://"+sidecarAddr,
		"ENGRAM_API_TOKEN_FILE="+apiTokenFile,
		"ENGRAM_SIDECAR_TOKEN_FILE="+wrongFile,
	)
	refused := exec.Command(bin, "serve")
	refused.Env = wrongEnv
	out, err := refused.CombinedOutput()
	t.Logf("$ engram serve   (with a wrong sidecar token)\n%s", lastLine(string(out)))
	if ee, ok := err.(*exec.ExitError); !ok || ee.ExitCode() != 1 {
		t.Fatalf("serve with a wrong sidecar token: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "the sidecar refused engram's token") || !strings.Contains(string(out), "ENGRAM_SIDECAR_TOKEN") {
		t.Fatalf("not a clear auth error:\n%s", out)
	}
	for _, tok := range []string{wrongToken, testSidecarToken, testAPIToken} {
		if strings.Contains(string(out), tok) {
			t.Fatalf("the output holds a token:\n%s", out)
		}
	}

	// ask runs the question twice: with --json first, which is what the
	// checks read, then in the plain form for the transcript. The second
	// run finds every segment already held, so its "segments built" is 0.
	ask := func(args ...string) httpapi.AskReply {
		t.Helper()
		var a httpapi.AskReply
		raw := cli(0, append([]string{"ask", "--json"}, args...)...)
		if err := json.Unmarshal([]byte(raw), &a); err != nil {
			t.Fatalf("ask --json printed %q: %v", raw, err)
		}
		if strings.TrimSpace(a.Text) == "" {
			t.Fatalf("empty answer: %+v", a)
		}
		if len(a.Skipped) != 0 {
			t.Fatalf("records were skipped: %+v", a.Skipped)
		}
		plain := cli(0, append([]string{"ask"}, args...)...)
		if first, _, _ := strings.Cut(plain, "\n"); first != strings.TrimRight(a.Text, "\n") && !strings.Contains(a.Text, "\n") {
			t.Fatalf("the plain form answered %q and the JSON form %q", first, a.Text)
		}
		return a
	}
	used := func(a httpapi.AskReply) string { return strings.Join(a.Records, ",") }

	const (
		qAsha = "What is Asha's account limit? Answer with the number only."
		qRavi = "What is Ravi's account limit? Answer with the number only."
	)

	// Put two records.
	if out := cli(0, "put", "asha", "Record 1: Asha's account limit is 4200 rupees."); out != "put asha at seq 1\n" {
		t.Fatalf("put: %q", out)
	}
	if out := cli(0, "put", "ravi", "Record 2: Ravi's account limit is 9100 rupees."); out != "put ravi at seq 2\n" {
		t.Fatalf("put: %q", out)
	}

	// Ask. Both segments are built on this first read.
	a := ask(qAsha)
	if a.AsOf != 2 || used(a) != "asha,ravi" || a.Rebuilt != 2 {
		t.Fatalf("first ask: %+v", a)
	}
	if a = ask(qRavi); a.Rebuilt != 0 {
		t.Fatalf("second ask built %d segments", a.Rebuilt)
	}
	ask("--mode", "text", qAsha) // the text path, for comparison

	// Update one record and ask again: one new segment.
	if out := cli(0, "put", "asha", "Record 1: Asha's account limit is 5000 rupees."); out != "put asha at seq 3\n" {
		t.Fatalf("update: %q", out)
	}
	a = ask(qAsha)
	if a.AsOf != 3 || used(a) != "asha,ravi" || a.Rebuilt != 1 {
		t.Fatalf("ask after update: %+v", a)
	}
	ask("--mode", "text", qAsha)

	// Ask as of the sequence before the update: the old segments, already
	// built.
	a = ask("--as-of", "2", qAsha)
	if a.AsOf != 2 || used(a) != "asha,ravi" || a.Rebuilt != 0 {
		t.Fatalf("as-of ask: %+v", a)
	}
	ask("--as-of", "2", "--mode", "text", qAsha)
	if out := cli(0, "get", "--as-of", "2", "asha"); !strings.Contains(out, "4200") {
		t.Fatalf("as-of get: %q", out)
	}

	// Delete and ask: only the other record is left.
	if out := cli(0, "delete", "asha"); out != "deleted asha at seq 4\n" {
		t.Fatalf("delete: %q", out)
	}
	a = ask(qAsha)
	if a.AsOf != 4 || used(a) != "ravi" || a.Rebuilt != 0 {
		t.Fatalf("ask after delete: %+v", a)
	}
	a = ask(qRavi)
	ask("--mode", "text", qRavi)
	if out := cli(0, "list"); out != "ravi (seq 2): Record 2: Ravi's account limit is 9100 rupees.\n" {
		t.Fatalf("list: %q", out)
	}
	cli(1, "get", "asha")
	cli(1, "ask", "--id", "asha", qAsha)

	// A hostile id goes through the whole path, sidecar included.
	cli(0, "put", "--", "../../etc/passwd", "Record 3: Meera works at the Pune office.")
	a = ask("--id", "../../etc/passwd", "Which office does Meera work at? Answer with the city only.")
	if used(a) != "../../etc/passwd" || a.Rebuilt != 1 {
		t.Fatalf("ask over a hostile id: %+v", a)
	}

	cli(0, "health")
	var st httpapi.Stats
	if err := json.Unmarshal([]byte(cli(0, "stats", "--server", "--json")), &st); err != nil {
		t.Fatal(err)
	}
	if st.Records != 2 || st.Versions != 5 || st.SegmentBytes <= 0 || st.Codec != "f16" {
		t.Fatalf("stats: %+v", st)
	}
	cli(0, "stats", "--server")
	cli(0, "verify", "--server")

	// Restart the server: the segments on disk are loaded, not built again.
	serverLog.stop()
	serverLog = start(t, "server", tmp, env, bin, "serve")
	for deadline := time.Now().Add(time.Minute); ; time.Sleep(200 * time.Millisecond) {
		if h, ok := health(); ok && h.Runtime == "ok" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("server did not come back:\n%s", serverLog.String())
		}
	}
	a = ask(qRavi)
	if a.Rebuilt != 0 || a.AsOf != 5 {
		t.Fatalf("ask after restart: %+v", a)
	}

	// Stop the server and check the store offline.
	serverLog.stop()
	cli(0, "verify")
	cli(0, "stats")

	for _, tok := range []string{testAPIToken, testSidecarToken} {
		if strings.Contains(serverLog.String(), tok) {
			t.Fatalf("the server log holds a token:\n%s", serverLog.String())
		}
	}
}

// proc is a child process and its combined output.
type proc struct {
	t    *testing.T
	name string
	cmd  *exec.Cmd
	done chan struct{}
	once sync.Once
	mu   sync.Mutex
	out  bytes.Buffer
}

func (p *proc) String() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.out.String()
}

// stop ends the process and its children and waits for it.
func (p *proc) stop() {
	p.once.Do(func() {
		syscall.Kill(-p.cmd.Process.Pid, syscall.SIGTERM)
		select {
		case <-p.done:
		case <-time.After(30 * time.Second):
			syscall.Kill(-p.cmd.Process.Pid, syscall.SIGKILL)
			<-p.done
			p.t.Errorf("%s did not stop on SIGTERM and was killed", p.name)
		}
	})
}

// start runs a process in its own process group and stops it when the test
// ends, so nothing is left running or listening.
func start(t *testing.T, name, dir string, env []string, bin string, args ...string) *proc {
	t.Helper()
	p := &proc{t: t, name: name, cmd: exec.Command(bin, args...), done: make(chan struct{})}
	p.cmd.Dir, p.cmd.Env = dir, env
	p.cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	pr, pw := io.Pipe()
	p.cmd.Stdout, p.cmd.Stderr = pw, pw
	if err := p.cmd.Start(); err != nil {
		t.Fatalf("start %s: %v", name, err)
	}
	go func() {
		sc := bufio.NewScanner(pr)
		sc.Buffer(make([]byte, 64<<10), 1<<20)
		for sc.Scan() {
			p.mu.Lock()
			p.out.WriteString(sc.Text() + "\n")
			p.mu.Unlock()
		}
	}()
	go func() {
		p.cmd.Wait()
		pw.Close()
		close(p.done)
	}()
	t.Cleanup(p.stop)
	return p
}

func lastLine(s string) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	return lines[len(lines)-1]
}
