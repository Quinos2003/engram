package segfs

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

var ctx = context.Background()

func open(t *testing.T) *Store {
	t.Helper()
	return openAt(t, filepath.Join(t.TempDir(), "segments"))
}

// openAt opens a store that is closed when the test ends.
func openAt(t *testing.T, dir string, opts ...Option) *Store {
	t.Helper()
	s, err := Open(dir, opts...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

func mustClose(t *testing.T, s *Store) {
	t.Helper()
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
}

func key(id string, seq uint64) domain.SegmentKey {
	return domain.SegmentKey{ID: domain.RecordID(id), Seq: domain.Seq(seq), Fingerprint: "fp-a"}
}

func mustPut(t *testing.T, s *Store, k domain.SegmentKey, blob []byte) {
	t.Helper()
	if err := s.Put(ctx, k, blob); err != nil {
		t.Fatal(err)
	}
}

func mustGet(t *testing.T, s *Store, k domain.SegmentKey) []byte {
	t.Helper()
	blob, err := s.Get(ctx, k)
	if err != nil {
		t.Fatal(err)
	}
	return blob
}

var segPath = regexp.MustCompile(`^[0-9a-f]{2}/[0-9a-f]{64}\.seg$`)

// files lists every file under the store root, relative to it.
func files(t *testing.T, s *Store) []string {
	t.Helper()
	var out []string
	err := filepath.WalkDir(s.root, func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(s.root, path)
		if rel == lockName {
			return nil
		}
		out = append(out, filepath.ToSlash(rel))
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestRoundTrip(t *testing.T) {
	s := open(t)
	k := key("doc-1", 7)
	blob := []byte("some encoded segment")
	mustPut(t, s, k, blob)
	if got := mustGet(t, s, k); !bytes.Equal(got, blob) {
		t.Fatalf("got %q", got)
	}
	// The returned slice is the caller's: appending must not reach the checksum.
	got := mustGet(t, s, k)
	if cap(got) != len(got) {
		t.Errorf("blob has spare capacity %d", cap(got)-len(got))
	}
	// A later store on the same directory sees it.
	mustClose(t, s)
	again := openAt(t, s.root)
	if got := mustGet(t, again, k); !bytes.Equal(got, blob) {
		t.Fatalf("after reopen got %q", got)
	}
}

func TestEmptyAndLargeBlob(t *testing.T) {
	s := open(t)
	mustPut(t, s, key("empty", 1), nil)
	if got := mustGet(t, s, key("empty", 1)); len(got) != 0 {
		t.Fatalf("empty blob came back with %d bytes", len(got))
	}
	big := bytes.Repeat([]byte{0xa5, 0x00, 0xff}, 1<<20)
	mustPut(t, s, key("big", 1), big)
	if got := mustGet(t, s, key("big", 1)); !bytes.Equal(got, big) {
		t.Fatal("large blob changed")
	}
}

func TestOverwrite(t *testing.T) {
	s := open(t)
	k := key("doc", 1)
	mustPut(t, s, k, []byte("first and longer"))
	mustPut(t, s, k, []byte("second"))
	if got := mustGet(t, s, k); string(got) != "second" {
		t.Fatalf("got %q", got)
	}
	if n := len(files(t, s)); n != 1 {
		t.Fatalf("%d files after an overwrite, want 1", n)
	}
}

func TestMissing(t *testing.T) {
	s := open(t)
	_, err := s.Get(ctx, key("nope", 1))
	if !errors.Is(err, domain.ErrNotFound) {
		t.Fatalf("got %v", err)
	}
	if errors.Is(err, domain.ErrCorrupt) {
		t.Fatal("a plain miss is reported as corrupt")
	}
}

func TestDelete(t *testing.T) {
	s := open(t)
	k := key("doc", 1)
	if err := s.Delete(ctx, k); err != nil {
		t.Fatalf("delete of a missing key: %v", err)
	}
	mustPut(t, s, k, []byte("x"))
	mustPut(t, s, key("other", 1), []byte("y"))
	if err := s.Delete(ctx, k); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Get(ctx, k); !errors.Is(err, domain.ErrNotFound) {
		t.Fatalf("after delete: %v", err)
	}
	if err := s.Delete(ctx, k); err != nil {
		t.Fatalf("second delete: %v", err)
	}
	if got := mustGet(t, s, key("other", 1)); string(got) != "y" {
		t.Fatal("delete touched another key")
	}
}

func TestKeysDoNotCollide(t *testing.T) {
	s := open(t)
	keys := []domain.SegmentKey{
		{ID: "a", Seq: 1, Fingerprint: "f"},
		{ID: "a", Seq: 2, Fingerprint: "f"},
		{ID: "a", Seq: 1, Fingerprint: "g"},
		{ID: "b", Seq: 1, Fingerprint: "f"},
		{ID: "ab", Seq: 1, Fingerprint: "c"},
		{ID: "a", Seq: 1, Fingerprint: "bc"},
		{ID: "", Seq: 1, Fingerprint: "abc"},
		{ID: "abc", Seq: 1, Fingerprint: ""},
		{ID: "a", Seq: 1 << 40, Fingerprint: "f"},
	}
	for i, k := range keys {
		mustPut(t, s, k, []byte(fmt.Sprint("blob ", i)))
	}
	for i, k := range keys {
		if got := mustGet(t, s, k); string(got) != fmt.Sprint("blob ", i) {
			t.Errorf("key %d: got %q", i, got)
		}
	}
	if n := len(files(t, s)); n != len(keys) {
		t.Errorf("%d files for %d keys", n, len(keys))
	}
}

func TestHostileIDs(t *testing.T) {
	parent := t.TempDir()
	s := openAt(t, filepath.Join(parent, "segments"))
	ids := []string{
		"../x", "../../etc/passwd", "/etc/passwd", "..", ".", "", " ", "\t\n", "a/b", `a\b`, `..\..\x`,
		"x\x00y", "\x00", "nul\x00/../../z", "CON", "aux.seg", "a.tmp", ".hidden", "-rf", "~", "$HOME", "%2e%2e%2f",
		"\xff\xfe", "ü/ñ", strings.Repeat("a", 300), strings.Repeat("../", 2000), strings.Repeat("x", 1<<16),
	}
	for i, id := range ids {
		k := domain.SegmentKey{ID: domain.RecordID(id), Seq: 3, Fingerprint: "../fp\x00/" + id}
		blob := []byte(fmt.Sprint("blob ", i))
		if err := s.Put(ctx, k, blob); err != nil {
			t.Fatalf("id %q: %v", id, err)
		}
		if got := mustGet(t, s, k); !bytes.Equal(got, blob) {
			t.Fatalf("id %q: got %q", id, got)
		}
	}
	got := files(t, s)
	if len(got) != len(ids) {
		t.Errorf("%d files for %d ids", len(got), len(ids))
	}
	for _, f := range got {
		if !segPath.MatchString(f) {
			t.Errorf("unexpected file %q", f)
		}
	}
	// Nothing was written next to the store.
	entries, err := os.ReadDir(parent)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "segments" {
		t.Errorf("parent directory holds %v", entries)
	}
	for _, id := range ids {
		k := domain.SegmentKey{ID: domain.RecordID(id), Seq: 3, Fingerprint: "../fp\x00/" + id}
		if err := s.Delete(ctx, k); err != nil {
			t.Fatalf("delete id %q: %v", id, err)
		}
	}
	if left := files(t, s); len(left) != 0 {
		t.Errorf("files left after deleting everything: %v", left)
	}
}

func TestConcurrentPutsOfOneKey(t *testing.T) {
	s := open(t)
	k := key("contended", 1)
	const writers, rounds = 8, 6
	blobs := make([][]byte, writers)
	for i := range blobs {
		blobs[i] = bytes.Repeat([]byte{byte('a' + i)}, 5000+i)
	}
	valid := func(got []byte) bool {
		for _, b := range blobs {
			if bytes.Equal(got, b) {
				return true
			}
		}
		return false
	}
	mustPut(t, s, k, blobs[0])

	var wg sync.WaitGroup
	errs := make(chan error, writers*rounds*2)
	for i := 0; i < writers; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			for r := 0; r < rounds; r++ {
				if err := s.Put(ctx, k, blobs[i]); err != nil {
					errs <- err
				}
			}
		}()
		go func() {
			defer wg.Done()
			for r := 0; r < rounds*4; r++ {
				got, err := s.Get(ctx, k)
				if err != nil {
					errs <- err
				} else if !valid(got) {
					errs <- fmt.Errorf("read a blob nobody wrote, %d bytes", len(got))
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if got := mustGet(t, s, k); !valid(got) {
		t.Error("final blob is not one that was written")
	}
	if got := files(t, s); len(got) != 1 || !segPath.MatchString(got[0]) {
		t.Errorf("files after concurrent puts: %v", got)
	}
}

func TestConcurrentMixedUse(t *testing.T) {
	s := open(t)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := 0; r < 5; r++ {
				k := key(fmt.Sprint("doc-", (i+r)%4), 1)
				want := []byte(fmt.Sprint("blob for ", k.ID))
				if err := s.Put(ctx, k, want); err != nil {
					t.Error(err)
				}
				got, err := s.Get(ctx, k)
				if err == nil && !bytes.Equal(got, want) {
					t.Errorf("got %q for %q", got, k.ID)
				} else if err != nil && !errors.Is(err, domain.ErrNotFound) {
					t.Error(err)
				}
				if r%2 == 1 {
					if err := s.Delete(ctx, k); err != nil {
						t.Error(err)
					}
				}
				if _, err := s.TotalBytes(); err != nil {
					t.Error(err)
				}
			}
		}()
	}
	wg.Wait()
}

func TestWrongKeyFileIsDetected(t *testing.T) {
	s := open(t)
	a, b := key("a", 1), key("b", 1)
	mustPut(t, s, a, []byte("blob of a"))
	_, fileA := s.path(a)
	dirB, fileB := s.path(b)
	data, err := os.ReadFile(fileA)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dirB, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fileB, data, 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = s.Get(ctx, b)
	if !errors.Is(err, domain.ErrNotFound) || !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("a file holding another key: %v", err)
	}
	// The same record under another sequence or model is also another key.
	for _, k := range []domain.SegmentKey{key("a", 2), {ID: "a", Seq: 1, Fingerprint: "fp-b"}} {
		_, file := s.path(k)
		os.MkdirAll(filepath.Dir(file), 0o755)
		if err := os.WriteFile(file, data, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Get(ctx, k); !errors.Is(err, domain.ErrNotFound) || !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("key %+v: %v", k, err)
		}
	}
	// A put repairs it, a delete removes it.
	mustPut(t, s, b, []byte("blob of b"))
	if got := mustGet(t, s, b); string(got) != "blob of b" {
		t.Fatalf("got %q", got)
	}
	if err := s.Delete(ctx, key("a", 2)); err != nil {
		t.Fatal(err)
	}
	if got := mustGet(t, s, a); string(got) != "blob of a" {
		t.Fatalf("got %q", got)
	}
}

func TestDamagedFileIsDetected(t *testing.T) {
	s := open(t)
	k := key("doc", 1)
	mustPut(t, s, k, []byte("a blob that will be damaged"))
	_, file := s.path(k)
	good, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	check := func(what string, data []byte) {
		t.Helper()
		if err := os.WriteFile(file, data, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Get(ctx, k); !errors.Is(err, domain.ErrNotFound) || !errors.Is(err, domain.ErrCorrupt) {
			t.Fatalf("%s: %v", what, err)
		}
	}
	for n := 0; n < len(good); n++ {
		check(fmt.Sprintf("cut to %d bytes", n), good[:n])
	}
	for i := 0; i < len(good)*8; i++ {
		bad := bytes.Clone(good)
		bad[i/8] ^= 1 << (i % 8)
		check(fmt.Sprintf("bit %d flipped", i), bad)
	}
	check("extra byte", append(bytes.Clone(good), 0))
	if err := os.WriteFile(file, good, 0o644); err != nil {
		t.Fatal(err)
	}
	if got := mustGet(t, s, k); string(got) != "a blob that will be damaged" {
		t.Fatalf("got %q", got)
	}
}

func TestOpenRemovesOrphanTempFiles(t *testing.T) {
	s := open(t)
	k := key("doc", 1)
	mustPut(t, s, k, []byte("kept"))
	dir, file := s.path(k)
	orphans := []string{
		filepath.Join(dir, filepath.Base(file)+".123456.tmp"),
		filepath.Join(dir, "whatever.tmp"),
	}
	other := filepath.Join(s.root, "ff")
	if err := os.MkdirAll(other, 0o755); err != nil {
		t.Fatal(err)
	}
	orphans = append(orphans, filepath.Join(other, "half-written.tmp"))
	for _, o := range orphans {
		if err := os.WriteFile(o, []byte("partial"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Files that are not ours stay.
	stranger := filepath.Join(s.root, "notes.tmp")
	if err := os.WriteFile(stranger, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}

	mustClose(t, s)
	again := openAt(t, s.root)
	for _, o := range orphans {
		if _, err := os.Stat(o); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("%s survived: %v", filepath.Base(o), err)
		}
	}
	if _, err := os.Stat(stranger); err != nil {
		t.Errorf("file outside the shard directories was removed: %v", err)
	}
	if got := mustGet(t, again, k); string(got) != "kept" {
		t.Fatalf("got %q", got)
	}
}

func TestTotalBytes(t *testing.T) {
	s := open(t)
	if n, err := s.TotalBytes(); err != nil || n != 0 {
		t.Fatalf("empty store: %d, %v", n, err)
	}
	var want int64
	for i, size := range []int{0, 10, 1000} {
		k := key(fmt.Sprint("doc-", i), 1)
		mustPut(t, s, k, make([]byte, size))
		want += int64(fixedLen + len(k.ID) + len(k.Fingerprint) + size)
	}
	if n, err := s.TotalBytes(); err != nil || n != want {
		t.Fatalf("got %d, %v, want %d", n, err, want)
	}
	// Temporary files and files that are not ours are not counted.
	dir, _ := s.path(key("doc-0", 1))
	os.WriteFile(filepath.Join(dir, "x.tmp"), make([]byte, 500), 0o644)
	os.WriteFile(filepath.Join(s.root, "README"), make([]byte, 500), 0o644)
	if n, _ := s.TotalBytes(); n != want {
		t.Fatalf("with stray files got %d, want %d", n, want)
	}
	mustPut(t, s, key("doc-2", 1), make([]byte, 1)) // overwrite with a smaller blob
	want -= 999
	if err := s.Delete(ctx, key("doc-1", 1)); err != nil {
		t.Fatal(err)
	}
	want -= int64(fixedLen + len("doc-1") + len("fp-a") + 10)
	if n, _ := s.TotalBytes(); n != want {
		t.Fatalf("after overwrite and delete got %d, want %d", n, want)
	}
}

func TestCancelledContext(t *testing.T) {
	s := open(t)
	k := key("doc", 1)
	mustPut(t, s, k, []byte("x"))
	done, cancel := context.WithCancel(ctx)
	cancel()
	if err := s.Put(done, k, []byte("y")); !errors.Is(err, context.Canceled) {
		t.Errorf("put: %v", err)
	}
	if _, err := s.Get(done, k); !errors.Is(err, context.Canceled) {
		t.Errorf("get: %v", err)
	}
	if err := s.Delete(done, k); !errors.Is(err, context.Canceled) {
		t.Errorf("delete: %v", err)
	}
	if got := mustGet(t, s, k); string(got) != "x" {
		t.Errorf("a cancelled call changed the store: %q", got)
	}
}

func TestOpenFailsOnAFile(t *testing.T) {
	file := filepath.Join(t.TempDir(), "plain-file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(file); err == nil {
		t.Fatal("opened a store on a regular file")
	}
}

func TestGetRefusesAnOversizedFile(t *testing.T) {
	const limit = 4096
	s := openAt(t, filepath.Join(t.TempDir(), "segments"), WithMaxFileBytes(limit))
	k := key("doc", 1)
	room := limit - fixedLen - len(k.ID) - len(k.Fingerprint)
	mustPut(t, s, k, make([]byte, room)) // a file of exactly the limit is fine
	if got := mustGet(t, s, k); len(got) != room {
		t.Fatalf("got %d bytes, want %d", len(got), room)
	}
	if err := s.Put(ctx, k, make([]byte, room+1)); err == nil {
		t.Fatal("put of a blob over the limit succeeded")
	}
	if got := mustGet(t, s, k); len(got) != room {
		t.Fatal("a refused put changed the stored blob")
	}

	// A sound file one byte over the limit, written by a store with a
	// larger limit.
	mustClose(t, s)
	wide := openAt(t, s.root, WithMaxFileBytes(2*limit))
	mustPut(t, wide, k, make([]byte, room+1))
	if got := mustGet(t, wide, k); len(got) != room+1 {
		t.Fatal("the wider store cannot read its own file")
	}
	mustClose(t, wide)
	s = openAt(t, s.root, WithMaxFileBytes(limit))
	if _, err := s.Get(ctx, k); !errors.Is(err, domain.ErrNotFound) || !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("file one byte over the limit: %v", err)
	}
	// A put within the limit replaces it.
	mustPut(t, s, k, []byte("small again"))
	if got := mustGet(t, s, k); string(got) != "small again" {
		t.Fatalf("got %q", got)
	}
}

// A file far larger than memory must be refused from its size alone. The file
// is sparse, so it takes no disk space.
func TestGetDoesNotReadAHugeSparseFile(t *testing.T) {
	s := open(t)
	k := key("doc", 1)
	mustPut(t, s, k, []byte("x"))
	_, file := s.path(k)
	if err := os.Truncate(file, 1<<40); err != nil {
		t.Skipf("cannot make a sparse file here: %v", err)
	}
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	_, err := s.Get(ctx, k)
	runtime.ReadMemStats(&after)
	if !errors.Is(err, domain.ErrNotFound) || !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("1 TiB sparse file: %v", err)
	}
	if got := after.TotalAlloc - before.TotalAlloc; got > 1<<20 {
		t.Fatalf("refusing the file allocated %d bytes", got)
	}
	if err := s.Delete(ctx, k); err != nil {
		t.Fatal(err)
	}
}

func TestSecondOpenIsRefused(t *testing.T) {
	s := open(t)
	k := key("doc", 1)
	mustPut(t, s, k, []byte("kept"))
	// A write in flight in the first store looks like this to a second one.
	dir, file := s.path(k)
	inFlight := filepath.Join(dir, filepath.Base(file)+".1.tmp")
	if err := os.WriteFile(inFlight, []byte("half written"), 0o644); err != nil {
		t.Fatal(err)
	}

	if _, err := Open(s.root); !errors.Is(err, ErrLocked) {
		t.Fatalf("second open: %v", err)
	}
	if _, err := os.Stat(inFlight); err != nil {
		t.Fatalf("the refused open removed a temp file: %v", err)
	}
	if got := mustGet(t, s, k); string(got) != "kept" {
		t.Fatalf("got %q", got)
	}

	mustClose(t, s)
	mustClose(t, s) // closing twice is harmless
	again := openAt(t, s.root)
	if _, err := os.Stat(inFlight); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("open after close left the temp file: %v", err)
	}
	if got := mustGet(t, again, k); string(got) != "kept" {
		t.Fatalf("got %q", got)
	}
}

// TestOpenFromAnotherProcess runs this test binary again as a second process
// that tries to open a directory the first one holds.
func TestOpenFromAnotherProcess(t *testing.T) {
	if dir := os.Getenv("SEGFS_TEST_OPEN_DIR"); dir != "" {
		s, err := Open(dir)
		switch {
		case errors.Is(err, ErrLocked):
			fmt.Println("child: locked")
		case err != nil:
			fmt.Println("child: error:", err)
		default:
			fmt.Println("child: opened")
			s.Close()
		}
		return
	}
	child := func(dir string) string {
		cmd := exec.Command(os.Args[0], "-test.run=^TestOpenFromAnotherProcess$", "-test.v")
		cmd.Env = append(os.Environ(), "SEGFS_TEST_OPEN_DIR="+dir)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("child process: %v\n%s", err, out)
		}
		return string(out)
	}

	s := open(t)
	dir, _ := s.path(key("doc", 1))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	inFlight := filepath.Join(dir, "in-flight.tmp")
	if err := os.WriteFile(inFlight, []byte("half written"), 0o644); err != nil {
		t.Fatal(err)
	}
	if out := child(s.root); !strings.Contains(out, "child: locked") {
		t.Fatalf("second process was not refused:\n%s", out)
	}
	if _, err := os.Stat(inFlight); err != nil {
		t.Fatalf("the second process removed a temp file: %v", err)
	}
	mustClose(t, s)
	if out := child(s.root); !strings.Contains(out, "child: opened") {
		t.Fatalf("second process could not open after close:\n%s", out)
	}
}
