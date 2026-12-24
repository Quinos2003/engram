package segfs

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"regexp"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

var ctx = context.Background()

func open(t *testing.T) *Store {
	t.Helper()
	s, err := Open(filepath.Join(t.TempDir(), "segments"))
	if err != nil {
		t.Fatal(err)
	}
	return s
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
	// A second store on the same directory sees it.
	again, err := Open(s.root)
	if err != nil {
		t.Fatal(err)
	}
	if got := mustGet(t, again, k); !bytes.Equal(got, blob) {
		t.Fatalf("after reopen got %q", got)
	}
	// The returned slice is the caller's: appending must not reach the checksum.
	got := mustGet(t, s, k)
	if cap(got) != len(got) {
		t.Errorf("blob has spare capacity %d", cap(got)-len(got))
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
