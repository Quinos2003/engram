package lsm

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestLockRefusesSecondHolder(t *testing.T) {
	path := filepath.Join(t.TempDir(), lockName)
	l, err := lockDir(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := lockDir(path); !errors.Is(err, ErrLocked) {
		t.Fatalf("second lock: got %v, want ErrLocked", err)
	}
	if err := unlockDir(l); err != nil {
		t.Fatal(err)
	}
	l, err = lockDir(path)
	if err != nil {
		t.Fatalf("lock after unlock: %v", err)
	}
	unlockDir(l)
}

// TestLockRefusesSecondProcess runs this test binary again as a child that
// tries to take the same lock.
func TestLockRefusesSecondProcess(t *testing.T) {
	if path := os.Getenv("ENGRAM_LOCK_CHILD"); path != "" {
		l, err := lockDir(path)
		switch {
		case errors.Is(err, ErrLocked):
			os.Exit(3)
		case err != nil:
			os.Exit(4)
		}
		unlockDir(l)
		os.Exit(0)
	}
	path := filepath.Join(t.TempDir(), lockName)
	child := func() int {
		cmd := exec.Command(os.Args[0], "-test.run=^TestLockRefusesSecondProcess$")
		cmd.Env = append(os.Environ(), "ENGRAM_LOCK_CHILD="+path)
		err := cmd.Run()
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			return exit.ExitCode()
		}
		if err != nil {
			t.Fatal(err)
		}
		return 0
	}
	l, err := lockDir(path)
	if err != nil {
		t.Fatal(err)
	}
	if code := child(); code != 3 {
		t.Fatalf("child exit %d while lock is held, want 3 (refused)", code)
	}
	unlockDir(l)
	if code := child(); code != 0 {
		t.Fatalf("child exit %d after release, want 0", code)
	}
}
