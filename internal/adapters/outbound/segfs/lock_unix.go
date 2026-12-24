//go:build unix

package segfs

import (
	"errors"
	"os"
	"syscall"
)

// lockFile takes an exclusive lock on path without waiting, creating the file
// if needed. The lock belongs to the returned file and is released when it is
// closed, or when the process dies. It returns ErrLocked if another open
// file, in this process or any other, holds the lock.
func lockFile(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o644)
	if err != nil {
		return nil, err
	}
	for {
		err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if !errors.Is(err, syscall.EINTR) {
			break
		}
	}
	if err != nil {
		f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, ErrLocked
		}
		return nil, err
	}
	return f, nil
}
