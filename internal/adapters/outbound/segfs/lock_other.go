//go:build !unix

package segfs

import (
	"errors"
	"os"
)

// lockFile is not implemented here. Opening a store fails, which is better
// than running without the lock.
func lockFile(path string) (*os.File, error) {
	return nil, errors.New("segfs: directory locking is not supported on this platform")
}
