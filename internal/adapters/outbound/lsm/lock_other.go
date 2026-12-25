//go:build !unix

package lsm

import (
	"errors"
	"os"
)

func lockDir(string) (*os.File, error) {
	return nil, errors.New("lsm: directory locking is only implemented for unix")
}

func unlockDir(f *os.File) error { return f.Close() }
