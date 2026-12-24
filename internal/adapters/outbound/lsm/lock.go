package lsm

import "errors"

// ErrLocked means another open store already holds the directory.
var ErrLocked = errors.New("lsm: directory is locked by another store")

const lockName = "LOCK"
