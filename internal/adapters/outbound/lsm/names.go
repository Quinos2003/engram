package lsm

import (
	"fmt"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	manifestName = "MANIFEST"
	tmpSuffix    = ".tmp"
	walSuffix    = ".wal"
	tableSuffix  = ".sst"
)

func walPath(dir string, num uint64) string {
	return filepath.Join(dir, fmt.Sprintf("%06d%s", num, walSuffix))
}

func tablePath(dir string, num uint64) string {
	return filepath.Join(dir, fmt.Sprintf("%06d%s", num, tableSuffix))
}

// parseFileName splits "000012.sst" into 12 and ".sst". ok is false for any
// name that is not a numbered WAL or table.
func parseFileName(name string) (num uint64, suffix string, ok bool) {
	for _, s := range []string{walSuffix, tableSuffix} {
		if base, found := strings.CutSuffix(name, s); found {
			n, err := strconv.ParseUint(base, 10, 64)
			if err != nil {
				return 0, "", false
			}
			return n, s, true
		}
	}
	return 0, "", false
}
