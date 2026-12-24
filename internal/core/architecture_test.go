package core_test

import (
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// The core may import the standard library and itself, nothing else.
func TestCoreImportsOnlyStdlibAndItself(t *testing.T) {
	const self = "github.com/Quinos2003/engram/internal/core/"
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") {
			return err
		}
		f, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.ImportsOnly)
		if err != nil {
			return err
		}
		for _, imp := range f.Imports {
			p, _ := strconv.Unquote(imp.Path.Value)
			first := strings.Split(p, "/")[0]
			if strings.HasPrefix(p, self) || !strings.Contains(first, ".") {
				continue
			}
			t.Errorf("%s imports %s", path, p)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
