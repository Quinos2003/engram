package adapters_test

import (
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// An adapter may import the core and the standard library. It must not
// import another adapter, the composition root or the configuration: only
// internal/app and cmd put adapters together.
func TestAdaptersDoNotImportEachOther(t *testing.T) {
	const module = "github.com/Quinos2003/engram/"
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") {
			return err
		}
		parts := strings.Split(filepath.ToSlash(path), "/")
		if len(parts) < 3 {
			return nil // this file
		}
		own := module + "internal/adapters/" + parts[0] + "/" + parts[1]
		f, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.ImportsOnly)
		if err != nil {
			return err
		}
		for _, imp := range f.Imports {
			p, _ := strconv.Unquote(imp.Path.Value)
			if !strings.HasPrefix(p, module) || strings.HasPrefix(p, module+"internal/core/") || p == own || strings.HasPrefix(p, own+"/") {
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
