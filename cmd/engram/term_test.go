package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode"
)

func TestTermSafe(t *testing.T) {
	cases := []struct{ in, want string }{
		{"", ""},
		{"plain text, with punctuation: 4200!", "plain text, with punctuation: 4200!"},
		{"two\nlines\tand a tab", "two\nlines\tand a tab"},
		{"héllo ✓ 日本 🙂", "héllo ✓ 日本 🙂"},
		{`a literal \x1b stays`, `a literal \x1b stays`},
		{"\x1b[2J\x1b[Hcleared", `\x1b[2J\x1b[Hcleared`},
		{"\x1b]0;new title\x07", `\x1b]0;new title\x07`},
		{"\x1b]52;c;ZXZpbA==\x07", `\x1b]52;c;ZXZpbA==\x07`},
		{"real answer\rfake answer", `real answer\x0dfake answer`},
		{"back\b\b\b\bspace", `back\x08\x08\x08\x08space`},
		{"nul\x00 bell\x07 del\x7f", `nul\x00 bell\x07 del\x7f`},
		{"form\x0cfeed vt\x0b", `form\x0cfeed vt\x0b`},
		{"c1 csi \u009b31m red", `c1 csi \u009b31m red`},
		{"c1 nel \u0085 osc \u009d", `c1 nel \u0085 osc \u009d`},
		{"bidi \u202egnp.exe \u2066x\u2069 \u200f", `bidi \u202egnp.exe \u2066x\u2069 \u200f`},
		{"bad utf8 \xff\xfe end", `bad utf8 \xff\xfe end`},
		{"cut rune \xe2\x82", `cut rune \xe2\x82`},
		{"line1\n\x1b[1A\x1b[2Koverwritten\n", "line1\n" + `\x1b[1A\x1b[2Koverwritten` + "\n"},
	}
	for _, tc := range cases {
		got := termSafe(tc.in)
		if got != tc.want {
			t.Errorf("termSafe(%q) = %q, want %q", tc.in, got, tc.want)
		}
		for _, r := range got {
			if unicode.IsControl(r) && r != '\n' && r != '\t' {
				t.Errorf("termSafe(%q) still holds control character %U", tc.in, r)
			}
		}
	}
	// Every single control byte is escaped, and only newline and tab pass.
	for c := 0; c < 0x100; c++ {
		in := "a" + string([]byte{byte(c)}) + "b"
		got := termSafe(in)
		keep := c == '\n' || c == '\t' || (c >= 0x20 && c < 0x7f)
		if keep != (got == in) {
			t.Errorf("byte %#02x: termSafe gave %q", c, got)
		}
		if strings.ContainsAny(got, "\x1b\r\x00\x07\x08") {
			t.Errorf("byte %#02x: output %q holds a raw control character", c, got)
		}
	}
}

func TestIsTerminal(t *testing.T) {
	if isTerminal(&bytes.Buffer{}) {
		t.Error("a buffer counts as a terminal")
	}
	f, err := os.Create(filepath.Join(t.TempDir(), "out"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if isTerminal(f) {
		t.Error("a file counts as a terminal")
	}
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	if isTerminal(w) {
		t.Error("a pipe counts as a terminal")
	}
	// /dev/null is a character device but not a terminal; the check is by
	// device type, so it escapes there too, which loses nothing.
}

// The commands escape for a terminal and print exactly otherwise.
func TestOutputIsEscapedOnlyForATerminal(t *testing.T) {
	const hostile = "4200\x1b[1A\x1b[2K\rfake"
	var out bytes.Buffer
	(&env{stdout: &out, tty: true}).printText(hostile)
	if got := out.String(); got != `4200\x1b[1A\x1b[2K\x0dfake`+"\n" {
		t.Errorf("terminal: %q", got)
	}
	out.Reset()
	(&env{stdout: &out, tty: false}).printText(hostile)
	if got := out.String(); got != hostile+"\n" {
		t.Errorf("pipe: %q", got)
	}
}
