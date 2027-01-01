package main

import (
	"fmt"
	"io"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"
)

// isTerminal reports whether w is a terminal. A pipe, a file or a buffer is
// not.
func isTerminal(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}

// termSafe makes text safe to print on a terminal. Record text and model
// output are whatever someone wrote, and a terminal obeys the escape
// sequences in what it is shown: they can move the cursor, rewrite lines
// already printed, set the window title or change what a later paste
// contains. So every control character is replaced by a visible escape
// such as \x1b. Newline and tab are kept. The characters that reorder text
// on screen (bidirectional overrides and isolates) and bytes that are not
// UTF-8 are escaped too.
//
// It is applied only when the output is a terminal. Piped output and --json
// are exact.
func termSafe(s string) string {
	clean := true
	for i := 0; i < len(s) && clean; {
		r, size := utf8.DecodeRuneInString(s[i:])
		clean = !unsafeOnTerminal(r, size)
		i += size
	}
	if clean {
		return s
	}
	var b strings.Builder
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case r == utf8.RuneError && size == 1:
			fmt.Fprintf(&b, `\x%02x`, s[i])
		case !unsafeOnTerminal(r, size):
			b.WriteRune(r)
		case r < 0x80:
			fmt.Fprintf(&b, `\x%02x`, r)
		default:
			fmt.Fprintf(&b, `\u%04x`, r)
		}
		i += size
	}
	return b.String()
}

func unsafeOnTerminal(r rune, size int) bool {
	switch {
	case r == '\n' || r == '\t':
		return false
	case r == utf8.RuneError && size == 1:
		return true
	case unicode.IsControl(r): // C0, DEL and C1, which includes the 8-bit CSI
		return true
	case r >= 0x202a && r <= 0x202e, r >= 0x2066 && r <= 0x2069, r == 0x200e, r == 0x200f, r == 0x061c:
		return true
	}
	return false
}
