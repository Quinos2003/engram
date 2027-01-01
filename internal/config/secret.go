package config

import (
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"strings"
)

// Secret is a token. It prints as "[redacted]" through fmt, slog and JSON,
// so a Config can be logged whole. Reveal returns the value.
type Secret struct{ v string }

// NewSecret wraps a token.
func NewSecret(v string) Secret { return Secret{v} }

func (s Secret) Reveal() string { return s.v }
func (s Secret) IsSet() bool    { return s.v != "" }

const redacted = "[redacted]"

func (s Secret) String() string {
	if s.v == "" {
		return ""
	}
	return redacted
}
func (s Secret) GoString() string             { return s.String() }
func (s Secret) Format(f fmt.State, _ rune)   { fmt.Fprint(f, s.String()) }
func (s Secret) LogValue() slog.Value         { return slog.StringValue(s.String()) }
func (s Secret) MarshalText() ([]byte, error) { return []byte(s.String()), nil }
func (s Secret) MarshalJSON() ([]byte, error) { return []byte(`"` + s.String() + `"`), nil }

// MinTokenBytes is the shortest token accepted. `openssl rand -hex 32`
// gives 64.
const MinTokenBytes = 32

// checkToken refuses a token that is too short to be random or that could
// not travel in an HTTP header. The error never contains the token.
func checkToken(name, tok string) error {
	if len(tok) < MinTokenBytes {
		return fmt.Errorf("%s is %d characters; use at least %d random ones, for example from `openssl rand -hex 32`", name, len(tok), MinTokenBytes)
	}
	for i := 0; i < len(tok); i++ {
		if c := tok[i]; c <= ' ' || c >= 0x7f {
			return fmt.Errorf("%s holds a space, a control character or a non-ASCII character", name)
		}
	}
	return nil
}

// resolveToken returns the token from the variable or, failing that, from
// the file the _FILE variable names. It returns an unset Secret when
// neither is given. A token file must be readable by its owner only.
func resolveToken(name, value, file string) (Secret, error) {
	switch {
	case value != "" && file != "":
		return Secret{}, fmt.Errorf("%s and %s_FILE are both set; set one", name, name)
	case value != "":
		if err := checkToken(name, value); err != nil {
			return Secret{}, err
		}
		return Secret{value}, nil
	case file == "":
		return Secret{}, nil
	}
	info, err := os.Stat(file)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return Secret{}, fmt.Errorf("%s_FILE names %s, which does not exist", name, file)
		}
		return Secret{}, fmt.Errorf("%s_FILE: %w", name, err)
	}
	if !info.Mode().IsRegular() {
		return Secret{}, fmt.Errorf("%s_FILE names %s, which is not a regular file", name, file)
	}
	if perm := info.Mode().Perm(); perm&0o077 != 0 {
		return Secret{}, fmt.Errorf("%s_FILE names %s, which others can read (mode %04o); run `chmod 600 %s`", name, file, perm, file)
	}
	if info.Size() > 4096 {
		return Secret{}, fmt.Errorf("%s_FILE names %s, which is too large to be a token", name, file)
	}
	raw, err := os.ReadFile(file)
	if err != nil {
		return Secret{}, fmt.Errorf("%s_FILE: %w", name, err)
	}
	tok := strings.TrimSpace(string(raw))
	if err := checkToken(name+"_FILE ("+file+")", tok); err != nil {
		return Secret{}, err
	}
	return Secret{tok}, nil
}
