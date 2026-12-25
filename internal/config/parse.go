package config

import (
	"fmt"
	"strconv"
	"strings"
	"time"
)

// parser reads typed values out of the environment and collects every
// error, so one run reports all the bad variables.
type parser struct {
	env   map[string]string
	names map[string]bool
	errs  []error
}

// get returns the value of name and whether it is set and not empty.
func (p *parser) get(name string) (string, bool) {
	if p.names == nil {
		p.names = make(map[string]bool)
	}
	p.names[name] = true
	v, ok := p.env[name]
	return v, ok
}

func (p *parser) fail(name, value, want string) {
	p.errs = append(p.errs, fmt.Errorf("%s is %q; %s", name, value, want))
}

func (p *parser) str(name string, dst *string) {
	if v, ok := p.get(name); ok {
		*dst = v
	}
}

func (p *parser) boolean(name string, dst *bool) {
	v, ok := p.get(name)
	if !ok {
		return
	}
	switch strings.ToLower(v) {
	case "1", "true", "yes", "on":
		*dst = true
	case "0", "false", "no", "off":
		*dst = false
	default:
		p.fail(name, v, "use 1 or 0")
	}
}

func (p *parser) integer(name string, dst *int) {
	v, ok := p.get(name)
	if !ok {
		return
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		p.fail(name, v, "use a whole number")
		return
	}
	*dst = n
}

// duration takes Go duration syntax ("30s", "5m"). A bare number is
// refused: it would be read as nanoseconds, which nobody means.
func (p *parser) duration(name string, dst *time.Duration) {
	v, ok := p.get(name)
	if !ok {
		return
	}
	d, err := time.ParseDuration(v)
	if err != nil {
		p.fail(name, v, `use a duration with a unit, for example "30s" or "5m"`)
		return
	}
	*dst = d
}

// bytes takes a byte count: a whole number, optionally followed by K, M or
// G (powers of 1024), with an optional "iB" or "B" after that.
func (p *parser) bytes(name string, dst *int64) {
	v, ok := p.get(name)
	if !ok {
		return
	}
	n, err := parseBytes(v)
	if err != nil {
		p.fail(name, v, `use a byte count, for example "1048576", "64K" or "4MiB"`)
		return
	}
	*dst = n
}

func parseBytes(s string) (int64, error) {
	u := strings.ToUpper(strings.TrimSpace(s))
	u = strings.TrimSuffix(strings.TrimSuffix(u, "IB"), "B")
	shift := 0
	switch {
	case strings.HasSuffix(u, "K"):
		shift = 10
	case strings.HasSuffix(u, "M"):
		shift = 20
	case strings.HasSuffix(u, "G"):
		shift = 30
	}
	if shift > 0 {
		u = u[:len(u)-1]
	}
	n, err := strconv.ParseInt(strings.TrimSpace(u), 10, 64)
	if err != nil {
		return 0, err
	}
	if n < 0 || n > (1<<62)>>shift {
		return 0, fmt.Errorf("out of range")
	}
	return n << shift, nil
}

// token reads name, or the file name_FILE points at. Both names count as
// known.
func (p *parser) token(name string, dst *Secret) {
	value, _ := p.get(name)
	file, _ := p.get(name + "_FILE")
	s, err := resolveToken(name, value, file)
	if err != nil {
		p.errs = append(p.errs, err)
		return
	}
	*dst = s
}
