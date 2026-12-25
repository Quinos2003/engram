package lsm

import (
	"errors"
	"strings"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func TestEntryRoundTrip(t *testing.T) {
	cases := []entry{
		{id: "a", seq: 1, text: "hello"},
		{id: "a\x00b", seq: 2, deleted: true},
		{id: "\xff\xfe", seq: 1 << 60, text: strings.Repeat("x", 70_000)},
		{id: strings.Repeat("k", 300), seq: 3, text: "\x00"},
	}
	var buf []byte
	for _, e := range cases {
		buf = appendEntry(buf, e)
	}
	for _, want := range cases {
		r, n, ok := readRaw(buf)
		if !ok {
			t.Fatalf("entry %q did not decode", want.id)
		}
		if got := r.entry(); got != want {
			t.Fatalf("got %+v, want %+v", got.id, want.id)
		}
		buf = buf[n:]
	}
	if len(buf) != 0 {
		t.Fatalf("%d bytes left over", len(buf))
	}
}

func TestReadRawRejectsMalformed(t *testing.T) {
	good := appendEntry(nil, entry{id: "id", seq: 7, text: "text"})
	for cut := 0; cut < len(good); cut++ {
		if _, _, ok := readRaw(good[:cut]); ok {
			t.Errorf("accepted entry cut to %d of %d bytes", cut, len(good))
		}
	}
	emptyID := appendEntry(nil, entry{id: "", seq: 7, text: "t"})
	if _, _, ok := readRaw(emptyID); ok {
		t.Error("accepted an empty id")
	}
	zeroSeq := appendEntry(nil, entry{id: "a", seq: 0, text: "t"})
	if _, _, ok := readRaw(zeroSeq); ok {
		t.Error("accepted sequence zero")
	}
	badFlag := appendEntry(nil, entry{id: "a", seq: 1, text: "t"})
	badFlag[1+1+8] = 0x80
	if _, _, ok := readRaw(badFlag); ok {
		t.Error("accepted unknown flag bits")
	}
}

func TestKeyOrder(t *testing.T) {
	// Sorted: ids ascending by bytes, newest sequence first within an id.
	keys := []struct {
		id  string
		seq uint64
	}{{"\x00", 1}, {"a", 9}, {"a", 3}, {"a\x00", 5}, {"ab", 2}, {"b", 1}, {"\xff", 4}}
	for i := range keys {
		for j := range keys {
			got := keyLess(keys[i].id, keys[i].seq, keys[j].id, keys[j].seq)
			if got != (i < j) {
				t.Errorf("keyLess(%q/%d, %q/%d) = %v", keys[i].id, keys[i].seq, keys[j].id, keys[j].seq, got)
			}
		}
	}
}

func TestCorruptfWrapsErrCorrupt(t *testing.T) {
	if err := corruptf("block %d", 3); !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("%v does not wrap ErrCorrupt", err)
	}
}
