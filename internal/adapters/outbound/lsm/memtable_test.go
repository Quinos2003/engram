package lsm

import (
	"reflect"
	"testing"
)

// drain reads an iterator to the end.
func drain(t *testing.T, it iterator) []entry {
	t.Helper()
	var out []entry
	for {
		e, ok, err := it.next()
		if err != nil {
			t.Fatal(err)
		}
		if !ok {
			return out
		}
		out = append(out, e)
	}
}

func TestMemtableGetAsOf(t *testing.T) {
	m := newMemtable()
	m.put(entry{id: "a", seq: 2, text: "a2"})
	m.put(entry{id: "b", seq: 3, text: "b3"})
	m.put(entry{id: "a", seq: 5, deleted: true})
	m.put(entry{id: "a", seq: 7, text: "a7"})

	cases := []struct {
		id   string
		asOf uint64
		seq  uint64 // 0 means not found
	}{
		{"a", 1, 0}, {"a", 2, 2}, {"a", 4, 2}, {"a", 5, 5}, {"a", 6, 5}, {"a", 7, 7}, {"a", 99, 7},
		{"b", 2, 0}, {"b", 3, 3}, {"c", 99, 0},
	}
	for _, c := range cases {
		e, ok := m.get(c.id, c.asOf)
		if ok != (c.seq != 0) || e.seq != c.seq {
			t.Errorf("get(%q, %d) = seq %d, found %v; want seq %d", c.id, c.asOf, e.seq, ok, c.seq)
		}
	}
	if e, _ := m.get("a", 5); !e.deleted {
		t.Error("tombstone lost its flag")
	}
	if m.count != 4 || m.bytes <= 0 {
		t.Errorf("count %d, bytes %d", m.count, m.bytes)
	}
}

func TestMemtableIteratesInKeyOrder(t *testing.T) {
	m := newMemtable()
	for _, e := range []entry{
		{id: "b", seq: 1, text: "b1"},
		{id: "a\x00", seq: 2, text: "x"},
		{id: "a", seq: 3, text: "a3"},
		{id: "b", seq: 4, deleted: true},
		{id: "\xff", seq: 5, text: "z"},
		{id: "a", seq: 6, text: "a6"},
	} {
		m.put(e)
	}
	got := drain(t, m.iter())
	want := []entry{
		{id: "a", seq: 6, text: "a6"},
		{id: "a", seq: 3, text: "a3"},
		{id: "a\x00", seq: 2, text: "x"},
		{id: "b", seq: 4, deleted: true},
		{id: "b", seq: 1, text: "b1"},
		{id: "\xff", seq: 5, text: "z"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v", got)
	}
	if len(drain(t, newMemtable().iter())) != 0 {
		t.Error("empty memtable yielded entries")
	}
}
