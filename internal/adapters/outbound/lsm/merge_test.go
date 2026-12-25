package lsm

import (
	"errors"
	"reflect"
	"testing"

	"github.com/Quinos2003/engram/internal/core/domain"
)

func TestMergeIterOrdersAcrossSources(t *testing.T) {
	a := []entry{{id: "a", seq: 9, text: "a9"}, {id: "a", seq: 2, text: "a2"}, {id: "c", seq: 4, text: "c4"}}
	b := []entry{{id: "a", seq: 5, deleted: true}, {id: "b", seq: 1, text: "b1"}}
	c := []entry{{id: "b", seq: 7, text: "b7"}, {id: "d", seq: 3, text: "d3"}}
	got := drain(t, newMergeIter(&sliceIter{es: a}, &sliceIter{}, &sliceIter{es: b}, &sliceIter{es: c}))
	want := append(append(append([]entry(nil), a...), b...), c...)
	sortEntries(want)
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v", got)
	}
	if len(drain(t, newMergeIter())) != 0 {
		t.Error("merge of nothing yielded entries")
	}
}

func TestMergeIterRejectsDuplicateKey(t *testing.T) {
	a := []entry{{id: "a", seq: 1, text: "x"}}
	b := []entry{{id: "a", seq: 1, text: "y"}}
	_, _, err := newMergeIter(&sliceIter{es: a}, &sliceIter{es: b}).next()
	if !errors.Is(err, domain.ErrCorrupt) {
		t.Fatalf("got %v", err)
	}
}
