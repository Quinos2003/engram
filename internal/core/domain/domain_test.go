package domain

import "testing"

func fp() Fingerprint {
	return Fingerprint{Model: "m", Revision: "r", Tokenizer: "t", Prefix: "p", Layers: 2, KVHeads: 2, HeadDim: 4}
}

func TestFingerprintKeyChangesWithEveryField(t *testing.T) {
	base := fp().Key()
	muts := []func(*Fingerprint){
		func(f *Fingerprint) { f.Model = "m2" },
		func(f *Fingerprint) { f.Revision = "r2" },
		func(f *Fingerprint) { f.Tokenizer = "t2" },
		func(f *Fingerprint) { f.Prefix = "p2" },
		func(f *Fingerprint) { f.Layers = 3 },
		func(f *Fingerprint) { f.KVHeads = 3 },
		func(f *Fingerprint) { f.HeadDim = 5 },
	}
	for i, m := range muts {
		f := fp()
		m(&f)
		if f.Key() == base {
			t.Errorf("mutation %d did not change the key", i)
		}
	}
}

func TestFingerprintKeyIsNotFooledByFieldBoundaries(t *testing.T) {
	a := Fingerprint{Model: "ab", Revision: "c"}
	b := Fingerprint{Model: "a", Revision: "bc"}
	if a.Key() == b.Key() {
		t.Fatal("moving a byte across a field boundary kept the key")
	}
}

func TestSegmentValidate(t *testing.T) {
	f := fp()
	n := f.KVHeads * 3 * f.HeadDim
	ok := Segment{Fingerprint: f, Tokens: 3, Layers: []LayerKV{
		{K: make([]float32, n), V: make([]float32, n)},
		{K: make([]float32, n), V: make([]float32, n)},
	}}
	if err := ok.Validate(); err != nil {
		t.Fatal(err)
	}
	short := ok
	short.Layers = ok.Layers[:1]
	if short.Validate() == nil {
		t.Error("missing layer accepted")
	}
	bad := ok
	bad.Layers = []LayerKV{ok.Layers[0], {K: make([]float32, n-1), V: make([]float32, n)}}
	if bad.Validate() == nil {
		t.Error("short tensor accepted")
	}
	empty := ok
	empty.Tokens = 0
	if empty.Validate() == nil {
		t.Error("zero tokens accepted")
	}
}
