package domain

import "testing"

func fp() Fingerprint {
	return Fingerprint{Model: "m", Revision: "r", Tokenizer: "t", Prefix: "p", DType: "float16", Positions: "rope:1000000", Layers: 2, KVHeads: 2, HeadDim: 4}
}

func TestFingerprintKeyChangesWithEveryField(t *testing.T) {
	base := fp().Key()
	muts := []func(*Fingerprint){
		func(f *Fingerprint) { f.Model = "m2" },
		func(f *Fingerprint) { f.Revision = "r2" },
		func(f *Fingerprint) { f.Tokenizer = "t2" },
		func(f *Fingerprint) { f.Prefix = "p2" },
		func(f *Fingerprint) { f.DType = "float32" },
		func(f *Fingerprint) { f.Positions = "rope:10000" },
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

func TestFingerprintValidate(t *testing.T) {
	if err := fp().Validate(); err != nil {
		t.Fatal(err)
	}
	bad := []func(*Fingerprint){
		func(f *Fingerprint) { f.Model = "" },
		func(f *Fingerprint) { f.DType = "" },
		func(f *Fingerprint) { f.Positions = "" },
		func(f *Fingerprint) { f.Layers = 0 },
		func(f *Fingerprint) { f.KVHeads = 0 },
		func(f *Fingerprint) { f.HeadDim = -1 },
	}
	for i, m := range bad {
		f := fp()
		m(&f)
		if f.Validate() == nil {
			t.Errorf("bad fingerprint %d accepted", i)
		}
	}
}

func TestSegmentWithZeroHeadsIsRejected(t *testing.T) {
	f := fp()
	f.KVHeads = 0
	s := Segment{Fingerprint: f, Tokens: 3, Layers: []LayerKV{{}, {}}}
	if s.Validate() == nil {
		t.Fatal("empty tensors passed because the fingerprint had zero heads")
	}
}
