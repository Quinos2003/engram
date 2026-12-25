package lsm

// mergeIter merges iterators that are each in key order into one stream in
// key order. The sources never share a key, because a sequence is written
// once; seeing the same key twice means the files are wrong.
type mergeIter struct {
	srcs   []iterator
	heads  []entry
	live   []bool
	primed bool
}

func newMergeIter(srcs ...iterator) *mergeIter {
	return &mergeIter{srcs: srcs, heads: make([]entry, len(srcs)), live: make([]bool, len(srcs))}
}

func (m *mergeIter) advance(i int) error {
	e, ok, err := m.srcs[i].next()
	if err != nil {
		return err
	}
	m.heads[i], m.live[i] = e, ok
	return nil
}

func (m *mergeIter) next() (entry, bool, error) {
	if !m.primed {
		for i := range m.srcs {
			if err := m.advance(i); err != nil {
				return entry{}, false, err
			}
		}
		m.primed = true
	}
	best := -1
	for i, h := range m.heads {
		if !m.live[i] {
			continue
		}
		if best < 0 {
			best = i
			continue
		}
		b := m.heads[best]
		switch {
		case keyLess(h.id, h.seq, b.id, b.seq):
			best = i
		case !keyLess(b.id, b.seq, h.id, h.seq):
			return entry{}, false, corruptf("version %q/%d is stored twice", h.id, h.seq)
		}
	}
	if best < 0 {
		return entry{}, false, nil
	}
	e := m.heads[best]
	if err := m.advance(best); err != nil {
		return entry{}, false, err
	}
	return e, true, nil
}
