package lsm

import "sort"

// iterator yields entries in key order: IDs ascending, and within an ID the
// newest sequence first. ok is false when there are no more.
type iterator interface {
	next() (e entry, ok bool, err error)
}

type version struct {
	seq     uint64
	deleted bool
	text    string
}

// memtable holds the versions that are in the WAL but not yet in a table.
// ids is kept sorted; each ID's versions are in ascending sequence order,
// which is the order they arrive in because sequences only grow.
type memtable struct {
	ids   []string
	vers  map[string][]version
	bytes int
	count int
}

func newMemtable() *memtable { return &memtable{vers: make(map[string][]version)} }

// versionOverhead is a rough per-version cost used for the flush threshold.
const versionOverhead = 32

func (m *memtable) put(e entry) {
	vs, ok := m.vers[e.id]
	if !ok {
		i := sort.SearchStrings(m.ids, e.id)
		m.ids = append(m.ids, "")
		copy(m.ids[i+1:], m.ids[i:])
		m.ids[i] = e.id
	}
	m.vers[e.id] = append(vs, version{seq: e.seq, deleted: e.deleted, text: e.text})
	m.bytes += len(e.id) + len(e.text) + versionOverhead
	m.count++
}

// get returns the newest version of id with seq <= asOf.
func (m *memtable) get(id string, asOf uint64) (entry, bool) {
	vs := m.vers[id]
	// First version with seq > asOf; the one before it is the answer.
	i := sort.Search(len(vs), func(i int) bool { return vs[i].seq > asOf })
	if i == 0 {
		return entry{}, false
	}
	v := vs[i-1]
	return entry{id: id, seq: v.seq, deleted: v.deleted, text: v.text}, true
}

func (m *memtable) iter() iterator { return &memIter{m: m} }

type memIter struct {
	m    *memtable
	i, j int // id index, and how many versions of that id were returned
}

func (it *memIter) next() (entry, bool, error) {
	for it.i < len(it.m.ids) {
		id := it.m.ids[it.i]
		vs := it.m.vers[id]
		if it.j < len(vs) {
			v := vs[len(vs)-1-it.j]
			it.j++
			return entry{id: id, seq: v.seq, deleted: v.deleted, text: v.text}, true, nil
		}
		it.i++
		it.j = 0
	}
	return entry{}, false, nil
}
