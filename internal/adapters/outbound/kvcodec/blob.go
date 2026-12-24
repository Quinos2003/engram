// Package kvcodec turns KV segments into bytes and back. Every codec writes
// the same container and differs only in how it packs the tensors.
//
// Blob layout, all integers little endian:
//
//	magic            4 bytes  "EGKV"
//	format version   1 byte   1
//	codec name       1 byte length, then the name
//	model            2 byte length, then the string
//	revision         2 byte length, then the string
//	tokenizer        2 byte length, then the string
//	prefix           2 byte length, then the string
//	dtype            2 byte length, then the string
//	positions        2 byte length, then the string
//	layers           uint32
//	kv heads         uint32
//	head dim         uint32
//	tokens           uint32
//	base position    int64
//	body length      uint64
//	body             codec specific
//	checksum         uint32   CRC-32C of every byte before it
//
// The body holds the tensors layer by layer, keys then values, each in the
// domain layout [head][token][dim].
package kvcodec

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"math"

	"github.com/Quinos2003/engram/internal/core/domain"
)

const (
	magic         = "EGKV"
	formatVersion = 1
	maxNameLen    = 32
	maxStringLen  = math.MaxUint16
	trailerLen    = 4
	// minBlobLen is a blob with a one-byte name, empty strings and no body.
	minBlobLen = 4 + 1 + 1 + 1 + 6*2 + 4*4 + 8 + 8 + trailerLen

	// DefaultMaxElements is the largest segment a codec accepts unless told
	// otherwise, counted in float32 values over all layers. It is 1 GiB of
	// decoded tensors.
	DefaultMaxElements = 1 << 28
)

// ErrWrongCodec is returned by Decode, together with domain.ErrCorrupt, when
// a sound blob was written by a different codec.
var ErrWrongCodec = errors.New("kvcodec: blob was written by a different codec")

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// header is the decoded fixed part of a blob.
type header struct {
	fp      domain.Fingerprint
	tokens  int
	basePos int
	perTen  int // float32 values in one tensor: heads*tokens*dim
	tensors int // layers*2
}

func corrupt(format string, args ...any) error {
	return fmt.Errorf("%w: %s", domain.ErrCorrupt, fmt.Sprintf(format, args...))
}

// shape checks a segment's sizes and returns the values per tensor and the
// number of tensors. Every dimension must be at least one, and the total must
// fit under max.
func shape(layers, heads, dim, tokens, max uint64) (perTen, tensors int, ok bool) {
	if layers == 0 || heads == 0 || dim == 0 || tokens == 0 {
		return 0, 0, false
	}
	n := uint64(1)
	for _, f := range []uint64{heads, dim, tokens, 2, layers} {
		if f > max || n > max/f {
			return 0, 0, false
		}
		n *= f
	}
	return int(heads * dim * tokens), int(layers * 2), true
}

// fpStrings lists the fingerprint's strings in header order.
func fpStrings(f domain.Fingerprint) [6]string {
	return [6]string{f.Model, f.Revision, f.Tokenizer, f.Prefix, f.DType, f.Positions}
}

// describe validates a segment and returns its header.
func describe(seg domain.Segment, max uint64) (header, error) {
	var h header
	if err := seg.Validate(); err != nil {
		return h, err
	}
	f := seg.Fingerprint
	perTen, tensors, ok := shape(uint64(f.Layers), uint64(f.KVHeads), uint64(f.HeadDim), uint64(seg.Tokens), max)
	if !ok || uint64(f.Layers) > math.MaxUint32 || uint64(f.KVHeads) > math.MaxUint32 ||
		uint64(f.HeadDim) > math.MaxUint32 || uint64(seg.Tokens) > math.MaxUint32 {
		return h, fmt.Errorf("kvcodec: segment of %d layers, %d heads, %d dims and %d tokens is over the limit of %d values",
			f.Layers, f.KVHeads, f.HeadDim, seg.Tokens, max)
	}
	for _, s := range fpStrings(f) {
		if len(s) > maxStringLen {
			return h, fmt.Errorf("kvcodec: fingerprint string of %d bytes is too long", len(s))
		}
	}
	return header{fp: f, tokens: seg.Tokens, basePos: seg.BasePos, perTen: perTen, tensors: tensors}, nil
}

// appendHeader writes the header with a zero body length. finish fills the
// length in.
func appendHeader(dst []byte, name string, h header) []byte {
	f := h.fp
	dst = append(dst, magic...)
	dst = append(dst, formatVersion, byte(len(name)))
	dst = append(dst, name...)
	for _, s := range fpStrings(f) {
		dst = binary.LittleEndian.AppendUint16(dst, uint16(len(s)))
		dst = append(dst, s...)
	}
	dst = binary.LittleEndian.AppendUint32(dst, uint32(f.Layers))
	dst = binary.LittleEndian.AppendUint32(dst, uint32(f.KVHeads))
	dst = binary.LittleEndian.AppendUint32(dst, uint32(f.HeadDim))
	dst = binary.LittleEndian.AppendUint32(dst, uint32(h.tokens))
	dst = binary.LittleEndian.AppendUint64(dst, uint64(int64(h.basePos)))
	return binary.LittleEndian.AppendUint64(dst, 0)
}

// headerLen is the size of the header for a codec name and fingerprint.
func headerLen(name string, f domain.Fingerprint) int {
	n := minBlobLen - 1 - trailerLen + len(name)
	for _, s := range fpStrings(f) {
		n += len(s)
	}
	return n
}

// finish writes the body length into a blob whose body starts at bodyStart
// and appends the checksum.
func finish(blob []byte, bodyStart int) []byte {
	binary.LittleEndian.PutUint64(blob[bodyStart-8:], uint64(len(blob)-bodyStart))
	return binary.LittleEndian.AppendUint32(blob, crc32.Checksum(blob, castagnoli))
}

// open checks the container and returns the header and the body. It verifies
// the checksum before it trusts any field, and bounds every size by max and
// by the length of the blob before the caller allocates from it.
func open(blob []byte, name string, max uint64) (header, []byte, error) {
	var h header
	if len(blob) < minBlobLen {
		return h, nil, corrupt("blob of %d bytes is too short", len(blob))
	}
	if string(blob[:4]) != magic {
		return h, nil, corrupt("bad magic")
	}
	if blob[4] != formatVersion {
		return h, nil, corrupt("unknown format version %d", blob[4])
	}
	end := len(blob) - trailerLen
	if crc32.Checksum(blob[:end], castagnoli) != binary.LittleEndian.Uint32(blob[end:]) {
		return h, nil, corrupt("checksum mismatch")
	}

	r := reader{b: blob[:end], off: 5}
	got := r.str(1)
	if r.bad || len(got) == 0 || len(got) > maxNameLen {
		return h, nil, corrupt("bad codec name")
	}
	if got != name {
		return h, nil, fmt.Errorf("%w: %w: blob is %q, codec is %q", domain.ErrCorrupt, ErrWrongCodec, got, name)
	}
	h.fp.Model = r.str(2)
	h.fp.Revision = r.str(2)
	h.fp.Tokenizer = r.str(2)
	h.fp.Prefix = r.str(2)
	h.fp.DType = r.str(2)
	h.fp.Positions = r.str(2)
	layers, heads, dim, tokens := r.u32(), r.u32(), r.u32(), r.u32()
	basePos := int64(r.u64())
	bodyLen := r.u64()
	if r.bad {
		return h, nil, corrupt("header runs past the end")
	}
	if bodyLen != uint64(len(r.b)-r.off) {
		return h, nil, corrupt("body length %d does not match the %d bytes present", bodyLen, len(r.b)-r.off)
	}
	if max > math.MaxInt32 && math.MaxInt == math.MaxInt32 {
		max = math.MaxInt32
	}
	perTen, tensors, ok := shape(uint64(layers), uint64(heads), uint64(dim), uint64(tokens), max)
	if !ok {
		return h, nil, corrupt("segment of %d layers, %d heads, %d dims and %d tokens is empty or over the limit of %d values",
			layers, heads, dim, tokens, max)
	}
	if int64(int(basePos)) != basePos {
		return h, nil, corrupt("base position %d does not fit", basePos)
	}
	h.fp.Layers, h.fp.KVHeads, h.fp.HeadDim = int(layers), int(heads), int(dim)
	if err := h.fp.Validate(); err != nil {
		return h, nil, corrupt("%v", err)
	}
	h.tokens, h.basePos = int(tokens), int(basePos)
	h.perTen, h.tensors = perTen, tensors
	return h, r.b[r.off:], nil
}

// reader reads header fields and remembers if any ran past the end.
type reader struct {
	b   []byte
	off int
	bad bool
}

func (r *reader) take(n int) []byte {
	if r.bad || n > len(r.b)-r.off {
		r.bad = true
		return nil
	}
	p := r.b[r.off : r.off+n]
	r.off += n
	return p
}

// str reads a string with a length prefix of 1 or 2 bytes.
func (r *reader) str(prefix int) string {
	p := r.take(prefix)
	if p == nil {
		return ""
	}
	n := int(p[0])
	if prefix == 2 {
		n = int(binary.LittleEndian.Uint16(p))
	}
	return string(r.take(n))
}

func (r *reader) u32() uint32 {
	if p := r.take(4); p != nil {
		return binary.LittleEndian.Uint32(p)
	}
	return 0
}

func (r *reader) u64() uint64 {
	if p := r.take(8); p != nil {
		return binary.LittleEndian.Uint64(p)
	}
	return 0
}

// newLayers allocates the tensors of a segment as one block and slices it
// into layers. Each slice is capped so an append cannot run into its
// neighbour.
func newLayers(h header) []domain.LayerKV {
	n := h.perTen
	all := make([]float32, n*h.tensors)
	layers := make([]domain.LayerKV, h.tensors/2)
	for i := range layers {
		k := all[2*i*n:]
		layers[i] = domain.LayerKV{K: k[:n:n], V: k[n : 2*n : 2*n]}
	}
	return layers
}

// tensor returns tensor i of a segment in body order: keys then values of
// each layer.
func tensor(layers []domain.LayerKV, i int) []float32 {
	if i&1 == 0 {
		return layers[i/2].K
	}
	return layers[i/2].V
}
