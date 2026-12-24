package kvcodec

import (
	"github.com/Quinos2003/engram/internal/core/domain"
	"github.com/Quinos2003/engram/internal/core/ports"
)

// packer packs tensors into a blob body and back. It is the part that
// differs between codecs.
type packer interface {
	// size is the body size if it is known up front, or an estimate.
	size(h header) int
	// pack appends the body for the segment's layers. It fails if the
	// codec cannot hold the values.
	pack(dst []byte, h header, layers []domain.LayerKV) ([]byte, error)
	// unpack fills layers from a body. It must check the body against the
	// header before trusting any length in it.
	unpack(body []byte, h header, layers []domain.LayerKV) error
	// bytesPerValue is the least number of body bytes per float32 value.
	// Decode uses it to refuse a body too small for the header's sizes
	// before it allocates the tensors.
	bytesPerValue() int
}

// Codec is a ports.Codec made of the shared container and one packer.
type Codec struct {
	name string
	p    packer
	max  uint64
}

var _ ports.Codec = (*Codec)(nil)

// Option changes how a codec is built.
type Option func(*Codec)

// WithMaxElements sets the largest segment the codec encodes or decodes,
// counted in float32 values over all layers.
func WithMaxElements(n int) Option {
	return func(c *Codec) {
		if n > 0 {
			c.max = uint64(n)
		}
	}
}

func newCodec(name string, p packer, opts []Option) *Codec {
	c := &Codec{name: name, p: p, max: DefaultMaxElements}
	for _, o := range opts {
		o(c)
	}
	return c
}

// Name is written into every blob. Decode refuses a blob with another name.
//
// The name is not part of domain.SegmentKey, so a segment store holds one
// blob per record version and model whatever codec wrote it. Use one codec
// per store directory.
func (c *Codec) Name() string { return c.name }

// Encode returns the blob for a segment. It fails if the segment is not
// valid, is larger than the codec's limit, or holds values the codec cannot
// store (see F16).
func (c *Codec) Encode(seg domain.Segment) ([]byte, error) {
	h, err := describe(seg, c.max)
	if err != nil {
		return nil, err
	}
	hl := headerLen(c.name, h.fp)
	out := make([]byte, 0, hl+c.p.size(h)+trailerLen)
	out = appendHeader(out, c.name, h)
	out, err = c.p.pack(out, h, seg.Layers)
	if err != nil {
		return nil, err
	}
	return finish(out, hl), nil
}

// Decode returns the segment in a blob. The segment always passes Validate.
// Any failure wraps domain.ErrCorrupt. It does not panic on arbitrary input, and it does not
// allocate more than a small multiple of the blob's own size.
func (c *Codec) Decode(blob []byte) (domain.Segment, error) {
	h, body, err := open(blob, c.name, c.max)
	if err != nil {
		return domain.Segment{}, err
	}
	// The tensors are only allocated once the body is known to be large
	// enough to fill them.
	if uint64(len(body)) < uint64(h.perTen)*uint64(h.tensors)*uint64(c.p.bytesPerValue()) {
		return domain.Segment{}, corrupt("body of %d bytes is too small for the segment", len(body))
	}
	layers := newLayers(h)
	if err := c.p.unpack(body, h, layers); err != nil {
		return domain.Segment{}, err
	}
	seg := domain.Segment{Fingerprint: h.fp, Tokens: h.tokens, BasePos: h.basePos, Layers: layers}
	if err := seg.Validate(); err != nil {
		return domain.Segment{}, corrupt("%v", err)
	}
	return seg, nil
}
