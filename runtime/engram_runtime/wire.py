"""Binary framing for KV segments and load requests.

All integers are little-endian. See runtime/README.md for the layout.
"""

from __future__ import annotations

import json
import struct
import sys
from dataclasses import dataclass

import torch

if sys.byteorder != "little":  # tensors are written as raw little-endian bytes
    raise ImportError("engram_runtime needs a little-endian machine")

SEGMENT_MAGIC = b"EGS1"
LOAD_MAGIC = b"EGL1"

DTYPE_F32 = 1
DTYPE_F16 = 2
_DTYPES = {DTYPE_F32: (torch.float32, 4), DTYPE_F16: (torch.float16, 2)}

# magic, dtype, 3 pad bytes, layers, kv_heads, head_dim, tokens, base_pos, key
_HEADER = struct.Struct("<4sB3xIIIII32s")
HEADER_SIZE = _HEADER.size  # 60
KEY_SIZE = 32


class WireError(ValueError):
    """A frame is malformed. `code` is the error code sent to the client."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Segment:
    key: bytes  # raw 32-byte fingerprint key
    tokens: int
    base_pos: int
    keys: list[torch.Tensor]  # per layer, float32 [kv_heads, tokens, head_dim]
    values: list[torch.Tensor]


@dataclass
class Shape:
    layers: int
    kv_heads: int
    head_dim: int


def segment_size(shape: Shape, tokens: int, dtype: int = DTYPE_F32) -> int:
    """Bytes one segment frame takes on the wire."""
    width = _DTYPES[dtype][1]
    return HEADER_SIZE + shape.layers * 2 * shape.kv_heads * tokens * shape.head_dim * width


def encode_segment(seg: Segment, dtype: int = DTYPE_F32) -> bytes:
    if dtype not in _DTYPES:
        raise WireError("bad_dtype", f"unknown dtype code {dtype}")
    tdtype, _ = _DTYPES[dtype]
    k0 = seg.keys[0]
    out = bytearray(
        _HEADER.pack(
            SEGMENT_MAGIC, dtype, len(seg.keys), k0.shape[0], k0.shape[2],
            seg.tokens, seg.base_pos, seg.key,
        )
    )
    for k, v in zip(seg.keys, seg.values):
        for t in (k, v):
            t = t.to(tdtype).contiguous()
            if not torch.isfinite(t).all():
                raise WireError("not_finite", "segment does not fit the wire dtype")
            out += t.numpy().tobytes()
    return bytes(out)


def decode_segment(buf, offset: int, shape: Shape, max_tokens: int,
                   key: bytes | None = None,
                   base_pos: int | None = None) -> tuple[Segment, int]:
    """Read one segment frame from buf at offset. Returns it and the new offset.

    The header is checked before any payload is touched, so a frame cannot
    make the reader allocate more than it holds. With `key`, a frame carrying
    another fingerprint key is refused first: a segment from another model
    is a fingerprint mismatch whatever its shape. With `base_pos`, a frame
    encoded at any other position is refused: it would be moved by the wrong
    amount at read time.
    """
    view = memoryview(buf)
    if len(view) - offset < HEADER_SIZE:
        raise WireError("bad_frame", "segment header is cut short")
    magic, dtype, layers, heads, dim, tokens, base, k = _HEADER.unpack_from(view, offset)
    if magic != SEGMENT_MAGIC:
        raise WireError("bad_frame", "segment magic is wrong")
    if dtype not in _DTYPES:
        raise WireError("bad_dtype", f"unknown dtype code {dtype}")
    if key is not None and bytes(k) != key:
        raise WireError("fingerprint_mismatch", "segment was built by a different model")
    if (layers, heads, dim) != (shape.layers, shape.kv_heads, shape.head_dim):
        raise WireError(
            "bad_shape",
            f"segment is {layers} layers x {heads} heads x {dim} dims, "
            f"model is {shape.layers} x {shape.kv_heads} x {shape.head_dim}",
        )
    if tokens == 0:
        raise WireError("bad_shape", "segment has no tokens")
    if tokens > max_tokens:
        raise WireError("too_large", f"segment has {tokens} tokens, limit is {max_tokens}")
    if base_pos is not None and base != base_pos:
        raise WireError(
            "bad_base_pos", f"segment was encoded at position {base}, expected {base_pos}")
    tdtype, width = _DTYPES[dtype]
    n = heads * tokens * dim
    need = layers * 2 * n * width
    offset += HEADER_SIZE
    if len(view) - offset < need:
        raise WireError("bad_frame", "segment payload is cut short")
    if view.readonly:  # torch wants a writable buffer; copy this frame only
        view = memoryview(bytearray(view[offset:offset + need]))
        end, offset = offset + need, 0
    else:
        end = offset + need
    keys, values = [], []
    for _ in range(layers):
        pair = []
        for _ in range(2):
            t = torch.frombuffer(view, dtype=tdtype, count=n, offset=offset)
            offset += n * width
            if not torch.isfinite(t).all():
                raise WireError("not_finite", "segment holds NaN or infinity")
            pair.append(t.to(torch.float32).reshape(heads, tokens, dim))
        keys.append(pair[0])
        values.append(pair[1])
    return Segment(bytes(k), tokens, base, keys, values), end


_ENVELOPE = struct.Struct("<4sI")


def encode_load(header: dict, frame: bytes) -> bytes:
    """Build a load request: magic, header length, JSON header, one frame."""
    js = json.dumps(header).encode()
    return b"".join([_ENVELOPE.pack(LOAD_MAGIC, len(js)), js, frame])


def decode_load_header(buf, max_header: int) -> tuple[dict, int]:
    """Read the envelope and JSON header. Returns the header and the offset
    of the segment frame."""
    view = memoryview(buf)
    if len(view) < _ENVELOPE.size:
        raise WireError("bad_frame", "load envelope is cut short")
    magic, n = _ENVELOPE.unpack_from(view, 0)
    if magic != LOAD_MAGIC:
        raise WireError("bad_frame", "load magic is wrong")
    if n > max_header:
        raise WireError("too_large", f"load header is {n} bytes, limit is {max_header}")
    end = _ENVELOPE.size + n
    if len(view) < end:
        raise WireError("bad_frame", "load header is cut short")
    try:
        header = json.loads(bytes(view[_ENVELOPE.size:end]))
    except ValueError as e:
        raise WireError("bad_frame", f"load header is not JSON: {e}") from None
    if not isinstance(header, dict):
        raise WireError("bad_frame", "load header is not a JSON object")
    return header, end
