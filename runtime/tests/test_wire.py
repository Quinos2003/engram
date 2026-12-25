import struct

import pytest
import torch

from engram_runtime import wire

SHAPE = wire.Shape(layers=2, kv_heads=2, head_dim=4)
KEY = bytes(range(32))


def seg(tokens=3, base=5):
    g = torch.Generator().manual_seed(1)
    mk = lambda: torch.randn(SHAPE.kv_heads, tokens, SHAPE.head_dim, generator=g)  # noqa: E731
    return wire.Segment(KEY, tokens, base, [mk(), mk()], [mk(), mk()])


def test_segment_round_trip_float32_is_exact():
    s = seg()
    buf = wire.encode_segment(s)
    assert len(buf) == wire.segment_size(SHAPE, 3) == 60 + 2 * 2 * 2 * 3 * 4 * 4
    got, off = wire.decode_segment(buf, 0, SHAPE, 16)
    assert off == len(buf)
    assert (got.key, got.tokens, got.base_pos) == (KEY, 3, 5)
    for a, b in zip(got.keys + got.values, s.keys + s.values):
        assert torch.equal(a, b)


def test_segment_round_trip_float16_is_close_and_half_the_size():
    s = seg()
    buf = wire.encode_segment(s, wire.DTYPE_F16)
    assert len(buf) == wire.segment_size(SHAPE, 3, wire.DTYPE_F16) == 60 + 2 * 2 * 2 * 3 * 4 * 2
    got, _ = wire.decode_segment(buf, 0, SHAPE, 16)
    for a, b in zip(got.keys + got.values, s.keys + s.values):
        assert a.dtype == torch.float32
        assert torch.allclose(a, b, atol=2e-3)


def test_frames_decode_back_to_back_from_a_writable_buffer():
    a, b = seg(2, 1), seg(4, 9)
    buf = bytearray(wire.encode_segment(a) + wire.encode_segment(b))
    x, off = wire.decode_segment(buf, 0, SHAPE, 16)
    y, off = wire.decode_segment(buf, off, SHAPE, 16)
    assert off == len(buf)
    assert (x.tokens, y.tokens, y.base_pos) == (2, 4, 9)
    assert torch.equal(y.values[1], b.values[1])


def header(**over):
    f = dict(magic=b"EGS1", dtype=1, layers=2, heads=2, dim=4, tokens=3, base=5)
    f.update(over)
    return struct.pack("<4sB3xIIIII32s", f["magic"], f["dtype"], f["layers"], f["heads"],
                       f["dim"], f["tokens"], f["base"], KEY)


PAYLOAD = bytes(2 * 2 * 2 * 3 * 4 * 4)


@pytest.mark.parametrize(
    "buf, code",
    [
        (b"EGS1", "bad_frame"),
        (header(magic=b"NOPE") + PAYLOAD, "bad_frame"),
        (header() + PAYLOAD[:-1], "bad_frame"),
        (header(dtype=9) + PAYLOAD, "bad_dtype"),
        (header(layers=3) + PAYLOAD, "bad_shape"),
        (header(heads=4) + PAYLOAD, "bad_shape"),
        (header(dim=8) + PAYLOAD, "bad_shape"),
        (header(tokens=0), "bad_shape"),
        (header(tokens=17) + PAYLOAD, "too_large"),
        # a huge token count must be refused from the header alone
        (header(tokens=0xFFFFFFFF), "too_large"),
    ],
)
def test_bad_frames_are_rejected(buf, code):
    with pytest.raises(wire.WireError) as e:
        wire.decode_segment(buf, 0, SHAPE, 16)
    assert e.value.code == code


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("where", [0, len(PAYLOAD) - 4])
def test_non_finite_values_are_rejected(bad, where):
    payload = bytearray(PAYLOAD)
    payload[where:where + 4] = struct.pack("<f", bad)
    with pytest.raises(wire.WireError) as e:
        wire.decode_segment(header() + bytes(payload), 0, SHAPE, 16)
    assert e.value.code == "not_finite"


def test_float16_overflow_is_not_written():
    s = seg()
    s.keys[0][0, 0, 0] = 1e6  # past the float16 range
    with pytest.raises(wire.WireError) as e:
        wire.encode_segment(s, wire.DTYPE_F16)
    assert e.value.code == "not_finite"


def test_load_envelope_round_trip():
    frame = wire.encode_segment(seg())
    buf = wire.encode_load({"key": {"seq": 4}}, frame)
    head, off = wire.decode_load_header(buf, 1024)
    assert head == {"key": {"seq": 4}}
    assert buf[off:] == frame


@pytest.mark.parametrize(
    "buf, code",
    [
        (b"EGL", "bad_frame"),
        (b"NOPE" + struct.pack("<I", 2) + b"{}", "bad_frame"),
        (b"EGL1" + struct.pack("<I", 5) + b"{}", "bad_frame"),
        (b"EGL1" + struct.pack("<I", 2) + b"{x", "bad_frame"),
        (b"EGL1" + struct.pack("<I", 2) + b"[]", "bad_frame"),
        (b"EGL1" + struct.pack("<I", 2000) + b"{}", "too_large"),
    ],
)
def test_bad_envelopes_are_rejected(buf, code):
    with pytest.raises(wire.WireError) as e:
        wire.decode_load_header(buf, 1024)
    assert e.value.code == code


def test_another_models_key_is_refused_before_its_shape():
    buf = header(layers=9) + PAYLOAD
    with pytest.raises(wire.WireError) as e:
        wire.decode_segment(buf, 0, SHAPE, 16, key=bytes(32))
    assert e.value.code == "fingerprint_mismatch"
    with pytest.raises(wire.WireError) as e:
        wire.decode_segment(buf, 0, SHAPE, 16, key=KEY)
    assert e.value.code == "bad_shape"


def test_frame_encoded_at_another_position_is_refused():
    buf = wire.encode_segment(seg(base=5))
    got, _ = wire.decode_segment(buf, 0, SHAPE, 16, base_pos=5)
    assert got.base_pos == 5
    for want in (4, 6, 0):
        with pytest.raises(wire.WireError) as e:
            wire.decode_segment(buf, 0, SHAPE, 16, base_pos=want)
        assert e.value.code == "bad_base_pos"
