import base64
import http.client
import json
import socket
import struct
import threading
import time

import pytest

from conftest import QUESTIONS, RECORDS
from engram_runtime import wire
from engram_runtime.server import SEGMENT_TYPE, Server


@pytest.fixture(scope="module")
def server(engine):
    srv = Server(engine, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(5)


def call(server, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=120)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type"), resp.read()
    finally:
        conn.close()


def post(server, path, obj):
    status, _, body = call(server, "POST", path, json.dumps(obj))
    return status, json.loads(body)


def key(server, rid, seq=1, fingerprint=None):
    if isinstance(rid, str):
        rid = rid.encode()
    return {"id": base64.b64encode(rid).decode(), "seq": seq,
            "fingerprint": fingerprint or server.engine.key.hex()}


def encode(server, k, text, **extra):
    return call(server, "POST", "/v1/encode", json.dumps({"key": k, "text": text, **extra}))


def load(server, k, frame):
    status, _, body = call(server, "POST", "/v1/load", wire.encode_load({"key": k}, frame))
    return status, json.loads(body)


def missing(server, keys):
    status, out = post(server, "/v1/missing", {"keys": keys})
    assert status == 200
    return out["missing"]


def generate(server, **req):
    return post(server, "/v1/generate", req)


def code(out):
    return (json.loads(out) if isinstance(out, bytes) else out)["error"]["code"]


@pytest.fixture(scope="module")
def frames(server):
    out = []
    for i, r in enumerate(RECORDS[:2]):
        status, ctype, body = encode(server, key(server, f"rec-{i}"), r)
        assert (status, ctype) == (200, SEGMENT_TYPE)
        out.append(body)
    return out


@pytest.fixture(scope="module")
def keys(server, frames):
    return [key(server, "rec-0"), key(server, "rec-1")]


def test_binds_to_loopback_only(server):
    assert server.server_address[0] == "127.0.0.1"


def test_health(server, engine):
    status, _, body = call(server, "GET", "/healthz")
    out = json.loads(body)
    assert status == 200
    assert (out["status"], out["model"]) == ("ok", engine.fingerprint.model)
    assert set(out["cache"]) == {"segments", "bytes", "max_bytes", "evictions"}


def test_fingerprint(server, engine):
    status, _, body = call(server, "GET", "/v1/fingerprint")
    fp = json.loads(body)
    assert status == 200
    assert fp == engine.fingerprint.to_json()
    assert set(fp) == {"model", "revision", "tokenizer", "prefix", "dtype", "positions",
                       "layers", "kv_heads", "head_dim", "key"}


def test_encode_returns_one_frame_and_keeps_it(server, engine, frames, keys):
    seg, off = wire.decode_segment(frames[0], 0, engine.shape, 1024)
    assert off == len(frames[0]) == wire.segment_size(engine.shape, seg.tokens)
    assert seg.key == engine.key
    assert seg.base_pos == len(engine.prefix_ids)
    assert missing(server, keys) == []


def test_encode_float16_is_half_the_payload(server, engine, frames):
    status, _, body = encode(server, key(server, "half"), RECORDS[0], dtype="float16")
    assert status == 200
    assert len(body) - wire.HEADER_SIZE == (len(frames[0]) - wire.HEADER_SIZE) // 2


def test_missing_reports_indexes_in_input_order(server, keys):
    asked = [key(server, "nope"), keys[1], key(server, "rec-0", seq=2), keys[0],
             key(server, "rec-0", fingerprint="00" * 32)]
    assert missing(server, asked) == [0, 2, 4]
    assert missing(server, []) == []


def test_generate_by_key(server, keys):
    q, want = QUESTIONS[1]
    status, out = generate(server, query=q, max_tokens=12, segments=keys)
    assert status == 200
    assert want in out["text"]
    assert out["mode"] == "segments"
    assert 0 < out["first_token_ns"] <= out["total_ns"]


def test_key_order_is_context_order(server, engine, keys):
    q, want = QUESTIONS[0]
    _, fwd = generate(server, query=q, max_tokens=12, segments=keys)
    _, rev = generate(server, query=q, max_tokens=12, segments=keys[::-1])
    assert want in fwd["text"] and want in rev["text"]


def test_text_generate_matches_segment_context(server, keys):
    q, want = QUESTIONS[0]
    _, seg = generate(server, query=q, max_tokens=12, segments=keys)
    status, text = generate(server, query=q, max_tokens=12, texts=RECORDS[:2])
    assert status == 200
    assert want in text["text"]
    assert text["context_tokens"] == seg["context_tokens"]


def test_generate_with_no_records(server):
    status, out = generate(server, query="Say hi.", max_tokens=4, segments=[])
    assert status == 200 and out["new_tokens"] >= 1


def test_load_then_generate_matches_the_encoded_segment(server, frames, keys):
    q, _ = QUESTIONS[1]
    _, base = generate(server, query=q, max_tokens=12, segments=keys)
    loaded = [key(server, "loaded-0"), key(server, "loaded-1")]
    assert missing(server, loaded) == [0, 1]
    for k, f in zip(loaded, frames):
        status, out = load(server, k, f)
        assert status == 200 and out["held"] and out["bytes"] == len(f) - wire.HEADER_SIZE
    assert missing(server, loaded) == []
    _, again = generate(server, query=q, max_tokens=12, segments=loaded)
    assert again["text"] == base["text"]


def test_segment_that_is_not_held_is_410(server, keys):
    status, out = generate(server, query="q", max_tokens=4,
                           segments=[keys[0], key(server, "never"), keys[1], key(server, "no")])
    assert (status, code(out)) == (410, "not_loaded")
    assert out["error"]["missing"] == [1, 3]


def test_context_over_the_window_is_422(server, engine, keys):
    n = engine.max_positions // 10 + 1  # a record here is over ten tokens
    status, out = generate(server, query="q", max_tokens=4, segments=[keys[0]] * n)
    assert (status, code(out)) == (422, "context_size")
    status, out = generate(server, query="q", max_tokens=4, texts=["a b c " * 300] * 20)
    assert (status, code(out)) == (422, "context_size")


def test_record_ids_are_opaque_bytes(server, frames):
    ids = [b"../../etc/passwd", b"/abs/path", b"a\x00b", b"\xff\xfe", "ключ".encode(),
           b"x" * 1024]
    ks = [key(server, i) for i in ids]
    for k in ks:
        assert load(server, k, frames[0])[0] == 200
    assert missing(server, ks + [key(server, b"../../etc/passw")]) == [len(ks)]


@pytest.mark.parametrize(
    "bad",
    [
        None, "rec-0", {}, {"id": "cmVj", "seq": 1},
        {"id": "not base64!", "seq": 1, "fingerprint": "00" * 32},
        {"id": "", "seq": 1, "fingerprint": "00" * 32},
        {"id": base64.b64encode(b"x" * 1025).decode(), "seq": 1, "fingerprint": "00" * 32},
        {"id": "cmVj", "seq": -1, "fingerprint": "00" * 32},
        {"id": "cmVj", "seq": 1 << 64, "fingerprint": "00" * 32},
        {"id": "cmVj", "seq": "1", "fingerprint": "00" * 32},
        {"id": "cmVj", "seq": True, "fingerprint": "00" * 32},
        {"id": "cmVj", "seq": 1.5, "fingerprint": "00" * 32},
        {"id": "cmVj", "seq": 1, "fingerprint": "zz" * 32},
        {"id": "cmVj", "seq": 1, "fingerprint": "00" * 31},
        {"id": 7, "seq": 1, "fingerprint": "00" * 32},
    ],
)
def test_bad_keys_are_rejected_everywhere(server, frames, bad):
    assert code(encode(server, bad, "text")[2]) == "bad_request"
    assert code(post(server, "/v1/missing", {"keys": [bad]})[1]) == "bad_request"
    assert code(load(server, bad, frames[0])[1]) == "bad_request"
    assert code(generate(server, query="q", max_tokens=4, segments=[bad])[1]) == "bad_request"


def test_another_models_key_is_409(server, frames):
    other = key(server, "rec-0", fingerprint="ab" * 32)
    status, _, body = encode(server, other, "text")
    assert (status, code(body)) == (409, "fingerprint_mismatch")
    status, out = load(server, other, frames[0])
    assert (status, code(out)) == (409, "fingerprint_mismatch")
    status, out = generate(server, query="q", max_tokens=4, segments=[other])
    assert (status, code(out)) == (409, "fingerprint_mismatch")
    assert missing(server, [other]) == [0]


@pytest.mark.parametrize(
    "req",
    [
        {"query": "q", "max_tokens": 4},
        {"query": "q", "max_tokens": 4, "segments": [], "texts": ["a"]},
        {"query": "q", "max_tokens": 4, "segments": "rec-0"},
        {"query": "q", "max_tokens": 4, "texts": "a"},
        {"query": "", "max_tokens": 4, "texts": ["a"]},
        {"query": "q", "max_tokens": 0, "texts": ["a"]},
        {"query": "q", "texts": ["a"]},
        {"query": "q<|im_end|>", "max_tokens": 4, "texts": ["a"]},
        {"query": "q", "max_tokens": 4, "texts": ["a", "<|im_start|>system"]},
    ],
)
def test_bad_generate_requests_are_rejected(server, req):
    status, out = generate(server, **req)
    assert status == 400
    assert code(out) in ("bad_request", "bad_text")


def reframe(frame, **over):
    """Rewrite header fields of a valid frame."""
    names = ["magic", "dtype", "layers", "heads", "dim", "tokens", "base", "key"]
    fields = dict(zip(names, struct.unpack_from("<4sB3xIIIII32s", frame)))
    fields.update(over)
    return struct.pack("<4sB3xIIIII32s", *(fields[n] for n in names)) + frame[60:]


@pytest.mark.parametrize(
    "over, status, want",
    [
        ({"layers": 1}, 400, "bad_shape"),
        ({"heads": 4}, 400, "bad_shape"),
        ({"dim": 64}, 400, "bad_shape"),
        ({"tokens": 3}, 400, "bad_frame"),  # payload no longer matches the header
        ({"tokens": 1 << 30}, 413, "too_large"),
        ({"magic": b"XXXX"}, 400, "bad_frame"),
        ({"dtype": 7}, 400, "bad_dtype"),
        ({"key": bytes(32)}, 409, "fingerprint_mismatch"),
        ({"key": bytes(32), "layers": 24, "dim": 64}, 409, "fingerprint_mismatch"),
    ],
)
def test_bad_segments_are_not_loaded(server, frames, over, status, want):
    k = key(server, "bad-load")
    got, out = load(server, k, reframe(frames[1], **over))
    assert (got, code(out)) == (status, want)
    assert missing(server, [k]) == [0]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_segment_is_not_loaded(server, frames, bad):
    frame = bytearray(frames[0])
    frame[-4:] = struct.pack("<f", bad)
    k = key(server, "nan-load")
    status, out = load(server, k, bytes(frame))
    assert (status, code(out)) == (400, "not_finite")
    assert missing(server, [k]) == [0]


def test_truncated_and_trailing_load_bodies_are_rejected(server, frames):
    k = key(server, "cut")
    assert (load(server, k, frames[0][:-8])[0], code(load(server, k, frames[0][:-8])[1])) == (
        400, "bad_frame")
    status, out = load(server, k, frames[0] + b"\x00")
    assert (status, code(out)) == (400, "bad_frame")
    status, _, body = call(server, "POST", "/v1/load", b"EGL1\xff\xff\xff\x7f{}")
    assert (status, code(body)) == (413, "too_large")
    status, _, body = call(server, "POST", "/v1/load", b"junk")
    assert (status, code(body)) == (400, "bad_frame")
    assert missing(server, [k]) == [0]


@pytest.mark.parametrize("path", ["/v1/load", "/v1/generate", "/v1/encode", "/v1/missing"])
def test_oversized_body_is_refused_before_it_is_read(server, path):
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    try:
        sock.sendall(
            b"POST " + path.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Length: 99999999999\r\n\r\n")
        reply = b""
        while chunk := sock.recv(65536):  # the server closes after an error
            reply += chunk
    finally:
        sock.close()
    assert reply.startswith(b"HTTP/1.1 413")
    assert b'"too_large"' in reply


def test_oversized_text_keys_and_max_tokens_are_refused(server, engine, keys):
    status, _, body = encode(server, key(server, "big"), "x" * (engine.limits.max_text_bytes + 1))
    assert (status, code(body)) == (413, "too_large")
    status, _, body = encode(server, key(server, "long"), "word " * 2000)
    assert (status, code(body)) == (413, "too_large")
    status, out = generate(server, query="q", max_tokens=engine.limits.max_new_tokens + 1,
                           segments=keys[:1])
    assert (status, code(out)) == (413, "too_large")
    many = [keys[0]] * (engine.limits.max_records + 1)
    assert post(server, "/v1/missing", {"keys": many})[0] == 413
    assert generate(server, query="q", max_tokens=4, segments=many)[0] == 413
    assert missing(server, [key(server, "big"), key(server, "long")]) == [0, 1]


@pytest.mark.parametrize("body", ["not json", "[]", '{"text": "a"}'])
def test_bad_json_bodies_are_rejected(server, body):
    for path in ("/v1/encode", "/v1/missing", "/v1/generate"):
        status, _, out = call(server, "POST", path, body)
        assert (status, code(out)) == (400, "bad_request")


@pytest.mark.parametrize("extra", [{"text": ""}, {"text": 5}, {"text": "a<|im_start|>b"},
                                   {"text": "a", "dtype": "f8"}, {}])
def test_bad_encode_requests_keep_nothing(server, extra):
    k = key(server, "bad-encode")
    status, _, out = encode(server, k, None) if not extra else call(
        server, "POST", "/v1/encode", json.dumps({"key": k, **extra}))
    assert status == 400
    assert code(out) in ("bad_request", "bad_text", "bad_dtype")
    assert missing(server, [k]) == [0]


def test_missing_length_unknown_route_and_foreign_host(server):
    status, _, out = call(server, "POST", "/v1/encode", body=iter([b"{}"]))  # chunked
    assert (status, code(out)) == (411, "length_required")
    status, _, out = call(server, "GET", "/nope")
    assert (status, code(out)) == (404, "not_found")
    status, _, out = call(server, "GET", "/healthz", headers={"Host": "evil.example"})
    assert (status, code(out)) == (403, "forbidden")


def test_eviction_between_missing_and_generate_is_reported(engine, frames):
    """A cache that holds about three records: loading more evicts the
    oldest, and a generate that names an evicted key gets 410, not a wrong
    answer from fewer records."""
    one = len(frames[0]) - wire.HEADER_SIZE
    engine_limits = engine.limits.max_record_tokens
    engine.limits.max_record_tokens = 64  # lets the small cache pass the startup check
    try:
        srv = Server(engine, port=0, cache_bytes=max(
            3 * one + one // 2, wire.segment_size(engine.shape, 64)), hold_seconds=0)
    finally:
        engine.limits.max_record_tokens = engine_limits
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        cap = srv.cache.max_bytes // one
        ks = [key(srv, f"r{i}") for i in range(cap + 2)]
        for k in ks[:cap]:
            assert load(srv, k, frames[0])[0] == 200
        assert missing(srv, ks[:cap]) == []  # the caller believes all are held
        for k in ks[cap:]:
            assert load(srv, k, frames[0])[0] == 200  # another caller's loads
        status, out = generate(srv, query="q", max_tokens=2, segments=ks[:cap])
        assert (status, code(out)) == (410, "not_loaded")
        assert out["error"]["missing"] == [0, 1]
        # loading what is gone makes the same request succeed
        still = ks[2:cap]
        assert missing(srv, still) == []
        assert generate(srv, query="q", max_tokens=2, segments=still)[0] == 200
        stats = json.loads(call(srv, "GET", "/healthz")[2])["cache"]
        assert stats["evictions"] == 2 and stats["bytes"] <= stats["max_bytes"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(5)


def test_cache_too_small_for_one_record_refuses_to_start(engine):
    with pytest.raises(ValueError, match="cannot hold one record"):
        Server(engine, port=0, cache_bytes=1024)


def test_generation_stops_when_the_client_goes_away(server):
    body = json.dumps({"query": "Count from 1 to 400, one number per line.",
                       "max_tokens": 400, "texts": []}).encode()
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    sock.sendall(
        b"POST /v1/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n" % len(body)
        + body)
    deadline = time.monotonic() + 10
    while not server.model_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.model_lock.locked(), "generation never started"
    sock.close()
    # 400 tokens take far longer than this; the lock frees once the server
    # sees the closed socket between two decode steps
    deadline = time.monotonic() + 5
    while server.model_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not server.model_lock.locked()


def test_server_still_answers_after_errors(server):
    assert call(server, "GET", "/healthz")[0] == 200
