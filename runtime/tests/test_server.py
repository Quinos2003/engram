import http.client
import json
import socket
import struct
import threading

import pytest

from conftest import QUESTIONS, RECORDS
from engram_runtime import wire
from engram_runtime.server import GENERATE_TYPE, SEGMENT_TYPE, Server


@pytest.fixture(scope="module")
def server(engine):
    srv = Server(engine, port=0, max_body=64 * 1024 * 1024)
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


def encode(server, text, **extra):
    return call(server, "POST", "/v1/encode", json.dumps({"text": text, **extra}))


def generate(server, header, frames=()):
    status, _, body = call(server, "POST", "/v1/generate", wire.encode_generate(header, frames))
    return status, json.loads(body)


def code(body):
    return json.loads(body)["error"]["code"] if isinstance(body, bytes) else body["error"]["code"]


@pytest.fixture(scope="module")
def frames(server):
    out = []
    for r in RECORDS[:2]:
        status, ctype, body = encode(server, r)
        assert (status, ctype) == (200, SEGMENT_TYPE)
        out.append(body)
    return out


def test_binds_to_loopback_only(server):
    assert server.server_address[0] == "127.0.0.1"


def test_health(server, engine):
    status, _, body = call(server, "GET", "/healthz")
    assert status == 200
    assert json.loads(body) == {"status": "ok", "model": engine.fingerprint.model}


def test_fingerprint(server, engine):
    status, _, body = call(server, "GET", "/v1/fingerprint")
    fp = json.loads(body)
    assert status == 200
    assert fp == engine.fingerprint.to_json()
    assert set(fp) == {"model", "revision", "tokenizer", "prefix", "layers", "kv_heads",
                       "head_dim", "key"}


def test_encode_returns_one_frame(server, engine, frames):
    seg, off = wire.decode_segment(frames[0], 0, engine.shape, 1024)
    assert off == len(frames[0]) == wire.segment_size(engine.shape, seg.tokens)
    assert seg.key == engine.key
    assert seg.base_pos == len(engine.prefix_ids)


def test_encode_float16_is_half_the_payload(server, engine, frames):
    status, _, body = encode(server, RECORDS[0], dtype="float16")
    assert status == 200
    assert len(body) - wire.HEADER_SIZE == (len(frames[0]) - wire.HEADER_SIZE) // 2


def test_encode_then_generate(server, frames):
    q, want = QUESTIONS[1]
    status, out = generate(server, {"query": q, "max_tokens": 12, "segments": 2}, frames)
    assert status == 200
    assert want in out["text"]
    assert out["mode"] == "segments"
    assert out["body_bytes"] > sum(len(f) for f in frames)
    assert 0 < out["first_token_ns"] <= out["total_ns"]


def test_text_generate_matches_segment_context(server, frames):
    q, want = QUESTIONS[0]
    _, seg = generate(server, {"query": q, "max_tokens": 12, "segments": 2}, frames)
    status, text = generate(server, {"query": q, "max_tokens": 12, "texts": RECORDS[:2]})
    assert status == 200
    assert want in text["text"]
    assert text["context_tokens"] == seg["context_tokens"]


def test_generate_with_no_records(server):
    status, out = generate(server, {"query": "Say hi.", "max_tokens": 4, "segments": 0})
    assert status == 200 and out["new_tokens"] >= 1


@pytest.mark.parametrize(
    "header",
    [
        {"query": "q", "max_tokens": 4},
        {"query": "q", "max_tokens": 4, "segments": 2, "texts": ["a"]},
    ],
)
def test_segments_and_texts_are_exclusive(server, frames, header):
    extra = frames if "segments" in header else ()
    status, out = generate(server, header, extra)
    assert (status, code(out)) == (400, "bad_request")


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
def test_bad_segments_are_rejected(server, frames, over, status, want):
    got, out = generate(server, {"query": "q", "max_tokens": 4, "segments": 2},
                        [frames[0], reframe(frames[1], **over)])
    assert (got, code(out)) == (status, want)


def test_nan_segment_is_rejected(server, frames):
    bad = bytearray(frames[0])
    bad[-4:] = struct.pack("<f", float("nan"))
    status, out = generate(server, {"query": "q", "max_tokens": 4, "segments": 1}, [bytes(bad)])
    assert (status, code(out)) == (400, "not_finite")


def test_truncated_and_trailing_bytes_are_rejected(server, frames):
    head = {"query": "q", "max_tokens": 4, "segments": 1}
    status, out = generate(server, head, [frames[0][:-8]])
    assert (status, code(out)) == (400, "bad_frame")
    status, out = generate(server, head, [frames[0] + b"\x00"])
    assert (status, code(out)) == (400, "bad_frame")
    status, out = generate(server, {**head, "segments": 2}, [frames[0]])
    assert (status, code(out)) == (400, "bad_frame")


def test_oversized_body_is_refused_before_it_is_read(server):
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    try:
        sock.sendall(
            b"POST /v1/generate HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Length: 99999999999\r\n\r\n")
        reply = sock.recv(65536)
    finally:
        sock.close()
    assert reply.startswith(b"HTTP/1.1 413")
    assert b'"too_large"' in reply


def test_oversized_text_and_max_tokens_are_refused(server, engine, frames):
    status, _, body = encode(server, "x" * (engine.limits.max_text_bytes + 1))
    assert (status, code(body)) == (413, "too_large")
    status, out = generate(
        server, {"query": "q", "max_tokens": engine.limits.max_new_tokens + 1, "segments": 1},
        frames[:1])
    assert (status, code(out)) == (413, "too_large")


@pytest.mark.parametrize("body", ["not json", "[]", '{"text": ""}', '{"text": 5}',
                                  '{"text": "a<|im_start|>b"}', '{"text": "a", "dtype": "f8"}'])
def test_bad_encode_requests_are_rejected(server, body):
    status, _, out = call(server, "POST", "/v1/encode", body)
    assert status == 400
    assert code(out) in ("bad_request", "bad_text", "bad_dtype")


def test_missing_length_unknown_route_and_foreign_host(server):
    status, _, out = call(server, "POST", "/v1/encode", body=iter([b"{}"]))  # chunked
    assert (status, code(out)) == (411, "length_required")
    status, _, out = call(server, "GET", "/nope")
    assert (status, code(out)) == (404, "not_found")
    status, _, out = call(server, "GET", "/healthz", headers={"Host": "evil.example"})
    assert (status, code(out)) == (403, "forbidden")


def test_server_still_answers_after_errors(server):
    assert call(server, "GET", "/healthz")[0] == 200


def test_generation_stops_when_the_client_goes_away(server):
    import time

    body = wire.encode_generate(
        {"query": "Count from 1 to 400, one number per line.", "max_tokens": 400, "texts": []})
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
