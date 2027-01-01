import base64
import http.client
import json
import logging
import secrets
import socket
import struct
import threading
import time

import pytest

from conftest import QUESTIONS, RECORDS
from engram_runtime import wire
from engram_runtime.server import JSON_TYPE, LOAD_TYPE, SEGMENT_TYPE, Server

TOKEN = secrets.token_hex(16)  # made up per run; nothing to leak
AUTH = {"Authorization": "Bearer " + TOKEN}


@pytest.fixture(scope="module")
def server(engine):
    srv = Server(engine, port=0, token=TOKEN)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(5)


def call(server, method, path, body=None, headers=None):
    """One request. `headers` replaces the defaults a well-behaved client sends."""
    if headers is None:
        headers = dict(AUTH)
        if method == "POST":
            headers["Content-Type"] = LOAD_TYPE if path == "/v1/load" else JSON_TYPE
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=120)
    try:
        conn.request(method, path, body=body, headers=headers)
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


def drop(server, keys):
    return post(server, "/v1/drop", {"keys": keys})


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
    assert fp.pop("prefix_tokens") == len(engine.prefix_ids)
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
    assert code(drop(server, [bad])[1]) == "bad_request"
    assert code(generate(server, query="q", max_tokens=4, segments=[bad])[1]) == "bad_request"


def test_drop_forgets_held_keys(server, frames):
    ks = [key(server, "drop-0"), key(server, "drop-1")]
    for k, f in zip(ks, frames):
        assert load(server, k, f)[0] == 200
    assert missing(server, ks) == []
    held, used = len(server.cache), server.cache.bytes
    assert drop(server, [ks[0]]) == (200, {"dropped": 1})
    # a dropped key is reported missing and cannot be generated from
    assert missing(server, ks) == [0]
    status, out = generate(server, query="q", max_tokens=4, segments=ks)
    assert (status, code(out)) == (410, "not_loaded") and out["error"]["missing"] == [0]
    assert len(server.cache) == held - 1
    assert server.cache.bytes == used - (len(frames[0]) - wire.HEADER_SIZE)
    # it can be loaded again afterwards
    assert load(server, ks[0], frames[0])[0] == 200 and missing(server, ks) == []
    assert drop(server, ks) == (200, {"dropped": 2})
    assert missing(server, ks) == [0, 1]


def test_drop_of_a_key_that_is_not_held_is_not_an_error(server, keys):
    before = len(server.cache)
    gone = [key(server, "never-held"), key(server, "rec-0", seq=99),
            key(server, "rec-0", fingerprint="ab" * 32)]  # another model's key is just unknown
    assert drop(server, gone) == (200, {"dropped": 0})
    assert drop(server, gone) == (200, {"dropped": 0})
    assert drop(server, []) == (200, {"dropped": 0})
    assert len(server.cache) == before and missing(server, keys) == []


@pytest.mark.parametrize("body", [{}, {"keys": None}, {"keys": "rec-0"}, {"keys": {"id": "cmVj"}}])
def test_drop_needs_a_list_of_keys(server, keys, body):
    status, out = post(server, "/v1/drop", body)
    assert (status, code(out)) == (400, "bad_request")
    assert missing(server, keys) == []


def test_drop_with_one_bad_key_drops_nothing(server, frames, engine):
    k = key(server, "drop-all-or-none")
    assert load(server, k, frames[0])[0] == 200
    status, out = drop(server, [k, {"id": "cmVj", "seq": -1, "fingerprint": "00" * 32}])
    assert (status, code(out)) == (400, "bad_request")
    assert missing(server, [k]) == []
    many = [k] * (engine.limits.max_records + 1)
    assert drop(server, many)[0] == 413
    assert missing(server, [k]) == []
    assert drop(server, [k]) == (200, {"dropped": 1})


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
    ],
)
def test_bad_generate_requests_are_rejected(server, req):
    status, out = generate(server, **req)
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


@pytest.mark.parametrize(
    "path", ["/v1/load", "/v1/generate", "/v1/encode", "/v1/missing", "/v1/drop"])
def test_oversized_body_is_refused_before_it_is_read(server, path):
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    try:
        sock.sendall(
            b"POST " + path.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Authorization: Bearer " + TOKEN.encode() + b"\r\nContent-Type: "
            + (LOAD_TYPE if path == "/v1/load" else JSON_TYPE).encode()
            + b"\r\nContent-Length: 99999999999\r\n\r\n")
        reply = b""
        while chunk := sock.recv(65536):  # the server closes after an error
            reply += chunk
    finally:
        sock.close()
    assert reply.startswith(b"HTTP/1.1 413")
    assert b'"too_large"' in reply


def test_oversized_keys_and_max_tokens_are_refused(server, engine, keys):
    status, out = generate(server, query="q", max_tokens=engine.limits.max_new_tokens + 1,
                           segments=keys[:1])
    assert (status, code(out)) == (413, "too_large")
    many = [keys[0]] * (engine.limits.max_records + 1)
    assert post(server, "/v1/missing", {"keys": many})[0] == 413
    assert generate(server, query="q", max_tokens=4, segments=many)[0] == 413


BAD_TEXTS = [
    ('""', "invalid_text"),
    ('"lone \\ud800 surrogate"', "invalid_text"),
    ('"a<|im_start|>b"', "control_token"),
    (json.dumps("word " * 1100), "too_many_tokens"),
    (json.dumps("x" * (64 * 1024 + 1)), "too_many_bytes"),
]


@pytest.mark.parametrize("text, reason", BAD_TEXTS)
def test_refused_record_text_is_406_with_a_reason(server, text, reason):
    k = key(server, "refused")
    body = '{"key": %s, "text": %s}' % (json.dumps(k), text)
    status, _, out = call(server, "POST", "/v1/encode", body)
    err = json.loads(out)["error"]
    assert status == 406
    assert (err["code"], err["rejected"]) == ("text_rejected", [{"index": -1, "reason": reason}])
    assert missing(server, [k]) == [0]


@pytest.mark.parametrize("text, reason", BAD_TEXTS)
def test_refused_text_in_generate_names_its_index(server, text, reason):
    body = '{"query": "q", "max_tokens": 4, "texts": ["fine", "fine too", %s, "ok", " "]}' % text
    status, _, out = call(server, "POST", "/v1/generate", body)
    err = json.loads(out)["error"]
    assert status == 406
    assert (err["code"], err["rejected"]) == ("text_rejected", [
        {"index": 2, "reason": reason}, {"index": 4, "reason": "invalid_text"}])


@pytest.mark.parametrize(
    "query, reason",
    [('"bad \\udfff"', "invalid_text"), ('"q<|im_end|>"', "control_token"),
     (json.dumps("x" * (64 * 1024 + 1)), "too_many_bytes")],
)
def test_refused_query_is_406_at_index_minus_one(server, keys, query, reason):
    for ctx in ('"texts": ["a"]', '"segments": %s' % json.dumps(keys)):
        body = '{"query": %s, "max_tokens": 4, %s}' % (query, ctx)
        status, _, out = call(server, "POST", "/v1/generate", body)
        err = json.loads(out)["error"]
        assert status == 406
        assert err["rejected"] == [{"index": -1, "reason": reason}]


@pytest.mark.parametrize("body", ["not json", "[]", '{"text": "a"}'])
def test_bad_json_bodies_are_rejected(server, body):
    for path in ("/v1/encode", "/v1/missing", "/v1/drop", "/v1/generate"):
        status, _, out = call(server, "POST", path, body)
        assert (status, code(out)) == (400, "bad_request")


@pytest.mark.parametrize("extra", [{"text": 5}, {"text": "a", "dtype": "f8"}, {}])
def test_bad_encode_requests_keep_nothing(server, extra):
    k = key(server, "bad-encode")
    status, _, out = call(server, "POST", "/v1/encode", json.dumps({"key": k, **extra}))
    assert status == 400
    assert code(out) in ("bad_request", "bad_dtype")
    assert missing(server, [k]) == [0]


def test_missing_length_unknown_route_and_foreign_host(server):
    status, _, out = call(server, "POST", "/v1/encode", body=iter([b"{}"]))  # chunked
    assert (status, code(out)) == (411, "length_required")
    status, _, out = call(server, "GET", "/nope")
    assert (status, code(out)) == (404, "not_found")
    status, _, out = call(server, "GET", "/healthz", headers={**AUTH, "Host": "evil.example"})
    assert (status, code(out)) == (403, "forbidden")


ROUTES = [("GET", "/healthz"), ("GET", "/v1/fingerprint"), ("POST", "/v1/encode"),
          ("POST", "/v1/missing"), ("POST", "/v1/load"), ("POST", "/v1/drop"),
          ("POST", "/v1/generate")]


def good_headers(method, path):
    h = dict(AUTH)
    if method == "POST":
        h["Content-Type"] = LOAD_TYPE if path == "/v1/load" else JSON_TYPE
    return h


@pytest.mark.parametrize("method, path", ROUTES + [("GET", "/nope"), ("POST", "/nope")])
@pytest.mark.parametrize(
    "auth",
    [None, "", "Bearer", "Bearer ", "Bearer " + "0" * len(TOKEN), "Bearer " + TOKEN[:-1],
     "Bearer " + TOKEN + "x", "bearer " + TOKEN, "Basic " + TOKEN, TOKEN, "Bearer  " + TOKEN,
     "Bearer t\u00f6ken"],
    ids=["none", "empty", "scheme-only", "scheme-space", "wrong", "one-short", "one-long",
         "lower-scheme", "basic", "bare", "two-spaces", "non-ascii"],
)
def test_missing_or_wrong_token_is_401_on_every_route(server, keys, method, path, auth):
    headers = good_headers(method, path)
    del headers["Authorization"]
    if auth is not None:
        headers["Authorization"] = auth.encode("latin-1")
    before = len(server.cache)
    body = None
    if method == "POST":  # a drop that would remove a held segment if it got through
        body = json.dumps({"keys": keys}) if path == "/v1/drop" else "{}"
    status, _, out = call(server, method, path, body=body, headers=headers)
    assert (status, code(out)) == (401, "unauthorized")
    assert TOKEN.encode() not in out
    assert len(server.cache) == before


@pytest.mark.parametrize("method, path", ROUTES)
@pytest.mark.parametrize("origin", ["https://evil.example", "http://127.0.0.1:8765", "null", ""])
def test_any_origin_header_is_403_even_with_the_token(server, keys, method, path, origin):
    headers = {**good_headers(method, path), "Origin": origin}
    body = None
    if method == "POST":
        body = json.dumps({"keys": keys}) if path == "/v1/drop" else "{}"
    status, _, out = call(server, method, path, body=body, headers=headers)
    assert (status, code(out)) == (403, "forbidden")
    assert missing(server, keys) == []


@pytest.mark.parametrize(
    "path", ["/v1/encode", "/v1/missing", "/v1/load", "/v1/drop", "/v1/generate"])
@pytest.mark.parametrize(
    "ctype",
    [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data",
     "application/json; charset=utf-8", "Application/JSON", "application/octet-stream"],
)
def test_wrong_content_type_is_415(server, engine, frames, path, ctype):
    headers = dict(AUTH)
    if ctype is not None:
        headers["Content-Type"] = ctype
    # a valid request for the route in every other way
    k = key(server, "ct")
    tiny = wire.encode_load({"key": k}, reframe(frames[0], tokens=1)[:60 + engine.bytes_per_token])
    held = key(server, "rec-0")
    body = tiny if path == "/v1/load" else json.dumps(
        {"key": k, "text": "a", "keys": [held] if path == "/v1/drop" else [],
         "query": "q", "max_tokens": 2, "texts": []})
    status, _, out = call(server, "POST", path, body=body, headers=headers)
    assert (status, code(out)) == (415, "unsupported_media_type")
    assert missing(server, [k, held]) == [0]


def test_each_route_takes_only_its_own_content_type(server, frames):
    body = wire.encode_load({"key": key(server, "ct")}, frames[0][:4096])
    status, _, out = call(server, "POST", "/v1/load", body, {**AUTH, "Content-Type": JSON_TYPE})
    assert (status, code(out)) == (415, "unsupported_media_type")
    for path in ("/v1/missing", "/v1/drop"):
        status, _, out = call(server, "POST", path, '{"keys": []}',
                              {**AUTH, "Content-Type": LOAD_TYPE})
        assert (status, code(out)) == (415, "unsupported_media_type")


def test_bad_requests_are_answered_while_the_model_is_busy(server, keys):
    """Validation happens before the model lock, so a request that will be
    refused does not wait behind a running generation."""
    def refuse(path, obj):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        try:
            conn.request("POST", path, json.dumps(obj), {**AUTH, "Content-Type": JSON_TYPE})
            return conn.getresponse().status
        finally:
            conn.close()

    with server.model_lock:
        assert refuse("/v1/generate", {"query": "q", "max_tokens": 4,
                                       "texts": ["ok", "a<|im_end|>"]}) == 406
        assert refuse("/v1/generate", {"query": "q", "max_tokens": 4,
                                       "texts": ["a b c " * 300] * 30}) == 422
        assert refuse("/v1/generate", {"query": "q", "max_tokens": 4,
                                       "segments": [keys[0]] * 1700}) == 422
        assert refuse("/v1/generate", {"query": "", "max_tokens": 4, "segments": keys}) == 400
        assert refuse("/v1/encode", {"key": keys[0], "text": "a<|im_end|>"}) == 406


def test_server_needs_a_token_unless_told_otherwise(engine):
    with pytest.raises(ValueError, match="token is required"):
        Server(engine, port=0)
    with pytest.raises(ValueError, match="at least 32 bytes"):
        Server(engine, port=0, token="short")
    srv = Server(engine, port=0, insecure=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        assert call(srv, "GET", "/healthz", headers={})[0] == 200
        # the Origin check does not depend on the token
        assert call(srv, "GET", "/healthz", headers={"Origin": "https://x.example"})[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(5)


def test_main_refuses_to_start_without_a_token(monkeypatch):
    from engram_runtime import server as mod

    monkeypatch.delenv(mod.TOKEN_ENV, raising=False)
    monkeypatch.delenv(mod.INSECURE_ENV, raising=False)
    monkeypatch.setattr(mod, "Engine", lambda *a, **k: pytest.fail("model was loaded"))
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert mod.TOKEN_ENV in str(e.value)


def test_segment_at_the_wrong_base_position_is_not_loaded(server, engine, frames):
    k = key(server, "moved")
    for base in (0, len(engine.prefix_ids) - 1, len(engine.prefix_ids) + 1, 4000):
        status, out = load(server, k, reframe(frames[0], base=base))
        assert (status, code(out)) == (400, "bad_base_pos")
    assert missing(server, [k]) == [0]


def test_connections_past_the_cap_are_turned_away(engine):
    srv = Server(engine, port=0, token=TOKEN, max_connections=2)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    idle = []
    try:
        for _ in range(2):  # two connections that send nothing hold both slots
            idle.append(socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5))
        deadline = time.monotonic() + 5
        while srv._slots._value and time.monotonic() < deadline:
            time.sleep(0.01)
        status, _, out = call(srv, "GET", "/healthz")
        assert (status, code(out)) == (503, "busy")
        for sock in idle:
            sock.close()
        deadline = time.monotonic() + 5
        while call(srv, "GET", "/healthz")[0] != 200:
            assert time.monotonic() < deadline, "slots were not given back"
            time.sleep(0.05)
    finally:
        for sock in idle:
            sock.close()
        srv.shutdown()
        srv.server_close()
        thread.join(5)


def test_claimed_length_reserves_no_memory(server):
    """A client that claims a large body and sends none must not make the
    server allocate it."""
    import tracemalloc

    claimed = server.max_load_body - 1
    tracemalloc.start()
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    try:
        sock.sendall(
            b"POST /v1/load HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer "
            + TOKEN.encode() + b"\r\nContent-Type: " + LOAD_TYPE.encode()
            + b"\r\nContent-Length: %d\r\n\r\nEGL1" % claimed)
        time.sleep(0.5)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        sock.close()
    assert claimed > 50_000_000
    assert peak < 8_000_000


def test_context_limit_follows_a_small_cache(engine):
    saved = engine.max_positions
    one = wire.segment_size(engine.shape, engine.limits.max_record_tokens)
    try:
        srv = Server(engine, port=0, token=TOKEN, cache_bytes=2 * one)
        srv.server_close()
        assert srv.context_lowered_from == saved
        assert engine.max_positions == 2 * one // engine.bytes_per_token
        assert engine.max_positions * engine.bytes_per_token <= 2 * one
        engine.max_positions = saved
        srv = Server(engine, port=0, token=TOKEN)  # the default cache holds a full context
        srv.server_close()
        assert srv.context_lowered_from is None and engine.max_positions == saved
    finally:
        engine.max_positions = saved


def test_eviction_between_missing_and_generate_is_reported(engine, frames):
    """A cache that holds about three records: loading more evicts the
    oldest, and a generate that names an evicted key gets 410, not a wrong
    answer from fewer records."""
    one = len(frames[0]) - wire.HEADER_SIZE
    engine_limits, window = engine.limits.max_record_tokens, engine.max_positions
    engine.limits.max_record_tokens = 64  # lets the small cache pass the startup check
    try:
        srv = Server(engine, port=0, token=TOKEN, cache_bytes=max(
            3 * one + one // 2, wire.segment_size(engine.shape, 64)), hold_seconds=0)
    finally:
        engine.limits.max_record_tokens = engine_limits
        engine.max_positions = window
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
        Server(engine, port=0, token=TOKEN, cache_bytes=1024)


def test_generation_stops_when_the_client_goes_away(server, monkeypatch):
    """Once the client closes, generation stops within a few decode steps,
    far short of max_tokens. Steps are counted, so the result does not depend
    on how fast the machine is; the timeouts only bound a hung test."""
    max_tokens, slack = 400, 3
    steps = []  # one entry per forward pass, appended by the model thread
    real = server.engine._forward

    def counted(*args, **kwargs):
        steps.append(None)
        return real(*args, **kwargs)

    monkeypatch.setattr(server.engine, "_forward", counted)
    body = json.dumps({"query": "Count from 1 to 400, one number per line.",
                       "max_tokens": max_tokens, "texts": []}).encode()
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    try:
        sock.sendall(
            b"POST /v1/generate HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer "
            + TOKEN.encode() + b"\r\nContent-Type: application/json\r\n"
            + b"Content-Length: %d\r\n\r\n" % len(body) + body)
        deadline = time.monotonic() + 600
        while len(steps) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(steps) >= 3, "generation never got going"
        assert server.model_lock.locked()
    finally:
        sock.close()
    at_close = len(steps)
    deadline = time.monotonic() + 600
    while server.model_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not server.model_lock.locked(), "generation did not stop"
    # the step that was running may finish, and the close may take a step to
    # be seen; nothing like the remaining tokens is generated
    assert len(steps) - at_close <= slack
    assert len(steps) < max_tokens


def test_encode_keeps_nothing_for_a_caller_that_went_away(server, monkeypatch):
    """A caller that gives up mid-encode never gets the segment, so it cannot
    store it. The sidecar must not keep it either."""
    k = key(server, "abandoned")
    running, finish, done = threading.Event(), threading.Event(), threading.Event()
    real = server.engine.encode_ids

    def slow(ids):
        running.set()
        assert finish.wait(60)
        try:
            return real(ids)
        finally:
            done.set()

    monkeypatch.setattr(server.engine, "encode_ids", slow)
    body = json.dumps({"key": k, "text": RECORDS[2]}).encode()
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
    try:
        sock.sendall(
            b"POST /v1/encode HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer "
            + TOKEN.encode() + b"\r\nContent-Type: application/json\r\n"
            + b"Content-Length: %d\r\n\r\n" % len(body) + body)
        assert running.wait(30), "encode never started"
    finally:
        sock.close()
    finish.set()
    assert done.wait(120)
    deadline = time.monotonic() + 30
    while server.model_lock.locked() and time.monotonic() < deadline:
        time.sleep(0.01)
    for _ in range(20):  # the handler has nothing left to do but return
        assert missing(server, [k]) == [0]
        time.sleep(0.02)
    monkeypatch.undo()
    # the same request from a caller that waits is kept
    assert encode(server, k, RECORDS[2])[0] == 200
    assert missing(server, [k]) == []
    assert drop(server, [k]) == (200, {"dropped": 1})


@pytest.fixture
def escaped(server, monkeypatch):
    """Exceptions that left a request handler. socketserver hands each one to
    handle_error, which prints a traceback."""
    seen = []
    monkeypatch.setattr(server, "handle_error", lambda request, addr: seen.append(addr))
    return seen


def idle(server):
    """Wait until no request is being handled."""
    deadline = time.monotonic() + 120
    while server._slots._value != server._slots._initial_value:
        assert time.monotonic() < deadline, "a handler never finished"
        time.sleep(0.01)


def test_error_reply_to_a_client_that_went_away_raises_nothing(server, escaped):
    """A client that sends part of a body and closes gets an error reply it
    will never read. The failed write must only close the connection."""
    for claimed, sent in [(4096, b"EGL1"), (100, b""), (64, b'{"keys": [')]:
        for _ in range(10):  # whether the write fails depends on when the reset lands
            path, ctype = ("/v1/load", LOAD_TYPE) if sent.startswith(b"EGL1") else (
                "/v1/drop", JSON_TYPE)
            sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=10)
            sock.sendall(
                b"POST " + path.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Authorization: Bearer " + TOKEN.encode() + b"\r\nContent-Type: "
                + ctype.encode() + b"\r\nContent-Length: %d\r\n\r\n" % claimed + sent)
            sock.close()
    idle(server)
    assert escaped == []
    assert call(server, "GET", "/healthz")[0] == 200


def _rejected(server, monkeypatch):
    return "/v1/encode", JSON_TYPE, json.dumps(
        {"key": key(server, "gone"), "text": "a<|im_end|>"}).encode()


def _request_error(server, monkeypatch):
    return "/v1/missing", JSON_TYPE, b"not json"


def _wire_error(server, monkeypatch):
    return "/v1/load", LOAD_TYPE, b"junk"


def _unexpected(server, monkeypatch):
    def boom(keys):
        raise RuntimeError("boom")

    monkeypatch.setattr(server.cache, "missing", boom)
    return "/v1/missing", JSON_TYPE, b'{"keys": []}'


@pytest.mark.parametrize(
    "case, status",
    [(_rejected, 406), (_request_error, 400), (_wire_error, 400), (_unexpected, 500)],
    ids=["text-rejected", "request-error", "wire-error", "unexpected"])
def test_every_error_reply_survives_a_write_that_fails(server, escaped, monkeypatch, case, status):
    """Each kind of error reply is written from an except block. Make that
    write fail, as it does when the client is gone, and nothing may escape."""
    from engram_runtime.server import Handler

    path, ctype, body = case(server, monkeypatch)
    request = (b"POST " + path.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
               b"Authorization: Bearer " + TOKEN.encode() + b"\r\nContent-Type: "
               + ctype.encode() + b"\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    # with a working socket the request gets the error reply it should
    assert raw(server, request).startswith(b"HTTP/1.1 %d " % status)
    idle(server)
    assert escaped == []

    failed = []

    def broken(self, code, body, ctype):
        failed.append(code)
        raise BrokenPipeError("the client is gone")

    monkeypatch.setattr(Handler, "_send", broken)
    assert raw(server, request) == b""  # no reply, the connection just closes
    idle(server)
    assert failed == [status]
    assert escaped == []
    monkeypatch.undo()
    assert call(server, "GET", "/healthz")[0] == 200


def test_encode_keeps_nothing_when_the_drop_beats_the_put(server, monkeypatch):
    """The caller goes away after encode's first check and its drop runs
    before the segment is kept. The drop removes nothing, so encode itself
    must take the segment out again."""
    k = key(server, "raced")
    parsed = (b"raced", 1, server.engine.key)
    real, order = server.cache.put, []
    body = json.dumps({"key": k, "text": RECORDS[3]}).encode()
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=600)

    def put(cache_key, seg):
        if cache_key == parsed and not order:
            # by now encode has seen the caller still connected
            sock.close()
            order.append(("drop", drop(server, [k])))
            order.append(("put", real(cache_key, seg)))
            return order[-1][1]
        return real(cache_key, seg)

    monkeypatch.setattr(server.cache, "put", put)
    try:
        sock.sendall(
            b"POST /v1/encode HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer "
            + TOKEN.encode() + b"\r\nContent-Type: application/json\r\n"
            + b"Content-Length: %d\r\n\r\n" % len(body) + body)
        deadline = time.monotonic() + 600
        while len(order) < 2:
            assert time.monotonic() < deadline, "encode never reached the put"
            time.sleep(0.01)
    finally:
        sock.close()
    idle(server)
    # the drop came first and found nothing; the put then kept the segment
    assert order == [("drop", (200, {"dropped": 0})), ("put", True)]
    assert missing(server, [k]) == [0]


LOGGER = "engram_runtime.server"


def logged(caplog, level):
    return [r for r in caplog.records if r.name == LOGGER and r.levelno == level]


def test_handler_fault_is_logged_without_the_request(server, monkeypatch, caplog):
    """An unexpected exception is a 500 for the caller and a logged stack for
    the operator. The log line names the route, the status and the exception
    type; it holds neither the token nor anything the request carried, even
    when the exception's own message quotes them."""
    marker = secrets.token_hex(12)
    rid = secrets.token_hex(12)
    body = json.dumps({"keys": [key(server, rid)], "note": marker})

    def boom(keys):
        raise RuntimeError(f"failed on {TOKEN} {body} {keys!r}")

    monkeypatch.setattr(server.cache, "missing", boom)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        status, _, out = call(server, "POST", "/v1/missing", body)
        idle(server)
    assert (status, code(out)) == (500, "internal")
    [record] = logged(caplog, logging.ERROR)
    text = record.getMessage()
    assert record.exc_info is None  # a formatter would add the message back
    for want in ("POST /v1/missing", "status 500", "RuntimeError", "in boom", "in _missing"):
        assert want in text
    # the stack shows source lines, never the values in them
    for secret in (TOKEN, marker, rid, base64.b64encode(rid.encode()).decode(), "Bearer"):
        assert secret not in text
    assert logged(caplog, logging.DEBUG) == []


def test_closed_connection_is_one_debug_line(server, monkeypatch, caplog):
    from engram_runtime.server import Handler

    def broken(self, code, body, ctype):
        raise BrokenPipeError("the client is gone")

    monkeypatch.setattr(Handler, "_send", broken)
    marker = secrets.token_hex(12)
    body = json.dumps({"keys": "nope", "note": marker}).encode()
    post_drop = (b"POST /v1/drop HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer "
                 + TOKEN.encode() + b"\r\nContent-Type: application/json\r\n"
                 + b"Content-Length: %d\r\n\r\n" % len(body) + body)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert raw(server, post_drop) == b""
        # a path that is not a route is the client's text and is not repeated
        assert raw(server, get("/" + marker + "?token=" + TOKEN)) == b""
        idle(server)
    lines = [r.getMessage() for r in logged(caplog, logging.DEBUG)]
    assert lines == [
        "POST /v1/drop: connection closed, status not sent, BrokenPipeError",
        "GET (no such route): connection closed, status not sent, BrokenPipeError",
    ]
    assert logged(caplog, logging.ERROR) == []


def test_abandoned_encode_is_logged_at_debug_only(server, monkeypatch, caplog):
    from engram_runtime.server import Handler

    monkeypatch.setattr(Handler, "_gone", lambda self: True)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        with pytest.raises((http.client.RemoteDisconnected, ConnectionError)):
            encode(server, key(server, "left"), RECORDS[4])
        idle(server)
    assert [r.getMessage() for r in logged(caplog, logging.DEBUG)] == [
        "POST /v1/encode: connection closed, status not sent, Cancelled"]
    assert logged(caplog, logging.ERROR) == []
    monkeypatch.undo()
    assert missing(server, [key(server, "left")]) == [0]


def test_expect_100_continue_with_an_unread_body_closes_the_connection(server):
    reply = raw(server, get("/healthz", b"Expect: 100-continue\r\nContent-Length: 5\r\n"))
    interim, _, final = reply.partition(b"\r\n\r\n")
    assert interim == b"HTTP/1.1 100 Continue"
    assert final.startswith(b"HTTP/1.1 200") and b"\r\nConnection: close\r\n" in final


def raw(server, request: bytes) -> bytes:
    """Send bytes on one connection and read until the server closes it."""
    sock = socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=30)
    try:
        sock.sendall(request)
        reply = b""
        while chunk := sock.recv(65536):
            reply += chunk
        return reply
    finally:
        sock.close()


def get(path: str, extra: bytes = b"") -> bytes:
    return (b"GET " + path.encode() + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Authorization: Bearer " + TOKEN.encode() + b"\r\n" + extra + b"\r\n")


def test_unread_body_on_a_get_closes_the_connection(server):
    """A GET with a body gets its 200, but the body is never read, so the
    connection must close: otherwise the body is taken as the next request."""
    smuggled = get("/v1/fingerprint")
    reply = raw(server, get("/healthz", b"Content-Length: %d\r\n" % len(smuggled)) + smuggled)
    head, _, rest = reply.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200")
    assert b"\r\nConnection: close" in head
    # one reply only: the body was not answered as a request
    assert reply.count(b"HTTP/1.1 ") == 1
    assert json.loads(rest)["status"] == "ok" and b"prefix_tokens" not in rest


@pytest.mark.parametrize("extra", [b"Content-Length: 5\r\n", b"Transfer-Encoding: chunked\r\n",
                                   b"Content-Length: junk\r\n"])
def test_any_claimed_body_on_a_get_closes_the_connection(server, extra):
    # the claimed body is never sent; the server must still answer and close
    reply = raw(server, get("/healthz", extra))
    assert reply.startswith(b"HTTP/1.1 200") and b"\r\nConnection: close\r\n" in reply


def test_requests_without_an_unread_body_keep_the_connection(server, keys):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    try:
        for method, path, body, headers in [
            ("GET", "/healthz", None, AUTH),
            ("GET", "/v1/fingerprint", None, {**AUTH, "Content-Length": "0"}),
            ("POST", "/v1/missing", json.dumps({"keys": keys}), {**AUTH, "Content-Type": JSON_TYPE}),
            ("POST", "/v1/drop", '{"keys": []}', {**AUTH, "Content-Type": JSON_TYPE}),
            ("GET", "/healthz", None, AUTH),
        ]:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 200
            assert resp.getheader("Connection") is None and not resp.will_close
    finally:
        conn.close()


def test_server_still_answers_after_errors(server):
    assert call(server, "GET", "/healthz")[0] == 200
