"""HTTP server for the sidecar. Binds to loopback only.

    GET  /healthz
    GET  /v1/fingerprint
    POST /v1/encode     JSON {"key", "text"}        -> one segment frame, kept under key
    POST /v1/missing    JSON {"keys"}               -> JSON {"missing": [indexes]}
    POST /v1/load       load envelope + one frame   -> JSON, segment kept under key
    POST /v1/generate   JSON {"segments" | "texts"} -> JSON

Statuses that mean something to the caller: 409 the segment or key belongs
to another model, 410 a named segment is not held (evicted or never
loaded), 422 the context does not fit the model window, 413 a size limit.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import wire
from .cache import SegmentCache, segment_bytes
from .engine import DEFAULT_MODEL, Cancelled, Engine, Limits, RequestError

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_CACHE_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_HOLD_SECONDS = 30
MAX_JSON_BODY = 64 * 1024 * 1024  # the text path carries every record here
MAX_LOAD_HEADER = 64 * 1024
MAX_ID_BYTES = 1024
SEGMENT_TYPE = "application/vnd.engram.segment"
LOAD_TYPE = "application/vnd.engram.load"
_LOCAL_HOSTS = {"127.0.0.1", "localhost"}
_STATUS = {"too_large": 413, "fingerprint_mismatch": 409}


def parse_key(obj):
    """Turn a JSON key {"id": base64, "seq": n, "fingerprint": hex} into a
    cache key. The id is opaque bytes: it is compared and nothing else."""
    if not isinstance(obj, dict):
        raise RequestError("bad_request", "key must be an object")
    rid, seq, fp = obj.get("id"), obj.get("seq"), obj.get("fingerprint")
    if not isinstance(rid, str):
        raise RequestError("bad_request", "key id must be base64 text")
    try:
        raw = base64.b64decode(rid, validate=True)
    except (binascii.Error, ValueError):
        raise RequestError("bad_request", "key id is not base64") from None
    if not 0 < len(raw) <= MAX_ID_BYTES:
        raise RequestError("bad_request", f"key id must be 1 to {MAX_ID_BYTES} bytes")
    if isinstance(seq, bool) or not isinstance(seq, int) or not 0 <= seq < 1 << 64:
        raise RequestError("bad_request", "key seq must be an unsigned 64-bit integer")
    try:
        fpk = bytes.fromhex(fp) if isinstance(fp, str) else b""
    except ValueError:
        fpk = b""
    if len(fpk) != wire.KEY_SIZE:
        raise RequestError("bad_request", "key fingerprint must be 64 hex digits")
    return (raw, seq, fpk)


def own_key(obj, own: bytes):
    """parse_key for a segment about to be stored: it must name this model."""
    key = parse_key(obj)
    if key[2] != own:
        raise RequestError("fingerprint_mismatch", "key names a different model", 409)
    return key


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "engram-runtime/0.1"
    timeout = 60  # seconds a client may stall while sending

    # plumbing

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if status >= 400:
            # the body may be unread, so the connection cannot be reused
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _error(self, status: int, code: str, message: str) -> None:
        self._json(status, {"error": {"code": code, "message": message}})

    def _host_ok(self) -> bool:
        # A browser page on another origin can reach 127.0.0.1 through DNS
        # rebinding; its Host header will not be a loopback name.
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in _LOCAL_HOSTS

    def _body(self, limit: int) -> bytearray:
        raw = self.headers.get("Content-Length")
        if raw is None or self.headers.get("Transfer-Encoding"):
            raise RequestError("length_required", "Content-Length is required", 411)
        try:
            n = int(raw)
        except ValueError:
            raise RequestError("bad_request", "Content-Length is not a number") from None
        if n < 0:
            raise RequestError("bad_request", "Content-Length is negative")
        if n > limit:
            raise RequestError("too_large", f"body is {n} bytes, limit is {limit}", 413)
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            r = self.rfile.readinto(view[got:])
            if not r:
                raise RequestError("bad_request", "body is shorter than Content-Length")
            got += r
        return buf

    def _gone(self) -> bool:
        """True when the client has closed the connection."""
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            if not ready:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _route(self, routes) -> None:
        try:
            if not self._host_ok():
                return self._error(403, "forbidden", "Host must be a loopback name")
            fn = routes.get(self.path)
            if fn is None:
                return self._error(404, "not_found", f"no route {self.path}")
            fn()
        except RequestError as e:
            self._error(e.status, e.code, str(e))
        except wire.WireError as e:
            self._error(_STATUS.get(e.code, 400), e.code, str(e))
        except Cancelled:
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 - last resort, keep the server up
            self._error(500, "internal", f"{type(e).__name__}: {e}")

    def do_GET(self):
        self._route({"/healthz": self._health, "/v1/fingerprint": self._fingerprint})

    def do_POST(self):
        self._route({"/v1/encode": self._encode, "/v1/missing": self._missing,
                     "/v1/load": self._load, "/v1/generate": self._generate})

    # endpoints

    def _health(self):
        self._json(200, {"status": "ok", "model": self.server.engine.fingerprint.model,
                         "cache": self.server.cache.stats()})

    def _fingerprint(self):
        self._json(200, self.server.engine.fingerprint.to_json())

    def _json_body(self) -> dict:
        try:
            req = json.loads(self._body(MAX_JSON_BODY))
        except ValueError as e:
            raise RequestError("bad_request", f"body is not JSON: {e}") from None
        if not isinstance(req, dict):
            raise RequestError("bad_request", "body is not a JSON object")
        return req

    def _encode(self):
        srv = self.server
        req = self._json_body()
        key = own_key(req.get("key"), srv.engine.key)
        dtype = {"float32": wire.DTYPE_F32, "float16": wire.DTYPE_F16}.get(
            req.get("dtype", "float32"))
        if dtype is None:
            raise RequestError("bad_dtype", "dtype must be float32 or float16")
        with srv.model_lock:
            seg = srv.engine.encode(req.get("text"))
        frame = wire.encode_segment(seg, dtype)
        if dtype != wire.DTYPE_F32:
            # keep what the caller will store, so a later load of the stored
            # copy and this one are the same segment
            seg, _ = wire.decode_segment(frame, 0, srv.engine.shape, seg.tokens)
        srv.cache.put(key, seg)
        self._send(200, frame, SEGMENT_TYPE)

    def _missing(self):
        srv = self.server
        keys = self._json_body().get("keys")
        if not isinstance(keys, list):
            raise RequestError("bad_request", "keys must be a list")
        if len(keys) > srv.engine.limits.max_records:
            raise RequestError("too_large", f"over {srv.engine.limits.max_records} keys", 413)
        parsed = [parse_key(k) for k in keys]
        self._json(200, {"missing": srv.cache.missing(parsed)})

    def _load(self):
        srv = self.server
        body = self._body(srv.max_load_body)
        header, off = wire.decode_load_header(body, MAX_LOAD_HEADER)
        key = own_key(header.get("key"), srv.engine.key)
        seg, off = wire.decode_segment(
            body, off, srv.engine.shape, srv.engine.limits.max_record_tokens, srv.engine.key)
        if off != len(body):
            raise RequestError("bad_frame", "bytes follow the segment")
        # the tensors alias the request body; give them their own memory
        seg.keys = [t.clone() for t in seg.keys]
        seg.values = [t.clone() for t in seg.values]
        srv.cache.put(key, seg)
        self._json(200, {"held": True, "bytes": segment_bytes(seg), "tokens": seg.tokens})

    def _generate(self):
        srv = self.server
        engine: Engine = srv.engine
        started = time.perf_counter_ns()
        req = self._json_body()
        keys, texts = req.get("segments"), req.get("texts")
        if (keys is None) == (texts is None):
            raise RequestError("bad_request", "send segments or texts, exactly one of them")
        query, max_tokens = req.get("query"), req.get("max_tokens")
        if texts is not None:
            run = lambda: engine.generate_texts(  # noqa: E731
                texts, query, max_tokens, started, self._gone)
        else:
            if not isinstance(keys, list):
                raise RequestError("bad_request", "segments must be a list of keys")
            if len(keys) > engine.limits.max_records:
                raise RequestError(
                    "too_large", f"over {engine.limits.max_records} segments", 413)
            parsed = [own_key(k, engine.key) for k in keys]
            # One lookup for all keys. From here the request owns references
            # to the tensors, so eviction cannot touch this generation.
            segs, gone = srv.cache.get_all(parsed)
            if gone:
                return self._json(410, {"error": {
                    "code": "not_loaded",
                    "message": f"{len(gone)} of {len(keys)} segments are not held",
                    "missing": gone}})
            run = lambda: engine.generate_segments(  # noqa: E731
                segs, query, max_tokens, started, self._gone)
        ready = time.perf_counter_ns()
        with srv.model_lock:
            waited = time.perf_counter_ns()
            res = run()
        # time spent queued behind another request is not this request's cost
        res.update(queue_ns=waited - ready)
        self._json(200, res)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, engine: Engine, port: int = DEFAULT_PORT,
                 cache_bytes: int = DEFAULT_CACHE_BYTES,
                 hold_seconds: float = DEFAULT_HOLD_SECONDS, verbose: bool = False):
        shape, limits = engine.shape, engine.limits
        largest = wire.segment_size(shape, limits.max_record_tokens)
        if cache_bytes < largest:
            raise ValueError(
                f"segment cache of {cache_bytes} bytes cannot hold one record of "
                f"{limits.max_record_tokens} tokens ({largest} bytes)")
        super().__init__((HOST, port), Handler)
        self.engine = engine
        self.cache = SegmentCache(cache_bytes, hold_seconds)
        self.max_load_body = largest + 8 + MAX_LOAD_HEADER
        self.verbose = verbose
        # one forward pass at a time; torch already uses every core
        self.model_lock = threading.Lock()


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def main() -> None:
    limits = Limits()
    limits.max_record_tokens = env_int("ENGRAM_MAX_RECORD_TOKENS", limits.max_record_tokens)
    limits.max_context_tokens = env_int("ENGRAM_MAX_CONTEXT_TOKENS", limits.max_context_tokens)
    limits.max_new_tokens = env_int("ENGRAM_MAX_NEW_TOKENS", limits.max_new_tokens)
    name = os.environ.get("ENGRAM_MODEL") or DEFAULT_MODEL
    engine = Engine(name, limits, allow_download=os.environ.get("ENGRAM_ALLOW_DOWNLOAD") == "1")
    server = Server(
        engine,
        port=env_int("ENGRAM_PORT", DEFAULT_PORT),
        cache_bytes=env_int("ENGRAM_CACHE_BYTES", DEFAULT_CACHE_BYTES),
        hold_seconds=env_int("ENGRAM_HOLD_SECONDS", DEFAULT_HOLD_SECONDS),
        verbose=os.environ.get("ENGRAM_VERBOSE") == "1",
    )
    host, port = server.server_address[:2]
    print(f"engram-runtime: {name} on http://{host}:{port} key {engine.key.hex()} "
          f"cache {server.cache.max_bytes} bytes", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
