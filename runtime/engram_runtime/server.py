"""HTTP server for the sidecar. Binds to loopback only.

    GET  /healthz
    GET  /v1/fingerprint
    POST /v1/encode     JSON {"text": ...} -> one segment frame
    POST /v1/generate   generate envelope  -> JSON
"""

from __future__ import annotations

import json
import os
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import wire
from .engine import DEFAULT_MODEL, Cancelled, Engine, Limits, RequestError

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_MAX_BODY = 512 * 1024 * 1024
MAX_JSON_BODY = 1024 * 1024
MAX_GENERATE_HEADER = 64 * 1024 * 1024  # the text path carries the records here
SEGMENT_TYPE = "application/vnd.engram.segment"
GENERATE_TYPE = "application/vnd.engram.generate"
_LOCAL_HOSTS = {"127.0.0.1", "localhost"}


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
            status = {"too_large": 413, "fingerprint_mismatch": 409}.get(e.code, 400)
            self._error(status, e.code, str(e))
        except Cancelled:
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as e:  # noqa: BLE001 - last resort, keep the server up
            self._error(500, "internal", f"{type(e).__name__}: {e}")

    def do_GET(self):
        self._route({"/healthz": self._health, "/v1/fingerprint": self._fingerprint})

    def do_POST(self):
        self._route({"/v1/encode": self._encode, "/v1/generate": self._generate})

    # endpoints

    def _health(self):
        self._json(200, {"status": "ok", "model": self.server.engine.fingerprint.model})

    def _fingerprint(self):
        self._json(200, self.server.engine.fingerprint.to_json())

    def _encode(self):
        try:
            req = json.loads(self._body(MAX_JSON_BODY))
        except ValueError as e:
            raise RequestError("bad_request", f"body is not JSON: {e}") from None
        if not isinstance(req, dict):
            raise RequestError("bad_request", "body is not a JSON object")
        dtype = {"float32": wire.DTYPE_F32, "float16": wire.DTYPE_F16}.get(
            req.get("dtype", "float32"))
        if dtype is None:
            raise RequestError("bad_dtype", "dtype must be float32 or float16")
        with self.server.model_lock:
            seg = self.server.engine.encode(req.get("text"))
        self._send(200, wire.encode_segment(seg, dtype), SEGMENT_TYPE)

    def _generate(self):
        engine: Engine = self.server.engine
        started = time.perf_counter_ns()
        body = self._body(self.server.max_body)
        read_ns = time.perf_counter_ns() - started
        header, off = wire.decode_generate_header(body, MAX_GENERATE_HEADER)
        count = header.get("segments")
        texts = header.get("texts")
        if (count is None) == (texts is None):
            raise RequestError("bad_request", "send segments or texts, exactly one of them")
        if texts is not None:
            if off != len(body):
                raise RequestError("bad_frame", "bytes follow the header of a text request")
            run = lambda: engine.generate_texts(  # noqa: E731
                texts, header.get("query"), header.get("max_tokens"), started, self._gone)
            decode_ns = 0
        else:
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise RequestError("bad_request", "segments must be a count")
            if count > engine.limits.max_records:
                raise RequestError(
                    "too_large", f"over {engine.limits.max_records} segments", 413)
            t = time.perf_counter_ns()
            segs = []
            for _ in range(count):
                seg, off = wire.decode_segment(
                    body, off, engine.shape, engine.limits.max_record_tokens, engine.key)
                segs.append(seg)
            if off != len(body):
                raise RequestError("bad_frame", "bytes follow the last segment")
            decode_ns = time.perf_counter_ns() - t
            run = lambda: engine.generate_segments(  # noqa: E731
                segs, header.get("query"), header.get("max_tokens"), started, self._gone)
        with self.server.model_lock:
            waited = time.perf_counter_ns()
            res = run()
        # time spent queued behind another request is not the model's cost
        queue_ns = waited - started - read_ns - decode_ns
        res.update(read_ns=read_ns, decode_ns=decode_ns, queue_ns=queue_ns,
                   body_bytes=len(body))
        self._json(200, res)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, engine: Engine, port: int = DEFAULT_PORT,
                 max_body: int = DEFAULT_MAX_BODY, verbose: bool = False):
        super().__init__((HOST, port), Handler)
        self.engine = engine
        self.max_body = max_body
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
        max_body=env_int("ENGRAM_MAX_BODY", DEFAULT_MAX_BODY),
        verbose=os.environ.get("ENGRAM_VERBOSE") == "1",
    )
    host, port = server.server_address[:2]
    print(f"engram-runtime: {name} on http://{host}:{port} key {engine.key.hex()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
