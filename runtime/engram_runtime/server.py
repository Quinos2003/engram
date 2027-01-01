"""HTTP server for the sidecar. Binds to loopback only.

    GET  /healthz
    GET  /v1/fingerprint
    POST /v1/encode     JSON {"key", "text"}        -> one segment frame, kept under key
    POST /v1/missing    JSON {"keys"}               -> JSON {"missing": [indexes]}
    POST /v1/load       load envelope + one frame   -> JSON, segment kept under key
    POST /v1/drop       JSON {"keys"}               -> JSON {"dropped": n}, keys forgotten
    POST /v1/generate   JSON {"segments" | "texts"} -> JSON

Every request needs `Authorization: Bearer <token>`, must not carry an
`Origin` header, and a POST must have the exact content type of its route.

Statuses that mean something to the caller: 409 the segment or key belongs
to another model, 410 a named segment is not held (evicted or never
loaded), 422 the context does not fit the model window, 406 a record's text
or the query is refused (with a list of index and reason), 413 a size limit.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import os
import select
import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import wire
from .cache import SegmentCache, segment_bytes
from .engine import DEFAULT_MODEL, Cancelled, Engine, Limits, RequestError, TextRejected

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_CACHE_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_HOLD_SECONDS = 30
MAX_JSON_BODY = 64 * 1024 * 1024  # the text path carries every record here
MAX_LOAD_HEADER = 64 * 1024
MAX_ID_BYTES = 1024
SEGMENT_TYPE = "application/vnd.engram.segment"
LOAD_TYPE = "application/vnd.engram.load"
JSON_TYPE = "application/json"
DEFAULT_MAX_CONNECTIONS = 16
MIN_TOKEN_BYTES = 32
READ_CHUNK = 1024 * 1024
TOKEN_ENV = "ENGRAM_SIDECAR_TOKEN"
INSECURE_ENV = "ENGRAM_INSECURE_NO_TOKEN"
_LOCAL_HOSTS = {"127.0.0.1", "localhost"}
_STATUS = {"too_large": 413, "fingerprint_mismatch": 409}

# What the sidecar says about its own faults. A line names the method, the
# route, a status and an exception type, and a fault adds the stack. It never
# holds a header, a token, a request body, record text, a key or an
# exception's message, since a message can quote any of those.
log = logging.getLogger(__name__)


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
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        # An unread request body would be parsed as the next request on a
        # kept-alive connection. That is any early error, and also a reply to
        # a request whose body the handler never asked for, such as a GET
        # that carries one.
        close = status >= 400 or self._unread_body()
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)
        if close:
            self._drain()

    def _unread_body(self) -> bool:
        """True when the request says it has a body and it was not read."""
        if getattr(self, "_body_read", False):
            return False
        if self.headers.get("Transfer-Encoding"):
            return True
        raw = self.headers.get("Content-Length")
        return raw is not None and raw.strip() != "0"

    def _drain(self) -> None:
        """After a reply that closes, take in a small unread body so the client
        finishes sending and reads the reply instead of hitting a reset. A
        large body is left unread and the connection just closes."""
        if getattr(self, "_body_read", False):
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if 0 < n <= READ_CHUNK:
                self.connection.settimeout(1)
                self.rfile.read(n)
        except (ValueError, OSError):
            pass

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _error(self, status: int, code: str, message: str) -> None:
        self._json(status, {"error": {"code": code, "message": message}})

    def _guard(self) -> None:
        """Checks every request passes before anything is read or done."""
        # A browser page on another origin can reach 127.0.0.1 through DNS
        # rebinding; its Host header will not be a loopback name.
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host not in _LOCAL_HOSTS:
            raise RequestError("forbidden", "Host must be a loopback name", 403)
        # Browsers put Origin on cross-origin requests. No real client of
        # this server sends it.
        if self.headers.get("Origin") is not None:
            raise RequestError("forbidden", "requests with an Origin header are refused", 403)
        token = self.server.token
        if token is not None:
            given = (self.headers.get("Authorization") or "").encode("latin-1", "replace")
            if not hmac.compare_digest(given, b"Bearer " + token):
                raise RequestError("unauthorized", "missing or wrong bearer token", 401)

    def _body(self, limit: int, ctype: str) -> bytearray:
        if self.headers.get("Content-Type") != ctype:
            raise RequestError("unsupported_media_type", f"Content-Type must be {ctype}", 415)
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
        # grow with the bytes that arrive; the claimed length reserves nothing
        buf = bytearray()
        while len(buf) < n:
            chunk = self.rfile.read(min(READ_CHUNK, n - len(buf)))
            if not chunk:
                raise RequestError("bad_request", "body is shorter than Content-Length")
            buf += chunk
        self._body_read = True
        return buf

    def _gone(self) -> bool:
        """True when the client has closed the connection.

        A peer that closed only its write side and is still reading looks
        the same from here, so it counts as gone too. That is right for the
        Go adapter, which never half-closes, and wrong for a client that
        sends a request and shuts down its write side, as `nc` does."""
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            if not ready:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _route(self, routes) -> None:
        """Answer one request. Nothing leaves this method: a reply that
        cannot be written, because the client has gone, closes the
        connection. That includes the error replies written by _dispatch's
        own handlers, which its try cannot cover."""
        self._status = None  # the status of the reply, once one is being written
        self._known = self.path in routes
        try:
            self._dispatch(routes)
        except OSError as e:  # broken pipe, reset, timeout
            self._closed(e)

    def _where(self) -> str:
        """Method and route for a log line. A path that is not a route is
        the client's own text, so it is not repeated."""
        return f"{self.command} {self.path if self._known else '(no such route)'}"

    def _closed(self, e: BaseException) -> None:
        """Close the connection: the client went away or a reply could not
        be written."""
        self.close_connection = True
        log.debug("%s: connection closed, status %s, %s",
                  self._where(), self._status or "not sent", type(e).__name__)

    def _dispatch(self, routes) -> None:
        self._body_read = False
        try:
            self._guard()
            fn = routes.get(self.path)
            if fn is None:
                return self._error(404, "not_found", f"no route {self.path}")
            fn()
        except TextRejected as e:
            self._json(e.status, {"error": {
                "code": e.code, "message": str(e),
                "rejected": [{"index": i, "reason": r} for i, r in e.items]}})
        except RequestError as e:
            self._error(e.status, e.code, str(e))
        except wire.WireError as e:
            self._error(_STATUS.get(e.code, 400), e.code, str(e))
        except Cancelled as e:
            self._closed(e)
        except (BrokenPipeError, ConnectionResetError, TimeoutError) as e:
            self._closed(e)
        except Exception as e:  # noqa: BLE001 - last resort, keep the server up
            # the stack without the exception's message, which could quote
            # the request
            log.error("%s: status 500, %s\n%s", self._where(), type(e).__name__,
                      "".join(traceback.format_tb(e.__traceback__)).rstrip())
            self._error(500, "internal", f"{type(e).__name__}: {e}")

    def do_GET(self):
        self._route({"/healthz": self._health, "/v1/fingerprint": self._fingerprint})

    def do_POST(self):
        self._route({"/v1/encode": self._encode, "/v1/missing": self._missing,
                     "/v1/load": self._load, "/v1/drop": self._drop,
                     "/v1/generate": self._generate})

    # endpoints

    def _health(self):
        self._json(200, {"status": "ok", "model": self.server.engine.fingerprint.model,
                         "cache": self.server.cache.stats()})

    def _fingerprint(self):
        engine = self.server.engine
        # prefix_tokens is where every segment's base position must be
        self._json(200, {**engine.fingerprint.to_json(),
                         "prefix_tokens": len(engine.prefix_ids)})

    def _json_body(self) -> dict:
        try:
            req = json.loads(self._body(MAX_JSON_BODY, JSON_TYPE))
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
        ids = srv.engine.record_ids(req.get("text"))  # checked before the lock
        with srv.model_lock:
            seg = srv.engine.encode_ids(ids)
        frame = wire.encode_segment(seg, dtype)
        if dtype != wire.DTYPE_F32:
            # keep what the caller will store, so a later load of the stored
            # copy and this one are the same segment
            seg, _ = wire.decode_segment(frame, 0, srv.engine.shape, seg.tokens)
        if self._gone():
            # The caller gave up while the model ran. It will never store
            # this segment, and may already have asked for the key to be
            # dropped, so it is not kept.
            raise Cancelled()
        srv.cache.put(key, seg)
        if self._gone():
            # The caller went away after the check above. Its drop, sent on
            # another connection, may have run before the put and removed
            # nothing. Its close was sent before that drop, so it is seen
            # here, and the segment is taken out again.
            srv.cache.drop([key])
            raise Cancelled()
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

    def _drop(self):
        """Forget the named keys. One that is not held, or that names another
        model, is not an error: the caller only needs it gone."""
        srv = self.server
        keys = self._json_body().get("keys")
        if not isinstance(keys, list):
            raise RequestError("bad_request", "keys must be a list")
        if len(keys) > srv.engine.limits.max_records:
            raise RequestError("too_large", f"over {srv.engine.limits.max_records} keys", 413)
        parsed = [parse_key(k) for k in keys]  # all checked before any is dropped
        self._json(200, {"dropped": srv.cache.drop(parsed)})

    def _load(self):
        srv = self.server
        body = self._body(srv.max_load_body, LOAD_TYPE)
        header, off = wire.decode_load_header(body, MAX_LOAD_HEADER)
        key = own_key(header.get("key"), srv.engine.key)
        seg, off = wire.decode_segment(
            body, off, srv.engine.shape, srv.engine.limits.max_record_tokens, srv.engine.key,
            len(srv.engine.prefix_ids))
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
        # Everything is validated here, before the model lock is taken.
        if texts is not None:
            ids, limit = engine.prepare_texts(texts, query, max_tokens)
            run = lambda: engine.run_texts(ids, limit, started, self._gone)  # noqa: E731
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
            q, prompt, limit = engine.prepare_segments(segs, query, max_tokens)
            run = lambda: engine.run_segments(  # noqa: E731
                segs, q, prompt, limit, started, self._gone)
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
                 hold_seconds: float = DEFAULT_HOLD_SECONDS, verbose: bool = False,
                 token: str | None = None, insecure: bool = False,
                 max_connections: int = DEFAULT_MAX_CONNECTIONS):
        if token is None and not insecure:
            raise ValueError("a bearer token is required")
        if token is not None and len(token.encode()) < MIN_TOKEN_BYTES:
            raise ValueError(f"the bearer token must be at least {MIN_TOKEN_BYTES} bytes")
        shape, limits = engine.shape, engine.limits
        largest = wire.segment_size(shape, limits.max_record_tokens)
        if cache_bytes < largest:
            raise ValueError(
                f"segment cache of {cache_bytes} bytes cannot hold one record of "
                f"{limits.max_record_tokens} tokens ({largest} bytes)")
        # A context whose segments do not all fit in the cache could never be
        # generated, so the context limit follows the cache.
        self.context_lowered_from = None
        fits = cache_bytes // engine.bytes_per_token
        if fits < engine.max_positions:
            self.context_lowered_from = engine.max_positions
            engine.limit_context(fits)
        super().__init__((HOST, port), Handler)
        self.engine = engine
        self.token = None if token is None else token.encode()
        self.cache = SegmentCache(cache_bytes, hold_seconds)
        self.max_load_body = largest + 8 + MAX_LOAD_HEADER
        self.verbose = verbose
        self._slots = threading.BoundedSemaphore(max_connections)
        # one forward pass at a time; torch already uses every core
        self.model_lock = threading.Lock()

    def process_request(self, request, client_address):
        # Each connection is a thread; refuse past the cap instead of piling up.
        if not self._slots.acquire(blocking=False):
            try:
                request.sendall(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
                    b"Content-Length: 73\r\nConnection: close\r\n\r\n"
                    b'{"error": {"code": "busy", "message": "too many open connections"}}      ')
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def main() -> None:
    token = os.environ.get(TOKEN_ENV) or None
    insecure = os.environ.get(INSECURE_ENV) == "1"
    if token is None and not insecure:  # before the model is loaded
        raise SystemExit(
            f"engram-runtime: set {TOKEN_ENV} to a secret of at least {MIN_TOKEN_BYTES} bytes "
            f"(`make runtime` does this). {INSECURE_ENV}=1 runs without one, for tests only.")
    limits = Limits()
    limits.max_record_tokens = env_int("ENGRAM_MAX_RECORD_TOKENS", limits.max_record_tokens)
    limits.max_context_tokens = env_int("ENGRAM_MAX_CONTEXT_TOKENS", limits.max_context_tokens)
    limits.max_new_tokens = env_int("ENGRAM_MAX_NEW_TOKENS", limits.max_new_tokens)
    verbose = os.environ.get("ENGRAM_VERBOSE") == "1"
    # faults always reach stderr; the debug lines only when asked for, and
    # only this package's, not every library's
    logging.basicConfig(level=logging.WARNING,
                        format="engram-runtime: %(levelname)s %(message)s")
    if verbose:
        logging.getLogger(__package__).setLevel(logging.DEBUG)
    name = os.environ.get("ENGRAM_MODEL") or DEFAULT_MODEL
    engine = Engine(name, limits, allow_download=os.environ.get("ENGRAM_ALLOW_DOWNLOAD") == "1")
    server = Server(
        engine,
        token=token,
        insecure=insecure,
        max_connections=env_int("ENGRAM_MAX_CONNECTIONS", DEFAULT_MAX_CONNECTIONS),
        port=env_int("ENGRAM_PORT", DEFAULT_PORT),
        cache_bytes=env_int("ENGRAM_CACHE_BYTES", DEFAULT_CACHE_BYTES),
        hold_seconds=env_int("ENGRAM_HOLD_SECONDS", DEFAULT_HOLD_SECONDS),
        verbose=verbose,
    )
    host, port = server.server_address[:2]
    print(f"engram-runtime: {name} on http://{host}:{port} key {engine.key.hex()} "
          f"cache {server.cache.max_bytes} bytes, context {engine.max_positions} tokens, "
          f"{'bearer token required' if token else 'NO TOKEN (insecure)'}", flush=True)
    if server.context_lowered_from is not None:
        print(f"engram-runtime: context limit lowered from {server.context_lowered_from} to "
              f"{engine.max_positions} tokens, which is what the segment cache can hold",
              flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
