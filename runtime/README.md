# engram runtime

The model sidecar. It loads one local model, turns a record's text into a KV
segment, keeps segments in memory under the keys the store gives them, and
answers a question from an ordered list of held segments without reading the
record text again. It can also answer from the texts directly, which is the
baseline the segment path is measured against.

The Go side talks to it through `internal/adapters/outbound/sidecar`, which
implements `ports.Runtime`.

## Run

```
make runtime-venv     # once: creates runtime/.venv with uv
make runtime          # serves on http://127.0.0.1:8765
make runtime-test     # Python tests; model tests skip if the model is not cached
make test-integration # Go adapter against the real sidecar
make runtime-bench    # the measurement below
```

The server binds to 127.0.0.1 only. Loopback alone is not a boundary: a web
page open in a browser can send a cross-origin POST to 127.0.0.1, and so can
any other local user. So every request must:

- carry `Authorization: Bearer <token>`, compared in constant time (401
  otherwise). The sidecar reads the token from `ENGRAM_SIDECAR_TOKEN`, wants
  at least 32 bytes, and refuses to start without one.
  `ENGRAM_INSECURE_NO_TOKEN=1` turns the check off, for tests only.
- have no `Origin` header (403). Browsers add it to cross-origin requests; no
  real client of the sidecar sends it.
- have a loopback `Host` (403).
- on a POST, have exactly the route's content type: `application/json`, or
  `application/vnd.engram.load` for load (415). A page cannot send either
  without a preflight.

`make runtime` takes the token from `ENGRAM_SIDECAR_TOKEN` or from
`.tokens/sidecar` at the repository root, which it creates on first run
(ignored by git, mode 600). The token is never printed. The Go adapter takes
it with `sidecar.WithToken(...)`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENGRAM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face name or a local directory |
| `ENGRAM_PORT` | `8765` | listening port |
| `ENGRAM_CACHE_BYTES` | 2 GiB | cap on held segment tensors |
| `ENGRAM_HOLD_SECONDS` | `30` | how long a just-used key is passed over by eviction |
| `ENGRAM_MAX_RECORD_TOKENS` | `1024` | largest single record |
| `ENGRAM_MAX_CONTEXT_TOKENS` | `16384` | prompt plus new tokens; the model window if that is smaller |
| `ENGRAM_MAX_NEW_TOKENS` | `512` | largest `max_tokens` |
| `ENGRAM_SIDECAR_TOKEN` | none, required | bearer token every request must carry |
| `ENGRAM_MAX_CONNECTIONS` | `16` | open connections; more get 503 |
| `ENGRAM_ALLOW_DOWNLOAD` | unset | `1` lets the model be downloaded; otherwise only the local cache is used |
| `ENGRAM_VERBOSE` | unset | `1` logs each request, and each connection closed because the client went away or a reply could not be written |

The model runs on CPU in float32.

## Prompt layout

```
<|im_start|>system\nYou answer from the records below.<|im_end|>\n<|im_start|>user\n    prefix
record 1 text + "\n"
record 2 text + "\n"
...
query + "<|im_end|>\n<|im_start|>assistant\n"
```

Each piece is tokenized on its own and the ids are concatenated. The text
path runs exactly that id sequence, so both paths stand for the same token
ids in the same order. The attention differs: see below.

A segment is the KV of one record's tokens, computed after the prefix alone.
At read time the sidecar takes the prefix KV, appends each segment, and moves
each segment's keys to its new position: RoPE turns each key pair by
`pos * inv_freq`, turns compose, so `k' = k*cos(d*inv_freq) +
rotate_half(k)*sin(d*inv_freq)` for a shift of `d`. Values are not touched.
A segment never saw the records before it, so this is not the same
computation as the text path once there is more than one record.

## Endpoints

All bodies need `Content-Length`. Errors are JSON
`{"error": {"code", "message"}}`. A request is validated in full before the
model lock is taken, so one that will be refused never waits behind a
running generation.

| | Request | Reply |
| --- | --- | --- |
| `GET /healthz` | | `{"status","model","cache":{segments,bytes,max_bytes,evictions}}` |
| `GET /v1/fingerprint` | | `{"model","revision","tokenizer","prefix","dtype","positions","layers","kv_heads","head_dim","key","prefix_tokens"}` |
| `POST /v1/encode` | JSON `{"key", "text", "dtype"?}` | one segment frame; the segment is kept under `key`, unless the caller has gone away |
| `POST /v1/missing` | JSON `{"keys": [key...]}` | `{"missing": [indexes into keys, ascending]}` |
| `POST /v1/load` | load envelope (below) | `{"held": true, "bytes", "tokens"}` |
| `POST /v1/drop` | JSON `{"keys": [key...]}` | `{"dropped": how many of the keys were held}`; those keys are forgotten |
| `POST /v1/generate` | JSON `{"query", "max_tokens", "segments": [key...]}` or `{"query", "max_tokens", "texts": [...]}` | `{"text","context_tokens","new_tokens","first_token_ns","total_ns","compose_ns","queue_ns","mode"}` |

A key is `{"id": base64 of the record id bytes, "seq": unsigned 64-bit
integer, "fingerprint": 64 hex digits}`. The id is 1 to 1024 bytes chosen by
the caller. The sidecar only compares it; it is never part of a path or URL.

`drop` forgets the named keys. A key that is not held, or that names another
model, is not an error and counts as zero. Every key is checked before any
is dropped, so a request with one malformed key drops nothing. The store
calls it when it could not store a segment that `encode` had just built and
kept, so that a segment with no stored copy is never served from memory; the
Go adapter also calls it when an encode reply could not be read back. A
generation already running keeps the tensors it took.

`generate` takes `segments` or `texts`, never both. Decoding is greedy and
stops at `<|im_end|>`, end of text or `max_tokens`. `first_token_ns` runs from
the moment the request headers are parsed to the first chosen token, so it
includes reading the body, finding the segments, composing them
(`compose_ns`) and the forward pass. It also includes `queue_ns`, the time
spent waiting for another request's forward pass; subtract that when
requests overlap. `context_tokens` counts the whole prompt: prefix, records
and query.

Statuses the caller acts on. Each is used for nothing else:

| Status | Code | Meaning | Go error |
| --- | --- | --- | --- |
| 409 | `fingerprint_mismatch` | the key or the segment belongs to another model | `domain.ErrFingerprint` |
| 410 | `not_loaded` | a named segment is not held; `error.missing` lists the indexes | `domain.ErrNotLoaded` |
| 422 | `context_size` | prompt plus `max_tokens` does not fit the window | `domain.ErrContextSize` |
| 406 | `text_rejected` | a record's text or the query cannot be used; `error.rejected` lists `{index, reason}` | `*domain.RejectedError` |
| 413 | `too_large` | a body, key list or `max_tokens` is over a limit | `*sidecar.Error` |
| 400 | `bad_request`, `bad_frame`, `bad_shape`, `bad_dtype`, `bad_base_pos`, `not_finite` | the request is malformed | `*sidecar.Error` |
| 401, 403, 415 | `unauthorized`, `forbidden`, `unsupported_media_type` | see Run | `*sidecar.Error` |
| 503 | `busy` | too many open connections | `*sidecar.Error` |

### Refused text

One bad record must not fail every read, so text the model cannot take is a
typed rejection and not a generic error. Reasons: `control_token` (the text
tokenizes to a model control token such as `<|im_end|>`), `too_many_tokens`
(over `ENGRAM_MAX_RECORD_TOKENS`), `too_many_bytes` (over 64 KiB),
`invalid_text` (empty, only whitespace, or not valid Unicode such as a lone
surrogate).

- `encode`: one item with index -1.
- `generate` with texts: every refused text, each with its zero-based index
  in the request as sent, so the caller drops them all and resends once. The
  check only stops early when the texts accepted so far already overflow the
  window, which is a 422.
- A refused query (either kind of generate): one item with index -1.

The Go adapter checks that the indexes fit the request it sent, and rejects
text that is not valid UTF-8 itself, since JSON would replace the bad bytes
and the sidecar would encode different text.

## Fingerprint

A segment is only valid for the model that built it. The fingerprint is:

- `model`: the name the sidecar was started with
- `revision`: the commit hash of the snapshot in the Hugging Face cache, or
  `sha256:` of the weight files for a local directory
- `tokenizer`: SHA-256 over the tokenizer files in the snapshot
- `prefix`: SHA-256 over the exact prefix token ids and the record terminator
- `dtype`: what the model computed in (`float32`)
- `positions`: `rope:<base>`, with the base read back from the model's own
  `inv_freq`; the sidecar refuses to start on a model whose frequencies are
  not standard RoPE, since moving segments would be wrong
- `layers`, `kv_heads`, `head_dim`

`key` is `domain.Fingerprint.Key()` from the Go core, computed the same way
on both sides (SHA-256 over length-prefixed fields). Both test suites pin the
same test vector, and the Go adapter refuses a sidecar whose key disagrees
with its own calculation.

## Wire framing

Tensors travel as raw little-endian bytes, never as JSON arrays.

Segment frame (the reply of `encode`, and the tail of a `load` request):

```
offset  size  field
     0     4  magic "EGS1"
     4     1  dtype: 1 = float32, 2 = float16
     5     3  zero
     8     4  layers    u32
    12     4  kv_heads  u32
    16     4  head_dim  u32
    20     4  tokens    u32
    24     4  base_pos  u32   position of the first token when it was encoded
    28    32  fingerprint key, raw bytes
    60     -  for each layer: K then V, each kv_heads*tokens*head_dim values,
              laid out [head][token][dim]
```

A frame is exactly `60 + layers*2*kv_heads*tokens*head_dim*width` bytes.

Load request:

```
     0     4  magic "EGL1"
     4     4  n  u32
     8     n  JSON {"key": key}
   8+n     -  one segment frame, to the end of the body
```

The reader checks the header (magic, dtype, key, shape, token limit, base
position, length) before it touches the payload, then rejects NaN and
infinity. `base_pos` must equal the prefix length (`prefix_tokens` in the
fingerprint reply): a segment encoded anywhere else would be moved by the
wrong amount. The Go adapter checks the same on encode replies and before a
load.

### float32 or float16

float32 is the default, because it is exactly what the model computed: any
difference between the segment path and the text path is then due to
composing segments and not to rounding. On loopback the size costs little
(about 250 ms to load 235 MB, below). float16 is available per request
(`"dtype": "float16"` on encode, dtype 2 in a load frame, `WithFloat16()` in
the Go adapter). It halves the bytes; on the eight test questions it gave the
same eight answers as float32. A value past the float16 range is refused
rather than sent as infinity.

## Segment cache

Held segments are capped by tensor bytes and evicted least recently used.
`missing`, `load` and `encode` mark a key as used and hold it for
`ENGRAM_HOLD_SECONDS`, during which eviction passes over it while anything
older can go; the byte cap still wins if only held keys are left. `generate`
looks up all its keys in one step: it either gets every segment or answers
410 with the missing indexes, and from then on it owns references to the
tensors, so an eviction during the forward pass cannot affect it. The cache
must be at least as large as one record of `ENGRAM_MAX_RECORD_TOKENS`
tokens, or the sidecar refuses to start. A context whose segments do not all
fit in the cache could never be generated, so if the cache is smaller than
`ENGRAM_MAX_CONTEXT_TOKENS` times the bytes per token, the context limit is
lowered to what the cache holds and the startup log says so.

## Measured

`make runtime-bench`, Qwen2.5-1.5B-Instruct at revision `989aa7980e4c`, CPU
float32, Apple M4 Pro, torch 2.16, transformers 5.27. Records are one
sentence each (`Record N: <name>'s account limit is <amount> rupees.`), the
question asks for one record's amount, 12 new tokens at most. Times are the
sidecar's own `first_token_ns`, median of 3 runs (text: 2 runs).

These numbers were measured before the review fixes (the bearer token, and
validation moved outside the model lock) and have not been re-measured.

| | 20 records | 200 records |
| --- | --- | --- |
| context tokens | 423 | 4138 |
| text path, first token | 561.3 ms | 6536.6 ms |
| segments held (warm), first token | 121.8 ms | 229.5 ms |
| of which composing | 19.5 ms | 76.4 ms |
| segments loaded first (cold), first token | 149.3 ms | 526.1 ms |
| of which loading over HTTP | 25.2 ms | 253.6 ms |
| cold with float16 frames, first token | 155.9 ms | 482.8 ms |
| text / warm | 4.61x | 28.48x |
| text / cold | 3.76x | 12.42x |
| building the segments once (encode all) | 2886 ms | 21543 ms |
| segment bytes, float32 | 22,250,672 | 235,237,088 |
| bytes per token, float32 / float16 | 57,347 / 28,675 | 57,347 / 28,675 |
| record text bytes | 1,041 | 10,732 |

Cold is the sum of the client-side wall time of every load call plus the
generate that follows. Building segments is paid once per record version and
costs more than one text read of the same context (21.5 s against 6.5 s for
200 records), so segments pay back after about four reads.

Speed is not the whole result. On this set the records are near duplicates
of each other, and the answers were:

| | 20 records (want 1370) | 200 records (want 4700) |
| --- | --- | --- |
| text | `1370` | `5218` |
| segments | `1185` | `The answer is 7667 rupees.` |

The segment path was wrong at both sizes and the text path at 200. On the
eight unrelated test records (`tests/conftest.py`) the two paths gave the
same answer on 7 of 8 questions; text was right on 8, segments on 7 (it gave
Asha's limit when asked for Ravi's). Accuracy of composed segments is what
the benchmark work has to measure next; nothing here fixes it.

## Limits and gaps

- One forward pass at a time. Requests queue on a lock.
- Cancelling a request stops generation between decode steps, not inside one.
- A reply to a request whose body was not read carries `Connection: close`
  and the connection is closed, so the unread bytes cannot be taken as the
  next request. That is every error reply, and also a 200 to a request that
  carries a body its route does not read, such as a `GET` with a
  `Content-Length`. Such a reply reads up to 1 MiB of the unread body so the
  client sees the reply. Past that the connection closes unread, and a
  client still sending may see a reset instead of the status. The Go adapter
  checks sizes before it sends.
- `encode` does not keep its segment when the caller has closed the
  connection by the time the model is done, since that caller can no longer
  store it. It checks before it keeps the segment and again after, and
  takes the segment out if the caller left in between. A caller that only
  closed its write side and is still reading counts as gone.
- If engram dies between an encode and the drop that should follow it, the
  sidecar keeps one segment the store never received until it is evicted.
  There is no expiry for such segments.
- The hold window narrows the gap between `missing` and `generate` but does
  not close it; the store retries once on 410.
- The cache is in memory only. After a restart everything is missing and the
  store loads or rebuilds on demand.
