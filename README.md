# engram

A store that keeps text as the source of truth and holds model-native views of it:
token counts, and compressed KV-cache segments per model. Reads hand a local model
ready-made KV segments, so it does not re-read the text. Updates, deletes and
as-of reads work on those segments.

Status: early. Nothing here is benchmarked yet.

## Running it

Three processes: the model sidecar (`runtime/`, Python), the engram server
(Go), and the `engram` command as a client. `make demo` starts the first
two on spare ports, runs the loop below against a temporary data directory
and stops everything again.

```
make runtime-venv      # once: the sidecar's Python environment
make runtime           # terminal 1: the sidecar, on 127.0.0.1:8765
make serve             # terminal 2: the server, on 127.0.0.1:8766, data in ./data
```

`make serve` builds `bin/engram` and writes two random tokens under
`.tokens/` (ignored by git, readable only by you) if they are not there:
`.tokens/api` for the engram API and `.tokens/sidecar` for the sidecar. The
client needs the first one:

```
export ENGRAM_API_TOKEN_FILE=$PWD/.tokens/api
```

### The loop

Output of `make demo` on an Apple M4 Pro, Qwen2.5-1.5B-Instruct, CPU:

```
$ engram put asha "Record 1: Asha's account limit is 4200 rupees."
put asha at seq 1

$ engram put ravi "Record 2: Ravi's account limit is 9100 rupees."
put ravi at seq 2

$ engram ask "What is Asha's account limit? Answer with the number only."
4200
(as of seq 2; records used: asha, ravi; segments built: 2; context tokens: 70; first token 108ms, total 298ms)

$ engram put asha "Record 1: Asha's account limit is 5000 rupees."
put asha at seq 3

$ engram ask "What is Asha's account limit? Answer with the number only."
5000
(as of seq 3; records used: asha, ravi; segments built: 1; context tokens: 70; first token 108ms, total 287ms)

$ engram ask --as-of 2 "What is Asha's account limit? Answer with the number only."
4200
(as of seq 2; records used: asha, ravi; segments built: 0; context tokens: 70; first token 107ms, total 279ms)

$ engram delete asha
deleted asha at seq 4

$ engram ask "What is Asha's account limit? Answer with the number only."
9100
(as of seq 4; records used: ravi; segments built: 0; context tokens: 52; first token 101ms, total 272ms)
```

What to read off it:

- The first ask built two segments, one per record. The update built one:
  only the changed record's. Nothing else was touched.
- The as-of ask composed the segments of the versions live at sequence 2,
  which were already stored, so it built none.
- After the delete the read used only `ravi`. The model was still asked
  about Asha and answered with Ravi's number. The store did its part (the
  deleted record is not in the context); the model does not say "I don't
  know". Segment answers are also less accurate than text answers when
  records look alike; `runtime/README.md` has the numbers. `--mode text`
  puts the record text in the prompt instead, as the baseline.

An answer can leave a record out: the runtime refuses text that holds one
of the model's control tokens, or that is too long. The read then answers
from the rest and says so, under the answer and in the JSON (`skipped`):

```
WARNING: this answer did not use 1 live record(s) that the runtime refused:
  notes (seq 7): ...
```

With `--strict`, or when the ask named the record with `--id`, the ask
fails instead and lists the refused records.

### Commands

```
engram serve                 run the HTTP API in the foreground
engram put ID TEXT           write a new version; TEXT "-" reads stdin
engram get ID                print a record                [--as-of N]
engram delete ID             delete a record
engram list                  list live records             [--as-of N]
engram ask QUESTION          answer from the records       [--as-of N] [--id ID]...
                             [--mode segments|text] [--max-tokens N] [--strict]
engram health                the server's view of itself
engram stats                 records, versions, bytes of text, bytes of segments, tables
engram verify                read and check every block of the record log
```

Every command but `serve` takes `--json`. The ones that call the server
take `--addr` and `--timeout`. `stats` and `verify` open the data directory
themselves, which only works while the server is stopped; `--server` asks
the running server instead. Put `--` before an ID or a text that starts
with `-`.

A record ID is any string of 1 to 1024 bytes of UTF-8. It is never used as
a file name, so `../../etc/passwd` is an ordinary ID.

### HTTP API

JSON over HTTP on `ENGRAM_ADDR`. Errors are
`{"error": {"code", "message"}}`.

| | Request | Reply |
| --- | --- | --- |
| `GET /healthz` | | `{"status","codec","last_seq","runtime","background_error","background_failures","tail_recovery"}` |
| `PUT /v1/records/{id}` | `{"text"}` | `{"id","seq"}` |
| `GET /v1/records/{id}?as_of=N` | | `{"id","seq","text"}` |
| `DELETE /v1/records/{id}` | | `{"id","seq"}` |
| `GET /v1/records?as_of=N` | | `{"records": [{"id","seq","text"}]}` |
| `POST /v1/ask` | `{"query","as_of","ids","mode","max_tokens","strict"}` | `{"text","as_of","records","rebuilt","skipped","context_tokens","first_token_ns","total_ns"}` |
| `GET /v1/stats` | | `{"records","versions","text_bytes","segment_bytes","tables","last_seq","codec",...}` |
| `POST /v1/verify` | | `{"ok": true}` |

In a URL the ID is one path segment, percent-encoded; encode `/` as `%2F`
and `.` as `%2E`.

```
curl -sS -X PUT http://127.0.0.1:8766/v1/records/asha \
  -H "Authorization: Bearer $(cat .tokens/api)" -H 'Content-Type: application/json' \
  -d '{"text": "Record 1: Asha'\''s account limit is 4200 rupees."}'
```

| Status | Code | Meaning |
| --- | --- | --- |
| 400 | `bad_json`, `bad_id`, `empty_id`, `empty_text`, `invalid_text`, `bad_as_of`, `future_as_of`, `empty_query`, `bad_mode`, `bad_max_tokens` | the request is wrong; `future_as_of` means `as_of` is past the last sequence |
| 401 | `unauthorized` | no token, or not the right one |
| 403 | `forbidden_origin`, `forbidden_host` | the request came from a web page, or names another host |
| 404 | `not_found`, `no_route` | no such live record at that sequence; no such route |
| 413 | `body_too_large`, `text_too_long` | over `ENGRAM_MAX_BODY_BYTES`; record text over 64 KiB |
| 415 | `bad_content_type` | the body is not declared `application/json` |
| 422 | `context_too_large` | the context does not fit the model window; ask over fewer records with `ids`, or lower `max_tokens` |
| 422 | `records_refused` | the runtime refused records the ask could not do without; `error.skipped` lists each ID, sequence and reason |
| 500 | `codec_range` | a segment does not fit the f16 codec; see "Changing the codec" |
| 500 | `corrupt`, `internal` | stored data failed a check; anything else |
| 503 | `runtime_unavailable`, `too_many_tables` | the sidecar is not running; the record log refuses writes because merges keep failing |
| 504 | `timeout` | over `ENGRAM_REQUEST_TIMEOUT` or `ENGRAM_ASK_TIMEOUT` |

### Who can call it

The server listens on loopback, and that alone protects little: every
program on the machine can open the port, and so can a web page in your
browser, by sending a cross-origin request to `127.0.0.1`. So:

- every route, `/healthz` included, needs `Authorization: Bearer <token>`,
  compared in constant time;
- any request with an `Origin` header is refused, since browsers set it on
  requests made by pages and no client of this API is one;
- a body must be declared `application/json`, which a page cannot send
  cross-origin without a preflight the server never answers;
- the `Host` header must name a loopback address (DNS rebinding).

The sidecar takes its own token, and the two must differ, so a client of
the API cannot drive the sidecar directly. Tokens are never logged or put
in an error; a token file must not be readable by group or others. The
connection is plain HTTP: `ENGRAM_ADDR` refuses a non-loopback address
unless `ENGRAM_ALLOW_REMOTE=1`, because the token would cross the network
in clear text.

### Settings

All from the environment. Durations take a unit (`30s`, `5m`); sizes take
`K`, `M` or `G`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENGRAM_DATA_DIR` | `data` | data directory |
| `ENGRAM_CODEC` | `f16` | stored form of segments: `f16`, `f32` (exact, twice the size) or `q8` |
| `ENGRAM_ADDR` | `127.0.0.1:8766` | where the API listens, and where the client calls |
| `ENGRAM_ALLOW_REMOTE` | off | allow a non-loopback `ENGRAM_ADDR` |
| `ENGRAM_API_TOKEN`, `ENGRAM_API_TOKEN_FILE` | none; required | the API token, or a file that holds it; at least 32 characters |
| `ENGRAM_SIDECAR_TOKEN`, `ENGRAM_SIDECAR_TOKEN_FILE` | none; required by `serve` | the sidecar's token, or a file that holds it |
| `ENGRAM_SIDECAR_URL` | `http://127.0.0.1:8765` | the sidecar |
| `ENGRAM_MAX_BODY_BYTES` | `1M` | largest request body |
| `ENGRAM_REQUEST_TIMEOUT` | `30s` | limit for every route but ask and verify |
| `ENGRAM_ASK_TIMEOUT` | `10m` | limit for one ask, including segments it has to build |
| `ENGRAM_SHUTDOWN_TIMEOUT` | `15s` | how long `serve` waits for requests in flight when stopped |
| `ENGRAM_SIDECAR_SHORT_TIMEOUT` | `10s` | sidecar fingerprint, missing, health |
| `ENGRAM_SIDECAR_SEGMENT_TIMEOUT` | `2m` | sidecar encode or load of one segment |
| `ENGRAM_SIDECAR_GENERATE_TIMEOUT` | `10m` | sidecar generate |
| `ENGRAM_MAX_RECORD_TOKENS` | `1024` | largest record; the sidecar reads the same variable |
| `ENGRAM_LSM_MEMTABLE_BYTES` | 4 MiB | record log: memtable size that triggers a flush |
| `ENGRAM_LSM_COMPACT_AT` | 4 | record log: tables per background merge; negative turns merging off |
| `ENGRAM_LSM_MAX_TABLES` | 24 x compact-at | record log: table count at which writes are refused |
| `ENGRAM_LSM_VERIFY_ON_OPEN` | off | check the whole record log at start-up |
| `ENGRAM_LSM_STRICT_ZERO_TAIL` | off | refuse to start if the write-ahead log ends in zero bytes |
| `ENGRAM_LSM_RECOVER_TORN_TAIL` | off | cut a damaged write-ahead log tail instead of refusing to start; can drop an acknowledged write |
| `ENGRAM_SEGMENT_MAX_FILE_BYTES` | about 1 GiB | largest segment file |

`serve` warns about an `ENGRAM_` variable nothing reads.

### The data directory

```
data/records/    the record log: every version of every record. The source of truth.
data/segments/   encoded segments. Rebuilt from the records when missing.
data/CODEC       the codec the segments were written with
```

One data directory has one running engram; a second is refused.

### Changing the codec

A segment directory holds one codec, so starting with a different
`ENGRAM_CODEC` than the directory was created with is refused. To switch:

```
# stop engram first
rm -r data/segments data/CODEC
ENGRAM_CODEC=f32 make serve
```

This deletes no records. Each segment is built again from its record the
next time an ask needs it, which costs one model pass per record version.

`f16` stores half-precision values and fails, rather than store something
else, when a value is beyond the half range (about 65504). The ask then
answers `codec_range`. Nothing is written in the segment's place and
engram does not fall back to another codec; switch to `f32` or `q8` as
above. Asks with `--mode text` do not use segments and keep working.

### When something is wrong

- **Background merges fail.** The record log keeps taking writes and
  retries; the failure is logged, and `engram health` and `engram stats`
  show the last error and how many have failed in a row. If they keep
  failing, tables pile up and at `ENGRAM_LSM_MAX_TABLES` writes are refused
  (`too_many_tables`) until a merge gets through.
- **The write-ahead log was cut at start-up.** If the log ends in zero
  bytes, or in a damaged entry under `ENGRAM_LSM_RECOVER_TORN_TAIL`, the
  tail is cut off and the store opens. This is logged as an error starting
  `RECORD LOG RECOVERY`, and `engram health` shows it for as long as the
  process runs. A zero tail is either a write torn by a crash or storage
  that lost writes it had acknowledged; the two look the same. Set
  `ENGRAM_LSM_STRICT_ZERO_TAIL=1` to refuse to start instead.
- **The sidecar is down.** Records can still be written, read and listed.
  Asks answer `runtime_unavailable`, and health says `degraded`.
- **The sidecar restarted.** It holds segments in memory only. The next ask
  loads them from `data/segments` instead of building them.

### Tests

```
make vet test        # everything that needs no model
make test-e2e        # the loop above through the built binary, with the real sidecar
```
