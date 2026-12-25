# engram

engram is a store for text records that also keeps, for each record, the part of
a language model's working state that reading the record produces. A read hands
those stored pieces to a local model, so the model answers a question without
reading the record text again.

- **Text is the source of truth.** Every write is a new, immutable version of a
  record in a durable log.
- **Model state is a rebuildable view.** For each record version and each model,
  engram can hold one KV segment: the attention keys and values the model
  computed for that record's tokens. Losing a segment costs time, not data.
- **Updates and deletes never edit a segment.** They change which segments a
  read puts together. A read can also ask for the state of the store at any
  past write.

What it is not:

- Not a vector database. There are no embeddings and no similarity search. A
  read uses the records you name, or all live records.
- Not a model server. The model runs in one local process that does one
  forward pass at a time.
- Not production-ready. See [Status](#status) and the next paragraph.

> **Does it work yet? Partly.** The storage layers are merged and tested. The
> model runtime is in review. Reads from segments are 4.6 to 28 times faster to
> the first token than reads from text in the one measurement so far, but
> **they answer less accurately than text**, and that is not fixed. See
> [Known problem](#known-problem-composed-segments-answer-less-accurately).
> There is no binary, HTTP API or CLI in the repository yet.

## Contents

1. [Status](#status)
2. [The idea](#the-idea)
3. [Architecture](#architecture)
4. [Flows](#flows)
5. [Storage](#storage)
6. [The model runtime](#the-model-runtime-in-review)
7. [Measured results](#measured-results)
8. [Limits and open questions](#limits-and-open-questions)
9. [Running it](#running-it)
10. [Related work](#related-work)

Byte layouts are in [docs/formats.md](docs/formats.md).

## Status

Last updated 2026-12-25.

| Part | Where | State |
| --- | --- | --- |
| Core: domain types, ports, store service | `internal/core` | Merged (PR #1) |
| Segment codecs `f32`, `f16`, `q8` | `internal/adapters/outbound/kvcodec` | Merged (PR #2) |
| Segment store on a directory | `internal/adapters/outbound/segfs` | Merged (PR #2) |
| Record log, an LSM storage engine | `internal/adapters/outbound/lsm` | Merged (PR #3) |
| Model runtime: Python sidecar and Go adapter | `runtime/`, `internal/adapters/outbound/sidecar` | In review (PR #4) |
| Skip records the runtime refuses, write-time text checks | `internal/core` | Merged (PR #5) |
| Composition root, HTTP API, CLI | none | In progress on a local branch (`feat/app`). Not pushed, no PR. |
| Study of why composed segments answer worse | none | In progress on a local branch (`feat/compose`). Not pushed, no PR, no results. |
| Retention (dropping old versions and their segments) | none | Not built |
| Authentication, GPU, more than one forward pass at a time | none | Not built |

On `main` today the store service runs only inside its tests, against fakes for
the model. Nothing on `main` or in an open PR wires the service to the real
adapters.

## The idea

### Terms

| Term | Meaning |
| --- | --- |
| Record | A piece of text with an ID the caller chooses. |
| Version | One write of a record. Immutable. A delete is a version too, called a tombstone. |
| Sequence | A store-wide counter. Every put and delete takes the next value, starting at 1. A sequence also names a point in time. |
| As-of read | A read that sees the store as it was at a given sequence. |
| KV cache | See below. |
| Segment | The KV cache for the tokens of one record version, computed by one model. |
| Fingerprint | Everything a segment depends on: model, weights revision, tokenizer, prompt prefix, dtype, position scheme, tensor shape. |
| Runtime | The model, as the core sees it: a port with five calls. |
| Sidecar | The Python process that implements the runtime (in review). |

### What a KV cache is

In each attention layer a transformer turns every token into a key vector and a
value vector. Later tokens attend to earlier ones by comparing their query with
those keys and mixing the matching values. The keys and values of tokens the
model has already read do not change as more tokens arrive, so inference
engines keep them. That kept set is the KV cache, and it is why generating
token 1,001 does not re-read the first 1,000.

A KV cache normally lives in memory for one request. engram stores it on disk
in pieces, one segment per record version.

### Why a segment can be placed anywhere

The prompt layout is fixed: a shared prefix, then each record followed by a
newline, then the question.

1. A segment is built by running the model on the prefix and then on one
   record alone. Only the record's own keys and values are kept. The segment
   notes the position its first token had (`BasePos`).
2. At read time the record usually sits at a different position, after other
   records. Models that use rotary position embeddings (RoPE) encode position
   by rotating each key by an angle proportional to its position.
3. Rotations compose. A key rotated for position `p`, rotated again by `d`, is
   the key for position `p + d`. So the sidecar moves a segment by rotating
   its keys by the difference between the new position and `BasePos`.
4. Values carry no position. They are used as stored.

Moving keys this way is exact up to float rounding. Shifting a whole cache by
37 positions leaves the output logits unchanged within 1e-3, which is the bound
the runtime's rotation test asserts (PR #4). An early spike on the 0.5B model
measured a difference of about 5e-05.

One thing rotation does not give: a record encoded alone never attended to the
other records. In a plain prompt, each record's keys and values in the deeper
layers depend on every token before it. So a read from several segments is not
the same computation as a read from text. This difference is the leading
explanation for the
[known problem](#known-problem-composed-segments-answer-less-accurately). It
has not been confirmed as the whole cause.

### Why that turns updates into bookkeeping

A segment depends only on the model and on one record version's text. It does
not depend on which other records exist. So:

- An update writes a new version. Its segment is built the first time a read
  needs it. The old version's segment is untouched.
- A delete writes a tombstone. No segment is edited or removed.
- A read at sequence `S` picks the newest version of each record at or before
  `S`, skips tombstones, and composes those versions' segments.

```mermaid
flowchart TB
    subgraph reads["Reads"]
        direction LR
        r4["now, as of 4"]
        r3["as of 3"]
        r2["as of 2"]
    end
    subgraph segs["Segment store, one model"]
        direction LR
        s3["segment a at 3"]
        s2["segment b at 2"]
        s1["segment a at 1"]
    end
    subgraph log["Record log"]
        direction LR
        v4["seq 4: delete b"]
        v3["seq 3: put a = 'limit 5000'"]
        v2["seq 2: put b = 'limit 900'"]
        v1["seq 1: put a = 'limit 4200'"]
    end
    r2 --> s1
    r2 --> s2
    r3 --> s2
    r3 --> s3
    r4 --> s3
    s1 -.-> v1
    s2 -.-> v2
    s3 -.-> v3
```

A solid arrow means "this read composes that segment". A dotted arrow means
"built from that version". The tombstone at sequence 4 has no segment. No arrow
ever changes a segment. Each read is only a different choice among them.

## Architecture

The code is hexagonal: a core that knows nothing about disks, HTTP or Python,
and adapters around it.

```mermaid
flowchart TB
    subgraph inbound["Inbound adapters: not built"]
        http["HTTP API"]
        cli["CLI"]
    end
    subgraph core["internal/core: standard library only"]
        store(["port: Store"])
        svc["service"]
        dom["domain"]
        out(["ports: RecordLog, SegmentStore, Codec, Runtime"])
        store --> svc
        svc --> dom
        svc --> out
    end
    subgraph outbound["Outbound adapters"]
        lsm["lsm: record log"]
        segfs["segfs: segment store"]
        kvcodec["kvcodec: f32, f16, q8"]
        sidecar["sidecar: Go client, PR #4"]
    end
    py["runtime/: Python sidecar with the model, PR #4"]
    http --> store
    cli --> store
    out --> lsm
    out --> segfs
    out --> kvcodec
    out --> sidecar
    sidecar -- "HTTP on loopback" --> py
```

| Package | Role | State |
| --- | --- | --- |
| `internal/core/domain` | Records, sequences, segments, fingerprints, the ask request and answer, error values. | Merged |
| `internal/core/ports` | `Store` (what the core offers) and `RecordLog`, `SegmentStore`, `Codec`, `Runtime` (what it needs). | Merged |
| `internal/core/service` | Put, delete, get, list and ask, written against the ports. | Merged |
| `internal/adapters/outbound/lsm` | `RecordLog`: a durable log of record versions. | Merged |
| `internal/adapters/outbound/segfs` | `SegmentStore`: one file per segment. | Merged |
| `internal/adapters/outbound/kvcodec` | `Codec`: segment to bytes and back, three encodings. | Merged |
| `internal/adapters/outbound/sidecar` | `Runtime`: HTTP client for the Python sidecar. | PR #4 |
| `runtime/` | The Python sidecar that loads the model. | PR #4 |
| Inbound adapters and the composition root | HTTP API, CLI, and the `main` that builds adapters and passes them to the service. | Not built |

Rules:

- **The core imports only the standard library and itself.**
  `internal/core/architecture_test.go` parses every file under `internal/core`
  and fails on any other import.
- Adapters import the core. The core never imports an adapter.
- The merged adapters use only the standard library and the core. `go.mod` has
  no dependencies.

## Flows

Flows 1 to 6 describe `internal/core/service` on `main`. In the diagrams,
"Runtime" is the `ports.Runtime` port; the only implementation is the sidecar
in PR #4.

### 1. Put

```mermaid
sequenceDiagram
    participant C as Caller
    participant S as Service
    participant L as Record log
    C->>S: Put(id, text)
    S->>S: refuse empty id or empty text
    S->>L: Append(id, text)
    L->>L: take next sequence
    L->>L: write WAL entry and fsync
    L->>L: insert into memtable
    L-->>S: sequence
    S-->>C: sequence
```

A put does not touch the model. The segment is built by the first read that
needs it. A put refuses text that is empty or only whitespace, not valid
UTF-8, or over 64 KiB.

### 2. Ask with segments

This is the default mode.

```mermaid
sequenceDiagram
    participant C as Caller
    participant S as Service
    participant L as Record log
    participant R as Runtime
    C->>S: Ask(query, as-of, ids)
    S->>L: LastSeq
    S->>S: resolve as-of, zero means now
    S->>L: Scan(as-of), or Get per id
    L-->>S: live records
    S->>R: Fingerprint
    R-->>S: fingerprint
    S->>S: one key per record: id, seq, fingerprint
    S->>R: Missing(keys)
    R-->>S: keys it does not hold
    Note over S,R: provide each missing segment, see next diagram
    S->>R: Generate(keys in order, query)
    alt runtime evicted a segment
        R-->>S: ErrNotLoaded
        Note over S,R: run Missing, provide and Generate once more
    end
    R-->>S: text and timings
    S-->>C: answer, records used, segments rebuilt
```

How one missing segment is provided:

```mermaid
flowchart TD
    A["Runtime lacks segment K"] --> B{"Segment store has K?"}
    B -- "yes" --> C{"Decodes, fingerprint matches, sizes valid?"}
    B -- "not found" --> E
    B -- "other error" --> X["Fail the read"]
    C -- "yes" --> D["Runtime.Load: runtime now holds K"]
    C -- "no" --> E["Runtime.Encode from the record text"]
    E --> F{"Fingerprint matches, sizes valid?"}
    F -- "no" --> X
    F -- "yes" --> G["Codec.Encode, then SegmentStore.Put"]
    G --> H["Runtime holds K. Count one rebuild"]
```

Steps:

1. Resolve the as-of. Zero means the latest sequence. A sequence the store has
   not reached is an error.
2. Pick the records. With IDs, keep the caller's order and fail if one is not
   live. Without, take every live record in ID order.
3. Check every record the log returned is live at the as-of. A deleted or
   future version never reaches the model, even if the log has a bug.
4. Ask the runtime for its fingerprint and build one segment key per record.
5. Ask the runtime which keys it lacks. It keeps decoded segments in its own
   memory, so a segment it already holds costs nothing.
6. For each key it lacks, load from the segment store, or build from text if
   the stored copy is missing, corrupt, or from another model.
7. Generate. If the runtime evicted a segment between steps 5 and 7, repeat
   steps 5 to 7 once. A second failure is an error.

A record the runtime refuses to encode, for example one holding a control
token, is left out and listed in the answer as skipped. The read fails with
the list of refused records instead when the caller named the records, asked
for a strict read, or no record is left to answer from.

### 3. Ask with text (the baseline)

```mermaid
sequenceDiagram
    participant C as Caller
    participant S as Service
    participant L as Record log
    participant R as Runtime
    C->>S: Ask(query, mode text)
    S->>L: LastSeq, then Scan or Get
    L-->>S: live records
    S->>R: Generate(record texts in order, query)
    R->>R: run the whole prompt from scratch
    R-->>S: text and timings
    S-->>C: answer
```

Same record selection, no segments. The model reads every token. This is the
path the segment path is measured against, and the sidecar builds both from
the same token IDs.

### 4. Update, then an as-of read

```mermaid
sequenceDiagram
    participant C as Caller
    participant S as Service
    participant L as Record log
    participant R as Runtime
    C->>S: Put(a, "limit 4200")
    S-->>C: seq 1
    C->>S: Put(a, "limit 5000")
    S-->>C: seq 2
    C->>S: Ask(query), as-of zero
    S->>L: Get(a, as-of 2)
    L-->>S: version at seq 2
    S->>R: Generate with segment a at 2
    S-->>C: answer from "limit 5000"
    C->>S: Ask(query, as-of 1)
    S->>L: Get(a, as-of 1)
    L-->>S: version at seq 1
    S->>R: Generate with segment a at 1
    S-->>C: answer from "limit 4200"
```

The update wrote a second version. Both segments exist once each has been
read, and neither was changed by the other.

### 5. Delete

```mermaid
sequenceDiagram
    participant C as Caller
    participant S as Service
    participant L as Record log
    C->>S: Delete(id)
    S->>L: LastSeq
    S->>L: Get(id, last)
    alt not live
        L-->>S: ErrNotFound
        S-->>C: ErrNotFound
    else live
        S->>L: Append(id, tombstone)
        L-->>S: sequence
        S-->>C: sequence
    end
```

- Reads at or after the tombstone's sequence do not see the record.
- Reads before it still do.
- No segment is removed. The `SegmentStore` port has a `Delete`, but the
  service does not call it, because an as-of read may still need the segment.

### 6. The model changes

```mermaid
flowchart TD
    A["Model, weights, tokenizer, prefix, dtype or position scheme changes"] --> B["Runtime reports a new fingerprint"]
    B --> C["Every segment key changes: id, seq, new fingerprint key"]
    C --> D["Runtime holds none of the new keys"]
    D --> E["Segment store has no file under the new keys"]
    E --> F["Each segment is built from the record text and stored"]
    F --> G["Segments of the old model stay on disk, unused"]
```

Nothing has to notice the change or migrate anything. The fingerprint is part
of the segment key, so an old segment is simply never asked for. A stored blob
also carries its full fingerprint, and the service compares it before use, so a
mislabelled file is rebuilt and not served. Nothing cleans up the old model's
segments.

### 7. Crash recovery of the record log

```mermaid
flowchart TD
    A["Open: take the directory lock"] --> B["Remove *.tmp files"]
    B --> C["Read MANIFEST"]
    C --> D["Remove tables and WALs the manifest does not name"]
    D --> E["Open each table: check header, footer, bloom filter, index"]
    E --> F["Scan the live WAL"]
    F --> G{"How does the WAL end?"}
    G -- "cleanly" --> K
    G -- "last entry stops short of its length" --> H["Cut it off"]
    G -- "all zero bytes" --> I["Cut it off and report it"]
    G -- "anything else" --> J{"RecoverTornTail set and no intact entry after the damage?"}
    J -- "no" --> X["Fail with ErrCorrupt"]
    J -- "yes" --> S["Save the tail to a .torn file, cut it off, report it"]
    H --> K["Replay entries into the memtable"]
    I --> K
    S --> K
    K --> L{"Does the WAL continue at the tables' last sequence plus 1?"}
    L -- "no" --> X
    L -- "yes" --> M["Ready. Last sequence is recovered"]
```

Why a crash at any point is safe:

- The manifest is the only record of which files are live. Replacing it is the
  commit point of a flush and of a merge.
- A file is durable under its final name before a manifest names it, and is
  deleted only after a manifest that no longer names it is durable.
- So a crash leaves a manifest whose files are all complete, plus possibly
  files no manifest names, which open deletes.

By default a complete final WAL entry with a bad checksum is treated as
corruption, not as a torn write, and the store refuses to open instead of
dropping a write it may have acknowledged. A tail that is all zero bytes is cut
and reported. `Options.RecoverTornTail` cuts a damaged tail that has no intact
entry after it, saves the removed bytes to a `.torn` file first, and reports
what it dropped through `TailRecovery()`.

## Storage

### Record log

`internal/adapters/outbound/lsm` is a log-structured merge (LSM) engine: writes
go to an append-only log and a sorted in-memory table, which is written out as
immutable sorted files that are merged in the background.

| Piece | What it does |
| --- | --- |
| WAL (write-ahead log) | Every append writes one entry and fsyncs before it returns. One live WAL at a time. |
| Memtable | Sorted in-memory table of the versions in the live WAL. |
| SSTable | Immutable sorted file. Written when the memtable passes 4 MiB (default). 4 KiB data blocks, a bloom filter over IDs, a block index, a footer. |
| Manifest | Names the live WAL and tables. Replaced atomically. |
| Merge | A background goroutine joins 4 or more (default) neighbouring tables of similar size into one. This is size-tiered merging. **Every version is kept**, and a merge refuses to install a table whose version count differs from its inputs. |
| Tail recovery | See [flow 7](#7-crash-recovery-of-the-record-log). Every cut is reported through `TailRecovery()`. |
| Verify | `Verify()` reads every block of every table and the WAL. `VerifyOnOpen` runs it at start. Normal reads only check the blocks they touch. |

Keys are (record ID, sequence): IDs ascending as bytes, newest sequence first
within an ID. The newest version at or before an as-of is the first one a seek
lands on.

Things to know:

- One writer at a time, one fsync per append. No group commit.
- After any write-path I/O error the store refuses writes until reopened. Reads
  keep working.
- `Close` does not flush the memtable. The WAL is replayed on the next open.
- If background merges keep failing, `Append` returns `ErrTooManyTables` at 96
  tables (default).
- No block cache. No repair tool.

### Segment codecs

`internal/adapters/outbound/kvcodec` has three codecs. All write the same
container: a header with the full fingerprint and tensor shape, a body, and a
CRC-32C.

| Codec | Stores each value as | Loss |
| --- | --- | --- |
| `f32` | little-endian float32 | None, bit-exact. |
| `f16` | IEEE half, round to nearest even | Exact for values a float16 model produces. `Encode` fails with `ErrHalfRange` if a finite value would round to infinity. |
| `q8` | one byte, with a low bound and step per channel | Lossy. Outliers, NaN and infinities are stored exactly in an escape list. |

Bytes per token, including the header:

| Codec | 24 layers, 2 KV heads, 64 dim: 16 / 64 / 256 tokens | 28 layers, 2 KV heads, 128 dim: 16 / 64 / 256 tokens |
| --- | --- | --- |
| `f32` | 24,582 / 24,577 / 24,576 | 57,350 / 57,345 / 57,344 |
| `f16` | 12,294 / 12,289 / 12,288 | 28,678 / 28,673 / 28,672 |
| `q8` | 9,250 / 6,947 / 6,389 | 21,567 / 16,212 / 14,914 |

Source: PR #2, **synthetic** float32 tensors, Apple M-series, one core,
Go 1.27. `q8` pays 8 bytes per channel for its ranges whatever the token
count, so short segments cost more per token. The 28 x 2 x 128 shape is the one
the sidecar reports for Qwen2.5-1.5B, where real float32 segments measured
57,347 bytes per token on the wire (PR #4).

### Segment store

`internal/adapters/outbound/segfs` keeps one file per segment key:

```
<root>/<first byte of the hash, 2 hex digits>/<SHA-256 of the key, 64 hex digits>.seg
<root>/LOCK
```

- A segment key is (record ID, sequence, fingerprint key). No part of it is
  used in a path.
- Each file holds the key, the blob and a CRC-32C. A damaged file, or one
  holding another key, is reported as missing, so the caller rebuilds it.
- Writes go to a temp file, fsync, rename, fsync of the directory.
- The key does not name the codec. **Use one codec per directory.**
- No eviction, no size cap on the whole store, no cleanup.

## The model runtime (in review)

Everything in this section is PR #4 and is not on `main`.

The runtime is a Python sidecar (`runtime/`, torch and transformers, standard
library HTTP server bound to 127.0.0.1) and a Go adapter
(`internal/adapters/outbound/sidecar`) that implements `ports.Runtime` against
it. The model runs on CPU in float32. The default model is
`Qwen/Qwen2.5-1.5B-Instruct`.

| Port call | Endpoint | What the sidecar does |
| --- | --- | --- |
| `Fingerprint` | `GET /v1/fingerprint` | Reports what its segments depend on. |
| `Encode` | `POST /v1/encode` | Runs one record after the prefix, keeps the segment under the key, returns it. |
| `Missing` | `POST /v1/missing` | Says which keys it does not hold. |
| `Load` | `POST /v1/load` | Takes a stored segment back under a key. |
| `Generate` | `POST /v1/generate` | Answers from an ordered list of keys, or from a list of texts. Never both. Greedy decoding. |

**Fingerprint.** It covers:

| Field | Value |
| --- | --- |
| `model` | The name the sidecar was started with. |
| `revision` | Commit hash of the weights snapshot, or a SHA-256 of the weight files for a local directory. |
| `tokenizer` | SHA-256 over the tokenizer files. |
| `prefix` | SHA-256 over the prefix token IDs and the record terminator. |
| `dtype` | What the model computed in. |
| `positions` | `rope:<base>`, with the base read back from the model's own frequencies. |
| `layers`, `kv_heads`, `head_dim` | The tensor shape. |

The key is a SHA-256 over those fields, each length-prefixed. Go and Python
compute it the same way and both test suites pin the same test vector. The
sidecar refuses to start on a model whose position frequencies are not
standard RoPE, because moving segments would then be wrong.

**Segment cache.** The sidecar holds decoded segments in memory, capped by
tensor bytes (2 GiB by default), evicting the least recently used. A key
touched by `missing`, `load` or `encode` is passed over by eviction for 30
seconds. `generate` takes all its segments in one step or answers "not loaded"
with the missing indexes, which is what the service's one retry handles. The
cache does not survive a restart.

**Wire framing.** Tensors cross the process boundary as raw little-endian
bytes, not JSON. A segment frame is a 60-byte header (magic `EGS1`, dtype,
layers, KV heads, head dim, tokens, base position, 32-byte fingerprint key)
followed by K then V for each layer. float32 is the default; float16 is
available per request and halves the bytes. Full layout:
[docs/formats.md](docs/formats.md#sidecar-wire-framing).

**Errors the core acts on.** HTTP 409 maps to `ErrFingerprint`, 410 to
`ErrNotLoaded`, 422 to `ErrContextSize`.

## Measured results

Every number here comes from a PR description. None has been reproduced on
other hardware or by anyone else.

### Time to first token (PR #4)

Qwen2.5-1.5B-Instruct, CPU float32, Apple M4 Pro. Records are one sentence
each and near duplicates of each other. Times are measured inside the sidecar,
median of 3 runs (text: 2 runs).

| | 20 records | 200 records |
| --- | --- | --- |
| Context tokens | 423 | 4,138 |
| Text, first token | 561.3 ms | 6,536.6 ms |
| Segments already held by the sidecar, first token | 121.8 ms (4.61x) | 229.5 ms (28.48x) |
| Segments loaded over HTTP first, first token | 149.3 ms (3.76x) | 526.1 ms (12.42x) |
| of which loading | 25.2 ms | 253.6 ms |
| Building all segments once | 2,886 ms | 21,543 ms |
| Segment bytes, float32 | 22,250,672 | 235,237,088 |
| Record text bytes | 1,041 | 10,732 |
| Bytes per token, float32 / float16 | 57,347 / 28,675 | 57,347 / 28,675 |

Building segments costs more than one text read of the same context (21.5 s
against 6.5 s at 200 records), so segments pay back after about four reads.

### Known problem: composed segments answer less accurately

**In the same measurement the segment path gave wrong answers.**

| | 20 records (want 1370) | 200 records (want 4700) |
| --- | --- | --- |
| Text | `1370`, right | `5218`, wrong |
| Segments | `1185`, wrong | `The answer is 7667 rupees.`, wrong |

On eight unrelated test records, text was right on 8 of 8 questions and
segments on 7 of 8. float16 segments gave the same eight answers as float32.

What is known:

- The rotation is not the cause. With a single record, the composed cache
  matches the plain prompt's logits within 1e-3.
- With more than one record the two paths compute different things. A segment
  was encoded after the prefix alone, so its keys and values never attended to
  the records placed before it. In a plain prompt they would have.
- Whether that explains all of the gap, and what to do about it, is not known.
  A study is in progress on a local branch. Nothing is pushed and there are no
  results.

Until this is resolved, the speed numbers above describe a path that cannot be
trusted to give the right answer.

### Codec error (PR #2)

Synthetic float32 tensors, 256 tokens. Not measured on real model tensors.

| Codec | 24 x 2 x 64: max abs error | 24 x 2 x 64: RMS error / RMS value | 28 x 2 x 128: max abs error | 28 x 2 x 128: RMS error / RMS value |
| --- | --- | --- | --- | --- |
| `f32` | 0 | 0 | 0 | 0 |
| `f16` | 0.172 | 0.0002 | 0.23 | 0.000205 |
| `q8` | 0.432 | 0.00346 | 0.482 | 0.00358 |

Shapes are layers x KV heads x head dim. These are numeric errors. Nobody has
measured whether `q8`, or `f16` on a float32 model, changes what the model
answers.

### Record log (PR #3)

Apple M4 Pro, 1 KiB records, not tuned.

| Operation | Result |
| --- | --- |
| Append with real fsync (macOS `F_FULLFSYNC`) | 3.81 ms |
| Append with fsync turned off | 14 µs |
| Get from the memtable | 85 ns |
| Get from one table, latest | 1.60 µs |
| Get from one table, random as-of | 1.66 µs |
| Get across three tables, latest | 1.58 µs |
| Slowest append during a 120 MiB merge | 5.5 ms |
| Bytes written to tables per byte of text, 6,000 x 1 KiB records | 5.0 |

## Limits and open questions

- **Accuracy.** Covered above. It is the open question that decides whether the
  idea is useful.
- **A segment is tied to one exact model.** Any change to weights, tokenizer,
  prefix, dtype or position scheme makes every segment unusable, and all of
  them are rebuilt from text.
- **Size.** A float32 segment for Qwen2.5-1.5B is 57,347 bytes per token. In
  the 200-record measurement that is 235 MB of segments for 10,732 bytes of
  text. `q8` reduces this by under four times on synthetic data.
- **No retention.** Every version is kept so that any as-of read works. The
  record log and the segment store grow without bound. A retention horizon is
  planned and not built.
- **One forward pass at a time.** Requests to the sidecar queue on a lock.
- **Unix only.** The record log and the segment store lock their directories
  with `flock`. On other platforms `Open` returns an error.
- **Tested on two small models, on CPU.** Only Qwen2.5 1.5B and 0.5B were
  loaded. All timings are from the 1.5B model on one laptop.
- **RoPE only.** The sidecar refuses models with any other position scheme.
- **No authentication** on the sidecar's loopback port as of PR #4 at commit
  9d8e179. A bearer token on every route is being added in that PR.
- As of the same commit, a context larger than the sidecar's cache cannot be
  generated from segments. A startup check for this is being added.
- No selection of relevant records. A read uses the IDs you give it or every
  live record, and the whole context must fit the model window.

## Running it

You need Go 1.27 on macOS or Linux.

### On `main`

```sh
make build   # go build ./...
make vet     # go vet ./...
make test    # go test -race ./...  (the lsm package is the slow one, up to a minute)
```

Optional measurements:

```sh
# codec size, speed and error table
KVCODEC_TABLE=1 go test -run TestTable -v ./internal/adapters/outbound/kvcodec

# record log benchmarks
go test -run xxx -bench . -benchtime 2s ./internal/adapters/outbound/lsm

# fuzz the segment decoder
go test -fuzz FuzzDecode -fuzztime 60s ./internal/adapters/outbound/kvcodec
```

There is nothing to start on `main`: no binary, no server.

### With PR #4 (model runtime)

Check out `feat/runtime`. You also need Python 3.11 or later, `uv`, and the
model in the local Hugging Face cache.

```sh
make runtime-venv      # once: creates runtime/.venv
make runtime           # serves on http://127.0.0.1:8765
make runtime-test      # Python tests; model tests skip if the model is not cached
make test-integration  # Go adapter against the real sidecar
make runtime-bench     # the time-to-first-token table above
```

Settings are in `runtime/README.md` on that branch.

### End to end

Not possible yet. Putting a record and asking a question through one program
needs the composition root, which is not in the repository.

## Related work

engram has not been compared with any of these. The lines below say how the
ideas relate, not which is better.

| Work | Relation to engram |
| --- | --- |
| [Cartridges at Scale](https://arxiv.org/abs/2606.04557) | Trains one KV cache per document and reports that mixing caches trained in isolation collapses without special training. engram computes its segments with a plain forward pass and trains nothing. |
| [Where Should a Document Live](https://arxiv.org/abs/2609.17346) | Compares keeping a document in the context, in KV representations, or in parameters. engram is one point in that space: untrained KV representations stored next to the text. |
| [Positions Are Not Facts](https://arxiv.org/abs/2609.33759) | Studies how to update a KV cache when a fact changes, by masking or recomputing. engram takes the other route: versions are immutable and a read selects among them. |
| [KV-Repurpose](https://arxiv.org/abs/2610.13060) | A testbed for reusing KV segments that are not a prompt prefix. It reports that naive segment reuse has clear limits in cross-document reasoning, the same kind of problem seen here. |
| [CacheBlend](https://arxiv.org/abs/2405.16444) | Reuses per-chunk KV caches and recomputes a subset of tokens to restore attention across chunks. engram does no such recomputation today. |
| [LMCache](https://arxiv.org/abs/2510.09665) | A KV cache layer for serving engines that moves caches out of GPU memory. engram is a record store with versions and as-of reads, not a cache layer for a serving engine. |
| [kvtc](https://arxiv.org/abs/2511.01815) (ICLR 2026) | Transform coding for KV caches: decorrelation, quantization, entropy coding. engram's `q8` is a much simpler per-channel quantizer. |
