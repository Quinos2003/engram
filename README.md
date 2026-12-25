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
| Skip records the runtime refuses, write-time text checks | `internal/core` | In review (PR #5) |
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
37 positions changed the output logits by 6e-05 (measured in PR #4).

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

