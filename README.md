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

