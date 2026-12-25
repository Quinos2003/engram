# On-disk and wire formats

Byte layouts for everything engram writes. The [README](../README.md) describes
what each file is for; this page is the reference.

Rules that hold for every format here:

- Fixed-width integers are little endian.
- Checksums are CRC-32C (Castagnoli).
- Every byte of every file is covered by a checksum or compared against a
  constant.
- A failed check is reported as an error that wraps `domain.ErrCorrupt`. Nothing
  is repaired silently.

Contents:

1. [Record log](#record-log) (merged, `internal/adapters/outbound/lsm`)
2. [Segment blob](#segment-blob) (merged, `internal/adapters/outbound/kvcodec`)
3. [Segment store file](#segment-store-file) (merged, `internal/adapters/outbound/segfs`)
4. [Sidecar wire framing](#sidecar-wire-framing) (in review, PR #4)

## Record log

Directory layout:

| File | Purpose |
| --- | --- |
| `LOCK` | `flock` target. A second open of the directory gets `ErrLocked`. |
| `MANIFEST` | The live WAL number and the live tables. Replaced atomically. |
| `NNNNNN.wal` | The one live write-ahead log. |
| `NNNNNN.sst` | Immutable sorted tables. |
| `*.tmp` | A file being written. Removed on open. |
| `NNNNNN.wal.OFFSET.N.torn` | Bytes cut off a WAL under `RecoverTornTail`. One file per recovery. Never overwritten, read or removed by the store. |

### Entry

One record version. Used as the WAL payload and inside table blocks.

```
uvarint len(id) | id | seq u64 | flags u8 | uvarint len(text) | text
```

`flags` bit 0 marks a tombstone (a delete). One entry is at most 1 GiB of ID
plus text.

### WAL

```
magic "ENGWAL1\n"
entries, each:
  payload length u32 | crc of the length u32 | crc of the payload u32 | payload
```

The length has its own checksum so a damaged length is never mistaken for a
short file.

### SSTable

```
magic "ENGSST1\n"
data blocks, each: entries in key order | crc u32
bloom filter over IDs: k u32 | bits | crc u32
index, one item per data block | crc u32
  uvarint len(id) | id | seq u64     last key in the block
  offset u64 | length u32            block position, length without crc
footer, 60 bytes:
  bloom offset u64 | bloom length u32 | index offset u64 | index length u32
  entry count u64 | min seq u64 | max seq u64 | crc of the footer so far u32
  magic "ENGSSTF\n"
```

- Key order is record ID ascending as bytes, then sequence descending.
- A block is closed once it reaches the target size (4096 bytes by default), so
  an entry larger than the target gets a block of its own.
- The bloom filter uses 10 bits per distinct ID and 7 hashes.
- A table is written under a `.tmp` name, fsynced, renamed, and the directory is
  fsynced. A table that exists under its final name is complete.

### Manifest

```
magic "ENGMAN1\n" | payload length u32 | payload | crc of all before u32
payload:
  next file number u64 | live WAL number u64 | table count u32
  per table, oldest first:
    number u64 | size u64 | entries u64 | min seq u64 | max seq u64
```

The manifest is never edited. A new one is written to `MANIFEST.tmp`, fsynced
and renamed over the old one, then the directory is fsynced. On open the
tables must cover sequences from 1 with no gap, and each table must hold
exactly one version per sequence in its range.

## Segment blob

Written by every codec. The codecs differ only in the body.

```
magic            4 bytes  "EGKV"
format version   1 byte   2
codec name       1 byte length, then the name ("f32", "f16" or "q8")
model            2 byte length, then the string
revision         2 byte length, then the string
tokenizer        2 byte length, then the string
prefix           2 byte length, then the string
dtype            2 byte length, then the string
positions        2 byte length, then the string
layers           uint32
kv heads         uint32
head dim         uint32
tokens           uint32
base position    int64
body length      uint64
body             codec specific
checksum         uint32   CRC-32C of every byte before it
```

The six strings and three shape numbers are the full fingerprint, so a blob
says which model built it without help from its file name.

The body holds the tensors layer by layer, keys then values, each laid out
`[head][token][dim]`.

| Codec | Body, per tensor |
| --- | --- |
| `f32` | `heads*tokens*dim` float32 values. |
| `f16` | `heads*tokens*dim` IEEE half values, rounded to nearest even. |
| `q8` | Ranges, bytes, escapes. See below. |

### q8 body

A channel is one (layer, key or value, head, dim) position followed along the
token axis.

```
ranges    heads*dim pairs of (low float32, step float32), laid out [head][dim]
bytes     heads*tokens*dim quantized values, laid out [head][token][dim]
escapes   uvarint count, then per escape:
            uvarint index delta | float32 value
```

- A value `x` is stored as `round((x-low)/step)` and read back as `low+q*step`.
- `low` is the channel's smallest value and `step` is its range over 255.
- An escape holds a value exactly. Values that would stretch a channel's range
  go there, and so do NaN and infinities.
- The escape index is `(head*dim+d)*tokens+token` and strictly increases. The
  first delta is the index itself; later ones are the gap minus one.
- Decode refuses a range that is not finite, has a negative step, or ends
  beyond the largest float32.

### Decode order

`Decode` checks the checksum, then every size against a limit (2^28 values by
default) and against the body length, and only then allocates the tensors. A
blob from another codec fails with `kvcodec.ErrWrongCodec` as well as
`domain.ErrCorrupt`. Version 1 blobs are refused.

## Segment store file

One file per segment key at `<root>/<2 hex digits>/<64 hex digits>.seg`. The
name is the SHA-256 of the whole key. No part of the key is used in a path,
because a key holds a record ID chosen by the caller.

```
magic         4 bytes  "EGSF"
version       1 byte   1
id length     uint32, then the record ID
seq           uint64
fp length     uint32, then the fingerprint key
blob length   uint64, then the blob
checksum      uint32   CRC-32C of every byte before it
```

- The key is stored in the file so a read can tell it got the file it asked
  for.
- A file that is damaged, holds another key, or is over the size cap
  (2^30 bytes plus 1 MiB by default) is reported as missing and corrupt. The
  caller rebuilds the segment and overwrites the file.
- A write goes to a temp file, fsync, rename, fsync of the directory.
- `<root>/LOCK` is held with `flock` from `Open` to `Close`.

## Sidecar wire framing

In review (PR #4). The source of truth is `runtime/README.md` on that branch.

Tensors travel as raw little-endian bytes, never as JSON arrays.

Segment frame, the reply of `encode` and the tail of a `load` request:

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

A key in JSON is `{"id": base64 of the record ID bytes, "seq": u64,
"fingerprint": 64 hex digits}`.
