"""Model fingerprint: everything a KV segment depends on."""

from __future__ import annotations

import hashlib
import os
import struct
from dataclasses import asdict, dataclass

TOKENIZER_FILES = (
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin")


@dataclass(frozen=True)
class Fingerprint:
    model: str
    revision: str
    tokenizer: str
    prefix: str
    dtype: str  # what the model ran in when it produced the KV
    positions: str  # position scheme and its parameters, e.g. "rope:1000000"
    layers: int
    kv_heads: int
    head_dim: int

    def key(self) -> bytes:
        """The same digest as domain.Fingerprint.Key() in the Go core:
        SHA-256 over length-prefixed fields, lengths and ints as u64 BE."""
        h = hashlib.sha256()

        def s(v: str) -> None:
            b = v.encode()
            h.update(struct.pack(">Q", len(b)))
            h.update(b)

        s("engram/fingerprint/v2")
        s(self.model)
        s(self.revision)
        s(self.tokenizer)
        s(self.prefix)
        s(self.dtype)
        s(self.positions)
        for n in (self.layers, self.kv_heads, self.head_dim):
            h.update(struct.pack(">Q", n))
        return h.digest()

    def to_json(self) -> dict:
        return {**asdict(self), "key": self.key().hex()}


def _hash_files(directory: str, names) -> str:
    h = hashlib.sha256()
    for name in sorted(names):
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        h.update(struct.pack(">Q", len(name)))
        h.update(name.encode())
        h.update(struct.pack(">Q", os.path.getsize(path)))
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
    return h.hexdigest()


def tokenizer_hash(directory: str) -> str:
    """SHA-256 over the tokenizer files present in the snapshot."""
    return _hash_files(directory, TOKENIZER_FILES)


def weights_hash(directory: str) -> str:
    """Content hash of the weight files, for a model loaded from a plain
    directory that has no Hugging Face commit hash."""
    names = [n for n in os.listdir(directory) if n.endswith(WEIGHT_SUFFIXES)]
    return "sha256:" + _hash_files(directory, names)


def layout_hash(prefix_ids, record_end: str) -> str:
    """SHA-256 over the exact prefix token ids and the text that ends every
    record. Both are baked into every segment."""
    h = hashlib.sha256()
    h.update(b"engram/layout/v1")
    h.update(struct.pack("<I", len(prefix_ids)))
    h.update(struct.pack(f"<{len(prefix_ids)}I", *prefix_ids))
    end = record_end.encode()
    h.update(struct.pack("<I", len(end)))
    h.update(end)
    return h.hexdigest()


def rope_positions(inv_freq, head_dim: int) -> str:
    """Name the position scheme from the frequencies the model really uses:
    inv_freq[i] = base ** (-2i / head_dim), so the base is read back from
    the last one. Rotation at read time is only right for these."""
    n = len(inv_freq)
    if n != head_dim // 2 or n < 2 or abs(float(inv_freq[0]) - 1.0) > 1e-6:
        raise ValueError("model does not use standard rotary positions")
    base = float(inv_freq[-1]) ** (-head_dim / (2 * (n - 1)))
    for i in range(n):
        want = base ** (-2 * i / head_dim)
        if abs(float(inv_freq[i]) - want) > 1e-3 * want:
            raise ValueError("model rotary frequencies are not a geometric series")
    return f"rope:{round(base)}"
