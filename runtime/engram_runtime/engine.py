"""The model: encode one record to a KV segment, generate from segments or
from text.

Prompt layout, the same for both paths:

    PREFIX  record_1 "\\n"  record_2 "\\n" ...  query QUERY_END

Every piece (the prefix, each record with its newline, the query with its
end marker) is tokenized on its own and the ids are concatenated, so both
paths stand for the same token ids in the same order. The attention is not
the same: in the text path a record attends to every record before it, while
a segment was computed seeing only the prefix and itself. A record is
tokenized together with its newline because the tokenizer merges ".\n" into
one token, as it would in a prompt written as one string.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.utils import logging as hf_logging

from . import wire
from .fingerprint import (Fingerprint, layout_hash, rope_positions, tokenizer_hash,
                          weights_hash)

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

PREFIX = "<|im_start|>system\nYou answer from the records below.<|im_end|>\n<|im_start|>user\n"
RECORD_END = "\n"
QUERY_END = "<|im_end|>\n<|im_start|>assistant\n"
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


class RequestError(Exception):
    """The request is invalid. Becomes an HTTP error with this code."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


class TextRejected(RequestError):
    """Text that cannot be used. `items` is a list of (index, reason): the
    index is the text's place in a list of texts, or -1 for a single record
    and for the query. The caller drops the listed records and resends."""

    REASONS = ("control_token", "too_many_tokens", "too_many_bytes", "invalid_text")

    def __init__(self, reason: str, message: str, index: int = -1):
        super().__init__("text_rejected", message, 406)
        self.items = [(index, reason)]

    @classmethod
    def many(cls, found: list["TextRejected"]) -> "TextRejected":
        """One error for every refusal in a request."""
        first = found[0]
        extra = f" (and {len(found) - 1} more)" if len(found) > 1 else ""
        out = cls(first.items[0][1], str(first) + extra)
        out.items = [item for f in found for item in f.items]
        return out


class Cancelled(Exception):
    """The client went away while the model was running."""


@dataclass
class Limits:
    max_record_tokens: int = 1024
    max_records: int = 4096
    max_context_tokens: int = 16384  # prompt plus new tokens; the model window if smaller
    max_new_tokens: int = 512
    max_text_bytes: int = 64 * 1024  # one record or one query


def rotate(k: torch.Tensor, delta: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Move keys by `delta` positions.

    k is [..., tokens, head_dim]; delta has one entry per token. RoPE turns
    each (i, i + head_dim/2) pair by pos*inv_freq, and turns compose, so a
    key encoded at position p becomes the key for p + delta. Values carry no
    position and are left alone.
    """
    ang = delta.to(torch.float64)[:, None] * inv_freq.to(torch.float64)[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1).to(k.dtype)
    sin = torch.cat([ang.sin(), ang.sin()], -1).to(k.dtype)
    half = k.shape[-1] // 2
    turned = torch.cat([-k[..., half:], k[..., :half]], -1)
    return k * cos + turned * sin


class Engine:
    def __init__(self, name: str = DEFAULT_MODEL, limits: Limits | None = None,
                 allow_download: bool = False):
        self.limits = limits or Limits()
        local = not allow_download
        hf_logging.disable_progress_bar()
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=local)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float32, local_files_only=local
        ).eval()
        cfg = self.model.config
        self.shape = wire.Shape(
            layers=cfg.num_hidden_layers,
            kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.hidden_size // cfg.num_attention_heads,
        )
        self.inv_freq = self.model.model.rotary_emb.inv_freq.detach().float().cpu()
        self.max_positions = min(
            self.limits.max_context_tokens, getattr(cfg, "max_position_embeddings", 1 << 30)
        )
        self._forbidden = set(self.tok.added_tokens_decoder.keys())
        self._stop = {self.tok.convert_tokens_to_ids(t) for t in STOP_TOKENS}
        if self.tok.eos_token_id is not None:
            self._stop.add(self.tok.eos_token_id)

        self.prefix_ids = self._ids(PREFIX)
        self.query_end_ids = self._ids(QUERY_END)

        if os.path.isdir(name):
            directory, revision = name, weights_hash(name)
        else:
            from huggingface_hub import snapshot_download

            directory = snapshot_download(name, local_files_only=True,
                                          revision=getattr(cfg, "_commit_hash", None))
            revision = os.path.basename(directory)
        self.fingerprint = Fingerprint(
            model=name,
            revision=revision,
            tokenizer=tokenizer_hash(directory),
            prefix=layout_hash(self.prefix_ids, RECORD_END),
            dtype=str(self.model.dtype).removeprefix("torch."),
            positions=rope_positions(self.inv_freq.double().tolist(), self.shape.head_dim),
            layers=self.shape.layers,
            kv_heads=self.shape.kv_heads,
            head_dim=self.shape.head_dim,
        )
        self.key = self.fingerprint.key()
        with torch.inference_mode():
            out = self._forward(self.prefix_ids, 0, None)
        self._prefix = [(l.keys, l.values) for l in out.cache.layers]

    # tokens

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def query_ids(self, text) -> list[int]:
        """Token ids for the query and the end of the user turn. A query
        that is not text at all is a bad request; one that cannot be used
        (control token, too long, invalid Unicode) is a rejection at index
        -1, the same error a record gets."""
        if not isinstance(text, str):
            raise RequestError("bad_request", "query must be a string")
        try:
            size = len(text.encode())
        except UnicodeEncodeError:
            raise TextRejected("invalid_text", "query is not valid Unicode text") from None
        if not text.strip():
            raise RequestError("bad_request", "query is empty")
        if size > self.limits.max_text_bytes:
            raise TextRejected(
                "too_many_bytes", f"query is {size} bytes, limit is {self.limits.max_text_bytes}")
        ids = self._ids(text)
        if self._forbidden.intersection(ids):
            raise TextRejected("control_token", "query contains a model control token")
        return ids + self.query_end_ids

    def record_ids(self, text, index: int = -1) -> list[int]:
        """Token ids for one record and its newline. Text that cannot be
        used raises TextRejected, so one bad record can be skipped instead of
        failing every read. Control tokens are refused so a record cannot
        close the user turn and speak as the system."""
        if not isinstance(text, str):
            raise RequestError("bad_request", "record text must be a string")
        try:
            size = len(text.encode())
        except UnicodeEncodeError:  # a lone surrogate, e.g. JSON "\ud800"
            raise TextRejected("invalid_text", "record is not valid Unicode text", index) from None
        if not text.strip():
            raise TextRejected("invalid_text", "record is empty", index)
        if size > self.limits.max_text_bytes:
            raise TextRejected(
                "too_many_bytes",
                f"record is {size} bytes, limit is {self.limits.max_text_bytes}", index)
        ids = self._ids(text + RECORD_END)
        if self._forbidden.intersection(ids):
            raise TextRejected("control_token", "record contains a model control token", index)
        if len(ids) > self.limits.max_record_tokens:
            raise TextRejected(
                "too_many_tokens",
                f"record is {len(ids)} tokens, limit is {self.limits.max_record_tokens}", index)
        return ids

    def _max_tokens(self, max_tokens) -> int:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise RequestError("bad_request", "max_tokens must be a positive integer")
        if max_tokens > self.limits.max_new_tokens:
            raise RequestError(
                "too_large", f"max_tokens is over {self.limits.max_new_tokens}", 413)
        return max_tokens

    def _fits(self, prompt_tokens: int, max_tokens: int) -> None:
        if prompt_tokens + max_tokens > self.max_positions:
            raise RequestError(
                "context_size",
                f"prompt of at least {prompt_tokens} tokens plus {max_tokens} new tokens does "
                f"not fit the window of {self.max_positions}", 422)

    def limit_context(self, tokens: int) -> None:
        """Lower the context limit, e.g. to what the segment cache can hold."""
        self.max_positions = min(self.max_positions, tokens)

    @property
    def bytes_per_token(self) -> int:
        """Bytes one token of a held segment takes."""
        return self.shape.layers * 2 * self.shape.kv_heads * self.shape.head_dim * 4

    # Requests are checked in a prepare step that needs no model, so the
    # server can do it before it takes the model lock.

    def prepare_texts(self, texts, query, max_tokens) -> tuple[list[int], int]:
        """Validate a text request and return (prompt ids, max_tokens).

        Every text is checked, so one TextRejected lists all the refused
        ones and the caller can drop them in a single resend. It stops early
        only when the texts accepted so far already overflow the window:
        dropping more could not make that request fit."""
        if not isinstance(texts, list):
            raise RequestError("bad_request", "texts must be a list")
        if len(texts) > self.limits.max_records:
            raise RequestError("too_large", f"over {self.limits.max_records} texts", 413)
        max_tokens = self._max_tokens(max_tokens)
        refused: list[TextRejected] = []
        q: list[int] = []
        try:
            q = self.query_ids(query)
        except TextRejected as e:
            refused.append(e)
        ids = list(self.prefix_ids)
        for i, t in enumerate(texts):
            try:
                ids += self.record_ids(t, i)
            except TextRejected as e:
                refused.append(e)
                continue
            self._fits(len(ids) + len(q), max_tokens)
        self._fits(len(ids) + len(q), max_tokens)
        if refused:
            raise TextRejected.many(refused)
        return ids + q, max_tokens

    def prepare_segments(self, segs: list[wire.Segment], query, max_tokens):
        """Validate a segment request and return (query ids, prompt token
        count, max_tokens)."""
        if len(segs) > self.limits.max_records:
            raise RequestError("too_large", f"over {self.limits.max_records} segments", 413)
        base = len(self.prefix_ids)
        for i, s in enumerate(segs):
            if s.key != self.key:
                raise RequestError(
                    "fingerprint_mismatch", f"segment {i} was built by a different model", 409)
            if s.base_pos != base:
                raise RequestError("bad_base_pos", f"segment {i} was not encoded after the prefix")
        max_tokens = self._max_tokens(max_tokens)
        q = self.query_ids(query)
        prompt = base + sum(s.tokens for s in segs) + len(q)
        self._fits(prompt, max_tokens)
        return q, prompt, max_tokens

    # model

    def _forward(self, ids: list[int], pos0: int, past):
        n = len(ids)
        plen = 0 if past is None else past.get_seq_length()
        return self.model(
            input_ids=torch.tensor([ids]),
            position_ids=torch.arange(pos0, pos0 + n)[None],
            cache=past,
            attention_mask=torch.ones(1, plen + n, dtype=torch.long),
            use_cache=True,
        )

    @staticmethod
    def _cache(kvs) -> DynamicCache:
        c = DynamicCache()
        for i, (k, v) in enumerate(kvs):
            c.update(k, v, i)
        return c

    def encode(self, text) -> wire.Segment:
        """Encode one record after the shared prefix and keep only its own KV."""
        return self.encode_ids(self.record_ids(text))

    @torch.inference_mode()
    def encode_ids(self, ids: list[int]) -> wire.Segment:
        base = len(self.prefix_ids)
        out = self._forward(ids, base, self._cache(self._prefix))
        keys, values = [], []
        for layer in out.cache.layers:
            # clone, so the segment does not keep the whole cache alive
            keys.append(layer.keys[0, :, base:].clone())
            values.append(layer.values[0, :, base:].clone())
        return wire.Segment(self.key, len(ids), base, keys, values)

    def compose(self, segs: list[wire.Segment]):
        """Prefix KV, then every segment moved so positions are contiguous.
        Returns the per-layer (K, V) list and the next free position."""
        pos = len(self.prefix_ids)
        deltas = []
        for s in segs:
            deltas.append(torch.full((s.tokens,), pos - s.base_pos, dtype=torch.int64))
            pos += s.tokens
        if not segs:
            return list(self._prefix), pos
        delta = torch.cat(deltas)
        kvs = []
        for i, (pk, pv) in enumerate(self._prefix):
            k = rotate(torch.cat([s.keys[i] for s in segs], 1), delta, self.inv_freq)
            v = torch.cat([s.values[i] for s in segs], 1)
            kvs.append((torch.cat([pk, k[None]], 2), torch.cat([pv, v[None]], 2)))
        return kvs, pos

    def _decode(self, cache, pos: int, ids: list[int], max_tokens: int,
                started: int, cancelled: Callable[[], bool]) -> dict:
        out_ids: list[int] = []
        first = None
        x = ids
        while True:
            if cancelled():
                raise Cancelled()
            o = self._forward(x, pos, cache)
            cache = o.cache
            pos += len(x)
            t = int(o.logits[0, -1].argmax())
            if first is None:
                first = time.perf_counter_ns() - started
            if t in self._stop:
                break
            out_ids.append(t)
            if len(out_ids) >= max_tokens:
                break
            x = [t]
        return {
            "text": self.tok.decode(out_ids, skip_special_tokens=True),
            "new_tokens": len(out_ids),
            "first_token_ns": first,
            "total_ns": time.perf_counter_ns() - started,
        }

    def generate_segments(self, segs: list[wire.Segment], query, max_tokens,
                          started: int | None = None,
                          cancelled: Callable[[], bool] = lambda: False) -> dict:
        started = started or time.perf_counter_ns()
        q, prompt, max_tokens = self.prepare_segments(segs, query, max_tokens)
        return self.run_segments(segs, q, prompt, max_tokens, started, cancelled)

    @torch.inference_mode()
    def run_segments(self, segs, q: list[int], prompt: int, max_tokens: int, started: int,
                     cancelled: Callable[[], bool] = lambda: False) -> dict:
        t = time.perf_counter_ns()
        kvs, pos = self.compose(segs)
        cache = self._cache(kvs)
        compose_ns = time.perf_counter_ns() - t
        res = self._decode(cache, pos, q, max_tokens, started, cancelled)
        res.update(context_tokens=prompt, compose_ns=compose_ns, mode="segments")
        return res

    def generate_texts(self, texts, query, max_tokens,
                       started: int | None = None,
                       cancelled: Callable[[], bool] = lambda: False) -> dict:
        started = started or time.perf_counter_ns()
        ids, max_tokens = self.prepare_texts(texts, query, max_tokens)
        return self.run_texts(ids, max_tokens, started, cancelled)

    @torch.inference_mode()
    def run_texts(self, ids: list[int], max_tokens: int, started: int,
                  cancelled: Callable[[], bool] = lambda: False) -> dict:
        res = self._decode(None, 0, ids, max_tokens, started, cancelled)
        res.update(context_tokens=len(ids), compose_ns=0, mode="texts")
        return res

    def prompt_ids(self, texts: list, query) -> list[int]:
        """The full prompt as token ids: what the text path runs, and the
        tokens the segment path stands for."""
        ids = list(self.prefix_ids)
        for i, t in enumerate(texts):
            ids += self.record_ids(t, i)
        return ids + self.query_ids(query)
