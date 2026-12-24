"""The model: encode one record to a KV segment, generate from segments or
from text.

Prompt layout, the same for both paths:

    PREFIX  record_1 "\\n"  record_2 "\\n" ...  query QUERY_END

Every piece (the prefix, each record with its newline, the query with its
end marker) is tokenized on its own and the ids are concatenated, so the
text path sees exactly the token sequence the segment path represents. A
record is tokenized together with its newline because the tokenizer merges
".\n" into one token, as it would in a prompt written as one string.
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
        self._prefix = [(l.keys, l.values) for l in out.past_key_values.layers]

    # tokens

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def user_ids(self, text, what: str, end: str = "") -> list[int]:
        """Token ids for caller-supplied text followed by `end`. Control
        tokens are refused so a record cannot close the user turn and speak
        as the system."""
        if not isinstance(text, str):
            raise RequestError("bad_request", f"{what} must be a string")
        if not text.strip():
            raise RequestError("bad_request", f"{what} is empty")
        if len(text.encode()) > self.limits.max_text_bytes:
            raise RequestError(
                "too_large", f"{what} is over {self.limits.max_text_bytes} bytes", 413)
        ids = self._ids(text + end)
        if self._forbidden.intersection(ids):
            raise RequestError("bad_text", f"{what} contains a model control token")
        return ids

    def record_ids(self, text) -> list[int]:
        ids = self.user_ids(text, "record text", RECORD_END)
        if len(ids) > self.limits.max_record_tokens:
            raise RequestError(
                "too_large",
                f"record is {len(ids)} tokens, limit is {self.limits.max_record_tokens}", 413)
        return ids

    def _budget(self, prompt_tokens: int, max_tokens) -> int:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise RequestError("bad_request", "max_tokens must be a positive integer")
        if max_tokens > self.limits.max_new_tokens:
            raise RequestError(
                "too_large", f"max_tokens is over {self.limits.max_new_tokens}", 413)
        if prompt_tokens + max_tokens > self.max_positions:
            raise RequestError(
                "context_size",
                f"prompt of {prompt_tokens} tokens plus {max_tokens} new tokens does not fit "
                f"the window of {self.max_positions}", 422)
        return max_tokens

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

    @torch.inference_mode()
    def encode(self, text) -> wire.Segment:
        """Encode one record after the shared prefix and keep only its own KV."""
        ids = self.record_ids(text)
        base = len(self.prefix_ids)
        out = self._forward(ids, base, self._cache(self._prefix))
        keys, values = [], []
        for layer in out.past_key_values.layers:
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
            cache = o.past_key_values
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

    @torch.inference_mode()
    def generate_segments(self, segs: list[wire.Segment], query, max_tokens,
                          started: int | None = None,
                          cancelled: Callable[[], bool] = lambda: False) -> dict:
        started = started or time.perf_counter_ns()
        if len(segs) > self.limits.max_records:
            raise RequestError("too_large", f"over {self.limits.max_records} segments", 413)
        for i, s in enumerate(segs):
            if s.key != self.key:
                raise RequestError(
                    "fingerprint_mismatch", f"segment {i} was built by a different model", 409)
        q = self.user_ids(query, "query") + self.query_end_ids
        prompt = len(self.prefix_ids) + sum(s.tokens for s in segs) + len(q)
        max_tokens = self._budget(prompt, max_tokens)
        t = time.perf_counter_ns()
        kvs, pos = self.compose(segs)
        cache = self._cache(kvs)
        compose_ns = time.perf_counter_ns() - t
        res = self._decode(cache, pos, q, max_tokens, started, cancelled)
        res.update(context_tokens=prompt, compose_ns=compose_ns, mode="segments")
        return res

    @torch.inference_mode()
    def generate_texts(self, texts, query, max_tokens,
                       started: int | None = None,
                       cancelled: Callable[[], bool] = lambda: False) -> dict:
        started = started or time.perf_counter_ns()
        if not isinstance(texts, list):
            raise RequestError("bad_request", "texts must be a list")
        if len(texts) > self.limits.max_records:
            raise RequestError("too_large", f"over {self.limits.max_records} texts", 413)
        ids = self.prompt_ids(texts, query)
        max_tokens = self._budget(len(ids), max_tokens)
        res = self._decode(None, 0, ids, max_tokens, started, cancelled)
        res.update(context_tokens=len(ids), compose_ns=0, mode="texts")
        return res

    def prompt_ids(self, texts: list, query) -> list[int]:
        """The full prompt as token ids: what the text path runs and what the
        segment path stands for."""
        ids = list(self.prefix_ids)
        for t in texts:
            ids += self.record_ids(t)
        return ids + self.user_ids(query, "query") + self.query_end_ids
