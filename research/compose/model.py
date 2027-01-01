"""Model access for the composition study.

Loads the model through the sidecar's Engine so the prefix, tokenization and
rotation are the product's own, and adds a layer-by-layer forward that the
sidecar does not need: start at any layer, write recomputed KV into chosen
slots, attend under an arbitrary mask. check.py verifies it against the
Engine and against the plain Hugging Face forward.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "runtime"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engram_runtime.engine import Engine, rotate  # noqa: E402

MODELS = {"1.5B": "Qwen/Qwen2.5-1.5B-Instruct", "0.5B": "Qwen/Qwen2.5-0.5B-Instruct"}
ROOM = 96  # spare slots after a context for the query and the answer


class State:
    """Per-layer K and V buffers, [1, kv_heads, capacity, head_dim], of which
    the first n slots are filled. Slot i holds the token at position i."""

    def __init__(self, k, v, n):
        self.k, self.v, self.n = k, v, n

    @classmethod
    def of(cls, kvs, room=ROOM):
        """Copy a list of per-layer (K, V) into buffers with spare room."""
        n = kvs[0][0].shape[2]
        ks, vs = [], []
        for k, v in kvs:
            b, h, _, d = k.shape
            kb = torch.empty(b, h, n + room, d)
            vb = torch.empty(b, h, n + room, d)
            kb[:, :, :n] = k
            vb[:, :, :n] = v
            ks.append(kb)
            vs.append(vb)
        return cls(ks, vs, n)

    def kvs(self):
        return [(k[:, :, : self.n], v[:, :, : self.n]) for k, v in zip(self.k, self.v)]

    def nbytes(self):
        return sum(2 * k[:, :, : self.n].numel() * 4 for k in self.k)


class Runner:
    def __init__(self, name: str):
        self.eng = Engine(MODELS.get(name, name))
        self.name = name
        self.tok = self.eng.tok
        self.m = self.eng.model.model
        self.head = self.eng.model.lm_head
        self.layers = list(self.m.layers)
        self.L = len(self.layers)
        cfg = self.eng.model.config
        self.nh = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.g = self.nh // self.nkv
        self.D = cfg.hidden_size // cfg.num_attention_heads
        self.hidden = cfg.hidden_size
        self.P = len(self.eng.prefix_ids)
        self.prefix = self.eng._prefix
        self.stop = self.eng._stop
        self._ext: dict = {}  # KV of longer shared prefixes, by their extra tokens

    # pieces

    def ids(self, text: str) -> list[int]:
        return self.eng._ids(text)

    def embed(self, ids) -> torch.Tensor:
        return self.m.embed_tokens(torch.as_tensor(ids).reshape(1, -1) if not torch.is_tensor(ids) else ids)

    def rope(self, pos: torch.Tensor):
        """cos, sin of shape [B, 1, T, D] for positions [B, T] or [T]."""
        if pos.dim() == 1:
            pos = pos[None]
        cos, sin = self.m.rotary_emb(torch.zeros(1), pos)
        return cos[:, None], sin[:, None]

    def block(self, l: int, h, cos, sin, put, mask, tap=None):
        """One decoder layer. `put(l, k, v)` stores the new keys and values
        and returns the K and V to attend over. `mask` is None, a bool
        [T, S] (True = may attend) or a float [T, S] added to the scores."""
        layer = self.layers[l]
        a = layer.self_attn
        x = layer.input_layernorm(h)
        b, t, _ = x.shape
        q = a.q_proj(x).view(b, t, self.nh, self.D).transpose(1, 2)
        k = a.k_proj(x).view(b, t, self.nkv, self.D).transpose(1, 2)
        v = a.v_proj(x).view(b, t, self.nkv, self.D).transpose(1, 2)
        half = self.D // 2
        q = q * cos + torch.cat([-q[..., half:], q[..., :half]], -1) * sin
        k = k * cos + torch.cat([-k[..., half:], k[..., :half]], -1) * sin
        K, V = put(l, k, v)
        # grouped attention without repeating K and V per query head: fold
        # the g query heads that share a KV head into the token axis
        q = q.reshape(b, self.nkv, self.g * t, self.D)
        m = mask
        if m is not None and self.g > 1:
            m = m.repeat(self.g, 1)
        if tap is not None:
            # attention of the last new token, averaged over heads: [S]
            last = q[0, :, t - 1::t]  # [nkv, g, D]
            w = torch.softmax(last @ K[0].transpose(1, 2) * self.D ** -0.5, -1)
            tap(l, w.mean((0, 1)))
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=m)
        o = o.reshape(b, self.nh, t, self.D).transpose(1, 2).reshape(b, t, -1)
        h = h + a.o_proj(o)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def logits(self, h_last):
        return self.head(self.m.norm(h_last))

    # running tokens against a state

    @torch.inference_mode()
    def append(self, st: State, ids=None, h=None, lo=0, hi=None, mask=None, keep=None,
               tap=None):
        """Run new tokens after the state's n tokens through layers [lo, hi),
        appending their KV. Give `ids`, or `h` (hidden states entering layer
        lo). Returns the hidden states leaving layer hi-1; with `keep`, a
        dict of hidden states entering the listed layers as well."""
        hi = self.L if hi is None else hi
        if h is None:
            h = self.embed(ids)
        t = h.shape[1]
        n = st.n
        cos, sin = self.rope(torch.arange(n, n + t))
        if mask is None and t > 1:
            mask = torch.ones(t, n + t, dtype=torch.bool)
            mask[:, n:] = torch.tril(torch.ones(t, t, dtype=torch.bool))

        def put(l, k, v):
            st.k[l][:, :, n:n + t] = k
            st.v[l][:, :, n:n + t] = v
            return st.k[l][:, :, : n + t], st.v[l][:, :, : n + t]

        kept = {}
        for l in range(lo, hi):
            if keep is not None and l in keep:
                kept[l] = h.clone()
            h = self.block(l, h, cos, sin, put, mask, tap)
        if hi == self.L:
            st.n = n + t
        return (h, kept) if keep is not None else h

    @torch.inference_mode()
    def rewrite(self, st: State, slots: torch.Tensor, ids, lo=0, hi=None):
        """Recompute the tokens at `slots` (ascending positions inside the
        state) in place: each attends to everything before it, including
        slots rewritten earlier in the same call."""
        hi = self.L if hi is None else hi
        h = self.embed(ids)
        cos, sin = self.rope(slots)
        mask = torch.arange(st.n)[None, :] <= slots[:, None]

        def put(l, k, v):
            st.k[l][:, :, slots] = k
            st.v[l][:, :, slots] = v
            return st.k[l][:, :, : st.n], st.v[l][:, :, : st.n]

        for l in range(lo, hi):
            h = self.block(l, h, cos, sin, put, mask)
        return h

    @torch.inference_mode()
    def answer(self, st: State, q_ids: list[int], max_new: int = 10, mask=None, timer=None):
        """Greedy decode after the state. Leaves st.n as it found it, so one
        state serves many questions. `mask` is an optional float row
        [n] added to the scores of the context slots for every new token."""
        n0 = st.n

        def m(t):
            if mask is None:
                return None
            full = torch.zeros(t, st.n + t)
            full[:, :n0] = mask
            if t > 1:
                full[:, st.n:] = torch.triu(torch.full((t, t), float("-inf")), 1)
            return full

        out = []
        x = q_ids
        try:
            while True:
                h = self.append(st, x, mask=m(len(x)))
                tkn = int(self.logits(h[:, -1]).argmax())
                if timer is not None and not out and "first" not in timer:
                    timer["first"] = True
                    timer["t"] = __import__("time").perf_counter()
                if tkn in self.stop:
                    break
                out.append(tkn)
                if len(out) >= max_new:
                    break
                x = [tkn]
        finally:
            st.n = n0
        return self.tok.decode(out, skip_special_tokens=True)

    @torch.inference_mode()
    def answer_batch(self, st: State, qs: list[list[int]], max_new: int = 10, bias=None):
        """Greedy decode for several questions at once. `st` holds one
        context shared by all questions, or one context per question (batch
        dimension equal to len(qs), all of the same length). The context is
        read, never written. `bias` is an optional float [n] added to the
        attention scores of the context slots. Gives the same text as
        answer() up to float rounding."""
        B = len(qs)
        n0 = st.n
        shared = st.k[0].shape[0] == 1
        width = max(len(q) for q in qs)
        cap = width + max_new
        ids = torch.zeros(B, width, dtype=torch.long)
        lens = torch.tensor([len(q) for q in qs])
        for j, q in enumerate(qs):
            ids[j, : len(q)] = torch.tensor(q)
        nk = [torch.zeros(B, self.nkv, cap, self.D) for _ in range(self.L)]
        nv = [torch.zeros(B, self.nkv, cap, self.D) for _ in range(self.L)]
        # which new slots hold real tokens, per question
        real = torch.zeros(B, cap, dtype=torch.bool)
        real[:, :width] = torch.arange(width)[None] < lens[:, None]
        scale = self.D ** -0.5
        half = self.D // 2
        out = [[] for _ in range(B)]
        done = [False] * B

        def run(x, pos, s0):
            """x [B, t] token ids written at new slots s0..s0+t."""
            t = x.shape[1]
            cos, sin = self.rope(pos)
            h = self.m.embed_tokens(x)
            # scores over [context | new slots up to s0+t]
            m = torch.zeros(B, 1, t, n0 + s0 + t)
            if bias is not None:
                m[..., :n0] = bias
            vis = real[:, None, : s0 + t].expand(B, t, s0 + t).clone()
            vis[:, :, s0:] &= torch.tril(torch.ones(t, t, dtype=torch.bool))
            m[:, 0, :, n0:].masked_fill_(~vis, float("-inf"))
            for l in range(self.L):
                layer = self.layers[l]
                a = layer.self_attn
                xh = layer.input_layernorm(h)
                q = a.q_proj(xh).view(B, t, self.nh, self.D).transpose(1, 2)
                k = a.k_proj(xh).view(B, t, self.nkv, self.D).transpose(1, 2)
                v = a.v_proj(xh).view(B, t, self.nkv, self.D).transpose(1, 2)
                q = q * cos + torch.cat([-q[..., half:], q[..., :half]], -1) * sin
                k = k * cos + torch.cat([-k[..., half:], k[..., :half]], -1) * sin
                nk[l][:, :, s0:s0 + t] = k
                nv[l][:, :, s0:s0 + t] = v
                q = q.reshape(B, self.nkv, self.g * t, self.D)
                Kc, Vc = st.k[l][:, :, :n0], st.v[l][:, :, :n0]
                if shared:
                    qf = q.transpose(0, 1).reshape(self.nkv, B * self.g * t, self.D)
                    sc = (qf @ Kc[0].transpose(1, 2)).view(self.nkv, B, self.g * t, n0).transpose(0, 1)
                else:
                    sc = q @ Kc.transpose(2, 3)
                sn = q @ nk[l][:, :, : s0 + t].transpose(2, 3)
                w = torch.cat([sc, sn], -1) * scale + m.repeat(1, 1, self.g, 1)
                w = torch.softmax(w, -1)
                if shared:
                    wf = w[..., :n0].transpose(0, 1).reshape(self.nkv, B * self.g * t, n0)
                    o = (wf @ Vc[0]).view(self.nkv, B, self.g * t, self.D).transpose(0, 1)
                else:
                    o = w[..., :n0] @ Vc
                o = o + w[..., n0:] @ nv[l][:, :, : s0 + t]
                o = o.reshape(B, self.nh, t, self.D).transpose(1, 2).reshape(B, t, -1)
                h = h + a.o_proj(o)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
            return h

        h = run(ids, n0 + torch.arange(width)[None].expand(B, width), 0)
        last = h[torch.arange(B), lens - 1]
        for step in range(max_new + 1):
            nxt = self.logits(last).argmax(-1)
            for j in range(B):
                if done[j]:
                    continue
                tkn = int(nxt[j])
                if tkn in self.stop:
                    done[j] = True
                else:
                    out[j].append(tkn)
                    if len(out[j]) >= max_new:
                        done[j] = True
            if all(done):
                break
            s0 = width + step
            real[:, s0] = True
            last = run(nxt[:, None], (n0 + lens + step)[:, None], s0)[:, 0]
        return [self.tok.decode(o, skip_special_tokens=True) for o in out]

    @torch.inference_mode()
    def attention(self, st: State, q_ids: list[int]) -> torch.Tensor:
        """Attention from the last question token to every context slot,
        averaged over heads: [layers, st.n]."""
        n0 = st.n
        rows = []
        self.append(st, q_ids, tap=lambda l, w: rows.append(w[:n0].clone()))
        st.n = n0
        return torch.stack(rows)

    @torch.inference_mode()
    def first_logits(self, st: State, q_ids: list[int]):
        n0 = st.n
        h = self.append(st, q_ids)
        st.n = n0
        return self.logits(h[:, -1])[0]

    # building contexts

    def prefix_state(self, room: int) -> State:
        return State.of(self.prefix, room)

    @torch.inference_mode()
    def text_state(self, rec_ids: list[list[int]], room=ROOM, chunk=1024) -> State:
        """The plain prompt: every record token computed in context."""
        flat = [t for r in rec_ids for t in r]
        st = self.prefix_state(len(flat) + room)
        for i in range(0, len(flat), chunk):
            self.append(st, flat[i:i + chunk])
        return st

    @torch.inference_mode()
    def encode(self, rec_ids: list[list[int]], before: list[list[int]] | None = None,
               keep: tuple[int, ...] = (), batch: int = 64, after: list[int] | None = None):
        """Encode each record on its own after the prefix (and after
        `before[i]` when given), keeping only the record's own KV. Returns a
        list of segments {k, v: per-layer [kv_heads, T, D], base, n, h} where
        h holds the hidden states entering the layers in `keep`. Records
        without a `before` run as a right-padded batch; padding comes after
        a record's tokens, so it cannot change them. `after` is one fixed
        token sequence that every record follows: a longer shared prefix."""

        def cut(st, row, base, n, kept):
            return {
                "k": [k[row, :, base:base + n].clone() for k in st.k],
                "v": [v[row, :, base:base + n].clone() for v in st.v],
                "base": base, "n": n,
                "h": {l: x[row, :n].clone() for l, x in kept.items()},
            }

        segs = []
        if before:
            for ids, pre in zip(rec_ids, before):
                st = self.prefix_state(len(pre) + len(ids))
                if pre:
                    self.append(st, pre)
                base = st.n
                _, kept = self.append(st, ids, keep=set(keep))
                segs.append(cut(st, 0, base, len(ids), kept))
            return segs
        pre = self.prefix
        if after:
            key = tuple(after)
            if key not in self._ext:
                st = self.prefix_state(len(after))
                self.append(st, after)
                self._ext[key] = [(k.clone(), v.clone()) for k, v in st.kvs()]
            pre = self._ext[key]
        base = pre[0][0].shape[2]
        for lo in range(0, len(rec_ids), batch):
            part = rec_ids[lo:lo + batch]
            width = max(len(x) for x in part)
            ids = torch.zeros(len(part), width, dtype=torch.long)
            for j, x in enumerate(part):
                ids[j, : len(x)] = torch.tensor(x)
            st = State.of([(k.expand(len(part), -1, -1, -1), v.expand(len(part), -1, -1, -1))
                           for k, v in pre], width)
            _, kept = self.append(st, ids, keep=set(keep))
            for j, x in enumerate(part):
                segs.append(cut(st, j, base, len(x), kept))
        return segs

    def compose(self, segs, room=ROOM, layers=None) -> State:
        """Prefix KV, then each segment with its keys rotated to its place,
        as the sidecar does. `layers` limits which layers are filled."""
        total = sum(s["n"] for s in segs)
        st = self.prefix_state(total + room)
        pos = self.P
        deltas = []
        for s in segs:
            deltas.append(torch.full((s["n"],), pos - s["base"], dtype=torch.int64))
            pos += s["n"]
        if segs:
            delta = torch.cat(deltas)
            for l in range(self.L) if layers is None else layers:
                k = rotate(torch.cat([s["k"][l] for s in segs], 1), delta, self.eng.inv_freq)
                st.k[l][0, :, self.P:pos] = k
                st.v[l][0, :, self.P:pos] = torch.cat([s["v"][l] for s in segs], 1)
        st.n = pos
        return st

    def query_ids(self, q: str) -> list[int]:
        return self.ids(q) + self.eng.query_end_ids
