"""Ways to turn stored records into a context the model can answer from.

Every method is a function build(cx, q) -> State (plus an optional rewrite
of the question and an optional attention bias). `cx` holds what the store
would hold for one set of records; `q` is the question dict, which only the
oracle ordering looks at. Timing a method is timing build() plus one forward
of the question, so the accuracy and the cost come from the same code.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

import torch

import data
from model import ROOM, Runner, State

SEP_TEXT = "---\n"
STUB = "End of records. Answer the question using the records above.\n"
DUMMY_SEED = 7
FRESH_SEEDS = (7, 1, 2, 3)
GENERIC = "Record 0: This line is a placeholder.\nRecord 0: This line is also a placeholder.\n"


class Cx:
    """One set of records and everything stored for them."""

    def __init__(self, r: Runner, recs: list[dict], keep: tuple[int, ...] = (),
                 kind: str = "template"):
        self.r = r
        self.kind = kind
        self.recs = recs
        self.ids = [r.eng.record_ids(x["text"]) for x in recs]
        self.keep = keep
        self._c: dict = {}

    def sub(self, idx: list[int]) -> "Cx":
        """The same stored records, a subset or another order. Shares the
        stored segments; nothing is recomputed."""
        c = Cx.__new__(Cx)
        c.r, c.keep, c.kind = self.r, self.keep, self.kind
        c.recs = [self.recs[i] for i in idx]
        c.ids = [self.ids[i] for i in idx]
        c._c = {}
        for key in ("segs",) + tuple(k for k in self._c if isinstance(k, tuple) and k[0] == "nb"):
            if key in self._c:
                c._c[key] = [self._c[key][i] for i in idx]
        return c

    @property
    def n(self):
        return len(self.recs)

    @property
    def flat(self) -> list[int]:
        return [t for x in self.ids for t in x]

    def spans(self, lens=None) -> list[tuple[int, int]]:
        out, p = [], self.r.P
        for n in lens or [len(x) for x in self.ids]:
            out.append((p, p + n))
            p += n
        return out

    @property
    def segs(self):
        if "segs" not in self._c:
            self._c["segs"] = self.r.encode(self.ids, keep=self.keep)
        return self._c["segs"]

    @property
    def text(self) -> State:
        if "text" not in self._c:
            self._c["text"] = self.r.text_state(self.ids)
        return self._c["text"]

    def nb(self, k) -> list:
        """Segments encoded after k real preceding records, or after the
        fixed generic lines when k == 'generic'."""
        key = ("nb", k)
        if key not in self._c:
            if k == "generic":
                g = self.r.ids(GENERIC)
                before = [g for _ in self.ids]
            elif isinstance(k, tuple):
                self._c[key] = self.r.encode(self.ids, after=self.dummy_ids(*k))
                return self._c[key]
            else:
                before = [[t for x in self.ids[max(0, i - k):i] for t in x]
                          for i in range(self.n)]
            self._c[key] = self.r.encode(self.ids, before=before)
        return self._c[key]

    def dummy(self, which, count: int) -> list[dict]:
        """`count` fixed made-up records. `which` is 'same' (this context's
        kind, names from the pool the real records use: the first version,
        kept so its results can be reproduced), 'other' (another kind), or
        ('fresh', seed): this context's kind, names from a pool no real
        record uses. They are the same for every record and every context,
        so a segment encoded after them depends on nothing else in the
        store."""
        if isinstance(which, tuple):
            return data.records(which[1], self.kind, "dummy", count, fresh=True)
        other = {"template": "unrelated", "entity": "unrelated", "unrelated": "template"}
        kind = self.kind if which == "same" else other[self.kind]
        return data.records(DUMMY_SEED, kind, "dummy", count)

    def dummy_ids(self, which, count: int) -> list[int]:
        return [t for x in self.dummy(which, count) for t in self.r.eng.record_ids(x["text"])]

    def dummy_block(self, which: str, count: int):
        key = ("block", which, count)
        if key not in self._c:
            self._c[key] = self.r.encode([self.dummy_ids(which, count)])[0]
        return self._c[key]

    def sep(self):
        if "sep" not in self._c:
            self._c["sep"] = self.r.encode([self.r.ids(SEP_TEXT)])[0]
        return self._c["sep"]


@dataclass
class Method:
    name: str
    build: Callable  # (cx, q) -> State
    per_question: bool = False
    wrap: Callable = lambda s: s
    bias: Callable | None = None  # (cx, st) -> float [st.n] or None
    note: str = ""
    extra: dict = field(default_factory=dict)


def plain(cx, q=None, room=ROOM):
    return cx.r.compose(cx.segs, room)


def text(cx, q=None):
    # a fresh pass every time when timing; the cached one otherwise
    return cx.text


def with_sep(cx, q=None):
    segs = []
    for i, s in enumerate(cx.segs):
        if i:
            segs.append(cx.sep())
        segs.append(s)
    return cx.r.compose(segs)


def rewrite_slots(cx, slots: list[int]):
    """Compose, then recompute the record tokens at `slots` in context."""
    r = cx.r
    st = plain(cx)
    if slots:
        flat = cx.flat
        slots = sorted(slots)
        r.rewrite(st, torch.tensor(slots), [flat[s - r.P] for s in slots])
    return st


def rc_first(k):
    return lambda cx, q=None: rewrite_slots(
        cx, [s for a, b in cx.spans() for s in range(a, min(b, a + k))])


def rc_last(k):
    return lambda cx, q=None: rewrite_slots(
        cx, [s for a, b in cx.spans() for s in range(max(a, b - k), b)])


def rc_random(p, seed=0):
    def f(cx, q=None):
        g = torch.Generator().manual_seed(seed + len(cx.flat))
        T = len(cx.flat)
        pick = torch.randperm(T, generator=g)[: math.ceil(p * T)]
        return rewrite_slots(cx, (pick + cx.r.P).tolist())
    return f


def deviation(cx, st: State, upto: int = 2) -> torch.Tensor:
    """How far each record token's independent KV is from its in-context KV
    at layer upto-1, measured by running only the first `upto` layers over
    the records in context. One number per record token."""
    r = cx.r
    scratch = r.prefix_state(len(cx.flat))
    r.append(scratch, cx.flat, hi=upto)
    l = upto - 1
    a, b = r.P, r.P + len(cx.flat)
    dk = (scratch.k[l][0, :, a:b] - st.k[l][0, :, a:b]).pow(2).sum((0, 2))
    dv = (scratch.v[l][0, :, a:b] - st.v[l][0, :, a:b]).pow(2).sum((0, 2))
    nk = scratch.k[l][0, :, a:b].pow(2).sum((0, 2))
    nv = scratch.v[l][0, :, a:b].pow(2).sum((0, 2))
    return dk / nk + dv / nv


def rc_dev(p, upto=2):
    def f(cx, q=None):
        r = cx.r
        st = plain(cx)
        d = deviation(cx, st, upto)
        pick = d.topk(math.ceil(p * len(d))).indices.sort().values + r.P
        flat = cx.flat
        r.rewrite(st, pick, [flat[s - r.P] for s in pick.tolist()])
        return st
    return f


def rc_oracle(p):
    """Pick by the true deviation over all layers. Needs the full text pass,
    so it is a bound on what selection can do, not a method."""
    def f(cx, q=None):
        r = cx.r
        st = plain(cx)
        a, b = r.P, st.n
        d = torch.zeros(b - a)
        for l in range(r.L):
            for x, y in ((cx.text.k[l], st.k[l]), (cx.text.v[l], st.v[l])):
                d += (x[0, :, a:b] - y[0, :, a:b]).pow(2).sum((0, 2)) / x[0, :, a:b].pow(2).sum((0, 2))
        return rewrite_slots(cx, (d.topk(math.ceil(p * len(d))).indices + a).tolist())
    return f


def upper_ctx(s):
    """Layers below s from the store; layers s and up recomputed in context
    from the stored hidden states that enter layer s."""
    def f(cx, q=None):
        r = cx.r
        st = r.compose(cx.segs, layers=range(s))
        end, st.n = st.n, r.P
        h = torch.cat([x["h"][s] for x in cx.segs], 0)[None]
        r.append(st, h=h, lo=s)
        assert st.n == end
        return st
    return f


def lower_ctx(s):
    """Layers below s recomputed in context; layers s and up from the store."""
    def f(cx, q=None):
        r = cx.r
        st = r.compose(cx.segs, layers=range(s, r.L))
        end, st.n = st.n, r.P
        r.append(st, cx.flat, hi=s)
        st.n = end
        return st
    return f


def bridge(make_text):
    def f(cx, q=None):
        ids = cx.r.ids(make_text(cx))
        st = plain(cx, room=ROOM + len(ids))
        cx.r.append(st, ids)
        return st
    return f


def neighbour(k):
    return lambda cx, q=None: cx.r.compose(cx.nb(k))


def rc_records(which):
    """Recompute whole records in place: the question's target records
    ('target', an oracle) or all the others ('others')."""
    def f(cx, q):
        t = set(q["target"])
        return rewrite_slots(cx, [s for i, (a, b) in enumerate(cx.spans())
                                  if (i in t) == (which == "target") for s in range(a, b)])
    return f


def reread_target(cx, q):
    """Append the text of the target records after the composed segments."""
    ids = [t for i in sorted(q["target"]) for t in cx.ids[i]]
    st = plain(cx, room=ROOM + len(ids))
    cx.r.append(st, ids)
    return st


def dummy_prefix(k):
    """The made-up records become part of the shared prefix: every record
    is encoded after them and they stay in the context at read time."""
    def f(cx, q=None):
        return cx.r.compose([cx.dummy_block("same", k)] + cx.nb(("same", k)))
    return f


def order(cx, q, how) -> list[int]:
    """A read order for the records. Segments are position-free, so any
    order costs the same.
      "target"   the question's target records last (an oracle)
      "lex"      by word overlap with the question, best match last
      ("at", j)  the target j-th from the end, to see how exact a ranking
                 has to be"""
    if how == "lex":
        score = lexical_scores(cx, q)
        return sorted(range(cx.n), key=lambda i: score[i])
    t = sorted(q["target"])
    rest = [i for i in range(cx.n) if i not in t]
    if how == "target" or not t:
        return rest + t
    cut = len(rest) - (how[1] - 1)
    return rest[:cut] + t + rest[cut:]


def ordered(how, k=None):
    """Compose in a chosen order: plain segments, or the ones encoded after
    made-up records when k is given."""
    def f(cx, q):
        segs = cx.segs if k is None else cx.nb(k)
        return cx.r.compose([segs[i] for i in order(cx, q, how)])
    return f


def masked(cx, q=None):
    """Control: the plain prompt at its true positions, with attention from
    one record to another switched off."""
    r = cx.r
    T = len(cx.flat)
    mask = torch.zeros(T, r.P + T, dtype=torch.bool)
    mask[:, : r.P] = True
    for a, b in cx.spans():
        mask[a - r.P:b - r.P, a:b] = torch.tril(torch.ones(b - a, b - a, dtype=torch.bool))
    st = r.prefix_state(T + ROOM)
    r.append(st, cx.flat, mask=mask)
    return st


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def lexical_scores(cx, q) -> list[float]:
    """Rare-word overlap of each record with the question. On these records
    the target nearly always scores highest, which a real store cannot
    count on."""
    docs = [words(x["text"]) for x in cx.recs]
    df = {}
    for d in docs:
        for w in d:
            df[w] = df.get(w, 0) + 1
    qw = words(q["q"])
    return [sum(math.log(1 + len(docs) / df[w]) for w in qw & d) for d in docs]


def lexical_top(cx, q, k):
    score = lexical_scores(cx, q)
    return sorted(sorted(range(cx.n), key=lambda i: -score[i])[:k])


def attention_top(cx, q, k, st):
    """Records ranked by the attention the composed context gives them from
    the end of the question, summed over layers."""
    w = cx.r.attention(st, cx.r.query_ids(q["q"])).sum(0)
    mass = [float(w[a:b].sum()) for a, b in cx.spans()]
    return sorted(sorted(range(cx.n), key=lambda i: -mass[i])[:k])


def reread(pick: str, k: int):
    """Append the text of k chosen records after the composed segments."""
    def f(cx, q):
        r = cx.r
        st = plain(cx, room=ROOM + sum(sorted(len(x) for x in cx.ids)[-k:]))
        idx = lexical_top(cx, q, k) if pick == "lex" else attention_top(cx, q, k, st)
        r.append(st, [t for i in idx for t in cx.ids[i]])
        return st
    return f


def only_text(pick: str, k: int):
    """Retrieve and read: no segments at all, the prefix and the text of k
    chosen records."""
    def f(cx, q):
        idx = sorted(q["target"]) if pick == "target" else lexical_top(cx, q, k)
        return cx.r.text_state([cx.ids[i] for i in idx])
    return f


def ranking(cx, q, how: str) -> list[int]:
    """Record indices, best first, from a ranker that may be wrong.
      "lex"   the lexical ranker as it is (on this data: target first)
      "r2", "r3"    fault injection: the target forced to rank 2 or 3, the
                    places above it taken by the next-best lexical matches
                    (ties broken by nearness in store order)
      "n10", "n30"  with that probability in percent the target is put at
                    a random rank from 2 to 5; otherwise as "lex" """
    s = lexical_scores(cx, q)
    t = q["target"][0]
    base = sorted(range(cx.n), key=lambda i: (-s[i], abs(i - t)))
    if how == "lex":
        return base
    others = [i for i in base if i != t]
    if how[0] == "r":
        j = int(how[1:])
    else:
        rng = data._rng("noisy", how, cx.recs[0]["text"], q["q"])
        if rng.random() >= int(how[1:]) / 100:
            return base
        j = rng.randint(2, 5)
    return others[:j - 1] + [t] + others[j - 1:]


def ranked_text(how: str, k: int):
    """Retrieve and read with the given ranker: the text of its top k."""
    def f(cx, q):
        return cx.r.text_state([cx.ids[i] for i in sorted(ranking(cx, q, how)[:k])])
    return f


def ranked_segments(how: str, k: int):
    """Made-up-prefix segments in store order, with the ranker's top k
    moved to the end, best last."""
    def f(cx, q):
        top = ranking(cx, q, how)[:k]
        segs = cx.nb((("fresh", DUMMY_SEED), 16))
        rest = [i for i in range(cx.n) if i not in top]
        return cx.r.compose([segs[i] for i in rest + top[::-1]])
    return f


RANKERS = ("r2", "r3", "n10", "n30")


def kscale(c):
    """Multiply the record keys by c: sharper attention among record tokens
    and more of it relative to the prefix and the question."""
    def f(cx, q=None):
        st = plain(cx)
        for k in st.k:
            k[:, :, cx.r.P:st.n] *= c
        return st
    return f


def record_bias(b):
    def f(cx, st):
        m = torch.zeros(st.n)
        m[cx.r.P:] = b
        return m
    return f


def stack(states: list[State]) -> State:
    n = states[0].n
    assert all(s.n == n for s in states)
    return State([torch.cat([s.k[l][:, :, :n] for s in states]) for l in range(len(states[0].k))],
                 [torch.cat([s.v[l][:, :, :n] for s in states]) for l in range(len(states[0].v))], n)


def split_points(L: int) -> list[int]:
    return sorted({round(L * f) for f in (1 / 7, 2 / 7, 1 / 2, 5 / 7, 6 / 7)})


def repeat(s: str) -> str:
    return s + "\n" + s


def registry(L: int) -> dict[str, Method]:
    """Every method in the study, by name."""
    best = ("same", 16)
    ms = [
        Method("text", text, note="plain prompt"),
        Method("seg", plain, note="plain composition"),
        Method("masked", masked, note="control"),
        # 1. order and layout
        Method("text+repeat_q", text, wrap=repeat),
        Method("target_last", ordered("target"), per_question=True, note="oracle order"),
        Method("sep", with_sep),
        Method("repeat_q", plain, wrap=repeat),
        Method("target_last+repeat_q", ordered("target"), per_question=True, wrap=repeat),
        Method("lex_last", ordered("lex"), per_question=True),
    ]
    # 2. partial recompute of tokens
    ms += [Method(f"rc_first_{k}", rc_first(k)) for k in (1, 2, 4, 8)]
    ms += [Method("rc_last_8", rc_last(8))]
    ms += [Method(f"rc_dev_{p}", rc_dev(p / 100)) for p in (1, 5, 10, 20, 40, 80)]
    ms += [Method("rc_random_20", rc_random(0.20)), Method("rc_oracle_20", rc_oracle(0.20))]
    # 3. layer split
    ms += [Method(f"upper_ctx_{s}", upper_ctx(s)) for s in split_points(L)]
    ms += [Method(f"lower_ctx_{s}", lower_ctx(s)) for s in split_points(L)]
    # 4. bridge
    ms += [
        Method("bridge_stub", bridge(lambda cx: STUB)),
        Method("bridge_ids", bridge(lambda cx: "Records present: " + ", ".join(
            str(x["id"]) for x in cx.recs) + ".\n")),
        Method("bridge_keys", bridge(lambda cx: "Index: " + "; ".join(
            f"{x['id']} {x['subject']}" for x in cx.recs) + ".\n")),
    ]
    # 5. context at write time
    ms += [Method("nb_generic", neighbour("generic"))]
    ms += [Method(f"nb_prev_{k}", neighbour(k)) for k in (1, 2, 4, 8)]
    ms += [Method(f"nb_dummy_{k}", neighbour(("same", k))) for k in (2, 4, 8, 16, 32)]
    ms += [Method("nb_dummyx_4", neighbour(("other", 4))),
           Method("nb_dummyx_16", neighbour(("other", 16)))]
    # 6. others
    ms += [
        Method("pfx_dummy_16", dummy_prefix(16)),
        Method("nb_dummy_16+target_last", ordered("target", best), per_question=True, note="oracle order"),
        Method("nb_dummy_16+lex_last", ordered("lex", best), per_question=True),
        Method("rc_target", rc_records("target"), per_question=True, note="oracle"),
        Method("rc_others", rc_records("others"), per_question=True, note="oracle"),
        Method("reread_target", reread_target, per_question=True, note="oracle"),
        Method("only_target_text", only_text("target", 0), per_question=True, note="oracle"),
        Method("reread_lex_1", reread("lex", 1), per_question=True),
        Method("reread_lex_3", reread("lex", 3), per_question=True),
        Method("reread_attn_1", reread("attn", 1), per_question=True),
        Method("kscale_0.9", kscale(0.9)),
        Method("kscale_1.1", kscale(1.1)),
        Method("bias_+1", plain, bias=record_bias(1.0)),
    ]
    ms += [Method(f"nb_dummy_16+target_at_{j}", ordered(("at", j), best), per_question=True)
           for j in (2, 4, 8)]
    # added after review: retrieve-and-read with a real ranker, and made-up
    # records whose names no real record uses, for four draws
    ms += [Method(f"only_lex_{k}_text", only_text("lex", k), per_question=True) for k in (1, 2, 3)]
    for seed in FRESH_SEEDS:
        tag = "nb_fresh_16" if seed == DUMMY_SEED else f"nb_fresh_16_s{seed}"
        k = (("fresh", seed), 16)
        ms += [Method(tag, neighbour(k)),
               Method(f"{tag}+target_last", ordered("target", k), per_question=True, note="oracle order"),
               Method(f"{tag}+lex_last", ordered("lex", k), per_question=True)]
    ms += [Method(f"nb_fresh_16+target_at_{j}", ordered(("at", j), (("fresh", DUMMY_SEED), 16)),
                  per_question=True) for j in (2, 4)]
    # a ranker that is wrong: see ranking()
    for how in ("lex",) + RANKERS:
        ms += [Method(f"top1_text@{how}", ranked_text(how, 1), per_question=True),
               Method(f"top3_text@{how}", ranked_text(how, 3), per_question=True),
               Method(f"top5_text@{how}", ranked_text(how, 5), per_question=True),
               Method(f"fresh_top1_last@{how}", ranked_segments(how, 1), per_question=True),
               Method(f"fresh_top3_last@{how}", ranked_segments(how, 3), per_question=True)]
    return {m.name: m for m in ms}
