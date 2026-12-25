"""Shared pieces of the experiment scripts: the resumable results file,
asking a batch of questions, and the statistics used in the report."""

from __future__ import annotations

import json
import os
import random

import data
from methods import Cx, Method, stack
from model import Runner

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.environ.get("COMPOSE_RESULTS") or os.path.join(HERE, "results")
SEED = 20261225
MAX_NEW = 10
BATCH = 16


class Log:
    """Append-only JSON lines. A row is one (context, method, question type)
    with its answers; rows already present are skipped on a rerun."""

    def __init__(self, name: str, key: tuple[str, ...]):
        os.makedirs(RESULTS, exist_ok=True)
        self.path = os.path.join(RESULTS, name)
        self.key = key
        self.seen = set()
        if os.path.exists(self.path):
            for line in open(self.path):
                row = json.loads(line)
                self.seen.add(tuple(row[k] for k in key))
        self.f = open(self.path, "a")

    def has(self, **kw) -> bool:
        return tuple(kw[k] for k in self.key) in self.seen

    def add(self, row: dict):
        self.seen.add(tuple(row[k] for k in self.key))
        self.f.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.f.flush()


def ask(r: Runner, cx: Cx, m: Method, qs: list[dict]) -> list[str]:
    """Answers of one method to a list of questions over one context."""
    outs = []
    for i in range(0, len(qs), BATCH):
        part = qs[i:i + BATCH]
        qids = [r.query_ids(m.wrap(q["q"])) for q in part]
        if m.per_question:
            sts = [m.build(cx, q) for q in part]
            if len({s.n for s in sts}) > 1:  # contexts of different lengths: one at a time
                for s, ids in zip(sts, qids):
                    outs += r.answer_batch(s, [ids], MAX_NEW, m.bias(cx, s) if m.bias else None)
                continue
            st = stack(sts)
        else:
            st = m.build(cx, None) if i == 0 else st  # noqa: F821
        bias = m.bias(cx, st) if m.bias else None
        outs += r.answer_batch(st, qids, MAX_NEW, bias)
    return outs


def row(base: dict, qs: list[dict], outs: list[str]) -> dict:
    return {**base,
            "gold": [q["gold"] for q in qs],
            "out": outs,
            "ok": [int(data.score(q, o)) for q, o in zip(qs, outs)],
            "bucket": [q["bucket"] for q in qs],
            "target": [q["target"] for q in qs]}


def load(name: str) -> list[dict]:
    path = os.path.join(RESULTS, name)
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


# statistics: contexts are the sampling unit, questions within one context
# are not independent, so intervals resample contexts

def boot(groups: list[list[float]], n=2000, seed=0) -> tuple[float, float, float]:
    """Mean over all items and a 95% interval from resampling groups."""
    tot = sum(sum(g) for g in groups)
    cnt = sum(len(g) for g in groups)
    if cnt == 0:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    sums = [(sum(g), len(g)) for g in groups]
    means = []
    for _ in range(n):
        s = c = 0
        for _ in sums:
            a, b = sums[rng.randrange(len(sums))]
            s += a
            c += b
        means.append(s / c if c else 0.0)
    means.sort()
    return tot / cnt, means[int(0.025 * n)], means[int(0.975 * n) - 1]
