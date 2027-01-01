"""Part 1: the text path against plain composition.

One factor at a time around "template" records with single-record lookups:
  number of records   2, 5, 10 (own contexts); 20, 50, 100, 200 (the first
                      N records of one 200-record family, so the four sizes
                      are the same records with more added)
  similarity          unrelated, template, entity at 20 records
  position            every lookup is tagged with the third it sits in
  question type       lookup, compare, count, absent/present at 5 and 20

usage: part1.py MODEL [scale]   scale < 1 runs a fraction of the contexts
"""

import sys
import time

import data
from harness import SEED, Log, ask, row
from methods import Cx, registry
from model import Runner, State

PER = 12  # questions of one type per context

# group, kind, records generated, views, contexts
GROUPS = [
    ("t2", "template", 2, (2,), 120),
    ("t5", "template", 5, (5,), 60),
    ("t10", "template", 10, (10,), 30),
    ("fam", "template", 200, (200, 100, 50, 20), 24),
    ("unrelated", "unrelated", 20, (20,), 24),
    ("entity", "entity", 20, (20,), 24),
]
TYPED = {("t5", 5), ("fam", 20)}  # where the other question types are asked


def questions(group, recs, n):
    qs = {"lookup": data.lookups(SEED, recs, n, PER)}
    if (group, n) in TYPED:
        per = min(PER, 2 * n)
        qs["compare"] = data.compares(SEED, recs, n, per)
        qs["count"] = data.counts(SEED, recs, n, per)
        ab = data.absents(SEED, recs, n, per)
        qs["absent"] = [q for q in ab if q["type"] == "absent"]
        qs["present"] = [q for q in ab if q["type"] == "present"]
    return qs


def main():
    name = sys.argv[1]
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    log = Log(f"part1_{name}.jsonl", ("group", "ctx", "n", "method", "type"))
    r = None
    ms = registry(1)
    t0 = time.time()
    for group, kind, nmax, views, count in GROUPS:
        for ctx in range(max(2, round(count * scale))):
            recs = data.records(SEED, kind, f"{group}:{ctx}", nmax)
            todo = [(n, m, t) for n in views for t in questions(group, recs, n) for m in ("text", "seg")
                    if not log.has(group=group, ctx=ctx, n=n, method=m, type=t)]
            if not todo:
                continue
            r = r or Runner(name)
            full = Cx(r, recs, kind=kind)
            for n in views:
                cx = full.sub(list(range(n)))
                # the text state of the first n records is the first slots of
                # the full one: later records cannot change earlier tokens
                cx._c["text"] = State(full.text.k, full.text.v, r.P + len(cx.flat))
                for t, qs in questions(group, recs, n).items():
                    for m in ("text", "seg"):
                        if (n, m, t) in todo:
                            outs = ask(r, cx, ms[m], qs)
                            log.add(row({"model": name, "group": group, "kind": kind, "ctx": ctx,
                                         "n": n, "method": m, "type": t}, qs, outs))
            print(f"{name} {group} ctx {ctx} done at {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
