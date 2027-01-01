"""Part 2: fixes, on the contexts and questions of Part 1.

Cells:
  A  template, 20 records, lookups       every method on the first 8
                                         contexts, the short list on all 24
  B  unrelated, 20 records, lookups      short list
  F  entity, 20 records, lookups         short list
  C  template, 20 records, other types   short list
  D  template, 50 records, lookups       short list, 12 contexts
  E  template, 200 records, lookups      segment methods only, 8 contexts
                                         (text and seg are in Part 1)
  K  template, 50 records, compare       12 contexts
  H  hard, 20 records, lookups           shared first names, reworded question

usage: part2.py MODEL [cells] [scale] [methods]
"""

import sys
import time

import data
import part1
from harness import SEED, Log, ask, row
from methods import Cx, registry, split_points
from model import Runner

PER = 9  # lookups per context: the first three of each position bucket

SCREEN = 8  # contexts on which every method runs in cell A
SHORT = ["text", "seg", "nb_dummy_16", "nb_dummy_16+target_last", "nb_dummy_16+lex_last",
         "reread_lex_1"]
AT = [f"nb_dummy_16+target_at_{j}" for j in (2, 4, 8)]
FRESH = ["nb_fresh_16", "nb_fresh_16+target_last"]
SEEDS = [f"nb_fresh_16_s{s}{t}" for s in (1, 2, 3) for t in ("", "+target_last")]
WRONG = [f"{m}@{how}" for how in ("lex", "r2", "r3", "n10", "n30")
         for m in ("top1_text", "top3_text", "top5_text", "fresh_top1_last", "fresh_top3_last")]
LISTS = {
    "A": SHORT + ["target_last", "lex_last", "nb_prev_4", "reread_lex_3", "only_lex_1_text",
                  "nb_fresh_16+lex_last"] + FRESH + SEEDS + WRONG,
    "B": SHORT + ["only_lex_1_text"] + FRESH,
    "F": SHORT + ["only_lex_1_text"] + FRESH,
    "C": ["text", "seg", "nb_dummy_16", "nb_dummy_16+lex_last", "reread_lex_3", "only_lex_1_text",
          "only_lex_2_text", "only_lex_3_text"] + FRESH,
    "D": SHORT + ["lex_last", "nb_dummy_32"] + AT + ["only_lex_1_text", "nb_fresh_16+target_at_2",
                                                     "nb_fresh_16+target_at_4"] + FRESH + SEEDS + WRONG,
    "E": SHORT[2:] + ["only_lex_1_text"] + FRESH + WRONG,
    "K": ["text", "seg", "only_lex_2_text"] + FRESH,
    "H": ["text", "seg", "lex_last", "only_lex_1_text", "only_target_text", "nb_fresh_16+lex_last"] + FRESH + WRONG,
}

# cell, group, kind, records, question types, contexts
CELLS = {
    "A": ("fam", "template", 20, ("lookup",), 24),
    "B": ("unrelated", "unrelated", 20, ("lookup",), 20),
    "F": ("entity", "entity", 20, ("lookup",), 20),
    "C": ("fam", "template", 20, ("compare", "absent", "present"), 24),
    "D": ("fam", "template", 50, ("lookup",), 12),
    "E": ("fam", "template", 200, ("lookup",), 8),
    "K": ("fam", "template", 50, ("compare",), 12),
    "H": ("hard", "hard", 20, ("lookup",), 24),
}


def main():
    name = sys.argv[1]
    cells = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CELLS)
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
    log = Log(f"part2_{name}.jsonl", ("cell", "ctx", "method", "type"))
    r = None
    t0 = time.time()
    for cell in cells:
        group, kind, n, types, count = CELLS[cell]
        nmax = {**{g: m for g, _, m, _, _ in part1.GROUPS}, "hard": 20}[group]
        for ctx in range(max(2, round(count * scale))):
            recs = data.records(SEED, kind, f"{group}:{ctx}", nmax)
            qs = part1.questions(group, recs, n)
            qs["lookup"] = qs["lookup"][:PER]
            if "compare" in types and "compare" not in qs:
                qs["compare"] = data.compares(SEED, recs, n, 12)
            r = r or Runner(name)
            ms = registry(r.L)
            names = only or ([m for m in ms if m not in AT and "@" not in m] + WRONG
                             if cell == "A" and ctx < SCREEN else LISTS.get(cell, SHORT))
            todo = [(m, t) for m in names for t in types
                    if not log.has(cell=cell, ctx=ctx, method=m, type=t)]
            if not todo:
                continue
            cx = Cx(r, recs[:n], keep=tuple(split_points(r.L)), kind=kind)
            for m, t in todo:
                outs = ask(r, cx, ms[m], qs[t])
                log.add(row({"model": name, "cell": cell, "group": group, "kind": kind, "ctx": ctx,
                             "n": n, "method": m, "type": t}, qs[t], outs))
            print(f"{name} cell {cell} ctx {ctx} done at {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
