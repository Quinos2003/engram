"""Why composition fails: two measurements on template contexts of 20.

1. How far stored KV is from the KV the plain prompt computes for the same
   tokens, per layer (relative L2 distance over the record tokens).
2. Where the last question token looks: the share of its attention that
   lands on the target record, per layer, and how often the target is the
   most attended record.

usage: diag.py MODEL
"""

import json
import os
import sys

import torch

import data
from harness import RESULTS, SEED
from methods import Cx, masked, plain
from model import Runner

CONTEXTS = 6
N = 20


def main():
    name = sys.argv[1]
    r = Runner(name)
    dev: dict = {}
    att: dict = {}
    top: dict = {}
    count = 0
    for ctx in range(CONTEXTS):
        recs = data.records(SEED, "template", f"fam:{ctx}", 200)[:N]
        cx = Cx(r, recs, kind="template")
        states = {"text": cx.text, "seg": plain(cx), "masked": masked(cx),
                  "nb_dummy_16": r.compose(cx.nb(("same", 16))),
                  "nb_prev_4": r.compose(cx.nb(4))}
        a, b = r.P, cx.text.n
        for key, st in states.items():
            if key == "text":
                continue
            for part, mine, ref in (("k", st.k, cx.text.k), ("v", st.v, cx.text.v)):
                d = [((x[0, :, a:b] - y[0, :, a:b]).norm() / y[0, :, a:b].norm()).item()
                     for x, y in zip(mine, ref)]
                acc = dev.setdefault(f"{key}/{part}", [0.0] * r.L)
                for l in range(r.L):
                    acc[l] += d[l] / CONTEXTS
        spans = cx.spans()
        for q in data.lookups(SEED, recs, N, 9):
            count += 1
            for key in ("text", "seg", "nb_dummy_16"):
                w = r.attention(states[key], r.query_ids(q["q"]))  # [L, n]
                per = torch.stack([w[:, s:e].sum(1) for s, e in spans], 1)  # [L, records]
                t = q["target"][0]
                share = att.setdefault(key, torch.zeros(r.L))
                share += per[:, t] / w.sum(1)
                hit = top.setdefault(key, torch.zeros(r.L))
                hit += (per.argmax(1) == t).float()
    out = {"model": name, "layers": r.L, "contexts": CONTEXTS, "questions": count,
           "kv_distance_from_text": {k: [round(x, 4) for x in v] for k, v in dev.items()},
           "attention_share_on_target": {k: [round(float(x) / count, 4) for x in v] for k, v in att.items()},
           "target_is_most_attended": {k: [round(float(x) / count, 3) for x in v] for k, v in top.items()}}
    with open(os.path.join(RESULTS, f"diag_{name}.json"), "w") as f:
        json.dump(out, f)
    for k, v in out["attention_share_on_target"].items():
        print(k, " ".join(f"{x:.2f}" for x in v))
    for k, v in out["target_is_most_attended"].items():
        print(k, " ".join(f"{x:.2f}" for x in v))
    for k, v in out["kv_distance_from_text"].items():
        print(k, " ".join(f"{x:.2f}" for x in v))


if __name__ == "__main__":
    main()
