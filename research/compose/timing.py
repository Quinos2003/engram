"""Read-time cost of each method: time from "here are the stored segments
and a question" to the first answer token, and bytes stored.

The clock covers composing, whatever the method recomputes, and one forward
of the question. Segments are already in memory (the sidecar's warm case).
The text path is a full pass over the records. Median of REPS runs.

usage: timing.py MODEL
"""

import json
import os
import statistics
import sys
import time

import data
from harness import RESULTS, SEED
from methods import Cx, registry, split_points
from model import Runner

REPS = 3
SIZES = (20, 200)


def main():
    name = sys.argv[1]
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    r = Runner(name)
    ms = registry(r.L)
    recs_all = data.records(SEED, "template", "fam:0", 200)
    out = {"model": name, "sizes": {}}
    for n in SIZES:
        recs = recs_all[:n]
        cx = Cx(r, recs, keep=tuple(split_points(r.L)), kind="template")
        q = data.lookups(SEED, recs, n, 3)[1]
        tokens = len(cx.flat)
        res = {"record_tokens": tokens, "methods": {}, "write": {}}
        # write time, per context
        for label, fn in (("plain", lambda: r.encode(cx.ids)),
                          ("nb_dummy_16", lambda: r.encode(cx.ids, after=cx.dummy_ids("same", 16))),
                          ("nb_prev_4", lambda: Cx(r, recs, kind="template").nb(4))):
            fn()
            t = time.perf_counter()
            fn()
            res["write"][label] = time.perf_counter() - t
        cx.segs
        for m in ms.values():
            if (only and m.name not in only) or m.name.startswith(("rc_oracle", "only_")):
                continue
            if m.name.startswith("nb_"):
                m.build(cx, q)  # write-time work, not read-time
            qids = r.query_ids(m.wrap(q["q"]))
            times = []
            for rep in range(REPS + 1):
                t = time.perf_counter()
                st = r.text_state(cx.ids) if m.build.__name__ == "text" else m.build(cx, q)
                r.first_logits(st, qids)
                times.append(time.perf_counter() - t)
            res["methods"][m.name] = statistics.median(times[1:])  # first run warms up
            print(n, m.name, f"{res['methods'][m.name] * 1000:.0f} ms", flush=True)
        per_token = 2 * r.L * r.nkv * r.D * 4
        res["bytes"] = {"kv_per_token": per_token, "hidden_per_token": r.hidden * 4,
                        "segments": per_token * tokens,
                        "text": sum(len(x["text"]) + 1 for x in recs)}
        out["sizes"][str(n)] = res
    with open(os.path.join(RESULTS, f"timing_{name}.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
