"""Read-time cost of each method: time from "here are the stored segments
and a question" to the first answer token, and bytes stored.

The clock covers composing, whatever the method recomputes, and one forward
of the question. Segments are already in memory (the sidecar's warm case).
The text path is a full pass over the records. Fastest of 5 runs at 20
records and of 3 at 200, after one warm-up run: the machine was shared
while this ran, and the fastest run is the one least disturbed.

usage: timing.py MODEL
"""

import json
import os
import subprocess
import sys
import time

import data
from harness import RESULTS, SEED
from methods import Cx, registry, split_points
from model import Runner

REPS = {20: 5, 200: 3}
SIZES = (20, 200)
# methods whose read path differs; the write-time variants (nb_prev_*,
# nb_dummy_*) and the reorderings read exactly like plain composition
TIMED = ["text", "seg", "sep", "repeat_q", "lex_last", "nb_dummy_16", "nb_dummy_16+lex_last",
         "pfx_dummy_16", "rc_first_1", "rc_first_2", "rc_first_4", "rc_first_8", "rc_dev_1",
         "rc_dev_5", "rc_dev_10", "rc_dev_20", "rc_dev_40", "rc_dev_80", "bridge_stub",
         "bridge_ids", "bridge_keys", "reread_lex_1", "reread_lex_3", "reread_attn_1",
         "only_lex_1_text", "only_lex_3_text", "nb_fresh_16", "nb_fresh_16+lex_last"]


def cpu_state() -> str:
    """The machine-wide CPU line from top, e.g. '12% user, 8% sys, 80% idle'."""
    try:
        top = subprocess.run(["top", "-l", "2", "-n", "0"], capture_output=True, text=True,
                             timeout=30).stdout
        return [x for x in top.splitlines() if x.startswith("CPU usage")][-1].split(": ", 1)[1]
    except Exception:
        return "unknown"


def main():
    name = sys.argv[1]
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    r = Runner(name)
    ms = registry(r.L)
    recs_all = data.records(SEED, "template", "fam:0", 200)
    # other work on the machine stretches every number here, so say how
    # busy it was
    out = {"model": name, "load_average_at_start": os.getloadavg()[0], "cpu_at_start": cpu_state(),
           "sizes": {}}
    for n in SIZES:
        recs = recs_all[:n]
        cx = Cx(r, recs, keep=tuple(split_points(r.L)), kind="template")
        q = data.lookups(SEED, recs, n, 3)[1]
        tokens = len(cx.flat)
        res = {"record_tokens": tokens, "methods": {}, "write": {}}
        # write time, per context
        writes = [("plain", lambda: r.encode(cx.ids)),
                  ("nb_dummy_16", lambda: r.encode(cx.ids, after=cx.dummy_ids("same", 16)))]
        if n <= 20:  # one record at a time, slow at 200
            writes.append(("nb_prev_4", lambda: Cx(r, recs, kind="template").nb(4)))
        for label, fn in writes:
            fn()
            t = time.perf_counter()
            fn()
            res["write"][label] = time.perf_counter() - t
        cx.segs
        for m in ms.values():
            if m.name not in (only or TIMED) and not m.name.startswith(("upper_ctx", "lower_ctx")):
                continue
            if m.name.startswith("nb_"):
                m.build(cx, q)  # write-time work, not read-time
            qids = r.query_ids(m.wrap(q["q"]))
            times = []
            for rep in range(REPS[n] + 1):
                t = time.perf_counter()
                st = r.text_state(cx.ids) if m.build.__name__ == "text" else m.build(cx, q)
                r.first_logits(st, qids)
                times.append(time.perf_counter() - t)
            res["methods"][m.name] = min(times[1:])  # first run warms up
            print(n, m.name, f"{res['methods'][m.name] * 1000:.0f} ms", flush=True)
        per_token = 2 * r.L * r.nkv * r.D * 4
        res["bytes"] = {"kv_per_token": per_token, "hidden_per_token": r.hidden * 4,
                        "segments": per_token * tokens,
                        "text": sum(len(x["text"]) + 1 for x in recs)}
        out["sizes"][str(n)] = res
    with open(os.path.join(RESULTS, f"timing_{name}.json"), "w") as f:
        out["load_average_at_end"] = os.getloadavg()[0]
        out["cpu_at_end"] = cpu_state()
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
