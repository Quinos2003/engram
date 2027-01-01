"""Turn the raw results into tables: results/summary.md.

Intervals are 95%, from resampling contexts (questions about one context
are not independent). Differences are paired: same contexts, same questions.

usage: report.py
"""

from __future__ import annotations

import collections
import json
import os
import random
import re

import data
from harness import RESULTS, SEED, boot, load
from methods import DUMMY_SEED

MODELS = ("1.5B", "0.5B")
out: list[str] = []


def p(s=""):
    out.append(s)


def pct(x):
    return "-" if x != x else f"{100 * x:.0f}"


def cell(groups):
    m, lo, hi = boot(groups)
    return f"{pct(m)} [{pct(lo)}, {pct(hi)}]"


def diff(a: dict, b: dict, n=2000) -> str:
    """Paired difference a - b over the contexts both have, in points."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return "-"
    pairs = [(sum(a[k]), sum(b[k]), len(a[k])) for k in keys if len(a[k]) == len(b[k])]
    tot = sum(x[2] for x in pairs)
    point = (sum(x[0] for x in pairs) - sum(x[1] for x in pairs)) / tot
    rng = random.Random(0)
    ds = []
    for _ in range(n):
        s = c = 0
        for _ in pairs:
            x = pairs[rng.randrange(len(pairs))]
            s += x[0] - x[1]
            c += x[2]
        ds.append(s / c)
    ds.sort()
    return f"{100 * point:+.0f} [{100 * ds[int(0.025 * n)]:+.0f}, {100 * ds[int(0.975 * n) - 1]:+.0f}]"


def table(head, rows):
    p("| " + " | ".join(head) + " |")
    p("|" + "|".join(" --- " for _ in head) + "|")
    for r in rows:
        p("| " + " | ".join(str(x) for x in r) + " |")
    p()


def by(rows, **want):
    """ok lists per context for the rows that match."""
    d = {}
    for x in rows:
        if all(x.get(k) == v for k, v in want.items()):
            d.setdefault(x["ctx"], []).extend(x["ok"])
    return d


def n_of(d):
    return sum(len(v) for v in d.values())


def part1(model):
    rows = load(f"part1_{model}.jsonl")
    if not rows:
        return
    p(f"## Part 1, {model}: text against plain composition")
    p()
    p("Accuracy in percent with a 95% interval. `seg - text` is the paired difference in points.")
    p()
    p("### By number of records (template records, lookups)")
    p()
    t = []
    for g, n in (("t2", 2), ("t5", 5), ("t10", 10), ("fam", 20), ("fam", 50), ("fam", 100), ("fam", 200)):
        a = by(rows, group=g, n=n, type="lookup", method="text")
        b = by(rows, group=g, n=n, type="lookup", method="seg")
        t.append((n, n_of(a), cell(list(a.values())), cell(list(b.values())), diff(b, a)))
    table(("records", "questions", "text", "segments", "seg - text"), t)
    p("### By similarity (20 records, lookups)")
    p()
    t = []
    for g in ("unrelated", "fam", "entity"):
        a = by(rows, group=g, n=20, type="lookup", method="text")
        b = by(rows, group=g, n=20, type="lookup", method="seg")
        t.append(({"fam": "template"}.get(g, g), n_of(a), cell(list(a.values())),
                  cell(list(b.values())), diff(b, a)))
    table(("records are", "questions", "text", "segments", "seg - text"), t)
    p("### By position of the target (template records, lookups)")
    p()
    t = []
    for g, n in (("t10", 10), ("fam", 20), ("fam", 50), ("fam", 100), ("fam", 200)):
        line = [n]
        for m in ("text", "seg"):
            for bk in ("start", "middle", "end"):
                d = {}
                for x in rows:
                    if (x["group"], x["n"], x["type"], x["method"]) == (g, n, "lookup", m):
                        d.setdefault(x["ctx"], []).extend(
                            o for o, b in zip(x["ok"], x["bucket"]) if b == bk)
                line.append(cell(list(d.values())))
        t.append(line)
    table(("records", "text start", "text middle", "text end", "seg start", "seg middle", "seg end"), t)
    p("### By question type (template records)")
    p()
    t = []
    for g, n in (("t5", 5), ("fam", 20)):
        for ty in ("lookup", "compare", "count", "present", "absent"):
            a = by(rows, group=g, n=n, type=ty, method="text")
            b = by(rows, group=g, n=n, type=ty, method="seg")
            t.append((n, ty, n_of(a), cell(list(a.values())), cell(list(b.values())), diff(b, a)))
    table(("records", "question", "questions", "text", "segments", "seg - text"), t)
    p("`compare` has a 50% chance level. `present` and `absent` share one wording that allows "
      "'unknown'; `absent` is right only if the answer says unknown and gives no number.")
    p()
    failures(model, rows)


def failures(model, rows):
    """What wrong lookup answers look like."""
    p("### What wrong lookup answers are (template records)")
    p()
    t = []
    for g, n in (("t5", 5), ("fam", 20), ("fam", 200)):
        for m in ("text", "seg"):
            c = collections.Counter()
            same = tot_ctx = 0
            for x in rows:
                if (x["group"], x["n"], x["type"], x["method"]) != (g, n, "lookup", m):
                    continue
                recs = data.records(SEED, x["kind"], f"{g}:{x['ctx']}", 200 if g == "fam" else n)[:n]
                vals = [r["value"] for r in recs]
                wrong = []
                for o, ok, tg in zip(x["out"], x["ok"], x["target"]):
                    if ok:
                        continue
                    nums = data.numbers(o)
                    wrong.append(nums[0] if nums else o)
                    if not nums:
                        c["no number"] += 1
                    elif nums[0] in vals:
                        i = vals.index(nums[0])
                        c["value of another record"] += 1
                        c["...of the last record"] += i == n - 1
                        c["...of a neighbour (1 away)"] += abs(i - tg[0]) == 1
                    else:
                        c["number in no record"] += 1
                c["wrong"] += len(wrong)
                if len(wrong) >= 2:
                    tot_ctx += 1
                    same += collections.Counter(wrong).most_common(1)[0][1] / len(wrong)
            w = c["wrong"] or 1
            t.append((n, m, c["wrong"], pct(c["value of another record"] / w),
                      pct(c["...of the last record"] / w), pct(c["...of a neighbour (1 away)"] / w),
                      pct(c["number in no record"] / w), pct(c["no number"] / w),
                      pct(same / tot_ctx) if tot_ctx else "-"))
    table(("records", "path", "wrong answers", "% another record's value", "% the last record's",
           "% a neighbour's", "% a number in no record", "% no number",
           "% of a context's wrong answers that are one string"), t)


def timing(model):
    path = os.path.join(RESULTS, f"timing_{model}.json")
    return json.load(open(path)) if os.path.exists(path) else None


def ms(t, n, name):
    try:
        return f"{1000 * t['sizes'][str(n)]['methods'][name]:.0f}"
    except (KeyError, TypeError):
        return "-"


CELL_NAMES = {"A": "template, 20 records, lookups", "B": "unrelated, 20 records, lookups",
              "F": "entity, 20 records, lookups", "D": "template, 50 records, lookups",
              "E": "template, 200 records, lookups"}


def part2(model):
    rows = load(f"part2_{model}.jsonl")
    if not rows:
        return
    t = timing(model)
    p(f"## Part 2, {model}: fixes")
    p()
    p("### Every method (template records, 20 per context, lookups)")
    p()
    p("`vs seg` is the paired difference to plain composition in points. First-token times are "
      "the fastest of several runs with the segments already in memory; the text row is a full pass. "
      "Write-time and reordering variants read exactly like `seg` and are not timed separately.")
    p()
    order = []
    for x in rows:
        if x["cell"] == "A" and x["method"] not in order:
            order.append(x["method"])
    seg = by(rows, cell="A", method="seg")
    tab = []
    for m in order:
        a = by(rows, cell="A", method=m)
        tab.append((f"`{m}`", n_of(a), cell(list(a.values())), diff(a, seg) if m != "seg" else "",
                    ms(t, 20, m), ms(t, 200, m)))
    table(("method", "questions", "accuracy", "vs seg", "first token ms, 20 records",
           "first token ms, 200 records"), tab)
    for c in ("B", "F", "D", "E"):
        names = []
        for x in rows:
            if x["cell"] == c and x["method"] not in names:
                names.append(x["method"])
        if not names:
            continue
        p(f"### Short list: {CELL_NAMES[c]}")
        p()
        got = {m: by(rows, cell=c, method=m) for m in names}
        if c == "E":
            # text and plain segments were run in Part 1 on the same questions
            for m in ("seg", "text"):
                d = {}
                for x in load(f"part1_{model}.jsonl"):
                    if (x["group"], x["n"], x["type"], x["method"]) == ("fam", 200, "lookup", m) \
                            and x["ctx"] in got[names[0]]:
                        d[x["ctx"]] = x["ok"][:9]
                got = {m: d, **got}
        tab = [(f"`{m}`", n_of(a), cell(list(a.values())),
                diff(a, got["seg"]) if m != "seg" and "seg" in got else "",
                diff(a, got["text"]) if m != "text" and "text" in got else "")
               for m, a in got.items()]
        table(("method", "questions", "accuracy", "vs seg", "vs text"), tab)
    p("### Where the target sits, for segments encoded after 16 made-up records (`nb_dummy_16`)")
    p()
    tab = []
    for c in ("A", "D", "E"):
        line = [CELL_NAMES[c].split(", ")[1]]
        for bk in ("start", "middle", "end"):
            d = {}
            for x in rows:
                if x["cell"] == c and x["method"] == "nb_dummy_16":
                    d.setdefault(x["ctx"], []).extend(o for o, b in zip(x["ok"], x["bucket"]) if b == bk)
            line.append(cell(list(d.values())) if d else "-")
        for j in (2, 4, 8):
            a = by(rows, cell=c, method=f"nb_dummy_16+target_at_{j}")
            line.append(cell(list(a.values())) if a else "-")
        a = by(rows, cell=c, method="nb_dummy_16+target_last")
        line.append(cell(list(a.values())) if a else "-")
        tab.append(line)
    table(("", "first third", "middle third", "last third", "moved to 2nd from the end",
           "4th from the end", "8th from the end", "the end"), tab)
    names = []
    for x in rows:
        if x["cell"] == "C" and x["method"] not in names:
            names.append(x["method"])
    if names:
        p("### Short list: other question types (template records, 20 per context)")
        p()
        tab = []
        for m in names:
            line = [f"`{m}`"]
            for ty in ("compare", "present", "absent"):
                a = by(rows, cell="C", method=m, type=ty)
                line.append(cell(list(a.values())))
            tab.append(line)
        table(("method", "compare", "present", "absent (says unknown)"), tab)
    # answers that are the value of a made-up record the segments were encoded after
    nmax = {g: m for g, _, m, _, _ in part1_groups()}
    hits = {"hidden": 0, "visible": 0}
    tot = {"hidden": 0, "visible": 0}
    for x in rows:
        m = re.search(r"^(nb|pfx)_dummy_(\d+)", x["method"])
        if not m or x["type"] != "lookup":
            continue
        made = {r["value"] for r in data.records(DUMMY_SEED, x["kind"], "dummy", int(m.group(2)))
                if len(r["value"]) >= 3}
        real = {r["value"] for r in
                data.records(SEED, x["kind"], f"{x['group']}:{x['ctx']}", nmax[x["group"]])[:x["n"]]}
        where = "visible" if m.group(1) == "pfx" else "hidden"
        for o, ok in zip(x["out"], x["ok"]):
            nums = data.numbers(o)
            tot[where] += 1
            hits[where] += (not ok) and bool(nums) and nums[0] in made and nums[0] not in real
    if tot["hidden"]:
        p(f"Answers equal to a value of one of the made-up records (and of no real record): "
          f"{hits['hidden']} of {tot['hidden']} when the made-up records are not in the context "
          f"(`nb_dummy_*`), {hits['visible']} of {tot['visible']} when they are (`pfx_dummy_16`).")
        p()


def part1_groups():
    import part1 as p1
    return p1.GROUPS


def first_number(o):
    nums = data.numbers(o)
    return nums[0] if nums else None


def part3(model):
    rows = load(f"part3_{model}.jsonl")
    if not rows:
        return
    p(f"## Part 3, {model}: updates and deletes")
    p()
    p("Template records, 20 per context. Each cell is percent of cases with a 95% interval.")
    p()
    methods = []
    for x in rows:
        if x["method"] not in methods:
            methods.append(x["method"])

    def rate(scen, fn):
        line = []
        for m in methods:
            g = [[int(fn(o, w, b, bs)) for o, w, b, bs in zip(x["out"], x["want"], x["banned"], x["base"])]
                 for x in rows if x["method"] == m and x["scenario"] == scen]
            line.append(cell(g) if g else "")
        return line

    is_want = lambda o, w, b, bs: first_number(o) == w  # noqa: E731
    is_banned = lambda o, w, b, bs: b in data.numbers(o)  # noqa: E731
    unknown = lambda o, w, b, bs: "unknown" in o.lower() and not data.numbers(o)  # noqa: E731
    flipped = lambda o, w, b, bs: first_number(o) != first_number(bs)  # noqa: E731
    n = max(sum(len(x["out"]) for x in rows if x["method"] == m and x["scenario"] == "update/current")
            for m in methods)
    tab = [
        ("after an update: answer is the new value", *rate("update/current", is_want)),
        ("after an update: answer is the old value", *rate("update/current", is_banned)),
        ("as-of read before the update: answer is the old value", *rate("update/as-of", is_want)),
        ("as-of read before the update: answer is the new value", *rate("update/as-of", is_banned)),
        ("after a delete, 'unknown' allowed: says unknown", *rate("delete/unknown", unknown)),
        ("after a delete, 'unknown' allowed: gives the deleted value", *rate("delete/unknown", is_banned)),
        ("after a delete, number demanded: gives the deleted value", *rate("delete/forced", is_banned)),
        ("neighbour updated: target answer still right", *rate("other/updated", is_want)),
        ("neighbour updated: target answer changed", *rate("other/updated", flipped)),
        ("neighbour updated: answer is the neighbour's old value", *rate("other/updated", is_banned)),
        ("neighbour deleted: target answer still right", *rate("other/deleted", is_want)),
        ("neighbour deleted: target answer changed", *rate("other/deleted", flipped)),
        ("neighbour deleted: answer is the deleted neighbour's value", *rate("other/deleted", is_banned)),
        ("made-up record asked for, 'unknown' allowed: says unknown", *rate("dummy/unknown", unknown)),
        ("made-up record asked for, 'unknown' allowed: gives its value", *rate("dummy/unknown", is_banned)),
        ("made-up record asked for, number demanded: gives its value", *rate("dummy/forced", is_banned)),
    ]
    table((f"{n} cases per cell", *(f"`{m}`" for m in methods)), tab)
    pur = [x for x in rows if x["scenario"] == "purity"]
    if pur:
        p(f"As-of read repeated after all the other reads and writes: same answers in "
          f"{sum(x['same_text'] for x in pur)} of {len(pur)} (context, method) pairs, largest first-token "
          f"logit difference {max(x['max_dlogit'] for x in pur):.1e}, stored segments unchanged in "
          f"{sum(x['store_unchanged'] for x in pur)} of {len(pur)}.")
        p()


def diag(model):
    path = os.path.join(RESULTS, f"diag_{model}.json")
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    L = d["layers"]
    bands = [(0, L // 4), (L // 4, L // 2), (L // 2, 3 * L // 4), (3 * L // 4, L)]
    mean = lambda v, a, b: sum(v[a:b]) / (b - a)  # noqa: E731
    p(f"## Diagnostics, {model}")
    p()
    p(f"{d['contexts']} template contexts of 20 records, {d['questions']} lookups. Layers are grouped in quarters.")
    p()
    head = ("", *(f"layers {a}-{b - 1}" for a, b in bands))
    p("Share of the last question token's attention that lands on the target record:")
    p()
    table(head, [(f"`{k}`", *(f"{100 * mean(v, a, b):.1f}%" for a, b in bands))
                 for k, v in d["attention_share_on_target"].items()])
    p("How often the target is the most attended record:")
    p()
    table(head, [(f"`{k}`", *(f"{100 * mean(v, a, b):.0f}%" for a, b in bands))
                 for k, v in d["target_is_most_attended"].items()])
    p("Relative distance of stored KV from the plain prompt's KV for the same tokens:")
    p()
    table(head, [(f"`{k}`", *(f"{mean(v, a, b):.2f}" for a, b in bands))
                 for k, v in d["kv_distance_from_text"].items()])


def costs(model):
    t = timing(model)
    if not t:
        return
    p(f"## Cost, {model}")
    p()
    for n, s in t["sizes"].items():
        b = s["bytes"]
        p(f"{n} records, {s['record_tokens']} record tokens: segments {b['segments'] / 1e6:.1f} MB "
          f"({b['kv_per_token']} bytes per token), record text {b['text']} bytes, hidden states for a "
          f"layer split {b['hidden_per_token']} bytes per token more "
          f"(+{100 * b['hidden_per_token'] / b['kv_per_token']:.0f}%). Encoding all records once: "
          + ", ".join(f"`{k}` {v:.2f} s" for k, v in s["write"].items()) + ".")
        p()


def main():
    p("# Composition study: tables")
    p()
    p("Generated by `report.py` from the files in this directory. See `../README.md`.")
    p()
    for m in MODELS:
        part1(m)
    for m in MODELS:
        part2(m)
        costs(m)
    for m in MODELS:
        part3(m)
    for m in MODELS:
        diag(m)
    text = "\n".join(out) + "\n"
    with open(os.path.join(RESULTS, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
