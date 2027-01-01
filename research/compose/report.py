"""Turn the raw results into tables: results/summary.md.

Intervals are 95%, from resampling contexts (questions about one context
are not independent). Differences are paired: same contexts, same questions.

usage: report.py
"""

from __future__ import annotations

import collections
import json
import math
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


def wilson(k: int, n: int) -> str:
    """95% Wilson interval on pooled counts, ignoring that questions share
    contexts. A second view next to the context bootstrap, which collapses
    to a point when every context has the same score."""
    if n == 0:
        return "-"
    z = 1.96
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * k / n:.0f} [{100 * max(0, c - h):.0f}, {100 * min(1, c + h):.0f}]"


def is_exact(gold: str, o: str) -> int:
    return int(o.strip().rstrip(".").lower() == gold.lower())


def sel(rows, cell, method, types=("lookup",), ctxs=None, model=None):
    """Per context: (first-number ok, exact ok) lists for one method."""
    ok, ex = {}, {}
    if cell == "E" and method in ("text", "seg"):
        have = {x["ctx"] for x in rows if x["cell"] == "E"}
        for x in load(f"part1_{model}.jsonl"):
            if (x["group"], x["n"], x["type"], x["method"]) == ("fam", 200, "lookup", method) \
                    and x["ctx"] in have:
                ok[x["ctx"]] = x["ok"][:9]
                ex[x["ctx"]] = [is_exact(g, o) for g, o in zip(x["gold"][:9], x["out"][:9])]
        return ok, ex
    for x in rows:
        if x["cell"] == cell and x["method"] == method and x["type"] in types \
                and (ctxs is None or x["ctx"] in ctxs):
            ok.setdefault(x["ctx"], []).extend(x["ok"])
            ex.setdefault(x["ctx"], []).extend(is_exact(g, o) for g, o in zip(x["gold"], x["out"]))
    return ok, ex


def both(d):
    """Bootstrap and Wilson for one {context: [0/1]} dict."""
    if not d:
        return "-", "-"
    k, n = sum(map(sum, d.values())), n_of(d)
    return cell(list(d.values())), wilson(k, n)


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


def by_exact(rows, **want):
    d = {}
    for x in rows:
        if all(x.get(k) == v for k, v in want.items()):
            d.setdefault(x["ctx"], []).extend(
                int(o.strip().rstrip(".").lower() == g.lower()) for g, o in zip(x["gold"], x["out"]))
    return d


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
        ea = by_exact(rows, group=g, n=n, type="lookup", method="text")
        eb = by_exact(rows, group=g, n=n, type="lookup", method="seg")
        t.append((n, n_of(a), cell(list(a.values())), cell(list(b.values())), diff(b, a),
                  cell(list(ea.values())), cell(list(eb.values()))))
    table(("records", "questions", "text", "segments", "seg - text", "text, exact", "segments, exact"), t)
    p("`exact` counts an answer only if it is the gold value and nothing else (a final full stop "
      "aside). The other columns accept the gold value as the first number in the output.")
    p()
    p("### By similarity (20 records, lookups)")
    p()
    t = []
    for g in ("unrelated", "fam", "entity"):
        a = by(rows, group=g, n=20, type="lookup", method="text")
        b = by(rows, group=g, n=20, type="lookup", method="seg")
        ea = by_exact(rows, group=g, n=20, type="lookup", method="text")
        eb = by_exact(rows, group=g, n=20, type="lookup", method="seg")
        t.append(({"fam": "template"}.get(g, g), n_of(a), cell(list(a.values())),
                  cell(list(b.values())), diff(b, a), cell(list(ea.values())), cell(list(eb.values()))))
    table(("records are", "questions", "text", "segments", "seg - text", "text, exact", "segments, exact"), t)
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
        tab.append((f"`{m}`", n_of(a), cell(list(a.values())),
                    wilson(sum(map(sum, a.values())), n_of(a)), diff(a, seg) if m != "seg" else "",
                    ms(t, 20, m), ms(t, 200, m)))
    table(("method", "questions", "accuracy", "Wilson", "vs seg", "first token ms, 20 records",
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
        p(f"Wrong answers whose first number is a value of one of the made-up records (and of no real "
          f"record in the context; word-valued made-up values are not looked at here, see the wider "
          f"count in the review section): "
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
    p("Template records, 20 per context. Each cell is the count of cases, then the percent with a 95% interval.")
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
            line.append(f"{sum(map(sum, g))}/{sum(map(len, g))}, {cell(g)}" if g else "")
        return line

    is_want = lambda o, w, b, bs: first_number(o) == w  # noqa: E731
    is_banned = lambda o, w, b, bs: b in data.numbers(o)  # noqa: E731
    unknown = lambda o, w, b, bs: "unknown" in o.lower() and not data.numbers(o)  # noqa: E731
    flipped = lambda o, w, b, bs: first_number(o) != first_number(bs)  # noqa: E731
    broke = lambda o, w, b, bs: first_number(bs) == w and first_number(o) != w  # noqa: E731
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
        ("neighbour deleted: a right answer became wrong", *rate("other/deleted", broke)),
        ("neighbour updated: a right answer became wrong", *rate("other/updated", broke)),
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


NEW_CELLS = {"A": "template, 20", "D": "template, 50", "E": "template, 200", "B": "unrelated, 20",
             "F": "entity, 20", "H": "hard, 20"}


def review(model):
    """Tables added after review."""
    rows = load(f"part2_{model}.jsonl")
    if not rows:
        return
    p(f"## After review, {model}")
    p()
    p("### Headline cells by two scorings, with two intervals")
    p()
    p("`first number` is the scoring used everywhere else: the first number in the output equals the "
      "gold value (for word answers, the gold word appears). `exact` needs the output to be the gold "
      "value and nothing else, a final full stop aside. Each cell gives the context bootstrap, then the "
      "Wilson interval on the pooled count.")
    p()
    names = ["text", "only_lex_1_text", "seg", "nb_dummy_16", "nb_dummy_16+target_last", "nb_fresh_16",
             "nb_fresh_16+target_last"]
    tab = []
    for c, label in NEW_CELLS.items():
        for m in names:
            ok, ex = sel(rows, c, m, model=model)
            if not ok:
                continue
            a, aw = both(ok)
            e, ew = both(ex)
            tab.append((label, f"`{m}`", n_of(ok), a, aw, e, ew))
    table(("records", "method", "questions", "first number", "Wilson", "exact", "Wilson"), tab)

    p("### Made-up records: names shared with real records, and unshared")
    p()
    p("`nb_dummy_16` drew its made-up people from the pool the real records use. `nb_fresh_16` draws "
      "them from names no real record has. Same contexts and questions. The last two columns split the "
      "first version's target-last result by whether the asked-for person shares a name with a made-up "
      "record.")
    p()
    made = {x["subject"] for x in data.records(DUMMY_SEED, "template", "dummy", 16)}
    tab = []
    for c in ("A", "D", "E", "B", "F"):
        line = [NEW_CELLS[c]]
        for m in ("nb_dummy_16", "nb_fresh_16", "nb_dummy_16+target_last", "nb_fresh_16+target_last"):
            ok, _ = sel(rows, c, m)
            line.append(both(ok)[0] + f" ({n_of(ok)})" if ok else "-")
        hit, miss = [0, 0], [0, 0]
        if c in ("A", "D", "E"):
            for x in rows:
                if x["cell"] == c and x["method"] == "nb_dummy_16+target_last":
                    recs = data.records(SEED, "template", f"fam:{x['ctx']}", 200)
                    for o, t in zip(x["ok"], x["target"]):
                        side = hit if recs[t[0]]["subject"] in made else miss
                        side[0] += o
                        side[1] += 1
            line += [f"{pct(hit[0] / hit[1])} ({hit[1]})" if hit[1] else "-",
                     f"{pct(miss[0] / miss[1])} ({miss[1]})" if miss[1] else "-"]
        else:
            line += ["", ""]
        tab.append(line)
    table(("records", "shared names", "unshared names", "shared + target last", "unshared + target last",
           "shared + target last, name clash", "no clash"), tab)

    p("### Four draws of the made-up records (unshared names, 16 records)")
    p()
    tab = []
    for c in ("A", "D"):
        for suffix in ("", "+target_last"):
            line = [NEW_CELLS[c], "target last" if suffix else "as stored"]
            vals = []
            for s in (7, 1, 2, 3):
                tag = ("nb_fresh_16" if s == 7 else f"nb_fresh_16_s{s}") + suffix
                ok, _ = sel(rows, c, tag)
                line.append(both(ok)[0] if ok else "-")
                if ok:
                    vals.append(100 * sum(map(sum, ok.values())) / n_of(ok))
            line.append(f"{min(vals):.0f} to {max(vals):.0f}" if vals else "-")
            tab.append(line)
    table(("records", "order", "seed 7", "seed 1", "seed 2", "seed 3", "range"), tab)

    p("### The 16 contexts the method sweep did not see (template, 20 records)")
    p()
    p("The short list was picked on contexts 0 to 7 and then reported on all 24. Here are the other 16 alone.")
    p()
    tab = []
    for m in ("text", "seg", "target_last", "nb_prev_4", "nb_dummy_16", "nb_dummy_16+target_last",
              "reread_lex_1", "nb_fresh_16", "nb_fresh_16+target_last", "only_lex_1_text"):
        first, _ = sel(rows, "A", m, ctxs=set(range(8)))
        rest, _ = sel(rows, "A", m, ctxs=set(range(8, 24)))
        if rest:
            tab.append((f"`{m}`", both(first)[0], *both(rest), n_of(rest)))
    table(("method", "contexts 0-7", "contexts 8-23", "Wilson", "questions"), tab)

    for c, title in (("H", "Harder cell: shared first names, reworded question (20 records, lookups)"),
                     ("K", "Comparing two records at 50 template records (chance 50)")):
        names = []
        for x in rows:
            if x["cell"] == c and x["method"] not in names:
                names.append(x["method"])
        if not names:
            continue
        p(f"### {title}")
        p()
        tab = []
        for m in names:
            ok, ex = sel(rows, c, m, types=("lookup", "compare"))
            tab.append((f"`{m}`", n_of(ok), *both(ok), both(ex)[0]))
        table(("method", "questions", "first number" if c == "H" else "right name", "Wilson", "exact"), tab)
    ranker(rows)
    wrong_ranker(rows, model)
    leaks(rows)


def wrong_ranker(rows, model):
    """Retrieve-and-read and ordered segments under a ranker that errs."""
    label = {"lex": "as it is (target first)", "r2": "target forced to rank 2",
             "r3": "target forced to rank 3", "n10": "wrong 10% of the time",
             "n30": "wrong 30% of the time"}
    tab = []
    for c in ("A", "H", "D", "E"):
        text, _ = sel(rows, c, "text", model=model)
        for how in label:
            line = [NEW_CELLS[c], label[how]]
            for m in ("top1_text", "top3_text", "top5_text", "fresh_top1_last", "fresh_top3_last"):
                ok, _ = sel(rows, c, f"{m}@{how}")
                line.append(wilson(sum(map(sum, ok.values())), n_of(ok)) + f" ({n_of(ok)})" if ok else "-")
            line.append(wilson(sum(map(sum, text.values())), n_of(text)) if text else "-")
            if any(x != "-" for x in line[2:7]):
                tab.append(line)
    if not tab:
        return
    p("### A ranker that is wrong")
    p()
    p("Lookups. `top k as text` is retrieve-and-read with the ranker's top k records and no segments. "
      "`segments, top k last` is the made-up-prefix segments (unshared names) in store order with the "
      "ranker's top k moved to the end, best last. Forced ranks put the next-best lexical matches above "
      "the target (in the hard cell, the namesake first). The noisy ranker puts the target at a random "
      "rank from 2 to 5 with the given probability. Cells are percent with the Wilson interval and the "
      "number of questions. Full text does not use the ranker.")
    p()
    table(("records", "ranker", "top 1 as text", "top 3 as text", "top 5 as text", "segments, top 1 last",
           "segments, top 3 last", "full text"), tab)


def ranker(rows):
    """Where the lexical ranker puts the target, from the data alone."""
    from methods import lexical_scores

    class Shim:
        pass

    tab = []
    for c, group, kind, n, nmax in (("A", "fam", "template", 20, 200), ("D", "fam", "template", 50, 200),
                                    ("E", "fam", "template", 200, 200), ("B", "unrelated", "unrelated", 20, 20),
                                    ("F", "entity", "entity", 20, 20), ("H", "hard", "hard", 20, 20)):
        top = second = tot = 0
        for ctx in sorted({x["ctx"] for x in rows if x["cell"] == c}):
            recs = data.records(SEED, kind, f"{group}:{ctx}", nmax)[:n]
            cx = Shim()
            cx.recs, cx.n = recs, n
            for q in data.lookups(SEED, recs, n, 12)[:9]:
                s = lexical_scores(cx, q)
                t = q["target"][0]
                better = sum(1 for i in range(n) if s[i] > s[t])
                tied = sum(1 for i in range(n) if i != t and s[i] == s[t])
                tot += 1
                top += better == 0 and tied == 0
                second += better + tied == 1
        if tot:
            tab.append((NEW_CELLS[c], tot, pct(top / tot), pct(second / tot)))
    p("### What the lexical ranker does")
    p()
    p("Share of lookups where the target record has the single highest word-overlap score, and where "
      "exactly one other record scores as high or higher.")
    p()
    table(("records", "questions", "target ranked first alone", "one record ties or beats it"), tab)


def leaks(rows):
    """A wider count of made-up values in answers than the one in Part 2."""
    tot = hit = 0
    cells = collections.Counter()
    for x in rows:
        m = re.search(r"^nb_(dummy|fresh)_(\d+)(?:_s(\d+))?", x["method"])
        if not m or x["type"] != "lookup":
            continue
        if m.group(1) == "dummy":
            made = data.records(DUMMY_SEED, x["kind"], "dummy", int(m.group(2)))
        else:
            made = data.records(int(m.group(3) or DUMMY_SEED), x["kind"], "dummy", int(m.group(2)), fresh=True)
        nmax = {"fam": 200}.get(x["group"], 20)
        real = {r["value"].lower() for r in data.records(SEED, x["kind"], f"{x['group']}:{x['ctx']}", nmax)[:x["n"]]}
        vals = {r["value"].lower() for r in made if len(r["value"]) >= 3} - real
        for o in x["out"]:
            tot += 1
            words_ = set(re.findall(r"[a-z]+|\d+", o.lower().replace(",", "")))
            hit += bool(words_ & vals)
        cells[x["cell"]] += len(x["out"])
    p("### Made-up values in answers, counted widely")
    p()
    p(f"Any number or word anywhere in an answer that is the value of a made-up record the segments "
      f"were encoded after, and is not the value of a real record in that context (values shorter than "
      f"three characters are skipped because they collide by chance): {hit} of {tot} answers, over all "
      f"`nb_dummy_*` and `nb_fresh_*` methods, right and wrong answers alike. Answers per cell: "
      + ", ".join(f"{NEW_CELLS.get(c, c)}: {n}" for c, n in sorted(cells.items())) + ".")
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
    for m in MODELS:
        review(m)
    text = "\n".join(out) + "\n"
    with open(os.path.join(RESULTS, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
