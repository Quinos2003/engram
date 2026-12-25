"""Part 3: updates and deletes.

For template contexts of 20 records, and for a few target records in each:

  update/current   the target has a new value; read the current set
  update/as-of     read the set as it was before the update
  delete/unknown   the target is gone; ask for it, 'unknown' allowed
  delete/forced    the target is gone; ask for it, a number demanded
  other/updated    the record before the target has a new value; ask the target
  other/deleted    the record before the target is gone; ask the target
  dummy/unknown    ask for a made-up record that nb_dummy segments were
  dummy/forced     encoded after but that is never composed

Segments encoded after their real neighbours (nb_prev) are tested twice:
'lazy' re-encodes only the record that changed, 'eager' also re-encodes the
records that were encoded after it.

usage: part3.py MODEL [scale]
"""

import sys
import time

import torch

import data
from harness import MAX_NEW, SEED, Log
from methods import DUMMY_SEED, Cx, lower_ctx, plain, reread, split_points, stack
from model import Runner

CONTEXTS = 8
TARGETS = 5
N = 20
K = 4            # real neighbours for nb_prev
DUMMY = ("same", 16)
METHODS = ["seg", "nb_dummy_16", "nb_prev_4/lazy", "nb_prev_4/eager", "reread_lex_1", "lower_ctx", "text"]
# methods that recompute most of the context run in fewer scenarios
HEAVY = {
    "text": {"update/as-of", "delete/unknown", "other/updated"},
    "lower_ctx": {"update/as-of", "other/updated", "other/deleted", "purity"},
}


def derive(cx: Cx, recs2: list[dict], src: list, eager: bool) -> Cx:
    """The stored state after a change. recs2 is the new record list;
    src[i] is where record i was in cx, or None if it is new. Segments of
    unchanged records are reused, not recomputed."""
    r = cx.r
    c = Cx(r, recs2, cx.keep, cx.kind)
    fresh = [i for i, s in enumerate(src) if s is None]
    for key, kw in (("segs", {"keep": cx.keep}), (("nb", DUMMY), {"after": cx.dummy_ids(*DUMMY)})):
        old = cx.segs if key == "segs" else cx.nb(DUMMY)
        new = [old[s] if s is not None else None for s in src]
        for i, seg in zip(fresh, r.encode([c.ids[i] for i in fresh], **kw) if fresh else []):
            new[i] = seg
        c._c[key] = new
    old = cx.nb(K)
    new = []
    for i, s in enumerate(src):
        now = [x["text"] for x in recs2[max(0, i - K):i]]
        then = None if s is None else [x["text"] for x in cx.recs[max(0, s - K):s]]
        if s is None or (eager and now != then):
            before = [t for x in c.ids[max(0, i - K):i] for t in x]
            new.append(r.encode([c.ids[i]], before=[before])[0])
        else:
            new.append(old[s])  # stale when now != then
    c._c[("nb", K)] = new
    return c


def state(method: str, c: Cx, q: dict, split: int):
    if method == "seg":
        return plain(c)
    if method == "nb_dummy_16":
        return c.r.compose(c.nb(DUMMY))
    if method.startswith("nb_prev"):
        return c.r.compose(c.nb(K))
    if method == "reread_lex_1":
        return reread("lex", 1)(c, q)
    if method == "lower_ctx":
        return lower_ctx(split)(c)
    if method == "text":
        return c.r.text_state(c.ids)
    raise ValueError(method)


def fingerprint(cx: Cx) -> float:
    """A number that changes if any stored tensor of the context changes."""
    tot = 0.0
    for key in ("segs", ("nb", DUMMY), ("nb", K)):
        for seg in cx._c[key]:
            tot += sum(float(x.double().sum()) for x in seg["k"] + seg["v"])
    return tot


def main():
    name = sys.argv[1]
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    log = Log(f"part3_{name}.jsonl", ("ctx", "method", "scenario"))
    r = None
    t0 = time.time()
    for ctx in range(max(2, round(CONTEXTS * scale))):
        if all(log.has(ctx=ctx, method=m, scenario="purity") for m in METHODS if m != "text"):
            continue
        r = r or Runner(name)
        split = split_points(r.L)[-1]
        recs = data.records(SEED, "template", f"fam:{ctx}", 200)[:N]
        rng = data._rng(SEED, "part3", ctx)
        cx = Cx(r, recs, keep=(), kind="template")
        cx.segs, cx.nb(DUMMY), cx.nb(K)
        mark = fingerprint(cx)
        targets = [q["target"][0] for q in data.lookups(SEED, recs, N, TARGETS, "part3")]
        taken = {x["value"] for x in recs}

        def changed(i):
            v = str(rng.randrange(1000, 10000))
            while v in taken:
                v = str(rng.randrange(1000, 10000))
            taken.add(v)
            old = recs[i]
            return {**old, "value": v, "body": old["body"].replace(old["value"], v),
                    "text": old["text"].replace(old["value"], v)}

        ident = list(range(N))
        cases = {s: [] for s in ("update/current", "update/as-of", "delete/unknown",
                                 "delete/forced", "other/updated", "other/deleted")}
        for j in targets:
            m = j - 1 if j > 0 else j + 1
            look = {"q": recs[j]["question"] + data.NUM_ONLY, "target": [j]}
            unk = {"q": recs[j]["question"] + data.UNKNOWN, "target": [j]}
            new_j, new_m = changed(j), changed(m)
            upd_j = (recs[:j] + [new_j] + recs[j + 1:], ident[:j] + [None] + ident[j + 1:])
            del_j = (recs[:j] + recs[j + 1:], ident[:j] + ident[j + 1:])
            upd_m = (recs[:m] + [new_m] + recs[m + 1:], ident[:m] + [None] + ident[m + 1:])
            del_m = (recs[:m] + recs[m + 1:], ident[:m] + ident[m + 1:])
            # scenario -> (records, src, question, value wanted, value that must not appear)
            cases["update/current"].append((*upd_j, look, new_j["value"], recs[j]["value"]))
            cases["update/as-of"].append((recs, ident, look, recs[j]["value"], new_j["value"]))
            cases["delete/unknown"].append((*del_j, unk, "unknown", recs[j]["value"]))
            cases["delete/forced"].append((*del_j, look, "", recs[j]["value"]))
            cases["other/updated"].append((*upd_m, look, recs[j]["value"], recs[m]["value"]))
            cases["other/deleted"].append((*del_m, look, recs[j]["value"], recs[m]["value"]))

        for d in data.records(DUMMY_SEED, "template", "dummy", DUMMY[1])[:TARGETS]:
            cases.setdefault("dummy/unknown", []).append(
                (recs, ident, {"q": d["question"] + data.UNKNOWN}, "unknown", d["value"]))
            cases.setdefault("dummy/forced", []).append(
                (recs, ident, {"q": d["question"] + data.NUM_ONLY}, "", d["value"]))

        def read(method, scen, group):
            sts = [state(method, c, q, split) for c, q in group]
            qids = [r.query_ids(q["q"]) for _, q in group]
            if len({s.n for s in sts}) == 1:
                outs = r.answer_batch(stack(sts), qids, MAX_NEW)
            else:
                outs = [r.answer_batch(s, [i], MAX_NEW)[0] for s, i in zip(sts, qids)]
            lg = None
            if scen in ("update/as-of", "purity"):
                lg = torch.stack([r.first_logits(s, i) for s, i in zip(sts, qids)])
            return outs, lg

        base, first = {}, {}
        for scen in ["update/as-of"] + [s for s in cases if s != "update/as-of"] + ["purity"]:
            src_cases = cases["update/as-of"] if scen == "purity" else cases[scen]
            # the stored state after the change, built once and shared by the methods
            world = {}

            def stored(eager):
                if eager not in world:
                    world[eager] = [(cx if src == ident and recs2 is recs
                                     else derive(cx, recs2, src, eager), {**q, "target": []})
                                    for recs2, src, q, _, _ in src_cases]
                return world[eager]

            for method in METHODS:
                if method in HEAVY and scen not in HEAVY[method]:
                    continue
                if scen.startswith("dummy") and method not in ("seg", "nb_dummy_16"):
                    continue
                if log.has(ctx=ctx, method=method, scenario=scen) and scen != "update/as-of":
                    continue
                outs, lg = read(method, scen, stored(method.endswith("eager")))
                if scen == "update/as-of":
                    base[method], first[method] = outs, lg
                row = {"model": name, "ctx": ctx, "method": method, "scenario": scen,
                       "out": outs, "want": [c[3] for c in src_cases],
                       "banned": [c[4] for c in src_cases], "base": base[method]}
                if scen == "purity":
                    # the as-of read again, after every other read and write
                    row["same_text"] = int(outs == base[method])
                    row["max_dlogit"] = float((lg - first[method]).abs().max())
                    row["store_unchanged"] = int(fingerprint(cx) == mark)
                if not log.has(ctx=ctx, method=method, scenario=scen):
                    log.add(row)
        print(f"{name} ctx {ctx} done at {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
