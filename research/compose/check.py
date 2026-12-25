"""Checks that the study's forward is the product's computation.

1. Text path logits equal the plain Hugging Face forward.
2. A composed context answers like Engine.generate_segments, and the
   segments equal Engine.encode.
3. One record composed equals the text path.
4. Rewriting every record token of a composed context gives the text path.
5. Not a check, a measurement: a composed context is not the plain prompt
   with attention between records masked out. Each record was computed
   right after the prefix, not at its final distance from it, and rotating
   the keys afterwards does not undo that. Prints how far apart they are.
"""

import sys

import torch

sys.path.insert(0, __import__("os").path.dirname(__file__))
from model import Runner  # noqa: E402

RECORDS = [
    "Record 1: Asha's account limit is 4200 rupees.",
    "Record 2: Ravi's account limit is 9100 rupees.",
    "Record 3: Meera works at the Pune office.",
    "Record 4: Kabir's employee number is 7731.",
]
Q = "What is Ravi's account limit? Answer with the number only."


def main(name):
    r = Runner(name)
    e = r.eng
    rec = [e.record_ids(t) for t in RECORDS]
    q = r.query_ids(Q)

    ids = e.prompt_ids(RECORDS, Q)
    with torch.inference_mode():
        ref = e.model(input_ids=torch.tensor([ids])).logits[0, -1]
    text = r.text_state(rec)
    d = (r.first_logits(text, q) - ref).abs().max().item()
    print(f"text vs hf forward          max |dlogit| {d:.2e}")
    assert d < 1e-3

    segs = r.encode(rec)
    for s, t in zip(segs, RECORDS):
        w = e.encode(t)
        dk = max((a - b).abs().max().item() for a, b in zip(s["k"], w.keys))
        dv = max((a - b).abs().max().item() for a, b in zip(s["v"], w.values))
        assert max(dk, dv) < 1e-3, (dk, dv)
    comp = r.compose(segs)
    mine = r.answer(comp, q, 12)
    theirs = e.generate_segments([e.encode(t) for t in RECORDS], Q, 12)["text"]
    print(f"segments: study {mine!r} engine {theirs!r}")
    assert mine == theirs
    assert r.answer(text, q, 12) == e.generate_texts(RECORDS, Q, 12)["text"]

    one = r.compose(segs[:1])
    d = (r.first_logits(one, q) - r.first_logits(r.text_state(rec[:1]), q)).abs().max().item()
    print(f"one record composed vs text max |dlogit| {d:.2e}")
    assert d < 1e-3

    flat = [t for x in rec for t in x]
    r.rewrite(comp, torch.arange(r.P, comp.n), flat)
    d = (r.first_logits(comp, q) - r.first_logits(text, q)).abs().max().item()
    print(f"rewrite all vs text         max |dlogit| {d:.2e}")
    assert d < 1e-3
    print("ok")


def block_diagonal(name):
    """Distance between a composed context and the plain prompt with
    attention between records switched off (same tokens, same positions,
    each record seeing only the prefix and itself)."""
    import data
    from harness import SEED
    from methods import Cx

    r = Runner(name)
    cx = Cx(r, data.records(SEED, "template", "check", 6))
    comp = r.compose(cx.segs)
    T = len(cx.flat)
    mask = torch.zeros(T, r.P + T, dtype=torch.bool)
    mask[:, : r.P] = True
    for a, b in cx.spans():
        mask[a - r.P:b - r.P, a:b] = torch.tril(torch.ones(b - a, b - a, dtype=torch.bool))
    st = r.prefix_state(T + 96)
    r.append(st, cx.flat, mask=mask)
    d = max((x[:, :, :st.n] - y[:, :, :st.n]).abs().max().item()
            for x, y in zip(st.k + st.v, comp.k + comp.v))
    print(f"{name} composed vs masked prompt max |dKV| {d:.2e} (not expected to be zero)")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["0.5B", "1.5B"]:
        print(n)
        main(n)
        block_diagonal(n)
