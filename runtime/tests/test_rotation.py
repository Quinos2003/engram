import torch

from engram_runtime.engine import rotate

INV = 1.0 / (10000 ** (torch.arange(0, 8, 2).float() / 8))


def keys(tokens=5):
    return torch.randn(2, tokens, 8, generator=torch.Generator().manual_seed(7))


def test_zero_shift_changes_nothing():
    k = keys()
    assert torch.allclose(rotate(k, torch.zeros(5), INV), k, atol=1e-6)


def test_shifts_compose():
    k = keys()
    a, b = torch.full((5,), 37), torch.full((5,), -12)
    assert torch.allclose(rotate(rotate(k, a, INV), b, INV), rotate(k, a + b, INV), atol=1e-5)


def test_shift_keeps_the_norm_of_each_pair():
    k = keys()
    r = rotate(k, torch.arange(5) * 1000, INV)
    pair = lambda x: x[..., :4] ** 2 + x[..., 4:] ** 2  # noqa: E731
    assert torch.allclose(pair(r), pair(k), atol=1e-4)


def test_each_token_gets_its_own_shift():
    k = keys()
    delta = torch.tensor([0, 3, 3, -8, 500])
    whole = rotate(k, delta, INV)
    for i, d in enumerate(delta):
        one = rotate(k[:, i:i + 1], d[None], INV)
        assert torch.allclose(whole[:, i:i + 1], one, atol=1e-6)


def test_shifting_a_whole_cache_leaves_logits_unchanged(engine):
    """The model only sees relative positions, so moving every cached key and
    the query by the same amount must give the same logits."""
    ctx = engine.prompt_ids(["Record 1: Asha's account limit is 4200 rupees."], "x")
    q = engine.user_ids("What is Asha's account limit?", "query") + engine.query_end_ids
    ctx = ctx[: -len(engine.query_end_ids) - 1]  # prefix and record only
    with torch.inference_mode():
        plain = engine._forward(ctx + q, 0, None).logits[0, -1]
        cache = engine._forward(ctx, 0, None).past_key_values
        delta = torch.full((len(ctx),), 37)
        moved = engine._cache(
            [(rotate(l.keys, delta, engine.inv_freq), l.values) for l in cache.layers])
        shifted = engine._forward(q, len(ctx) + 37, moved).logits[0, -1]
    diff = (plain - shifted).abs().max().item()
    print(f"\nshift-all max abs logit diff: {diff:.2e}")
    assert diff < 1e-3
    assert plain.argmax() == shifted.argmax()
