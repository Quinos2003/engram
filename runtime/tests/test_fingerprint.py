import pytest

from engram_runtime.fingerprint import (Fingerprint, layout_hash, rope_positions,
                                        tokenizer_hash)


def test_fingerprint_key_matches_the_go_core():
    # The expected digest is domain.Fingerprint.Key() for the same fields.
    fp = Fingerprint("Qwen/Qwen2.5-1.5B-Instruct", "rev-1", "tok-ü", "pre", "float32",
                     "rope:1000000", 28, 2, 128)
    assert fp.key().hex() == "beffbdf03cf6bcace0b1810b0c5a58187632cc9dd2bd5625ce82ebc9b6fac890"
    assert fp.to_json()["key"] == fp.key().hex()


def test_layout_hash_covers_prefix_and_record_end():
    base = layout_hash([1, 2, 3], "\n")
    assert layout_hash([1, 2, 3], "\n") == base
    assert layout_hash([1, 2], "\n") != base
    assert layout_hash([1, 2, 4], "\n") != base
    assert layout_hash([1, 2, 3], "\n\n") != base


def test_tokenizer_hash_follows_file_contents(tmp_path):
    (tmp_path / "tokenizer.json").write_text("a")
    (tmp_path / "unrelated.txt").write_text("x")
    first = tokenizer_hash(str(tmp_path))
    (tmp_path / "unrelated.txt").write_text("y")
    assert tokenizer_hash(str(tmp_path)) == first
    (tmp_path / "tokenizer.json").write_text("b")
    assert tokenizer_hash(str(tmp_path)) != first


def test_rope_positions_reads_the_base_back():
    for base, dim in ((10000, 64), (1000000, 128)):
        inv = [base ** (-2 * i / dim) for i in range(dim // 2)]
        assert rope_positions(inv, dim) == f"rope:{base}"


@pytest.mark.parametrize(
    "inv, dim",
    [
        ([1.0, 0.5], 8),  # wrong count
        ([0.9, 0.1, 0.01, 0.001], 8),  # does not start at 1
        ([1.0, 0.5, 0.4, 0.001], 8),  # not a geometric series
    ],
)
def test_rope_positions_refuses_other_schemes(inv, dim):
    with pytest.raises(ValueError):
        rope_positions(inv, dim)
