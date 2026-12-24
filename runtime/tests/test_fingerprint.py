from engram_runtime.fingerprint import Fingerprint, layout_hash, tokenizer_hash


def test_fingerprint_key_matches_the_go_core():
    # The expected digest is domain.Fingerprint.Key() for the same fields.
    fp = Fingerprint("Qwen/Qwen2.5-1.5B-Instruct", "rev-1", "tok-ü", "pre", 28, 2, 128)
    assert fp.key().hex() == "72f07fec37a69a6c3cedf6f8be5b3f9f771f7f1129bfa2067855bc1e3762a5ed"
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
