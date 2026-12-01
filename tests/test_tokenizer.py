"""Test ByteTokenizer and trained BPE tokenizer."""

from __future__ import annotations

from pathlib import Path
import pytest

from sara.data.tokenizer import ByteTokenizer, load_tokenizer
from sara.data.train_tokenizer import train_bpe_tokenizer


def test_byte_tokenizer_round_trip() -> None:
    """Verify ByteTokenizer UTF-8 byte roundtrip including special characters and Unicode."""
    tok = ByteTokenizer()
    assert tok.vocab_size == 259
    assert tok.pad_token_id == 256
    assert tok.bos_token_id == 257
    assert tok.eos_token_id == 258

    samples = [
        "Hello, World!",
        "Testing UTF-8: ä, ö, ü, ß, é, ñ, 漢字, العربية, 🚀 SARA!",
        "",
        "Line 1\nLine 2\tTabbed\r\n",
    ]

    for s in samples:
        encoded = tok.encode(s, add_bos=True, add_eos=True)
        assert encoded[0] == tok.bos_token_id
        assert encoded[-1] == tok.eos_token_id
        decoded = tok.decode(encoded, skip_special_tokens=True)
        assert decoded == s


def test_bpe_tokenizer_train_and_round_trip(tmp_path: Path) -> None:
    """Train a small byte-level BPE tokenizer on synthetic text and verify load and roundtrip."""
    corpus_file = tmp_path / "corpus.txt"
    sample_text = (
        "The Syclient Associative Recall Architecture (SARA) combines "
        "block-diagonal orthogonal state transitions with dual-scale memory.\n"
        "Associative recall is strengthened by episodic memory gating."
    )
    corpus_file.write_text(sample_text * 10, encoding="utf-8")

    out_json = tmp_path / "tokenizer.json"
    trained = train_bpe_tokenizer(
        files=[corpus_file],
        vocab_size=300,
        output_path=out_json,
        min_frequency=1,
    )

    assert out_json.exists()
    assert trained.vocab_size <= 300
    assert trained.pad_token_id == 0
    assert trained.bos_token_id == 1
    assert trained.eos_token_id == 2

    # Round trip via load_tokenizer
    loaded = load_tokenizer(out_json)
    assert loaded.vocab_size == trained.vocab_size

    test_str = "Associative recall with SARA."
    enc = loaded.encode(test_str, add_bos=True, add_eos=True)
    assert enc[0] == loaded.bos_token_id
    assert enc[-1] == loaded.eos_token_id
    dec = loaded.decode(enc, skip_special_tokens=True)
    assert dec == test_str
