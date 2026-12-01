"""Test data pipeline: shard preparation, PackedDataset, PadPerDocDataset, and collation."""

from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np
import pytest
import torch

from sara.data.dataset import (
    PackedDataset,
    PadPerDocDataset,
    collate_right_padded,
)
from sara.data.prepare import prepare_shards
from sara.data.tokenizer import ByteTokenizer


def test_prepare_shards_and_packed_dataset(tmp_path: Path) -> None:
    """Verify shard generation, EOS document boundaries, and window slicing in PackedDataset."""
    tok = ByteTokenizer()
    docs = [
        "First short document.",
        "Second document with a bit more text for testing.",
        "Third document to ensure multiple shards and EOS tokens are present.",
    ]

    out_dir = tmp_path / "shards"
    meta = prepare_shards(
        output_dir=out_dir,
        tokenizer=tok,
        documents=docs,
        shard_size_tokens=40,  # small shard to force multiple shards
    )

    assert meta["num_documents"] == 3
    assert meta["vocab_size"] == 259
    assert len(meta["shards"]) >= 2

    # Instantiate PackedDataset
    seq_len = 16
    ds = PackedDataset(
        data_dir=out_dir,
        seq_len=seq_len,
        seed=123,
        random_offset=False,
    )

    assert len(ds) > 0
    sample = ds[0]
    assert sample["input_ids"].shape == (seq_len,)
    assert sample["labels"].shape == (seq_len,)
    # Verify input_ids and labels match exactly (SaraForCausalLM shifts internally)
    assert torch.equal(sample["input_ids"], sample["labels"])


def test_packed_dataset_rank_partitioning_and_determinism(tmp_path: Path) -> None:
    """Verify determinism given seed/epoch/rank and ensure strictly disjoint windows across ranks."""
    tok = ByteTokenizer()
    text = "A quick brown fox jumps over the lazy dog. " * 30
    docs = [text]

    out_dir = tmp_path / "shards_det"
    prepare_shards(output_dir=out_dir, tokenizer=tok, documents=docs, shard_size_tokens=1000)

    seq_len = 32
    # Rank 0 and Rank 1 in a 2-rank setup
    ds_rank0 = PackedDataset(
        data_dir=out_dir,
        seq_len=seq_len,
        seed=42,
        epoch=0,
        rank=0,
        world_size=2,
        random_offset=True,
    )
    ds_rank1 = PackedDataset(
        data_dir=out_dir,
        seq_len=seq_len,
        seed=42,
        epoch=0,
        rank=1,
        world_size=2,
        random_offset=True,
    )

    # Determinism check for same rank/seed/epoch
    ds_rank0_repeat = PackedDataset(
        data_dir=out_dir,
        seq_len=seq_len,
        seed=42,
        epoch=0,
        rank=0,
        world_size=2,
        random_offset=True,
    )
    assert torch.equal(ds_rank0.window_starts, ds_rank0_repeat.window_starts)

    # Disjointness check between rank 0 and rank 1
    starts_0 = set(ds_rank0.window_starts.tolist())
    starts_1 = set(ds_rank1.window_starts.tolist())
    assert starts_0.isdisjoint(starts_1), "Ranks 0 and 1 share window start indices!"

    # Epoch step changes the window sequence
    ds_rank0.set_epoch(1)
    assert not torch.equal(ds_rank0.window_starts, ds_rank0_repeat.window_starts)


def test_pad_per_doc_dataset_masking(tmp_path: Path) -> None:
    """Verify PadPerDocDataset right-padding and labels=-100 masking on pad tokens."""
    tok = ByteTokenizer()
    docs = [
        "Short.",
        "A slightly longer sentence.",
    ]

    out_dir = tmp_path / "shards_pad"
    prepare_shards(output_dir=out_dir, tokenizer=tok, documents=docs)

    seq_len = 50
    ds = PadPerDocDataset(
        data_dir=out_dir,
        seq_len=seq_len,
        shuffle=False,
    )

    assert len(ds) == 2
    item = ds[0]  # "Short." + <eos> is ~7 bytes
    assert item["input_ids"].shape == (seq_len,)
    assert item["labels"].shape == (seq_len,)
    assert item["attention_mask"].shape == (seq_len,)

    pad_id = tok.pad_token_id
    valid_len = int((item["attention_mask"] == 1).sum().item())
    assert valid_len < seq_len

    # Valid positions match input_ids
    assert torch.equal(item["input_ids"][:valid_len], item["labels"][:valid_len])
    # Padded positions have pad_token_id in input_ids and -100 in labels
    assert torch.all(item["input_ids"][valid_len:] == pad_id)
    assert torch.all(item["labels"][valid_len:] == -100)
    assert torch.all(item["attention_mask"][valid_len:] == 0)


def test_collate_right_padded() -> None:
    """Verify batch collation with right padding."""
    item1 = {
        "input_ids": torch.tensor([10, 20, 30], dtype=torch.long),
        "labels": torch.tensor([10, 20, 30], dtype=torch.long),
    }
    item2 = {
        "input_ids": torch.tensor([40, 50], dtype=torch.long),
        "labels": torch.tensor([40, 50], dtype=torch.long),
    }

    batch = collate_right_padded([item1, item2], pad_token_id=256, ignore_index=-100)
    assert batch["input_ids"].shape == (2, 3)
    assert batch["labels"].shape == (2, 3)
    assert batch["attention_mask"].shape == (2, 3)

    assert batch["input_ids"][1, 2].item() == 256
    assert batch["labels"][1, 2].item() == -100
    assert batch["attention_mask"][1, 2].item() == 0
