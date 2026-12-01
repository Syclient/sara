"""Smoke test for SARA trainer on small synthetic text."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch

from sara.data.dataset import PackedDataset
from sara.data.prepare import prepare_shards
from sara.data.tokenizer import ByteTokenizer
from sara.train.config import TrainConfig
from sara.train.trainer import Trainer


def test_trainer_smoke_loss_decreases_and_eval_ppl_finite(tmp_path: Path) -> None:
    """Run asm01_tiny with ByteTokenizer on synthetic text: loss descends and eval perplexity is finite."""
    tok = ByteTokenizer()
    sample_text = (
        "The quick brown fox jumps over the lazy dog. "
        "SARA memory combines working memory with episodic recall. "
        "Orthogonal Cayley rotations guarantee norm stability over long contexts.\n"
    ) * 40

    data_dir = tmp_path / "smoke_shards"
    prepare_shards(output_dir=data_dir, tokenizer=tok, documents=[sample_text])

    output_dir = tmp_path / "smoke_run"
    cfg = TrainConfig(
        model_preset="asm01_tiny",
        data_dir=str(data_dir),
        val_data_dir=str(data_dir),
        output_dir=str(output_dir),
        learning_rate=3e-3,
        warmup_steps=10,
        max_steps=50,
        batch_size=2,
        seq_len=64,
        eval_interval=25,
        save_interval=50,
        log_interval=10,
        log_state_interval=25,
        device="cpu",
        precision="fp32",
        seed=42,
    )

    trainer = Trainer(cfg)
    trainer.train()

    assert trainer.step == 50
    assert (output_dir / "checkpoints" / "checkpoint_final.pt").exists()

    metrics_lines = (output_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) >= 5
    records = [json.loads(line) for line in metrics_lines]

    initial_loss = records[0]["train_loss"]
    final_loss = records[-1]["train_loss"]
    assert final_loss < initial_loss, f"Expected final loss ({final_loss}) < initial loss ({initial_loss})"

    # Check evaluation perplexity
    eval_lines = (output_dir / "eval_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(eval_lines) >= 2
    eval_records = [json.loads(line) for line in eval_lines]
    for rec in eval_records:
        assert rec["eval_loss"] > 0
        assert 1.0 <= rec["eval_perplexity"] < 1000.0
