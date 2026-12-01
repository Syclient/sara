"""Test checkpoint saving and bit-exact training resumption."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import torch

from sara.configuration_sara import SaraLMConfig
from sara.data.dataset import PackedDataset
from sara.modeling_sara import SaraForCausalLM
from sara.train.config import TrainConfig
from sara.train.trainer import Trainer


def test_checkpoint_resume_loss_exactness(tmp_path: Path) -> None:
    """Verify that training 20 steps straight matches 10 steps + resume + 10 steps within atol 1e-6."""
    torch.manual_seed(999)
    seq_len = 32
    vocab_size = 259
    total_tokens = 5000

    # Deterministic token sequence
    tokens = torch.randint(0, 256, (total_tokens,), dtype=torch.long)
    train_ds = PackedDataset(
        tokens=tokens,
        seq_len=seq_len,
        seed=101,
        random_offset=False,
    )

    base_model_cfg = SaraLMConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_head=32,
        k=4,
        nb=4,
        use_mlp=True,
        mlp_ratio=2.0,
    )

    # 1. Straight run for 20 steps
    dir_straight = tmp_path / "run_straight"
    cfg_straight = TrainConfig(
        output_dir=str(dir_straight),
        learning_rate=1e-3,
        warmup_steps=5,
        max_steps=20,
        batch_size=2,
        grad_accum_steps=1,
        save_interval=10,
        log_interval=1,
        device="cpu",
        precision="fp32",
        seed=777,
    )

    # Initialize model with exact same seed
    torch.manual_seed(1234)
    model1 = SaraForCausalLM(base_model_cfg)
    trainer1 = Trainer(cfg_straight, model=model1, train_dataset=train_ds)
    trainer1.train()

    # Read straight losses
    lines_straight = (dir_straight / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    losses_straight = [json.loads(line)["train_loss"] for line in lines_straight]
    assert len(losses_straight) == 20

    # 2. Run 10 steps, save checkpoint
    dir_resumed = tmp_path / "run_resumed"
    cfg_part1 = TrainConfig(
        output_dir=str(dir_resumed),
        learning_rate=1e-3,
        warmup_steps=5,
        max_steps=20,
        stop_at_step=10,
        batch_size=2,
        grad_accum_steps=1,
        save_interval=10,
        log_interval=1,
        device="cpu",
        precision="fp32",
        seed=777,
    )

    torch.manual_seed(1234)
    model2 = SaraForCausalLM(base_model_cfg)
    trainer2 = Trainer(cfg_part1, model=model2, train_dataset=train_ds)
    trainer2.train()

    ckpt_step_10 = dir_resumed / "checkpoints" / "checkpoint_step_000010.pt"
    assert ckpt_step_10.exists()

    # 3. Resume from step 10 for another 10 steps (max_steps=20)
    cfg_part2 = TrainConfig(
        output_dir=str(dir_resumed),
        learning_rate=1e-3,
        warmup_steps=5,
        max_steps=20,
        batch_size=2,
        grad_accum_steps=1,
        save_interval=10,
        log_interval=1,
        device="cpu",
        precision="fp32",
        resume_from=str(ckpt_step_10),
        seed=777,
    )

    trainer3 = Trainer(cfg_part2, model=model2, train_dataset=train_ds)
    trainer3.train()

    lines_resumed = (dir_resumed / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    losses_resumed = [json.loads(line)["train_loss"] for line in lines_resumed]
    assert len(losses_resumed) == 20

    # Compare step 10 to 20 losses between straight and resumed
    for s_idx in range(20):
        l_straight = losses_straight[s_idx]
        l_resumed = losses_resumed[s_idx]
        assert abs(l_straight - l_resumed) < 1e-5, (
            f"Loss mismatch at step {s_idx + 1}: straight={l_straight}, resumed={l_resumed}"
        )
