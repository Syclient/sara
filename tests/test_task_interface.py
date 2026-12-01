"""Test generic TaskDataset protocol integration with SARA Trainer."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch
from torch.utils.data import Dataset

from sara.configuration_sara import SaraLMConfig
from sara.modeling_sara import SaraForCausalLM
from sara.train.config import TrainConfig
from sara.train.trainer import Trainer


class ToyCopyTaskDataset(Dataset[dict[str, torch.Tensor]]):
    """Toy copy task: repeat a short prefix after a delimiter token.

    Format (L = prefix_len * 2 + 1):
      Tokens: [prefix_0, ..., prefix_{k-1}, DELIMITER, prefix_0, ..., prefix_{k-1}]
      Labels: [-100,     ..., -100,         -100,      prefix_0, ..., prefix_{k-1}]
    Labels are masked with -100 on the prompt prefix and delimiter.
    """

    def __init__(
        self,
        num_samples: int = 200,
        prefix_len: int = 4,
        vocab_size: int = 64,
        delimiter_id: int = 63,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.prefix_len = prefix_len
        self.vocab_size = vocab_size
        self.delimiter_id = delimiter_id
        self.seq_len = prefix_len * 2 + 1

        gen = torch.Generator().manual_seed(seed)
        self.data: list[dict[str, torch.Tensor]] = []
        for _ in range(num_samples):
            # Sample prefix tokens strictly below delimiter_id
            prefix = torch.randint(1, delimiter_id, (prefix_len,), generator=gen)
            delim = torch.tensor([delimiter_id], dtype=torch.long)
            input_ids = torch.cat([prefix, delim, prefix], dim=0)

            labels = torch.full((self.seq_len,), fill_value=-100, dtype=torch.long)
            # Supervised copy tokens
            labels[prefix_len + 1 :] = prefix

            self.data.append({"input_ids": input_ids, "labels": labels})

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.data[index]


def test_task_dataset_trains_unchanged(tmp_path: Path) -> None:
    """Verify that a toy TaskDataset plugs into the Trainer unchanged and learns the task."""
    torch.manual_seed(123)
    prefix_len = 2
    vocab_size = 32
    delim_id = 31

    dataset = ToyCopyTaskDataset(
        num_samples=64,
        prefix_len=prefix_len,
        vocab_size=vocab_size,
        delimiter_id=delim_id,
        seed=42,
    )

    model_cfg = SaraLMConfig(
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
    model = SaraForCausalLM(model_cfg)

    output_dir = tmp_path / "copy_task_run"
    train_cfg = TrainConfig(
        output_dir=str(output_dir),
        learning_rate=4e-3,
        warmup_steps=10,
        max_steps=80,
        batch_size=8,
        grad_accum_steps=1,
        eval_interval=40,
        save_interval=80,
        log_interval=10,
        device="cpu",
        precision="fp32",
        seed=42,
    )

    trainer = Trainer(
        train_cfg,
        model=model,
        train_dataset=dataset,
        val_dataset=dataset,
    )
    trainer.train()

    assert trainer.step == 80
    metrics_lines = (output_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics_lines) >= 8
    records = [json.loads(line) for line in metrics_lines]

    init_loss = records[0]["train_loss"]
    final_loss = records[-1]["train_loss"]
    assert final_loss < init_loss * 0.7, (
        f"Copy task loss did not decrease sufficiently: init={init_loss}, final={final_loss}"
    )
