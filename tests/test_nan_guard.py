"""Test NaN / Inf guard in Trainer: skipping, counting, and aborting on consecutive failures."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from sara.configuration_sara import SaraLMConfig
from sara.data.dataset import PackedDataset
from sara.modeling_sara import SaraForCausalLM
from sara.train.config import TrainConfig
from sara.train.trainer import Trainer


class NaNInjectingModel(SaraForCausalLM):
    """Model wrapper that injects NaN into the loss at specified micro-steps."""

    def __init__(self, config: SaraLMConfig, nan_steps: set[int]) -> None:
        super().__init__(config)
        self.nan_steps = nan_steps
        self.forward_count = 0

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        self.forward_count += 1
        if self.forward_count in self.nan_steps:
            # Inject NaN loss
            out.loss = out.loss * float("nan")
        return out


def test_nan_loss_skip_and_consecutive_abort(tmp_path: Path) -> None:
    """Verify that isolated NaNs are skipped and consecutive NaNs trigger an abort."""
    seq_len = 16
    tokens = torch.randint(0, 256, (1000,), dtype=torch.long)
    train_ds = PackedDataset(tokens=tokens, seq_len=seq_len, random_offset=False)

    model_cfg = SaraLMConfig(
        vocab_size=259,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_head=16,
        k=2,
        nb=2,
        use_mlp=False,
    )

    # 1. Test isolated NaN skip: jects NaN, recovery at 
    dir_test1 = tmp_path / "run_isolated_nan"
    cfg1 = TrainConfig(
        output_dir=str(dir_test1),
        learning_rate=1e-3,
        warmup_steps=2,
        max_steps=5,
        batch_size=2,
        grad_accum_steps=1,
        log_interval=1,
        device="cpu",
        precision="fp32",
        max_consecutive_nan_skips=3,
    )
    # Inject NaN on the 2nd forward pass only
    model_nan1 = NaNInjectingModel(model_cfg, nan_steps={2})
    trainer1 = Trainer(cfg1, model=model_nan1, train_dataset=train_ds)
    trainer1.train()

    # The trainer should have completed 5 successful steps despite 1 NaN skip
    assert trainer1.step == 5
    assert trainer1.total_nan_skips == 1
    assert trainer1.consecutive_nan_skips == 0

    # 2. Test consecutive NaN abort
    dir_test2 = tmp_path / "run_consecutive_nan"
    cfg2 = TrainConfig(
        output_dir=str(dir_test2),
        learning_rate=1e-3,
        warmup_steps=2,
        max_steps=10,
        batch_size=2,
        grad_accum_steps=1,
        log_interval=1,
        device="cpu",
        precision="fp32",
        max_consecutive_nan_skips=3,
    )
    # Inject NaNs repeatedly starting at forward pass 3
    model_nan2 = NaNInjectingModel(model_cfg, nan_steps={3, 4, 5, 6, 7})
    trainer2 = Trainer(cfg2, model=model_nan2, train_dataset=train_ds)

    with pytest.raises(RuntimeError, match="exceeded max_consecutive_nan_skips=3"):
        trainer2.train()

    assert trainer2.consecutive_nan_skips == 3
    assert trainer2.total_nan_skips == 3
