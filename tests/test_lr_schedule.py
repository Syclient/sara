"""Test learning rate schedule (warmup + cosine decay)."""

from __future__ import annotations

import math
import pytest

from sara.train.trainer import compute_scheduled_lr


def test_lr_schedule_warmup_and_cosine_values() -> None:
    """Verify learning rate values at key steps during warmup and cosine decay."""
    base_lr = 1e-3
    warmup_steps = 100
    max_steps = 1000
    min_lr_ratio = 0.1
    min_lr = base_lr * min_lr_ratio

    # Step 0: warmup start -> 0.0
    lr_0 = compute_scheduled_lr(0, base_lr, warmup_steps, max_steps, min_lr_ratio)
    assert lr_0 == 0.0

    # Step 50: mid warmup -> 0.5 * base_lr
    lr_50 = compute_scheduled_lr(50, base_lr, warmup_steps, max_steps, min_lr_ratio)
    assert pytest.approx(lr_50, rel=1e-5) == 0.5 * base_lr

    # Step 100: end of warmup -> base_lr
    lr_100 = compute_scheduled_lr(100, base_lr, warmup_steps, max_steps, min_lr_ratio)
    assert pytest.approx(lr_100, rel=1e-5) == base_lr

    # Step 550: halfway through cosine decay (progress = (550 - 100) / 900 = 0.5)
    # Cosine multiplier at half progress is 0.5 * (1 + cos(pi/2)) = 0.5
    # lr = base_lr * (0.1 + 0.9 * 0.5) = base_lr * 0.55
    lr_550 = compute_scheduled_lr(550, base_lr, warmup_steps, max_steps, min_lr_ratio)
    expected_mid = base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5)
    assert pytest.approx(lr_550, rel=1e-5) == expected_mid

    # Step 1000: max_steps -> min_lr
    lr_1000 = compute_scheduled_lr(1000, base_lr, warmup_steps, max_steps, min_lr_ratio)
    assert pytest.approx(lr_1000, rel=1e-5) == min_lr

    # Step 1200: beyond max_steps -> remains min_lr
    lr_1200 = compute_scheduled_lr(1200, base_lr, warmup_steps, max_steps, min_lr_ratio)
    assert pytest.approx(lr_1200, rel=1e-5) == min_lr
