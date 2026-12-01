"""Unit test verifying asm01_tiny can overfit a fixed batch (>90% loss drop within 200 steps)."""

from __future__ import annotations

import torch

from sara import SaraForCausalLM, SaraLMConfig


def test_overfit_tiny_fixed_batch() -> None:
    """asm01_tiny must reduce cross-entropy loss by > 90% within 200 steps on CPU."""
    torch.manual_seed(707)
    cfg = SaraLMConfig.from_preset("asm01_tiny", chunk_size=16)
    model = SaraForCausalLM(cfg).to(dtype=torch.float32).train()

    bsz, seq_len = 2, 16
    batch = torch.randint(0, cfg.vocab_size, (bsz, seq_len))

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    with torch.no_grad():
        init_loss = model(input_ids=batch, labels=batch, use_cache=False).loss.item()

    final_loss = init_loss
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=batch, labels=batch, use_cache=False)
        assert out.loss is not None
        out.loss.backward()
        optimizer.step()
        final_loss = out.loss.item()
        if final_loss < 0.05 * init_loss:
            break

    assert final_loss < 0.10 * init_loss, (
        f"Expected >90% loss drop within 200 steps, got init={init_loss:.4f}, final={final_loss:.4f}"
    )
