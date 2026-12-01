"""GaSPO — GaSPO unit tests.

Covers: single dry optimizer step, detached token weights, the ``w_min`` floor, clip
behaviour, the two-tier LR multipliers, the verifiable rewards and the ``pass@8`` guard.
"""

from __future__ import annotations

import math

import pytest
import torch

from sara import SaraForCausalLM, SaraLMConfig
from sara.horizon.gaspo import (
    GaspoConfig,
    build_gaspo_param_groups,
    check_pass_at_k,
    clipped_policy_loss,
    gaspo_loss,
    gaspo_step,
    group_advantages,
    is_episodic_param,
    pass_at_k,
    rank_normalize,
    token_weights,
    verifiable_reward,
)

BASE_LM = dict(
    vocab_size=128, d_model=32, n_layers=2, n_heads=2, k=4, nb=2, d_conv=4,
    chunk_size=16, use_mlp=True, tie_word_embeddings=False,
)


def _lm(**overrides) -> SaraLMConfig:
    kwargs = dict(BASE_LM)
    kwargs.update(overrides)
    return SaraLMConfig(**kwargs)


# --------------------------------------------------------------------------------------
# Advantages / weights
# --------------------------------------------------------------------------------------


def test_group_advantages_are_normalised_per_group() -> None:
    """Advantages are zero-mean and unit-std inside each prompt group."""
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.5, 0.5, 0.5]])
    adv = group_advantages(rewards)
    assert adv.shape == rewards.shape
    torch.testing.assert_close(adv.mean(dim=-1), torch.zeros(2), atol=1e-6, rtol=0)
    # A constant group has no signal.
    torch.testing.assert_close(adv[1], torch.zeros(4), atol=1e-5, rtol=0)


def test_token_weights_are_detached_and_floored() -> None:
    """``w_t`` carries no gradient and never drops below ``w_min``."""
    gate = torch.rand(2, 12, requires_grad=True)
    w = token_weights(gate, w_min=0.2)
    assert w.requires_grad is False, "w_t must be detached"
    assert w.shape == gate.shape
    assert float(w.min()) >= 0.2 - 1e-6, "w_min floor violated"
    assert float(w.max()) <= 1.0 + 1e-6
    assert float(w.min()) <= 0.2 + 1e-5, "the minimum rank should sit at the floor"


def test_rank_normalize_is_monotone_and_bounded() -> None:
    """Ranks map to [0, 1] and preserve order."""
    x = torch.tensor([[3.0, 1.0, 2.0]])
    r = rank_normalize(x)
    assert float(r.min()) == 0.0 and float(r.max()) == 1.0
    assert float(r[0, 1]) < float(r[0, 2]) < float(r[0, 0])


# --------------------------------------------------------------------------------------
# Clipped policy loss
# --------------------------------------------------------------------------------------


def test_clip_stops_gradient_when_ratio_leaves_the_band() -> None:
    """A token whose ratio exceeds ``1 + eps`` must not receive gradient."""
    cfg = GaspoConfig(eps_clip=0.2)
    ones = torch.ones(1, 2)

    # ratio = exp(0) = 1 -> active
    logp_ok = torch.zeros(1, 2, requires_grad=True)
    loss_ok = clipped_policy_loss(
        logp_ok, torch.zeros(1, 2), torch.ones(1, 2), ones, torch.ones(1, 2, dtype=torch.bool),
        eps_clip=cfg.eps_clip,
    )
    loss_ok.backward()
    assert logp_ok.grad is not None and float(logp_ok.grad.abs().sum()) > 0

    # ratio = exp(2) ~ 7.4, well outside the band, advantage positive -> clipped branch wins,
    # whose gradient with respect to the ratio is zero.
    logp_far = torch.full((1, 1), 2.0, requires_grad=True)
    loss_far = clipped_policy_loss(
        logp_far, torch.zeros(1, 1), torch.ones(1, 1), torch.ones(1, 1),
        torch.ones(1, 1, dtype=torch.bool), eps_clip=cfg.eps_clip,
    )
    loss_far.backward()
    assert logp_far.grad is not None
    assert float(logp_far.grad.abs().sum()) < 1e-6, "clipped token leaked gradient"


def test_weights_change_the_loss_scale() -> None:
    """Higher ``w_t`` on a token increases its contribution."""
    logp = torch.zeros(1, 2, requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    adv = torch.ones(1, 2)
    old = torch.zeros(1, 2)

    # Constant weights cancel in the normalisation.
    low = clipped_policy_loss(logp, old, adv, torch.full((1, 2), 0.2), mask)
    high = clipped_policy_loss(logp, old, adv, torch.full((1, 2), 1.0), mask)
    torch.testing.assert_close(low.detach(), high.detach(), atol=1e-6, rtol=0)

    # With different per-token advantages, the weights decide the effective loss:
    # zero weight on token 1 must equal scoring token 0 alone.
    adv_mixed = torch.tensor([[1.0, 0.0]])
    equal_w = clipped_policy_loss(logp, old, adv_mixed, torch.ones(1, 2), mask)
    only_zero_w = clipped_policy_loss(logp, old, adv_mixed, torch.tensor([[1.0, 0.0]]), mask)
    torch.testing.assert_close(equal_w.detach(), torch.tensor(-0.5), atol=1e-6, rtol=0)
    torch.testing.assert_close(only_zero_w.detach(), torch.tensor(-1.0), atol=1e-6, rtol=0)


# --------------------------------------------------------------------------------------
# Two-tier learning rates
# --------------------------------------------------------------------------------------


def test_param_group_multipliers() -> None:
    """Episodic parameters get 1.0x and working parameters 0.1x of the base LR."""
    torch.manual_seed(0)
    cfg = GaspoConfig(lr_episodic=1.0, lr_working=0.1)
    model = SaraForCausalLM(_lm(horizon={"enabled": True, "esl_deltas": [2]}))
    groups = build_gaspo_param_groups(model, base_lr=1e-3, config=cfg)

    by_name = {g["group"]: g for g in groups}
    assert by_name["episodic"]["lr"] == pytest.approx(1e-3)
    assert by_name["working"]["lr"] == pytest.approx(1e-4)
    assert set(by_name) == {"episodic", "working"}

    episodic_ids = {id(p) for p in by_name["episodic"]["params"]}
    named_episodic = {
        n for n, p in model.named_parameters() if is_episodic_param(n)
    }
    assert named_episodic, "expected some episodic parameters"
    for name, param in model.named_parameters():
        if name in named_episodic:
            assert id(param) in episodic_ids, f"{name} should be in the episodic group"


def test_is_episodic_param_markers() -> None:
    """Marker detection matches the documented episodic pathway."""
    assert is_episodic_param("model.layers.0.mixer.proj_b_e.weight")
    assert is_episodic_param("model.layers.0.mixer.proj_g_e.weight")
    assert is_episodic_param("model.layers.0.mixer.cayley_m_e")
    assert is_episodic_param("horizon_head.proj.weight")
    assert is_episodic_param("model.layers.0.mixer.ponder_beta")
    assert not is_episodic_param("model.layers.0.mixer.proj_b_w.weight")
    assert not is_episodic_param("model.embed_tokens.weight")


# --------------------------------------------------------------------------------------
# Verifiable rewards + pass@k guard
# --------------------------------------------------------------------------------------


def test_verifiable_reward_terms() -> None:
    """Correctness, format bonus and ponder penalty combine as specified."""
    cfg = GaspoConfig(ponder_step_penalty=0.01)
    assert verifiable_reward(7, 7, kind="recall", config=cfg) == pytest.approx(1.1)
    assert verifiable_reward(7, 8, kind="recall", config=cfg) == pytest.approx(0.1)
    assert verifiable_reward(3, 3, kind="arithmetic", config=cfg) == pytest.approx(1.1)
    assert verifiable_reward(3, 3, kind="recall", format_ok=False, config=cfg) == pytest.approx(0.9)
    assert verifiable_reward(3, 3, kind="recall", ponder_steps=4, config=cfg) == pytest.approx(
        1.1 - 0.04
    )


def test_pass_at_k_estimator_and_guard() -> None:
    """``pass@8`` is 0 below the threshold and the guard reports it."""
    assert pass_at_k(0, 8, 8) == 0.0
    assert pass_at_k(8, 8, 8) == pytest.approx(1.0)
    # With k = n and at least one success, pass@k is 1; with k = 1 it is successes / n.
    assert pass_at_k(1, 8, 8) == pytest.approx(1.0)
    assert pass_at_k(3, 8, 1) == pytest.approx(3 / 8)

    value, ok = check_pass_at_k([0, 0, 1], n=8, k=8, threshold=0.05)
    assert ok is True and value > 0.0

    value_none, ok_none = check_pass_at_k([0, 0, 0], n=8, k=8, threshold=0.05)
    assert ok_none is False and value_none == 0.0

    # Half the prompts solved on the first try -> clear pass.
    good, ok_good = check_pass_at_k([1, 1, 0, 0], n=8, k=8, threshold=0.05)
    assert ok_good is True and math.isclose(good, 0.5, rel_tol=1e-6)


# --------------------------------------------------------------------------------------
# End-to-end dry step
# --------------------------------------------------------------------------------------


def test_gaspo_single_step_dry_run() -> None:
    """One optimizer step runs, produces finite losses and moves the weights."""
    torch.manual_seed(7)
    cfg = GaspoConfig(group_size=4)
    model = SaraForCausalLM(_lm()).train()
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(build_gaspo_param_groups(model, 1e-3, cfg))

    bsz, seq = 2, 12
    ids = torch.randint(0, BASE_LM["vocab_size"], (bsz, seq))
    labels = ids.clone()
    batch = {
        "input_ids": ids,
        "labels": labels,
        "logp_old": torch.zeros(bsz, seq - 1),
        "advantages": torch.tensor([1.0, -0.5]).unsqueeze(-1),
        "weights": torch.full((bsz, seq - 1), 0.5),
        "sft_input_ids": ids,
        "sft_labels": labels,
    }
    metrics = gaspo_step(model, None, batch, config=cfg, optimizer=opt)

    assert "loss" in metrics and math.isfinite(metrics["loss"])
    for key in ("rl", "kl", "sft"):
        assert key in metrics and math.isfinite(metrics[key])
    assert any(not torch.equal(b, a) for a, b in zip(before, model.parameters())), (
        "the optimizer step did not update any parameter"
    )
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()


def test_gaspo_loss_respects_rl_fraction() -> None:
    """The RL/SFT mix follows ``rl_fraction``."""
    cfg = GaspoConfig(rl_fraction=0.7, beta_sft=0.3, beta_kl=0.0)
    logp = torch.zeros(1, 4)
    mask = torch.ones(1, 4, dtype=torch.bool)
    common = dict(
        logp=logp, logp_old=torch.zeros(1, 4), logp_ref=torch.zeros(1, 4),
        advantages=torch.ones(1, 4), weights=torch.ones(1, 4), mask=mask, config=cfg,
    )
    rl_only = gaspo_loss(**common)
    with_sft = gaspo_loss(
        **common,
        sft_logits=torch.zeros(1, 5, BASE_LM["vocab_size"]),
        sft_labels=torch.randint(0, BASE_LM["vocab_size"], (1, 5)),
    )
    assert float(with_sft["loss"]) > float(rl_only["loss"]), "SFT term should add to the loss"
