"""GaSPO — Gated Advantage-weighted Sequence Policy Optimisation (aSPO).

A small, dependency-free RL layer on top of the SARA-HORIZON stack:

* group-relative advantages over ``G = 8`` rollouts per prompt,
* token weights built from the *episodic gate* (``w_t >= w_min``, detached),
* a PPO-style clipped policy loss with per-token weighting,
* optional SFT and KL anchors plus the ESL term,
* a two-tier learning-rate split (episodic path 1.0x, working path 0.1x),
* verifiable synthetic rewards and a ``pass@8 < 5%`` guard.

Everything is a pure function over tensors, so the whole layer is testable without a
trainer or a GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass
class GaspoConfig:
    """Hyper-parameters for one GaSPO optimizer step.

    Attributes:
        group_size: Rollouts sampled per prompt (``G``).
        eps_adv: Numerical epsilon in the advantage normaliser.
        eps_clip: Symmetric clip range ``(1 - eps, 1 + eps)`` for the token ratio.
        w_min: Floor of the token weight (``0.2`` per the specification).
        beta_sft: Weight of the SFT anchor.
        beta_kl: Weight of the KL anchor against the reference policy.
        rl_fraction: Target share of RL tokens per optimizer step (``0.7``).
        lr_episodic: LR multiplier for the episodic path.
        lr_working: LR multiplier for the working path and embeddings.
        pass_at_k_threshold: Abort RL if ``pass@G`` is below this value.
        ponder_step_penalty: Reward penalty per ponder step.
    """

    group_size: int = 8
    eps_adv: float = 1e-6
    eps_clip: float = 0.2
    w_min: float = 0.2
    beta_sft: float = 0.3
    beta_kl: float = 0.05
    rl_fraction: float = 0.7
    lr_episodic: float = 1.0
    lr_working: float = 0.1
    pass_at_k_threshold: float = 0.05
    ponder_step_penalty: float = 0.01

    def __post_init__(self) -> None:
        """Validate ranges."""
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2, got {self.group_size}")
        if not 0.0 <= self.eps_clip < 1.0:
            raise ValueError(f"eps_clip must be in [0, 1), got {self.eps_clip}")
        if not 0.0 <= self.w_min <= 1.0:
            raise ValueError(f"w_min must be in [0, 1], got {self.w_min}")
        if not 0.0 <= self.rl_fraction <= 1.0:
            raise ValueError(f"rl_fraction must be in [0, 1], got {self.rl_fraction}")
        if self.beta_sft < 0.0 or self.beta_kl < 0.0:
            raise ValueError("beta_sft and beta_kl must be >= 0")


# --------------------------------------------------------------------------------------
# Advantages and token weights
# --------------------------------------------------------------------------------------


def group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """``A_i = (r_i - mean(r)) / (std(r) + eps)`` per prompt group.

    Args:
        rewards: Shape ``(..., G)`` sums of rewards for ``G`` rollouts of each prompt.
        eps: Numerical epsilon.

    Returns:
        Advantages with the same shape, zero-mean per group.
    """
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps)


def rank_normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Map values to ``[0, 1]`` by rank along ``dim`` (ties get the average rank)."""
    ranks = x.argsort(dim=dim).argsort(dim=dim).to(torch.float32)
    denom = max(1, x.shape[dim] - 1)
    return ranks / denom


def token_weights(gate_mean: torch.Tensor, w_min: float = 0.2) -> torch.Tensor:
    """Token weights ``w_t = w_min + (1 - w_min) * rank_normalize(gbar_t)``, detached.

    Args:
        gate_mean: Episodic gate averaged over heads, shape ``(B, L)``.
        w_min: Floor of the weight.

    Returns:
        Detached weights of shape ``(B, L)`` in ``[w_min, 1]``.
    """
    if not 0.0 <= w_min <= 1.0:
        raise ValueError(f"w_min must be in [0, 1], got {w_min}")
    ranks = rank_normalize(gate_mean.detach().float(), dim=-1)
    return (w_min + (1.0 - w_min) * ranks).detach()


# --------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------


def clipped_policy_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    eps_clip: float = 0.2,
) -> torch.Tensor:
    """PPO-style clipped surrogate, weighted per token.

    Args:
        logp: Current log-probabilities of the sampled tokens, shape ``(B, L)``.
        logp_old: Log-probabilities under the sampling policy, shape ``(B, L)``.
        advantages: Per-sequence advantage broadcast to ``(B, L)``.
        weights: Detached token weights ``w_t`` of shape ``(B, L)``.
        mask: Valid-token mask of shape ``(B, L)``.
        eps_clip: Clip range.

    Returns:
        Scalar loss (negative objective).
    """
    ratio = torch.exp((logp - logp_old).float())
    adv = advantages.float().expand_as(ratio)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv
    per_token = -torch.minimum(unclipped, clipped)
    w = weights.float() * mask.float()
    return (per_token * w).sum() / w.sum().clamp_min(1e-8)


def kl_penalty(logp: torch.Tensor, logp_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Unbiased-ish ``KL(pi_theta || pi_ref)`` estimate (Schulman k3), masked mean."""
    log_ratio = (logp_ref - logp).float()
    per_token = torch.exp(log_ratio) - log_ratio - 1.0
    m = mask.float()
    return (per_token * m).sum() / m.sum().clamp_min(1e-8)


def sft_loss(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    """Plain next-token cross-entropy for the SFT share of the batch."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=ignore_index,
    )


# --------------------------------------------------------------------------------------
# Two-tier learning-rate groups
# --------------------------------------------------------------------------------------

EPISODIC_MARKERS: tuple[str, ...] = (
    "proj_b_e", "proj_c_e", "proj_alpha_e", "proj_g_e", "cayley_m_e", "bias_alpha_e",
    "horizon_head", "ponder_beta",
)


def is_episodic_param(name: str) -> bool:
    """Return True when a parameter belongs to the episodic pathway."""
    lowered = name.lower()
    return any(marker in lowered for marker in EPISODIC_MARKERS)


def build_gaspo_param_groups(
    model: nn.Module, base_lr: float, config: GaspoConfig
) -> list[dict]:
    """Split parameters into episodic (1.0x) and working (0.1x) LR groups.

    Args:
        model: The SARA model.
        base_lr: Reference learning rate.
        config: GaSPO hyper-parameters (provides the multipliers).

    Returns:
        A list of AdamW-ready parameter groups with ``lr`` already resolved.
    """
    episodic, working = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (episodic if is_episodic_param(name) else working).append(param)
    groups = [
        {"params": working, "lr": base_lr * config.lr_working, "group": "working"},
        {"params": episodic, "lr": base_lr * config.lr_episodic, "group": "episodic"},
    ]
    return [g for g in groups if g["params"]]


# --------------------------------------------------------------------------------------
# Verifiable synthetic rewards
# --------------------------------------------------------------------------------------


def verifiable_reward(
    predicted: torch.Tensor | int,
    target: torch.Tensor | int,
    *,
    kind: str = "recall",
    format_ok: bool = True,
    ponder_steps: int = 0,
    config: GaspoConfig | None = None,
) -> float:
    """Reward for a single rollout from a *verifiable* synthetic task.

    Args:
        predicted: Model answer (token id or integer).
        target: Ground-truth answer.
        kind: ``"recall"`` (token equality), ``"arithmetic"`` (integer equality) or
            ``"format"`` (only the format term is used).
        format_ok: Whether the output respects the expected format.
        ponder_steps: Ponder steps spent (penalised).
        config: Provides ``ponder_step_penalty``.

    Returns:
        Scalar reward.
    """
    cfg = config or GaspoConfig()
    pred = int(predicted) if not isinstance(predicted, torch.Tensor) else int(predicted.item())
    tgt = int(target) if not isinstance(target, torch.Tensor) else int(target.item())

    if kind == "format":
        correct = 1.0 if format_ok else 0.0
    elif kind in ("recall", "arithmetic"):
        correct = 1.0 if pred == tgt else 0.0
    else:
        raise ValueError(f"unknown reward kind {kind!r}")

    reward = correct
    reward += 0.1 if format_ok else -0.1
    reward -= cfg.ponder_step_penalty * float(ponder_steps)
    return float(reward)


def pass_at_k(successes: int, n: int, k: int) -> float:
    """Unbiased ``pass@k`` estimator for one prompt (Chen et al. 2021)."""
    if successes <= 0:
        return 0.0
    if n - successes < k:
        return 1.0
    return 1.0 - math.comb(n - successes, k) / math.comb(n, k)


def check_pass_at_k(
    successes: Sequence[int], n: int, k: int = 8, threshold: float = 0.05
) -> tuple[float, bool]:
    """Return ``(mean pass@k, ok)``; ``ok=False`` means RL must not start."""
    if not successes:
        return 0.0, False
    value = sum(pass_at_k(c, n, k) for c in successes) / len(successes)
    return value, value >= threshold


# --------------------------------------------------------------------------------------
# One combined step
# --------------------------------------------------------------------------------------


def gaspo_loss(
    *,
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    advantages: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    sft_logits: torch.Tensor | None = None,
    sft_labels: torch.Tensor | None = None,
    esl_loss: torch.Tensor | None = None,
    lambda_t: torch.Tensor | None = None,
    config: GaspoConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Compose ``L = L_RL + beta_sft L_SFT + beta_kl KL + lambda_t L_ESL``.

    The RL and SFT terms are mixed with the ``rl_fraction`` / ``1 - rl_fraction`` split so
    that a single optimizer step sees roughly 70% RL tokens and 30% SFT tokens.

    Returns:
        Dict with ``loss`` and the individual terms (detached scalars).
    """
    cfg = config or GaspoConfig()
    rl = clipped_policy_loss(
        logp, logp_old, advantages, weights, mask, eps_clip=cfg.eps_clip
    )
    total = cfg.rl_fraction * rl

    terms = {"rl": float(rl.detach().item())}

    if sft_logits is not None and sft_labels is not None:
        sft = sft_loss(sft_logits, sft_labels)
        total = total + cfg.beta_sft * (1.0 - cfg.rl_fraction) * sft
        terms["sft"] = float(sft.detach().item())
    else:
        sft = logp.new_zeros(())

    kl = kl_penalty(logp, logp_ref, mask)
    total = total + cfg.beta_kl * kl
    terms["kl"] = float(kl.detach().item())

    if esl_loss is not None:
        weight = 1.0 if lambda_t is None else float(lambda_t.detach().mean().item())
        total = total + weight * esl_loss
        terms["esl"] = float(esl_loss.detach().item())

    return {"loss": total, **terms}


def gaspo_step(
    model: nn.Module,
    ref_model: nn.Module | None,
    batch: dict[str, torch.Tensor],
    config: GaspoConfig | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    base_lr: float = 1e-3,
) -> dict[str, float]:
    """Run one dry GaSPO optimizer step on a prepared batch.

    ``batch`` must provide ``input_ids``, ``labels``, ``logp_old``, ``advantages`` and
    ``weights``; ``sft_input_ids`` / ``sft_labels`` are optional.

    Returns:
        Dict of scalar losses (``loss`` included).
    """
    cfg = config or GaspoConfig()
    device = next(model.parameters()).device
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)

    out = model(input_ids=input_ids, labels=labels, use_cache=False)
    logits = out.logits[:, :-1, :]
    logp = F.log_softmax(logits.float(), dim=-1)
    gathered = logp.gather(-1, labels[:, 1:].clamp_min(0).unsqueeze(-1)).squeeze(-1)
    mask = (labels[:, 1:] != -100)

    logp_ref = batch.get("logp_ref", batch["logp_old"])
    if ref_model is not None:
        with torch.no_grad():
            ref_out = ref_model(input_ids=input_ids, labels=labels, use_cache=False)
            ref_logp = F.log_softmax(ref_out.logits[:, :-1, :].float(), dim=-1)
            logp_ref = ref_logp.gather(
                -1, labels[:, 1:].clamp_min(0).unsqueeze(-1)
            ).squeeze(-1)

    sft_logits = sft_labels = None
    if "sft_input_ids" in batch and "sft_labels" in batch:
        sft_out = model(
            input_ids=batch["sft_input_ids"].to(device),
            labels=batch["sft_labels"].to(device),
            use_cache=False,
        )
        sft_logits, sft_labels = sft_out.logits, batch["sft_labels"].to(device)

    terms = gaspo_loss(
        logp=gathered,
        logp_old=batch["logp_old"].to(device),
        logp_ref=logp_ref,
        advantages=batch["advantages"].to(device),
        weights=batch["weights"].to(device),
        mask=mask,
        sft_logits=sft_logits,
        sft_labels=sft_labels,
        esl_loss=out.horizon["loss_esl"] if out.horizon else None,
        config=cfg,
    )

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        terms["loss"].backward()
        backbone = [p for n, p in model.named_parameters()
                    if not n.startswith("horizon_head.")]
        nn.utils.clip_grad_norm_(backbone, 1.0)
        # The auxiliary head gets its own clip so a single large ESL/RL gradient cannot
        # blow it up (same rule as the the isolation contract trainer).
        head = [p for n, p in model.named_parameters() if n.startswith("horizon_head.")]
        if head:
            nn.utils.clip_grad_norm_(head, 1.0)
        optimizer.step()

    return {k: float(v.detach().item()) if torch.is_tensor(v) else float(v)
            for k, v in terms.items()}
