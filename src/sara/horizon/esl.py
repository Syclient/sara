"""ESL (Extra-Sphere Learning / horizon) head and its supporting operators.

The head reads the *episodic memory* at horizon ``Delta`` without ever materialising the
state tensor: the query is counter-rotated by ``(R^Delta)^T`` (and scaled by
``Lambda^Delta`` when ``esl_decay="full"``) and the existing chunkwise read kernel is
reused. See ``sara.scan.ssm_scan_chunkwise``.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Gradient scaling
# --------------------------------------------------------------------------------------


class _GradScale(torch.autograd.Function):
    """Identity in forward, multiplies the incoming gradient by ``rho`` in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, rho: float) -> torch.Tensor:  # type: ignore[override]
        ctx.rho = float(rho)
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        return grad_out * ctx.rho, None


def grad_scale(x: torch.Tensor, rho: float) -> torch.Tensor:
    """Return ``x`` unchanged in forward; scale its gradient by ``rho`` (0 -> detach)."""
    if rho == 1.0:
        return x
    return _GradScale.apply(x, rho)


# --------------------------------------------------------------------------------------
# Horizon-shifted query
# --------------------------------------------------------------------------------------


def shift_episodic_query(
    c: torch.Tensor,
    r_pow_delta: torch.Tensor,
    alpha: torch.Tensor,
    delta: int,
    decay: str = "full",
) -> torch.Tensor:
    """Build the horizon-``Delta`` read key ``C' = Lambda^Delta (R^Delta)^T C``.

    The recurrence reads ``y_t = C_t^T S_t``. Reading the state ``Delta`` steps "ahead"
    without new writes means ``C_t^T (Lambda R)^Delta S_t``. Because every block decay is
    a scalar times the identity (``Lambda = alpha I_k`` per block), ``Lambda`` commutes
    with ``R`` and the operator can be moved onto the query:

        ``C' = Lambda^Delta (R^Delta)^T C``   ->   ``C'^T S = C^T R^Delta Lambda^Delta S``

    Args:
        c: Read keys of shape (B, L, H, nb, k) in float32.
        r_pow_delta: ``R^Delta`` of shape (H, nb, k, k).
        alpha: Per-block decays of shape (B, L, H, nb) in (0, 1).
        delta: Horizon offset ``Delta >= 1``.
        decay: ``"full"`` applies ``Lambda^Delta``; ``"none"`` applies the rotation only.

    Returns:
        Shifted read keys of the same shape as ``c``.
    """
    if delta < 1:
        raise ValueError(f"delta must be >= 1, got {delta}")
    if decay not in ("full", "none"):
        raise ValueError(f"decay must be 'full' or 'none', got {decay!r}")

    r_cast = r_pow_delta.to(dtype=c.dtype)
    # sum_l R[l, m] * C[l]  ->  ((R^Delta)^T C)_m
    # out[m] = sum_l R[l, m] * c[l]  ==  (R^T c)[m]
    shifted = torch.einsum("hjlm,bphjl->bphjm", r_cast, c)

    if decay == "full":
        alpha_clamped = alpha.to(dtype=c.dtype).clamp_min(1e-30)
        scale = torch.exp(delta * torch.log(alpha_clamped))  # alpha^Delta
        shifted = shifted * scale.unsqueeze(-1)
    return shifted


# --------------------------------------------------------------------------------------
# ESL head
# --------------------------------------------------------------------------------------


class ESLHead(nn.Module):
    """Per-horizon FiLM + scalar gate, projected into the model width.

    Every parameter starts at zero, so at initialisation the head emits a constant zero
    hidden state (logits 0, cross-entropy ``ln V``) and cannot perturb the pretrained
    behaviour until it is trained.

    Args:
        d_inner: Flattened head-value width ``H * P`` of the read it consumes.
        d_model: Model width expected by the tied unembedding.
        deltas: Horizon offsets this head serves, in order.
    """

    def __init__(
        self,
        d_inner: int,
        d_model: int,
        deltas: Iterable[int],
        detach_input: bool = True,
        freeze_unembedding: bool = True,
    ) -> None:
        super().__init__()
        self.detach_input = bool(detach_input)
        self.freeze_unembedding = bool(freeze_unembedding)
        self.deltas = tuple(int(d) for d in deltas)
        n = len(self.deltas)
        self.film_gamma = nn.Parameter(torch.zeros(n, d_inner))
        self.film_beta = nn.Parameter(torch.zeros(n, d_inner))
        # NOTE (documented deviation): SPEC says "all zero", but with alpha=0 *and* proj=0
        # the head is gradient-dead (dL/dproj = grad_logits (x) 0). Keeping alpha at the
        # identity value 1 still yields an exactly-zero output (proj is zero) while the
        # projection receives a non-zero gradient on the very first step.
        self.alpha = nn.Parameter(torch.ones(n))
        self.proj = nn.Linear(d_inner, d_model, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, reads: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        """Map ``{delta: (B, L, H*P)}`` to ``{delta: (B, L, d_model)}`` hidden states."""
        out: dict[int, torch.Tensor] = {}
        for i, delta in enumerate(self.deltas):
            y = reads[delta]
            if self.detach_input:
                # izolasyon sözleşmesi: the head reads the memory but never pushes gradient into it,
                # so the auxiliary objective cannot perturb the main t+1 prediction.
                y = y.detach()
            gamma = self.film_gamma[i].to(dtype=y.dtype)
            beta = self.film_beta[i].to(dtype=y.dtype)
            alpha = self.alpha[i].to(dtype=y.dtype)
            out[delta] = self.proj(alpha * ((1.0 + gamma) * y + beta))
        return out

    def extra_repr(self) -> str:
        return (f"deltas={self.deltas}, detach_input={self.detach_input}, "
                f"freeze_unembedding={self.freeze_unembedding}, "
                f"n_params={sum(p.numel() for p in self.parameters())}")


# --------------------------------------------------------------------------------------
# Horizon weight lambda_t and the ESL loss
# --------------------------------------------------------------------------------------


def compute_lambda_t(
    logits: torch.Tensor,
    gate: torch.Tensor,
    *,
    lambda_max: float,
    kappa: float,
    eps: float,
    ramp: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the detached per-token ESL weight ``lambda_t``.

    ``lambda_t = lambda_max * ramp * [eps + (1-eps) * detach(gbar_t * exp(-kappa Htilde_t))]``
    where ``gbar_t`` is the mean episodic gate over heads and ``Htilde_t = H(p_{t+1})/log V``
    is the normalised entropy of the model's own next-token distribution.

    Args:
        logits: Main-head logits of shape (B, L, V) (fp32 recommended).
        gate: Episodic gate of shape (B, L, H).
        lambda_max: Upper bound of the weight.
        kappa: Entropy sharpness.
        eps: Floor of the bracket.
        ramp: Schedule multiplier in [0, 1].

    Returns:
        Tuple ``(lambda_t, stats)`` where ``lambda_t`` has shape (B, L-1) and carries no
        gradient, and ``stats`` holds the detached means used for logging.
    """
    with torch.no_grad():
        p = F.softmax(logits[:, :-1, :].float(), dim=-1)
        entropy = -(p * torch.log(p.clamp_min(1e-9))).sum(dim=-1)  # (B, L-1) nats
        v = logits.shape[-1]
        h_tilde = (entropy / math.log(v)).clamp(0.0, 1.0)
        g_bar = gate.mean(dim=-1)[:, :-1]  # (B, L-1)
        sharp = torch.exp(-kappa * h_tilde)
        lam = lambda_max * float(ramp) * (eps + (1.0 - eps) * (g_bar * sharp))
    stats = {
        "lambda_mean": lam.mean(),
        "entropy_mean": h_tilde.mean(),
        "gate_mean": g_bar.mean(),
    }
    return lam, stats


def esl_loss(
    logits_by_delta: dict[int, torch.Tensor],
    labels: torch.Tensor,
    lambda_t: torch.Tensor,
    *,
    weights: dict[int, float] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weighted multi-horizon cross-entropy.

    ``L_ESL = sum_t lambda_t * sum_Delta w_Delta * CE(z_{t+Delta|t}, x_{t+Delta})`` with
    ``w_Delta ∝ 1/Delta`` (normalised) and positions beyond the sequence masked out.

    Args:
        logits_by_delta: ``{Delta: (B, L, V)}`` horizon logits.
        labels: Target token ids of shape (B, L) with ``-100`` at ignored positions.
        lambda_t: Per-position weights of shape (B, L-1) (detached).
        weights: Optional explicit ``w_Delta``; defaults to normalised ``1/Delta``.

    Returns:
        Tuple ``(loss, per_delta_ce)`` where ``per_delta_ce`` maps ``Delta -> scalar CE``.
    """
    if not logits_by_delta:
        raise ValueError("logits_by_delta is empty")
    deltas = sorted(logits_by_delta)
    if weights is None:
        raw = {d: 1.0 / float(d) for d in deltas}
        total = sum(raw.values())
        weights = {d: raw[d] / total for d in deltas}

    bsz, seq_len = labels.shape
    numerator = labels.new_zeros((), dtype=torch.float32)
    denominator = labels.new_zeros((), dtype=torch.float32)
    per_delta: dict[str, torch.Tensor] = {}

    for delta in deltas:
        if delta >= seq_len:
            continue
        z = logits_by_delta[delta][:, : seq_len - delta, :].float()
        target = labels[:, delta:]
        mask = target != -100
        if not bool(mask.any()):
            per_delta[str(delta)] = labels.new_zeros((), dtype=torch.float32)
            continue
        token_ce = F.cross_entropy(
            z.reshape(-1, z.shape[-1]),
            target.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(bsz, seq_len - delta)
        token_ce = token_ce * mask
        lam = lambda_t[:, : seq_len - delta].to(dtype=token_ce.dtype)
        numerator = numerator + weights[delta] * (lam * token_ce).sum()
        # The spec sums Delta inside a per-token average, so the normaliser counts
        # positions once (not once per horizon).
        denominator = denominator + weights[delta] * mask.sum()
        per_delta[str(delta)] = token_ce.sum() / mask.sum().clamp_min(1)

    loss = numerator / denominator.clamp_min(1)
    return loss, per_delta
