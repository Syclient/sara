"""Mathematical utilities and initialization helpers for SARA."""

from __future__ import annotations

import math
import torch


def cayley(m: torch.Tensor) -> torch.Tensor:
    """Map unconstrained square matrices M to orthogonal matrices R via Cayley transform.

    Given an arbitrary matrix M in R^{... x k x k}, forms the skew-symmetric matrix
    K = M - M^T and computes:
        R = (I - K)(I + K)^{-1}

    Because K^T = -K, (I + K) has eigenvalues 1 + i*lambda_j != 0 and is always
    invertible in exact arithmetic, and R satisfies R^T R = R R^T = I with det(R) = +1.

    Args:
        m: Unconstrained parameter tensor of shape (..., k, k).

    Returns:
        Orthogonal matrix tensor R of shape (..., k, k) with the same dtype and
        device as `m`.
    """
    if m.ndim < 2 or m.shape[-1] != m.shape[-2]:
        raise ValueError(
            f"cayley() expects a tensor of shape (..., k, k), got {tuple(m.shape)}"
        )

    k = m.shape[-1]
    # NOTE: Compute the linear system solve in at least float32 because
    # torch.linalg.solve does not support bfloat16/float16 and low precision
    # degrades orthogonality R^T R = I.
    orig_dtype = m.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    m_work = m.to(dtype=work_dtype)

    skew = m_work - m_work.transpose(-1, -2)
    eye = torch.eye(k, device=m.device, dtype=work_dtype).expand_as(skew)

    # R = (I - K)(I + K)^{-1}. Since (I - K) and (I + K) commute,
    # (I - K)(I + K)^{-1} == (I + K)^{-1}(I - K) == solve(I + K, I - K).
    r_work = torch.linalg.solve(eye + skew, eye - skew)
    return r_work.to(dtype=orig_dtype)


def build_block_diagonal(blocks: torch.Tensor) -> torch.Tensor:
    """Assemble nb blocks of size (k, k) into a block-diagonal matrix of size (N, N).

    Args:
        blocks: Tensor of shape (..., nb, k, k) where N = nb * k.

    Returns:
        Block-diagonal tensor of shape (..., N, N) with `blocks[..., j, :, :]`
        placed on the j-th diagonal k x k block and zeros elsewhere.
    """
    if blocks.ndim < 3 or blocks.shape[-1] != blocks.shape[-2]:
        raise ValueError(
            f"Expected blocks of shape (..., nb, k, k), got {tuple(blocks.shape)}"
        )
    *batch_dims, nb, k, _ = blocks.shape
    n = nb * k
    out = torch.zeros((*batch_dims, n, n), device=blocks.device, dtype=blocks.dtype)
    for j in range(nb):
        start = j * k
        end = start + k
        out[..., start:end, start:end] = blocks[..., j, :, :]
    return out


def inv_softplus(y: torch.Tensor) -> torch.Tensor:
    """Compute the inverse of softplus: x = log(exp(y) - 1) safely.

     satisfies softplus(inv_softplus(y)) == y for y > 0.

    Args:
        y: Positive tensor of target softplus outputs, shape (...).

    Returns:
        Tensor x of shape (...) such that F.softplus(x) = y.
    """
    if not y.is_meta and torch.any(y <= 0):
        raise ValueError("inv_softplus requires strictly positive inputs (y > 0).")
    # For large y (> 20), log(exp(y) - 1) ~ y; torch.expm1 handles small y accurately.
    return torch.where(y > 20.0, y, torch.log(torch.expm1(y)))


def init_half_life_bias(
    n_heads: int,
    nb: int,
    half_life_range: tuple[float, float],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Initialize decay bias b_alpha so alpha = exp(-softplus(b_alpha)) matches target half-lives.

    A token half-life tau_{1/2} means alpha^{tau_{1/2}} = 0.5, i.e.,
        alpha = exp(-ln(2) / tau_{1/2})
        softplus(b_alpha) = ln(2) / tau_{1/2}
        b_alpha = inv_softplus(ln(2) / tau_{1/2})

    Half-lives are spaced log-uniformly across the (n_heads * nb) head-block entries
    from `half_life_range[0]` to `half_life_range[1]`.

    Args:
        n_heads: Number of heads (H).
        nb: Number of k x k blocks per head (nb).
        half_life_range: Tuple (min_half_life, max_half_life) in tokens.
        device: Target torch device.
        dtype: Target torch dtype.

    Returns:
        Bias tensor b_alpha of shape (H, nb) with half-lives in `half_life_range`.
    """
    min_hl, max_hl = half_life_range
    if min_hl <= 0.0 or max_hl < min_hl:
        raise ValueError(
            f"half_life_range must satisfy 0 < min <= max, got {half_life_range}"
        )

    total = n_heads * nb
    log_min = math.log(min_hl)
    log_max = math.log(max_hl)
    if total == 1:
        log_taus = torch.tensor(
            [0.5 * (log_min + log_max)], device=device, dtype=torch.float64
        )
    else:
        log_taus = torch.linspace(
            log_min, log_max, steps=total, device=device, dtype=torch.float64
        )

    taus = torch.exp(log_taus)
    target_rate = math.log(2.0) / taus  # softplus(b_alpha) = ln(2) / tau
    b_alpha = inv_softplus(target_rate)
    return b_alpha.reshape(n_heads, nb).to(dtype=dtype)
