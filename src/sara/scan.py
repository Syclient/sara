"""Reference token-by-token and chunkwise-parallel state-space scans for SARA."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def compute_rotation_powers(r: torch.Tensor, max_power: int) -> torch.Tensor:
    """Precompute powers R^0, R^1, ..., R^{max_power} in float32 (or float64) by repeated matmul.

    Args:
        r: Orthogonal rotation blocks of shape (H, nb, k, k).
        max_power: Maximum power Lc to precompute (inclusive, >= 1).

    Returns:
        Tensor `r_pows` of shape (max_power + 1, H, nb, k, k) in float32 (or float64
        if `r.dtype == torch.float64`), where `r_pows[p] = R^p`.
    """
    if max_power < 0:
        raise ValueError(f"max_power must be >= 0, got {max_power}")

    h, nb, k, _ = r.shape
    work_dtype = torch.float64 if r.dtype == torch.float64 else torch.float32
    r_work = r.to(dtype=work_dtype)

    eye = (
        torch.eye(k, device=r.device, dtype=work_dtype)
        .reshape(1, 1, k, k)
        .expand(h, nb, k, k)
        .clone()
    )
    powers: list[torch.Tensor] = [eye]
    if max_power >= 1:
        powers.append(r_work)
        cur = r_work
        for _ in range(2, max_power + 1):
            cur = torch.matmul(cur, r_work)
            powers.append(cur)

    return torch.stack(powers, dim=0)  # (max_power + 1, H, nb, k, k)


def ssm_scan_reference(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    alpha: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the exact step-1 token-by-token reference SSM scan for a single memory scale.

    Recurrence per token t = 0..L-1 and block j = 0..nb-1:
        S_t[j] = alpha_t[j] * (R[j] @ S_{t-1}[j]) + g_t * (B_t[j] x_t^T)
        y_t   += sum_j C_t[j]^T S_t[j]

    Args:
        x: Per-head input values of shape (B, L, H, P).
        b: Input-dependent write keys of shape (B, L, H, N) where N = nb * k.
            (If write_norm == "one_minus_alpha", (1 - alpha) is already folded into b.)
        c: Input-dependent read keys of shape (B, L, H, N).
        alpha: Input-dependent block decays in (0, 1) of shape (B, L, H, nb).
        g: Per-head write gate of shape (B, L, H).
        r: Orthogonal rotation blocks of shape (H, nb, k, k).
        init_state: Optional initial state S_{-1} of shape (B, H, N, P).
            If None, initialized to zeros.

    Returns:
        Tuple `(y_ssm, final_state)` where:
            - `y_ssm`: Memory readout sequence of shape (B, L, H, P).
            - `final_state`: Terminal state S_{L-1} of shape (B, H, N, P).
    """
    bsz, seq_len, h, p = x.shape
    _, nb, k, _ = r.shape
    n = nb * k

    ssm_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    if init_state is None:
        state = torch.zeros((bsz, h, n, p), device=x.device, dtype=ssm_dtype)
    else:
        state = init_state.to(dtype=ssm_dtype)

    # Cast R to match state computation dtype (always >= float32)
    r_cast = r.to(dtype=ssm_dtype)

    outputs: list[torch.Tensor] = []
    for t in range(seq_len):
        x_t = x[:, t].to(dtype=ssm_dtype)  # (B, H, P)
        b_t = b[:, t].to(dtype=ssm_dtype)  # (B, H, N)
        c_t = c[:, t].to(dtype=ssm_dtype)  # (B, H, N)
        alpha_t = alpha[:, t].to(dtype=ssm_dtype)  # (B, H, nb)
        g_t = g[:, t].to(dtype=ssm_dtype)  # (B, H)

        s_blocks = state.reshape(bsz, h, nb, k, p)
        rot_s = torch.einsum("hjkl,bhjlp->bhjkp", r_cast, s_blocks)
        decayed = (alpha_t.unsqueeze(-1).unsqueeze(-1) * rot_s).reshape(bsz, h, n, p)

        write_term = g_t.unsqueeze(-1).unsqueeze(-1) * (
            b_t.unsqueeze(-1) * x_t.unsqueeze(-2)
        )
        state = decayed + write_term

        y_t = torch.einsum("bhn,bhnp->bhp", c_t, state).to(dtype=x.dtype)
        outputs.append(y_t)

    y_ssm = (
        torch.stack(outputs, dim=1)
        if seq_len > 0
        else x.new_empty((bsz, 0, h, p))
    )
    return y_ssm, state


def delta_rule_write(
    b: torch.Tensor,
    c: torch.Tensor,
    x: torch.Tensor,
    decayed_state: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Build the error-correcting (delta-rule) write term for one token.

    Implements the rank-1 correction of
    ``S_t = A_t S_{t-1} + g_t B_t (x_t - C_t^T A_t S_{t-1})^T`` with two
    *stability guards* that keep the fast-weight update non-expansive:

    1. **Unit-norm keys.** ``b_hat = b / ||b||`` and ``c_hat = c / ||c||`` (L2 over
       the state dimension, per head), so the rank-1 factor ``b_hat c_hat^T`` has
       spectral norm 1.
    2. **Non-negative, bounded coefficient.** The applied coefficient is
       ``coef = g * clamp(b_hat . c_hat, 0, 1) in [0, g]``. The transition block
       ``(I - coef b_hat c_hat^T)`` then has eigenvalues ``{1, 1 - coef (b_hat.c_hat)}``
       in ``[1 - g, 1]``, i.e. it can only shrink the stored component along the
       key. Without this guard, two *independent* read/write projections can make
       ``b.c < 0`` and the update expands by ``(1 + g)`` per token, which compounds
       to overflow over long sequences (observed empirically at ``L=64``).

    Args:
        b: Write keys of shape (..., H, N).
        c: Read keys of shape (..., H, N).
        x: Value vectors of shape (..., H, P).
        decayed_state: ``A_t S_{t-1}`` of shape (..., H, N, P).
        gate: Per-head write gate of shape (..., H) in (0, 1).
        eps: Numerical floor for the key norms.

    Returns:
        Write tensor of shape (..., H, N, P) to be added to `decayed_state`.
    """
    b_hat = b / b.norm(dim=-1, keepdim=True).clamp_min(eps)
    c_hat = c / c.norm(dim=-1, keepdim=True).clamp_min(eps)
    prediction = torch.einsum("...hn,...hnp->...hp", c_hat, decayed_state)
    residual = x - prediction
    overlap = (b_hat * c_hat).sum(dim=-1).clamp(min=0.0, max=1.0)
    coefficient = (gate * overlap).unsqueeze(-1)  # (..., H, 1)
    return coefficient.unsqueeze(-1) * b_hat.unsqueeze(-1) * residual.unsqueeze(-2)


def ssm_scan_delta(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    alpha: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the exact token-by-token **delta-rule** scan for a single memory scale.

    Recurrence per token t = 0..L-1 and block j = 0..nb-1:

        S_t[j] = alpha_t[j] * (R[j] @ S_{t-1}[j]) + g_t * B_t[j] (x_t - y_prev)^T
        y_t    = sum_j C_t[j]^T S_t[j]
        y_prev = sum_j C_t[j]^T (alpha_t[j] * R[j] @ S_{t-1}[j])

    Unlike the additive outer-product write, the delta rule first *reads* the value
    currently stored under the present key (`C_t^T A_t S_{t-1}`) and writes only the
    residual `x_t - prediction`, so a repeated key overwrites its old value instead
    of accumulating on top of it.

    This recurrence couples the state update to the current readout, so it does not
    admit the block-linear chunkwise decomposition of `ssm_scan_chunkwise`; it is
    evaluated sequentially (over a fully batched state, no Python loop over batch).
    `SaraMixer.forward_chunkwise` routes here whenever `config.use_delta_rule` is set,
    which keeps both public forward paths numerically identical.

    Args:
        x: Per-head input values of shape (B, L, H, P).
        b: Input-dependent write keys of shape (B, L, H, N).
        c: Input-dependent read keys of shape (B, L, H, N).
        alpha: Input-dependent block decays in (0, 1) of shape (B, L, H, nb).
        g: Per-head write gate of shape (B, L, H).
        r: Orthogonal rotation blocks of shape (H, nb, k, k).
        init_state: Optional initial state S_{-1} of shape (B, H, N, P).

    Returns:
        Tuple `(y_ssm, final_state)` with `y_ssm` of shape (B, L, H, P) and
        `final_state` of shape (B, H, N, P).
    """
    bsz, seq_len, h, p = x.shape
    _, nb, k, _ = r.shape
    n = nb * k

    ssm_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    if init_state is None:
        state = torch.zeros((bsz, h, n, p), device=x.device, dtype=ssm_dtype)
    else:
        state = init_state.to(dtype=ssm_dtype)
    r_cast = r.to(dtype=ssm_dtype)

    outputs: list[torch.Tensor] = []
    for t in range(seq_len):
        x_t = x[:, t].to(dtype=ssm_dtype)  # (B, H, P)
        b_t = b[:, t].to(dtype=ssm_dtype)  # (B, H, N)
        c_t = c[:, t].to(dtype=ssm_dtype)  # (B, H, N)
        alpha_t = alpha[:, t].to(dtype=ssm_dtype)  # (B, H, nb)
        g_t = g[:, t].to(dtype=ssm_dtype)  # (B, H)

        s_blocks = state.reshape(bsz, h, nb, k, p)
        rot_s = torch.einsum("hjkl,bhjlp->bhjkp", r_cast, s_blocks)
        decayed = (alpha_t.unsqueeze(-1).unsqueeze(-1) * rot_s).reshape(bsz, h, n, p)

        # Read what is currently stored under this key, then write the residual.
        write_term = delta_rule_write(b_t, c_t, x_t, decayed, g_t)
        state = decayed + write_term

        y_t = torch.einsum("bhn,bhnp->bhp", c_t, state).to(dtype=x.dtype)
        outputs.append(y_t)

    y_ssm = (
        torch.stack(outputs, dim=1) if seq_len > 0 else x.new_empty((bsz, 0, h, p))
    )
    return y_ssm, state


def ssm_scan_chunkwise(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    alpha: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    init_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    log_alpha: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the chunkwise-parallel SSM scan for a single memory scale.

    Implements the exact chunkwise decomposition from the design notes:
      (i)   Intra-chunk causal linear attention with counter-rotated keys
            Ctil_p = (R^p)^T C_p, Btil_q = (R^q)^T B_q and log-domain segsum
            exp(l_p^j - l_q^j) masked to -inf for q > p BEFORE exp().
      (ii)  Inter-chunk state readout sum_j exp(l_p^j) C_p^{jT} R^{p+1} S_prev^j.
      (iii) Chunk-end state update at E = Lc_valid - 1:
            S_end^j = exp(l_E^j) R^{Lc_valid} S_prev^j
                      + sum_{q<=E} exp(l_E^j - l_q^j) R^{E-q} (g_q B_q^j) x_q^T.

    Args:
        x: Per-head input values of shape (B, L, H, P).
        b: Input-dependent write keys of shape (B, L, H, N) where N = nb * k.
            (If write_norm == "one_minus_alpha", (1 - alpha) is already folded into b.)
        c: Input-dependent read keys of shape (B, L, H, N).
        alpha: Input-dependent block decays in (0, 1) of shape (B, L, H, nb).
        g: Per-head write gate of shape (B, L, H).
        r: Orthogonal rotation blocks of shape (H, nb, k, k).
        init_state: Optional initial state S_{-1} of shape (B, H, N, P).
            If None, initialized to zeros.
        chunk_size: Chunk length Lc >= 1 (default 64).
        log_alpha: Optional exact log(alpha) tensor of shape (B, L, H, nb)
            (e.g. `-F.softplus(alpha_logits)`). If None, computed as `torch.log(alpha)`.

    Returns:
        Tuple `(y_ssm, final_state)` where:
            - `y_ssm`: Memory readout sequence of shape (B, L, H, P).
            - `final_state`: Terminal state S_{L-1} of shape (B, H, N, P).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    bsz, seq_len, h, p = x.shape
    _, nb, k, _ = r.shape
    n = nb * k

    if init_state is None:
        init_state_tensor = torch.zeros((bsz, h, n, p), device=x.device, dtype=x.dtype)
    else:
        init_state_tensor = init_state

    if seq_len == 0:
        return x.new_empty((bsz, 0, h, p)), init_state_tensor.clone()

    # Compute rotation powers R^0..R^{Lc} in float32 (or float64 if inputs are float64)
    # as required by the design notes.
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    lc = min(chunk_size, seq_len) if seq_len < chunk_size else chunk_size
    r_pows = compute_rotation_powers(r, max_power=lc)  # (Lc + 1, H, nb, k, k) in work_dtype

    x_w = x.to(dtype=work_dtype)
    b_w = b.to(dtype=work_dtype).reshape(bsz, seq_len, h, nb, k)
    c_w = c.to(dtype=work_dtype).reshape(bsz, seq_len, h, nb, k)
    g_w = g.to(dtype=work_dtype)

    if log_alpha is not None:
        log_a = log_alpha.to(dtype=work_dtype)
    else:
        log_a = torch.log(alpha.to(dtype=work_dtype).clamp(min=1e-38))

    # Pad sequence to a multiple of lc if needed
    num_chunks = math.ceil(seq_len / lc)
    padded_len = num_chunks * lc
    pad_len = padded_len - seq_len

    if pad_len > 0:
        x_w = F.pad(x_w, (0, 0, 0, 0, 0, pad_len), value=0.0)
        b_w = F.pad(b_w, (0, 0, 0, 0, 0, 0, 0, pad_len), value=0.0)
        c_w = F.pad(c_w, (0, 0, 0, 0, 0, 0, 0, pad_len), value=0.0)
        g_w = F.pad(g_w, (0, 0, 0, pad_len), value=0.0)
        # Padded steps have log_alpha = 0 (alpha = 1) so cumulative sum does not change
        log_a = F.pad(log_a, (0, 0, 0, 0, 0, pad_len), value=0.0)

    # Reshape into chunks: (B, num_chunks, Lc, ...)
    x_chunks = x_w.reshape(bsz, num_chunks, lc, h, p)
    b_chunks = b_w.reshape(bsz, num_chunks, lc, h, nb, k)
    c_chunks = c_w.reshape(bsz, num_chunks, lc, h, nb, k)
    g_chunks = g_w.reshape(bsz, num_chunks, lc, h)
    log_a_chunks = log_a.reshape(bsz, num_chunks, lc, h, nb)

    # Precompute R^0..R^{Lc-1} and R^1..R^{Lc} views
    # r_pows_0_to_lc_m1: (Lc, H, nb, k, k) where index p is R^p
    r_pows_step = r_pows[:lc]  # (Lc, H, nb, k, k)
    # r_pows_1_to_lc: (Lc, H, nb, k, k) where index p is R^{p+1}
    r_pows_next = r_pows[1 : lc + 1]  # (Lc, H, nb, k, k)

    # Strict upper-triangular mask (q > p) for causal segsum in log-domain
    causal_upper_mask = torch.triu(
        torch.ones((lc, lc), device=x.device, dtype=torch.bool), diagonal=1
    )

    s_prev = init_state_tensor.to(dtype=work_dtype).reshape(bsz, h, nb, k, p)
    y_chunk_list: list[torch.Tensor] = []

    for c_idx in range(num_chunks):
        # Determine how many valid (non-padded) tokens are in this chunk
        if c_idx == num_chunks - 1 and pad_len > 0:
            valid_len = lc - pad_len
        else:
            valid_len = lc

        x_c = x_chunks[:, c_idx]  # (B, Lc, H, P)
        b_c = b_chunks[:, c_idx]  # (B, Lc, H, nb, k)
        c_c = c_chunks[:, c_idx]  # (B, Lc, H, nb, k)
        g_c = g_chunks[:, c_idx]  # (B, Lc, H)
        log_a_c = log_a_chunks[:, c_idx]  # (B, Lc, H, nb)

        # Inclusive cumulative sum l_p^j = sum_{r=0..p} log(alpha_r^j)
        # Permute to (B, H, nb, Lc) for contiguous cumsum along chunk position
        l_chunk = torch.cumsum(
            log_a_c.permute(0, 2, 3, 1), dim=-1
        )  # (B, H, nb, Lc), all <= 0

        # Counter-rotated keys:
        # Ctil_p = (R^p)^T C_p,  Btil_q = (R^q)^T B_q
        # r_pows_step has shape (Lc, H, nb, k, k) with matrix indices (m, l) -> R^T uses m
        c_til = torch.einsum("phjml,bphjm->bphjl", r_pows_step, c_c)  # (B, Lc, H, nb, k)
        b_til = torch.einsum("qhjml,bqhjm->bqhjl", r_pows_step, b_c)  # (B, Lc, H, nb, k)

        # (i) INTRA-chunk output:
        # Per block j, dot_pq = Ctil_p^{jT} Btil_q^j -> shape (B, H, nb, Lc, Lc)
        dot_pq = torch.einsum("bphjk,bqhjk->bhjpq", c_til, b_til)

        # Log-domain segment sum: l_p^j - l_q^j for q <= p, masked to -inf for q > p BEFORE exp
        segsum = l_chunk.unsqueeze(-1) - l_chunk.unsqueeze(-2)  # (B, H, nb, Lc, Lc)
        segsum = segsum.masked_fill(causal_upper_mask, -torch.inf)
        decay_pq = torch.exp(segsum)  # (B, H, nb, Lc, Lc), all entries in [0, 1]

        # Sum attention matrices over blocks j = 0..nb-1 -> (B, H, Lc, Lc)
        attn_matrix = (dot_pq * decay_pq).sum(dim=2)

        # Multiply by gated values (g_q * x_q) in R^{B x H x Lc x P}
        gx_c = (g_c.unsqueeze(-1) * x_c).permute(0, 2, 1, 3)  # (B, H, Lc, P)
        y_intra = torch.matmul(attn_matrix, gx_c)  # (B, H, Lc, P)

        # (ii) INTER-chunk read from incoming state S_prev:
        # y_p += sum_j exp(l_p^j) * C_p^{jT} (R^{p+1} S_prev^j)
        # Let C_rot_next_p = (R^{p+1})^T C_p * exp(l_p^j) -> shape (B, Lc, H, nb, k)
        c_rot_next = torch.einsum("phjml,bphjm->bphjl", r_pows_next, c_c)
        exp_l = torch.exp(l_chunk).permute(0, 3, 1, 2).unsqueeze(-1)  # (B, Lc, H, nb, 1)
        c_inter = c_rot_next * exp_l  # (B, Lc, H, nb, k)
        y_inter = torch.einsum("bthjk,bhjkp->bhtp", c_inter, s_prev)  # (B, H, Lc, P)

        y_c = (y_intra + y_inter).permute(0, 2, 1, 3)  # (B, Lc, H, P)
        y_chunk_list.append(y_c)

        # (iii) STATE UPDATE at chunk end E = valid_len - 1:
        # S_end^j = exp(l_E^j) R^{valid_len} S_prev^j
        #           + sum_{q=0..E} exp(l_E^j - l_q^j) R^{E - q} (g_q B_q^j) x_q^T
        end_idx = valid_len - 1
        l_end = l_chunk[:, :, :, end_idx]  # (B, H, nb)
        exp_l_end = torch.exp(l_end).unsqueeze(-1).unsqueeze(-1)  # (B, H, nb, 1, 1)

        r_total = r_pows[valid_len]  # (H, nb, k, k) = R^{valid_len}
        s_hom = exp_l_end * torch.einsum("hjkl,bhjlp->bhjkp", r_total, s_prev)

        # Driven term over q = 0..end_idx:
        # Decay from q to end_idx: exp(l_E^j - l_q^j), shape (B, H, nb, valid_len)
        decay_to_end = torch.exp(
            l_end.unsqueeze(-1) - l_chunk[:, :, :, :valid_len]
        )  # (B, H, nb, valid_len), all <= 0 in exponent

        # R^{E - q} for q = 0..E is r_pows[E, E-1, ..., 0]
        rev_indices = torch.arange(end_idx, -1, -1, device=x.device)
        r_to_end = r_pows.index_select(0, rev_indices)  # (valid_len, H, nb, k, k)

        b_valid = b_c[:, :valid_len]  # (B, valid_len, H, nb, k)
        g_valid = g_c[:, :valid_len]  # (B, valid_len, H)
        x_valid = x_c[:, :valid_len]  # (B, valid_len, H, P)

        # Rotate B_q^j by R^{E - q}: (B, valid_len, H, nb, k)
        b_rot_end = torch.einsum("qhjkl,bqhjl->bqhjk", r_to_end, b_valid)
        # Scale by exp(l_E^j - l_q^j) * g_q
        scale_q = decay_to_end.permute(0, 3, 1, 2) * g_valid.unsqueeze(-1)  # (B, valid_len, H, nb)
        b_scaled = b_rot_end * scale_q.unsqueeze(-1)  # (B, valid_len, H, nb, k)

        # Outer product sum over q = 0..E with x_q^T:
        s_driven = torch.einsum("bqhjk,bqhp->bhjkp", b_scaled, x_valid)
        s_prev = s_hom + s_driven

    y_all = torch.cat(y_chunk_list, dim=1)[:, :seq_len, :, :]  # (B, L, H, P)
    # State remains in work_dtype (float32 or float64) per the design notescision
    final_state = s_prev.reshape(bsz, h, n, p).to(dtype=work_dtype)
    return y_all.to(dtype=x.dtype), final_state
