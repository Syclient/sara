"""L2 Persistent Episodic Memory Bank (`EpisodicMemoryLayer`) with O(1) state.

Maintains a fixed bank of `M` persistent global memory slots per layer/depth-slot:
    E_t in R^{B x M x D}  (stored in float32 for precision safety)

Strictly Causal Read:
    Token at position `t` queries the prior episodic bank `E_{t-1}` via multi-head
    cross-attention (never reading writes from positions >= t).

Strictly Causal Gated Write (Slot-Level Delta Update):
    E_t = (1 - g_erase_t) * E_{t-1} + g_write_t * V_tilde_t
where `g_erase_t = a_t * sigmoid(erase_proj(x_t))` and
`g_write_t = a_t * sigmoid(write_proj(x_t))` with slot routing `a_t = softmax(addr_proj(x_t))`.

Dual Execution Modes:
  1. `recurrent_forward`: Exact step-by-step token update for cached generation.
  2. `chunkwise_forward`: Vectorized chunk-level parallel scan over `chunk_size`
     with exact mathematical equivalence to `recurrent_forward` and exact 0.0
     future leakage across positions < t.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.mag.config import SaraMAGConfig


@dataclass
class EpisodicState:
    """Fixed-size O(1) L2 episodic memory state for a single `EpisodicMemoryLayer`.

    Attributes:
        E: Episodic memory slot bank of shape `(B, M, D)` in `float32`.
    """

    E: torch.Tensor

    def state_bytes(self) -> int:
        """Total memory footprint in bytes (strictly O(1) in sequence length T)."""
        return self.E.numel() * self.E.element_size()

    def detach(self) -> EpisodicState:
        return EpisodicState(E=self.E.detach())

    def clone(self) -> EpisodicState:
        return EpisodicState(E=self.E.clone())

    def select_active(
        self, active_mask: torch.Tensor, fallback: EpisodicState
    ) -> EpisodicState:
        """Return `self` for batch elements where `active_mask` is True, else `fallback`."""
        mask_e = active_mask.view(-1, 1, 1)
        return EpisodicState(E=torch.where(mask_e, self.E, fallback.E))

    def repeat_interleave(self, repeats: int, dim: int = 0) -> EpisodicState:
        return EpisodicState(E=self.E.repeat_interleave(repeats, dim=dim))

    def index_select(self, indices: torch.Tensor, dim: int = 0) -> EpisodicState:
        return EpisodicState(E=self.E.index_select(dim, indices))


class EpisodicMemoryLayer(nn.Module):
    """L2 Persistent Episodic Memory Bank with strictly causal read and gated write."""

    def __init__(self, config: SaraMAGConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.num_slots = config.num_episodic_slots
        self.n_heads = config.episodic_n_heads
        self.head_dim = config.episodic_head_dim
        self.mem_dim = self.n_heads * self.head_dim
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.chunk_size = config.episodic_chunk_size
        self.use_chunkwise = config.use_chunkwise

        # Strictly causal multi-head cross-attention read projections (bias=False for exact linearity)
        self.q_proj = nn.Linear(self.d_model, self.mem_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.mem_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.mem_dim, bias=False)
        self.o_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(self.mem_dim, self.d_model, bias=config.bias)

        # Slot-level gated write projections
        self.addr_proj = nn.Linear(self.d_model, self.num_slots, bias=True)
        self.erase_proj = nn.Linear(self.d_model, self.num_slots, bias=True)
        self.write_proj = nn.Linear(self.d_model, self.num_slots, bias=True)
        self.val_proj = nn.Linear(self.d_model, self.d_model, bias=config.bias)

        self._reset_gate_biases()

    def _reset_gate_biases(self) -> None:
        """Initialize erase bias negative (favor persistence) and write bias moderately."""
        nn.init.zeros_(self.addr_proj.bias)
        nn.init.constant_(self.erase_proj.bias, self.config.episodic_erase_bias_init)
        nn.init.constant_(self.write_proj.bias, self.config.episodic_write_bias_init)

    def init_state(self, batch_size: int, device: torch.device) -> EpisodicState:
        """Allocate a fresh zero-initialized O(1) `EpisodicState` in float32."""
        E = torch.zeros(
            batch_size,
            self.num_slots,
            self.d_model,
            device=device,
            dtype=torch.float32,
        )
        return EpisodicState(E=E)

    def _prepare_inputs(
        self,
        x: torch.Tensor,
        past_state: EpisodicState | None,
    ) -> tuple[
        torch.Tensor,  # q: (B, T, H_e, d_e) float32
        torch.Tensor,  # f: (B, T, M) float32 retention = 1 - g_erase in (0, 1)
        torch.Tensor,  # u: (B, T, M) float32 write gate = g_write in (0, 1)
        torch.Tensor,  # v_write: (B, T, D) float32 candidate slot write values
        torch.Tensor,  # E_init: (B, M, D) float32
    ]:
        B, T, _ = x.shape
        q_raw = self.q_proj(x)
        addr_logits = self.addr_proj(x)
        erase_logits = self.erase_proj(x)
        write_logits = self.write_proj(x)
        v_raw = self.val_proj(x)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q = q_raw.float().view(B, T, self.n_heads, self.head_dim)
            addr = F.softmax(addr_logits.float(), dim=-1)  # (B, T, M)
            g_erase = addr * torch.sigmoid(erase_logits.float())  # (B, T, M) in (0, 1)
            g_write = addr * torch.sigmoid(write_logits.float())  # (B, T, M) in (0, 1)
            f = (1.0 - g_erase).clamp_min(1e-6)  # (B, T, M)
            v_write = v_raw.float()

            if past_state is None:
                E_init = torch.zeros(
                    B,
                    self.num_slots,
                    self.d_model,
                    device=x.device,
                    dtype=torch.float32,
                )
            else:
                E_init = past_state.E.to(device=x.device, dtype=torch.float32)

        return q, f, g_write, v_write, E_init

    def _project_kv_float32(
        self, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Linearly project float32 tensor `(..., D)` to `(K, V)` in float32."""
        k = F.linear(tensor, self.k_proj.weight.float())
        v = F.linear(tensor, self.v_proj.weight.float())
        return k, v

    def _finalize_output(
        self, o: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Apply per-head RMSNorm and output linear projection."""
        B, T, H, dh = o.shape
        o_normed = self.o_norm(o.to(dtype=out_dtype)).reshape(B, T, H * dh)
        return self.o_proj(o_normed).to(dtype=out_dtype)

    def recurrent_forward(
        self,
        x: torch.Tensor,
        past_state: EpisodicState | None = None,
    ) -> tuple[torch.Tensor, EpisodicState]:
        """Exact step-by-step strictly causal episodic memory read + gated write."""
        B, T, _ = x.shape
        q, f, u, v_write, E = self._prepare_inputs(x, past_state)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            outputs: list[torch.Tensor] = []
            for t in range(T):
                # 1. Strictly causal read from prior state E_{t-1}
                k_e, v_e = self._project_kv_float32(E)  # (B, M, mem_dim)
                k_e = k_e.view(B, self.num_slots, self.n_heads, self.head_dim)
                v_e = v_e.view(B, self.num_slots, self.n_heads, self.head_dim)

                q_t = q[:, t]  # (B, H, d_e)
                scores = torch.einsum("bhd,bmhd->bhm", q_t, k_e) * self.scale
                attn = F.softmax(scores, dim=-1)  # (B, H, M)
                o_t = torch.einsum("bhm,bmhd->bhd", attn, v_e)
                outputs.append(o_t)

                # 2. Strictly causal gated slot-level update:
                # E_t = (1 - g_erase_t) * E_{t-1} + g_write_t * V_tilde_t
                f_t = f[:, t].unsqueeze(-1)  # (B, M, 1)
                u_t = u[:, t].unsqueeze(-1)  # (B, M, 1)
                v_t = v_write[:, t].unsqueeze(1)  # (B, 1, D)
                E = f_t * E + u_t * v_t

            o = torch.stack(outputs, dim=1)  # (B, T, H, d_e)

        y = self._finalize_output(o, x.dtype)
        return y, EpisodicState(E=E)

    def chunkwise_forward(
        self,
        x: torch.Tensor,
        past_state: EpisodicState | None = None,
        chunk_size: int | None = None,
    ) -> tuple[torch.Tensor, EpisodicState]:
        """Vectorized intra-chunk parallel associative scan (Hillis-Steele doubling)
        over `E_t` with exact equivalence to `recurrent_forward` and exact 0.0
        future leakage across positions < t.
        """
        B, T, _ = x.shape
        if T == 1:
            return self.recurrent_forward(x, past_state=past_state)

        q, f, u, v_write, E_prev = self._prepare_inputs(x, past_state)
        C_cfg = chunk_size or self.chunk_size
        M = self.num_slots
        H = self.n_heads
        dh = self.head_dim

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            # Pre-project all write values into K/V space (exact because k_proj/v_proj have bias=False)
            kv_k_all, kv_v_all = self._project_kv_float32(v_write)  # (B, T, mem_dim)
            kv_all = torch.cat([kv_k_all, kv_v_all], dim=-1)  # (B, T, 2 * mem_dim)

            # Pad sequence length T to a multiple of C for batched intra-chunk Hillis-Steele scan
            C = min(C_cfg, T)
            pad_len = (C - (T % C)) % C
            if pad_len > 0:
                f_pad = F.pad(f, (0, 0, 0, pad_len), value=1.0)
                u_pad = F.pad(u, (0, 0, 0, pad_len), value=0.0)
                v_pad = F.pad(v_write, (0, 0, 0, pad_len), value=0.0)
                kv_pad = F.pad(kv_all, (0, 0, 0, pad_len), value=0.0)
                q_pad = F.pad(q, (0, 0, 0, 0, 0, pad_len), value=0.0)
            else:
                f_pad, u_pad, v_pad, kv_pad, q_pad = f, u, v_write, kv_all, q

            T_pad = T + pad_len
            N = T_pad // C

            a_chunks = f_pad.view(B, N, C, M).transpose(2, 3)  # (B, N, M, C)
            u_chunks = u_pad.view(B, N, C, M).transpose(2, 3)  # (B, N, M, C)
            v_chunks = v_pad.view(B, N, C, self.d_model)
            kv_chunks = kv_pad.view(B, N, C, 2 * self.mem_dim)

            # 1. Batched intra-chunk parallel associative scan (Hillis-Steele doubling in ceil(log2(C)) steps)
            # in exact float32 (no log/exp underflow) across all N chunks simultaneously:
            # E_t = a_t * E_{t-1} + u_t  =>  E_all = A * E_prev + U, where U = W @ V_tilde
            A = a_chunks  # (B, N, M, C)
            W = torch.diag_embed(u_chunks)  # (B, N, M, C, C)

            offset = 1
            while offset < C:
                A_hi = A[..., offset:]
                W = torch.cat(
                    [
                        W[..., :offset, :],
                        A_hi.unsqueeze(-1) * W[..., :-offset, :] + W[..., offset:, :],
                    ],
                    dim=-2,
                )
                A = torch.cat(
                    [A[..., :offset], A_hi * A[..., :-offset]],
                    dim=-1,
                )
                offset <<= 1

            # 2. Inter-chunk state propagation across N = ceil(T / C) chunk boundaries
            W_end = W[..., -1, :]  # (B, N, M, C) exact last-step weights
            U_end = torch.matmul(W_end, v_chunks)  # (B, N, M, D)
            A_end = A[..., -1:]  # (B, N, M, 1)

            E_bounds: list[torch.Tensor] = []
            for n in range(N):
                E_bounds.append(E_prev)
                E_prev = A_end[:, n] * E_prev + U_end[:, n]

            E_prev_all = torch.stack(E_bounds, dim=1)  # (B, N, M, D)
            k_prev_all, v_prev_all = self._project_kv_float32(E_prev_all)
            kv_prev_all = torch.cat([k_prev_all, v_prev_all], dim=-1)  # (B, N, M, 2 * mem_dim)

            # Strictly causal prior state coefficients (A_prior, W_prior) for reading at each token t in chunk:
            # equivalent to E_prior = torch.cat([E_prev.unsqueeze(1), E_all[:, :-1]], dim=1)
            ones_a = torch.ones((B, N, M, 1), device=x.device, dtype=torch.float32)
            zeros_w = torch.zeros((B, N, M, 1, C), device=x.device, dtype=torch.float32)
            A_prior = torch.cat([ones_a, A[..., :-1]], dim=-1).transpose(2, 3)  # (B, N, C, M)
            W_prior = torch.cat([zeros_w, W[..., :-1, :]], dim=-2).transpose(2, 3)  # (B, N, C, M, C)

            # Single contiguous batched GEMM (B*N, C*M, C) @ (B*N, C, 2*mem_dim) -> (B, N, C, M, 2*mem_dim)
            U_prior_kv = torch.matmul(
                W_prior.contiguous().view(B, N, C * M, C), kv_chunks
            ).view(B, N, C, M, 2 * self.mem_dim)
            KV_prior = A_prior.unsqueeze(-1) * kv_prev_all.unsqueeze(2) + U_prior_kv
            KV_prior_flat = KV_prior.reshape(B, T_pad, M, 2, H, dh)[:, :T]

            # 3. Fully vectorized multi-head cross-attention read across all T tokens simultaneously
            k_seq = KV_prior_flat[:, :, :, 0]  # (B, T, M, H, dh)
            v_seq = KV_prior_flat[:, :, :, 1]  # (B, T, M, H, dh)

            scores = torch.einsum("bthd,btmhd->bthm", q, k_seq) * self.scale
            attn = F.softmax(scores, dim=-1)  # (B, T, H, M)
            o = torch.einsum("bthm,btmhd->bthd", attn, v_seq)

        y = self._finalize_output(o, x.dtype)
        return y, EpisodicState(E=E_prev)

    def forward(
        self,
        x: torch.Tensor,
        past_state: EpisodicState | None = None,
        use_chunkwise: bool | None = None,
    ) -> tuple[torch.Tensor, EpisodicState]:
        """Dispatch to `chunkwise_forward` or `recurrent_forward`."""
        chunkwise = self.use_chunkwise if use_chunkwise is None else use_chunkwise
        if chunkwise and x.shape[1] > 1:
            return self.chunkwise_forward(x, past_state=past_state)
        return self.recurrent_forward(x, past_state=past_state)
