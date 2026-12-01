"""Fair ~351.4M parameter benchmark on RTX 3060 CUDA: SaraConnectome vs Transformer vs Mamba."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import math
import time
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from sara.connectome import ConnectomeState, SaraConnectome
from sara.core import SaraBrainConfig

try:
    import mamba_ssm  # type: ignore[import-not-found]
    HAS_MAMBA_SSM = True
    MAMBA_BACKEND = f"mamba_ssm ({getattr(mamba_ssm, '__version__', 'installed')})"
except Exception:
    HAS_MAMBA_SSM = False
    MAMBA_BACKEND = "Saf PyTorch Selective SSM (mamba_ssm kurulu degil — esdeger Hillis-Steele Selective Scan + Conv1D)"


def _unique_param_count(module: nn.Module) -> int:
    seen_ptrs: set[int] = set()
    total = 0
    for param in module.parameters():
        ptr = param.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total += param.numel()
    return total


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _reset_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    if val is None:
        return "OOM"
    return f"{val:.{decimals}f}"


class BenchRMSNorm(nn.Module):
    """Float32 RMSNorm shared by baseline Transformer and Mamba architectures."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(orig_dtype) * self.weight


class BenchSwiGLU(nn.Module):
    """Bias-free SwiGLU MLP matching SaraBrainConfig conventions."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_offset: int = 0,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embeddings to [B, H, T, d_h] tensors."""
    seq_len = q.size(2)
    head_dim = q.size(3)
    device = q.device
    orig_dtype = q.dtype

    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim))
    )
    positions = torch.arange(pos_offset, pos_offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos = freqs.cos().view(1, 1, seq_len, head_dim // 2)
    sin = freqs.sin().view(1, 1, seq_len, head_dim // 2)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        x1 = x_fp32[..., 0::2]
        x2 = x_fp32[..., 1::2]
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        return torch.stack((y1, y2), dim=-1).flatten(-2).to(orig_dtype)

    return _rotate(q), _rotate(k)


class TransformerBlock(nn.Module):
    """Standard Pre-Norm RoPE + Causal SDPA + SwiGLU Transformer block with KV-Cache."""

    def __init__(self, d_model: int, n_heads: int, ffn_hidden_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = BenchRMSNorm(d_model, eps=eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = BenchRMSNorm(d_model, eps=eps)
        self.mlp = BenchSwiGLU(d_model, ffn_hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, d_model = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        pos_offset = int(past_kv[0].size(2)) if past_kv is not None else 0
        q, k = _apply_rope(q, k, pos_offset=pos_offset)

        if past_kv is not None:
            k_all = torch.cat([past_kv[0], k], dim=2)
            v_all = torch.cat([past_kv[1], v], dim=2)
        else:
            k_all, v_all = k, v

        is_causal = (past_kv is None) and (seq_len > 1)
        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.o_proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        next_kv = (k_all, v_all) if use_cache else None
        return x, next_kv


class StandardTransformerLM(nn.Module):
    """~351.3M parameter RoPE + SwiGLU + growing KV-Cache Transformer baseline."""

    def __init__(
        self,
        vocab_size: int = 32768,
        d_model: int = 1024,
        n_layers: int = 24,
        n_heads: int = 16,
        ffn_hidden_dim: int = 2944,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_hidden_dim, eps=eps) for _ in range(n_layers)]
        )
        self.final_norm = BenchRMSNorm(d_model, eps=eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    @staticmethod
    def kv_cache_nbytes(past_kv_list: Optional[list[tuple[torch.Tensor, torch.Tensor]]]) -> int:
        if not past_kv_list:
            return 0
        return sum(
            k.numel() * k.element_size() + v.numel() * v.element_size()
            for k, v in past_kv_list
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[list[tuple[torch.Tensor, torch.Tensor]]], Optional[torch.Tensor]]:
        x = self.embed_tokens(input_ids)
        next_kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_kv = past_key_values[idx] if past_key_values is not None else None
            x, new_kv = layer(x, past_kv=layer_kv, use_cache=use_cache)
            if use_cache and new_kv is not None:
                next_kv_list.append(new_kv)

        logits = self.lm_head(self.final_norm(x))
        loss: Optional[torch.Tensor] = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, (next_kv_list if use_cache else None), loss


def _mamba_scan_micro_chunk(
    state: torch.Tensor,
    dA_c: torch.Tensor,
    dBx_c: torch.Tensor,
    C_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute exact Hillis-Steele Selective SSM scan over a micro-chunk in float32."""
    t_steps = dA_c.size(1)
    a = dA_c
    b = dBx_c

    b0 = b[:, :1] + a[:, :1] * state.unsqueeze(1)
    b = torch.cat([b0, b[:, 1:]], dim=1) if t_steps > 1 else b0

    stride = 1
    while stride < t_steps:
        b_upd = a[:, stride:] * b[:, :-stride] + b[:, stride:]
        b = torch.cat([b[:, :stride], b_upd], dim=1)
        a_upd = a[:, stride:] * a[:, :-stride]
        a = torch.cat([a[:, :stride], a_upd], dim=1)
        stride *= 2

    new_state = b[:, -1].contiguous().clone()
    y_c = torch.einsum("btdn,btn->btd", b, C_c)
    return y_c, new_state


class MambaBlock(nn.Module):
    """Selective SSM + Causal Conv1d + SwiGLU block with fixed O(1) recurrent state."""

    def __init__(
        self,
        d_model: int,
        d_inner: int,
        d_conv: int,
        d_state: int,
        dt_rank: int,
        ffn_hidden_dim: int,
        scan_chunk_size: int = 32,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.d_conv = d_conv
        self.d_state = d_state
        self.dt_rank = dt_rank
        self.scan_chunk_size = scan_chunk_size

        self.norm1 = BenchRMSNorm(d_model, eps=eps)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner,
            d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner,
            bias=True,
        )
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        A_init = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        self.norm2 = BenchRMSNorm(d_model, eps=eps)
        self.mlp = BenchSwiGLU(d_model, ffn_hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        layer_state: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype
        residual = x
        h = self.norm1(x)

        xz = self.in_proj(h)
        x_branch, z_branch = xz.chunk(2, dim=-1)

        if layer_state is None:
            conv_state = torch.zeros(
                bsz, self.d_inner, self.d_conv - 1, device=x.device, dtype=orig_dtype
            )
            ssm_state = torch.zeros(
                bsz, self.d_inner, self.d_state, device=x.device, dtype=torch.float32
            )
        else:
            conv_state, ssm_state = layer_state
            if ssm_state.dtype != torch.float32:
                ssm_state = ssm_state.float()

        x_bdt = x_branch.transpose(1, 2)  # [B, d_inner, T]
        if seq_len == 1:
            conv_in = torch.cat([conv_state, x_bdt], dim=-1)  # [B, d_inner, d_conv]
            next_conv_state = conv_in[:, :, 1:].contiguous()
            w = self.conv1d.weight.squeeze(1)
            conv_out = (conv_in * w.unsqueeze(0)).sum(dim=-1)
            if self.conv1d.bias is not None:
                conv_out = conv_out + self.conv1d.bias
            x_conv = F.silu(conv_out).unsqueeze(1)  # [B, 1, d_inner]
        else:
            conv_full = torch.cat([conv_state, x_bdt], dim=-1)
            next_conv_state = conv_full[:, :, -(self.d_conv - 1) :].contiguous()
            x_conv_raw = self.conv1d(conv_full)[:, :, self.d_conv - 1 : self.d_conv - 1 + seq_len]
            x_conv = F.silu(x_conv_raw.transpose(1, 2))

        proj = self.x_proj(x_conv)
        dt_raw, B_mat, C_mat = torch.split(proj, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_raw).float())
        B_fp32 = B_mat.float()
        C_fp32 = C_mat.float()
        x_fp32 = x_conv.float()
        A = -torch.exp(self.A_log.float())  # [d_inner, d_state]

        if seq_len == 1:
            dA = torch.exp(torch.clamp(dt[:, 0].unsqueeze(-1) * A.unsqueeze(0), min=-20.0, max=0.0))
            dBx = (dt[:, 0].unsqueeze(-1) * B_fp32[:, 0].unsqueeze(1)) * x_fp32[:, 0].unsqueeze(-1)
            ssm_state = dA * ssm_state + dBx
            y_fp32 = (ssm_state * C_fp32[:, 0].unsqueeze(1)).sum(dim=-1) + self.D.float() * x_fp32[:, 0]
            y_ssm = y_fp32.unsqueeze(1)
        else:
            dA = torch.exp(torch.clamp(dt.unsqueeze(-1) * A.view(1, 1, self.d_inner, self.d_state), min=-20.0, max=0.0))
            dBx = (dt.unsqueeze(-1) * B_fp32.unsqueeze(2)) * x_fp32.unsqueeze(-1)

            use_ckpt = torch.is_grad_enabled() and (
                dA.requires_grad or dBx.requires_grad or C_fp32.requires_grad or ssm_state.requires_grad
            )
            y_chunks: list[torch.Tensor] = []
            for start in range(0, seq_len, self.scan_chunk_size):
                end = min(start + self.scan_chunk_size, seq_len)
                dA_c = dA[:, start:end]
                dBx_c = dBx[:, start:end]
                C_c = C_fp32[:, start:end]
                if use_ckpt:
                    y_c, ssm_state = checkpoint.checkpoint(
                        _mamba_scan_micro_chunk,
                        ssm_state,
                        dA_c,
                        dBx_c,
                        C_c,
                        use_reentrant=False,
                    )
                else:
                    y_c, ssm_state = _mamba_scan_micro_chunk(ssm_state, dA_c, dBx_c, C_c)
                y_chunks.append(y_c)
            y_cat = torch.cat(y_chunks, dim=1) if len(y_chunks) > 1 else y_chunks[0]
            y_ssm = y_cat + self.D.float().view(1, 1, -1) * x_fp32

        y_gated = y_ssm.to(orig_dtype) * F.silu(z_branch)
        out = residual + self.out_proj(y_gated)
        out = out + self.mlp(self.norm2(out))
        return out, (next_conv_state, ssm_state)


class MambaSelectiveSSMLM(nn.Module):
    """~351.7M parameter Selective SSM (Mamba) language model with fixed O(1) state."""

    def __init__(
        self,
        vocab_size: int = 32768,
        d_model: int = 1024,
        n_layers: int = 24,
        d_inner: int = 2048,
        d_conv: int = 4,
        d_state: int = 16,
        dt_rank: int = 64,
        ffn_hidden_dim: int = 2144,
        scan_chunk_size: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                MambaBlock(
                    d_model=d_model,
                    d_inner=d_inner,
                    d_conv=d_conv,
                    d_state=d_state,
                    dt_rank=dt_rank,
                    ffn_hidden_dim=ffn_hidden_dim,
                    scan_chunk_size=scan_chunk_size,
                    eps=eps,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = BenchRMSNorm(d_model, eps=eps)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    @staticmethod
    def state_nbytes(states: Optional[list[tuple[torch.Tensor, torch.Tensor]]]) -> int:
        if not states:
            return 0
        return sum(
            c.numel() * c.element_size() + s.numel() * s.element_size()
            for c, s in states
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        past_states: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[list[tuple[torch.Tensor, torch.Tensor]]], Optional[torch.Tensor]]:
        x = self.embed_tokens(input_ids)
        next_states: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            st = past_states[idx] if past_states is not None else None
            x, new_st = layer(x, layer_state=st)
            if use_cache:
                next_states.append(new_st)

        logits = self.lm_head(self.final_norm(x))
        loss: Optional[torch.Tensor] = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, (next_states if use_cache else None), loss


@dataclass
class ArchBenchResult:
    name: str
    params: int
    scaling_state_mb: dict[int, Optional[float]]
    scaling_peak_mb: dict[int, Optional[float]]
    decode_2048_tok_s: Optional[float]
    decode_2048_ms: Optional[float]
    decode_8192_tok_s: Optional[float]
    decode_8192_ms: Optional[float]
    train_2048_tok_s: Optional[float]
    train_2048_peak_mb: Optional[float]
    train_note: str = ""


def _build_sara_inputs_for_mode(
    connectome: SaraConnectome,
    mode: str,
    device: torch.device,
) -> tuple[ConnectomeState, Optional[torch.Tensor]]:
    """Prepare initial state & optional fixed embedding stream for Reflex vs Deep Thinking."""
    state = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
    if mode == "reflex":
        connectome.config.max_think_steps = 1
        return state, None
    connectome.config.max_think_steps = 4
    # High-surprise initial expectation discrepancy triggers multi-step budget=4 immediately
    state.expected_state.fill_(2.5)
    state.past_states["hippocampal_states"] = [
        torch.full_like(s, 3.0) for s in state.past_states["hippocampal_states"]
    ]
    return state, None


def _measure_sara(
    mode: str,
    label: str,
    device: torch.device,
    seq_lengths: list[int],
    warmup_steps: int,
    measure_steps: int,
    train_warmup: int = 2,
    train_steps: int = 5,
) -> ArchBenchResult:
    cfg = SaraBrainConfig(use_fast_weights=True, use_thinking_loop=True)
    connectome = SaraConnectome(config=cfg).to(device=device, dtype=torch.bfloat16)
    params = connectome.count_unique_parameters(trainable_only=False)
    chunk_size = cfg.chunk_size
    vocab_size = cfg.vocab_size
    print(f"[START] {label} | params={params:,}", flush=True)

    scaling_state_mb: dict[int, Optional[float]] = {}
    scaling_peak_mb: dict[int, Optional[float]] = {}

    connectome.eval()
    for seq_len in seq_lengths:
        _reset_cuda(device)
        try:
            state, _ = _build_sara_inputs_for_mode(connectome, mode, device)
            with torch.no_grad():
                # 1-chunk warmup before peak reset
                w_ids = torch.randint(0, vocab_size, (1, min(64, chunk_size)), device=device)
                w_out = connectome.forward_step(w_ids, state=state, enable_rollback=False, allow_replay_push=False)
                del w_ids, w_out
            _reset_cuda(device)
            state, _ = _build_sara_inputs_for_mode(connectome, mode, device)
            with torch.no_grad():
                for start in range(0, seq_len, chunk_size):
                    cur_len = min(chunk_size, seq_len - start)
                    chunk_ids = torch.randint(0, vocab_size, (1, cur_len), device=device)
                    if mode == "deep":
                        # Keep surprise elevated so budget=4 remains active across all chunks
                        state.expected_state.neg_()
                    out = connectome.forward_step(
                        chunk_ids,
                        state=state,
                        enable_rollback=False,
                        allow_replay_push=False,
                    )
                    state = out.state
                    del chunk_ids, out
            torch.cuda.synchronize(device)
            scaling_state_mb[seq_len] = connectome.total_state_nbytes(state) / (1024.0 * 1024.0)
            scaling_peak_mb[seq_len] = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            del state
        except Exception as exc:
            if _is_oom(exc):
                scaling_state_mb[seq_len] = None
                scaling_peak_mb[seq_len] = None
            else:
                raise
        _reset_cuda(device)
    print(f"  [Phase A done] {label}", flush=True)

    decode_results: dict[int, tuple[Optional[float], Optional[float]]] = {}
    target_budget = 1 if mode == "reflex" else 4
    connectome.config.max_think_steps = target_budget
    runner = connectome.compile_for_inference(
        mode="reduce-overhead",
        batch_size=1,
        warmup_budgets=[target_budget],
    )
    infer_backend = runner.backend
    for ctx_len in (2048, 8192):
        _reset_cuda(device)
        try:
            state, _ = _build_sara_inputs_for_mode(connectome, mode, device)
            with torch.no_grad():
                for start in range(0, ctx_len, chunk_size):
                    cur_len = min(chunk_size, ctx_len - start)
                    chunk_ids = torch.randint(0, vocab_size, (1, cur_len), device=device)
                    if mode == "deep":
                        state.expected_state.neg_()
                    out = connectome.forward_step(
                        chunk_ids, state=state, enable_rollback=False, allow_replay_push=False
                    )
                    state = out.state
                    del chunk_ids, out

                tok = torch.randint(0, vocab_size, (1, 1), device=device)
                for _ in range(warmup_steps):
                    if mode == "deep":
                        state.expected_state.neg_()
                    w_out = runner.step(
                        tok,
                        state=state,
                        fixed_budget=target_budget,
                        return_aux_metrics=False,
                    )
                    state = w_out.state
                    del w_out

                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(measure_steps):
                    if mode == "deep":
                        state.expected_state.neg_()
                    s_out = runner.step(
                        tok,
                        state=state,
                        fixed_budget=target_budget,
                        return_aux_metrics=False,
                    )
                    state = s_out.state
                    del s_out
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
            tok_s = float(measure_steps) / elapsed
            ms_tok = (elapsed * 1000.0) / float(measure_steps)
            decode_results[ctx_len] = (tok_s, ms_tok)
            del state, tok
        except Exception as exc:
            if _is_oom(exc):
                decode_results[ctx_len] = (None, None)
            else:
                raise
        _reset_cuda(device)
    connectome.disable_compiled_inference()
    del runner
    _reset_cuda(device)
    print(f"  [Phase B done | backend={infer_backend}] {label}", flush=True)

    # Measurement C: Training T=2048 Forward + Backward with Layer Gradient Checkpointing + WY
    connectome.train()
    connectome.gradient_checkpointing_enable()
    connectome.config.max_think_steps = 1 if mode == "reflex" else 4
    train_tok_s: Optional[float] = None
    train_peak_mb: Optional[float] = None
    train_note = ""

    _reset_cuda(device)
    single_pass_oom = False
    try:
        train_ids = torch.randint(0, vocab_size, (1, 2048), device=device)
        st, _ = _build_sara_inputs_for_mode(connectome, mode, device)
        out = connectome.forward_step(
            train_ids, state=st, labels=train_ids, aux_pred_weight=0.1, allow_replay_push=False
        )
        out.loss.backward()
        connectome.zero_grad(set_to_none=True)
        del train_ids, st, out
    except Exception as exc:
        if _is_oom(exc):
            single_pass_oom = True
            connectome.zero_grad(set_to_none=True)
        else:
            raise
    _reset_cuda(device)

    if single_pass_oom:
        # Run SaraConnectome's O(1) Chunked-BPTT (256-token micro-sequences)
        _reset_cuda(device)
        try:
            st = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
            for _ in range(train_warmup):
                c_ids = torch.randint(0, vocab_size, (1, chunk_size), device=device)
                if mode == "deep":
                    st.expected_state.neg_()
                out = connectome.forward_step(
                    c_ids, state=st, labels=c_ids, aux_pred_weight=0.1, allow_replay_push=False
                )
                out.loss.backward()
                st = out.state.detach()
                connectome.zero_grad(set_to_none=True)
                del c_ids, out

            _reset_cuda(device)
            st = connectome.init_brain_state(1, device=device, dtype=torch.bfloat16)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(train_steps):
                c_ids = torch.randint(0, vocab_size, (1, chunk_size), device=device)
                if mode == "deep":
                    st.expected_state.neg_()
                out = connectome.forward_step(
                    c_ids, state=st, labels=c_ids, aux_pred_weight=0.1, allow_replay_push=False
                )
                out.loss.backward()
                st = out.state.detach()
                connectome.zero_grad(set_to_none=True)
                del c_ids, out
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            train_tok_s = (float(train_steps) * float(chunk_size)) / elapsed
            train_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            train_note = f"Tek-pas T=2048 OOM; O(1) Chunked-BPTT (decode={infer_backend})"
            del st
        except Exception as exc:
            if _is_oom(exc):
                train_tok_s = None
                train_peak_mb = None
                train_note = "OOM"
            else:
                raise
    else:
        _reset_cuda(device)
        try:
            for _ in range(train_warmup):
                train_ids = torch.randint(0, vocab_size, (1, 2048), device=device)
                st, _ = _build_sara_inputs_for_mode(connectome, mode, device)
                out = connectome.forward_step(
                    train_ids, state=st, labels=train_ids, aux_pred_weight=0.1, allow_replay_push=False
                )
                out.loss.backward()
                connectome.zero_grad(set_to_none=True)
                del train_ids, st, out

            _reset_cuda(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(train_steps):
                train_ids = torch.randint(0, vocab_size, (1, 2048), device=device)
                st, _ = _build_sara_inputs_for_mode(connectome, mode, device)
                out = connectome.forward_step(
                    train_ids, state=st, labels=train_ids, aux_pred_weight=0.1, allow_replay_push=False
                )
                out.loss.backward()
                connectome.zero_grad(set_to_none=True)
                del train_ids, st, out
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            train_tok_s = (float(train_steps) * 2048.0) / elapsed
            train_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            train_note = f"Tek-pas T=2048 (WY+GC, decode={infer_backend})"
        except Exception as exc:
            if _is_oom(exc):
                train_tok_s = None
                train_peak_mb = None
            else:
                raise

    connectome.config.max_think_steps = 8
    del connectome
    _reset_cuda(device)
    print(f"[DONE] {label} | decode_2048={_fmt_num(decode_results[2048][0], 1)} tok/s | decode_8192={_fmt_num(decode_results[8192][0], 1)} tok/s | train_2048={_fmt_num(train_tok_s, 1)} tok/s", flush=True)

    return ArchBenchResult(
        name=label,
        params=params,
        scaling_state_mb=scaling_state_mb,
        scaling_peak_mb=scaling_peak_mb,
        decode_2048_tok_s=decode_results[2048][0],
        decode_2048_ms=decode_results[2048][1],
        decode_8192_tok_s=decode_results[8192][0],
        decode_8192_ms=decode_results[8192][1],
        train_2048_tok_s=train_tok_s,
        train_2048_peak_mb=train_peak_mb,
        train_note=train_note,
    )


def _measure_generic_lm(
    model_builder: Any,
    label: str,
    state_size_fn: Any,
    device: torch.device,
    seq_lengths: list[int],
    warmup_steps: int,
    measure_steps: int,
    train_warmup: int = 2,
    train_steps: int = 5,
) -> ArchBenchResult:
    model = model_builder().to(device=device, dtype=torch.bfloat16)
    params = _unique_param_count(model)
    vocab_size = model.vocab_size
    chunk_size = 256
    print(f"[START] {label} | params={params:,}", flush=True)

    scaling_state_mb: dict[int, Optional[float]] = {}
    scaling_peak_mb: dict[int, Optional[float]] = {}

    model.eval()
    for seq_len in seq_lengths:
        _reset_cuda(device)
        try:
            with torch.no_grad():
                w_ids = torch.randint(0, vocab_size, (1, 64), device=device)
                _, w_st, _ = model(w_ids, use_cache=True)
                del w_ids, w_st
            _reset_cuda(device)
            past_st = None
            with torch.no_grad():
                for start in range(0, seq_len, chunk_size):
                    cur_len = min(chunk_size, seq_len - start)
                    chunk_ids = torch.randint(0, vocab_size, (1, cur_len), device=device)
                    _, past_st, _ = model(chunk_ids, past_st, use_cache=True)
                    del chunk_ids
            torch.cuda.synchronize(device)
            scaling_state_mb[seq_len] = state_size_fn(past_st) / (1024.0 * 1024.0)
            scaling_peak_mb[seq_len] = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            del past_st
        except Exception as exc:
            if _is_oom(exc):
                scaling_state_mb[seq_len] = None
                scaling_peak_mb[seq_len] = None
            else:
                raise
        _reset_cuda(device)
    print(f"  [Phase A done] {label}", flush=True)

    decode_results: dict[int, tuple[Optional[float], Optional[float]]] = {}
    for ctx_len in (2048, 8192):
        _reset_cuda(device)
        try:
            past_st = None
            with torch.no_grad():
                for start in range(0, ctx_len, chunk_size):
                    cur_len = min(chunk_size, ctx_len - start)
                    chunk_ids = torch.randint(0, vocab_size, (1, cur_len), device=device)
                    _, past_st, _ = model(chunk_ids, past_st, use_cache=True)
                    del chunk_ids

                tok = torch.randint(0, vocab_size, (1, 1), device=device)
                for _ in range(warmup_steps):
                    _, past_st, _ = model(tok, past_st, use_cache=True)

                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(measure_steps):
                    _, past_st, _ = model(tok, past_st, use_cache=True)
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - t0
            tok_s = float(measure_steps) / elapsed
            ms_tok = (elapsed * 1000.0) / float(measure_steps)
            decode_results[ctx_len] = (tok_s, ms_tok)
            del past_st, tok
        except Exception as exc:
            if _is_oom(exc):
                decode_results[ctx_len] = (None, None)
            else:
                raise
        _reset_cuda(device)
    print(f"  [Phase B done] {label}", flush=True)

    # Measurement C: Training T=2048 Forward + Backward
    model.train()
    train_tok_s: Optional[float] = None
    train_peak_mb: Optional[float] = None
    train_note = "Tek-pas T=2048"

    _reset_cuda(device)
    try:
        for _ in range(train_warmup):
            train_ids = torch.randint(0, vocab_size, (1, 2048), device=device)
            _, _, loss = model(train_ids, use_cache=False, labels=train_ids)
            loss.backward()
            model.zero_grad(set_to_none=True)
            del train_ids, loss

        _reset_cuda(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(train_steps):
            train_ids = torch.randint(0, vocab_size, (1, 2048), device=device)
            _, _, loss = model(train_ids, use_cache=False, labels=train_ids)
            loss.backward()
            model.zero_grad(set_to_none=True)
            del train_ids, loss
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        train_tok_s = (float(train_steps) * 2048.0) / elapsed
        train_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    except Exception as exc:
        if _is_oom(exc):
            train_tok_s = None
            train_peak_mb = None
            train_note = "OOM (>8GB)"
            model.zero_grad(set_to_none=True)
        else:
            raise

    del model
    _reset_cuda(device)
    print(f"[DONE] {label} | decode_2048={_fmt_num(decode_results[2048][0], 1)} tok/s | decode_8192={_fmt_num(decode_results[8192][0], 1)} tok/s | train_2048={_fmt_num(train_tok_s, 1)} tok/s", flush=True)

    return ArchBenchResult(
        name=label,
        params=params,
        scaling_state_mb=scaling_state_mb,
        scaling_peak_mb=scaling_peak_mb,
        decode_2048_tok_s=decode_results[2048][0],
        decode_2048_ms=decode_results[2048][1],
        decode_8192_tok_s=decode_results[8192][0],
        decode_8192_ms=decode_results[8192][1],
        train_2048_tok_s=train_tok_s,
        train_2048_peak_mb=train_peak_mb,
        train_note=train_note,
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for SaraConnectome vs Transformer vs Mamba benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark SaraConnectome vs StandardTransformerLM vs MambaSelectiveSSMLM."
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Execution device (default: auto; runs compact CPU benchmark when CUDA is unavailable).",
    )
    parser.add_argument(
        "--seq-lengths",
        nargs="+",
        type=int,
        default=[512, 2048, 8192, 16384],
        help="Sequence lengths for scaling benchmark (CUDA mode).",
    )
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=50)
    parser.add_argument("--train-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def _run_cpu_benchmark(warmup_steps: int, measure_steps: int, seed: int) -> int:
    """Run CPU-safe compact comparison across SaraConnectome, Transformer, and Mamba."""
    device = torch.device("cpu")
    torch.manual_seed(seed)
    cfg = SaraBrainConfig(
        vocab_size=1024,
        d_model=256,
        n_layers=2,
        n_heads=4,
        head_dim=64,
        state_dim=32,
        ffn_hidden_dim=512,
        gate_rank=128,
        chunk_size=64,
        scan_chunk_size=16,
        fast_bottleneck_dim=64,
        fast_key_dim=32,
        fast_val_dim=64,
        think_start_layer=1,
        max_think_steps=4,
        halting_hidden_dim=64,
        verifier_hidden_dim=128,
        use_fast_weights=True,
        use_thinking_loop=True,
    )
    cpu_warmup = max(1, min(warmup_steps, 3))
    cpu_measure = max(2, min(measure_steps, 8))
    ctx_len = 128

    print("=" * 84)
    print(f"SARA-BRAIN vs TRANSFORMER vs MAMBA (CPU Compact Benchmark) | PyTorch {torch.__version__}")
    print("=" * 84)

    rows: list[tuple[str, int, float, float, float]] = []
    for mode, label in (("reflex", "SaraConnectome (Refleks, budget=1)"), ("deep", "SaraConnectome (Derin, budget=4)")):
        connectome = SaraConnectome(config=cfg).to(device=device).eval()
        connectome.config.max_think_steps = 1 if mode == "reflex" else 4
        params = connectome.count_unique_parameters(trainable_only=False)
        state, _ = _build_sara_inputs_for_mode(connectome, mode, device)
        with torch.no_grad():
            for start in range(0, ctx_len, cfg.chunk_size):
                cur_len = min(cfg.chunk_size, ctx_len - start)
                chunk_ids = torch.randint(0, cfg.vocab_size, (1, cur_len), device=device)
                if mode == "deep":
                    state.expected_state.neg_()
                out = connectome.forward_step(chunk_ids, state=state, enable_rollback=False, allow_replay_push=False)
                state = out.state
            tok = torch.randint(0, cfg.vocab_size, (1, 1), device=device)
            for _ in range(cpu_warmup):
                out = connectome.forward_step(tok, state=state, enable_rollback=False, allow_replay_push=False)
                state = out.state
            t0 = time.perf_counter()
            for _ in range(cpu_measure):
                out = connectome.forward_step(tok, state=state, enable_rollback=False, allow_replay_push=False)
                state = out.state
            elapsed = max(time.perf_counter() - t0, 1e-9)
        state_kb = connectome.total_state_nbytes(state) / 1024.0
        tok_s = float(cpu_measure) / elapsed
        ms_tok = (elapsed * 1000.0) / float(cpu_measure)
        rows.append((label, params, state_kb, tok_s, ms_tok))

    for builder, state_fn, label in (
        (
            lambda: StandardTransformerLM(vocab_size=1024, d_model=256, n_layers=2, n_heads=4, ffn_hidden_dim=512),
            StandardTransformerLM.kv_cache_nbytes,
            "Standart Transformer (KV-Cache)",
        ),
        (
            lambda: MambaSelectiveSSMLM(vocab_size=1024, d_model=256, n_layers=2, d_inner=512, d_conv=4, d_state=16, dt_rank=16, ffn_hidden_dim=512),
            MambaSelectiveSSMLM.state_nbytes,
            "Mamba (Selective SSM, PyTorch)",
        ),
    ):
        model = builder().to(device=device).eval()
        params = _unique_param_count(model)
        with torch.no_grad():
            _, past_st, _ = model(torch.randint(0, 1024, (1, ctx_len), device=device), use_cache=True)
            tok = torch.randint(0, 1024, (1, 1), device=device)
            for _ in range(cpu_warmup):
                _, past_st, _ = model(tok, past_st, use_cache=True)
            t0 = time.perf_counter()
            for _ in range(cpu_measure):
                _, past_st, _ = model(tok, past_st, use_cache=True)
            elapsed = max(time.perf_counter() - t0, 1e-9)
        state_kb = state_fn(past_st) / 1024.0
        tok_s = float(cpu_measure) / elapsed
        ms_tok = (elapsed * 1000.0) / float(cpu_measure)
        rows.append((label, params, state_kb, tok_s, ms_tok))

    print("\n| Mimari | Parametre | Durum @ T=128 (KB) | Decode (tok/sn) | Decode (ms/tok) |")
    print("|---|---:|---:|---:|---:|")
    for label, params, state_kb, tok_s, ms_tok in rows:
        print(f"| {label} | {params:,} | {state_kb:.2f} | {tok_s:.2f} | {ms_tok:.2f} |")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Run architecture benchmark on CUDA (full-scale) or CPU (compact fallback)."""
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested via --device cuda, but CUDA is unavailable.")

    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    if not use_cuda:
        return _run_cpu_benchmark(args.warmup_steps, args.measure_steps, args.seed)

    device = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    seq_lengths = list(args.seq_lengths)
    warmup_steps = args.warmup_steps
    measure_steps = args.measure_steps

    print("=" * 84, flush=True)
    print(f"SARA-BRAIN vs TRANSFORMER vs MAMBA (~351.4M, bfloat16) | {gpu_name} ({vram_gb:.2f} GB)", flush=True)
    print(f"PyTorch: {torch.__version__} | Mamba Backend: {MAMBA_BACKEND}", flush=True)
    print("=" * 84, flush=True)

    res_sara_reflex = _measure_sara(
        mode="reflex",
        label="SaraConnectome (Refleks, budget=1)",
        device=device,
        seq_lengths=seq_lengths,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
    )
    res_sara_deep = _measure_sara(
        mode="deep",
        label="SaraConnectome (Derin Dusunme, budget=4)",
        device=device,
        seq_lengths=seq_lengths,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
    )
    res_transformer = _measure_generic_lm(
        model_builder=lambda: StandardTransformerLM(
            vocab_size=32768,
            d_model=1024,
            n_layers=24,
            n_heads=16,
            ffn_hidden_dim=2944,
        ),
        label="Standart Transformer (RoPE+SwiGLU+KV-Cache)",
        state_size_fn=StandardTransformerLM.kv_cache_nbytes,
        device=device,
        seq_lengths=seq_lengths,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
    )
    res_mamba = _measure_generic_lm(
        model_builder=lambda: MambaSelectiveSSMLM(
            vocab_size=32768,
            d_model=1024,
            n_layers=24,
            d_inner=2048,
            d_conv=4,
            d_state=16,
            dt_rank=64,
            ffn_hidden_dim=2144,
        ),
        label="Mamba (Selective SSM, PyTorch)",
        state_size_fn=MambaSelectiveSSMLM.state_nbytes,
        device=device,
        seq_lengths=seq_lengths,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
    )

    all_results = [res_sara_reflex, res_sara_deep, res_transformer, res_mamba]
    ref_params = res_sara_reflex.params
    for r in all_results:
        rel_diff = abs(r.params - ref_params) / float(ref_params)
        assert rel_diff <= 0.01, f"Parameter mismatch > 1% for {r.name}: {r.params} vs {ref_params}"

    print("\n### Tablo 1: Sayisal Performans Kiyas Tablosu (RTX 3060, bfloat16, Decode: 10+50 adim, Egitim: 2+5 adim)")
    print(
        "| Mimari | Parametre | Decode T=2048 (tok/sn) | Decode T=2048 (ms/tok) | "
        "Decode T=8192 (tok/sn) | Decode T=8192 (ms/tok) | Egitim T=2048 (tok/sn) | Egitim Tepe VRAM (MB) | Not |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in all_results:
        print(
            f"| {r.name} | {r.params:,} | "
            f"{_fmt_num(r.decode_2048_tok_s, 1)} | {_fmt_num(r.decode_2048_ms, 2)} | "
            f"{_fmt_num(r.decode_8192_tok_s, 1)} | {_fmt_num(r.decode_8192_ms, 2)} | "
            f"{_fmt_num(r.train_2048_tok_s, 1)} | {_fmt_num(r.train_2048_peak_mb, 2)} | {r.train_note} |"
        )

    print("\n### Tablo 2: Sekans Olcekleme (512 -> 16384) Durum / KV-Cache ve Tepe Cikarim VRAM (MB)")
    print(
        "| Mimari | T=512 Durum (MB) | T=512 Tepe (MB) | T=2048 Durum (MB) | T=2048 Tepe (MB) | "
        "T=8192 Durum (MB) | T=8192 Tepe (MB) | T=16384 Durum (MB) | T=16384 Tepe (MB) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in all_results:
        print(
            f"| {r.name} | "
            f"{_fmt_num(r.scaling_state_mb[512], 2)} | {_fmt_num(r.scaling_peak_mb[512], 2)} | "
            f"{_fmt_num(r.scaling_state_mb[2048], 2)} | {_fmt_num(r.scaling_peak_mb[2048], 2)} | "
            f"{_fmt_num(r.scaling_state_mb[8192], 2)} | {_fmt_num(r.scaling_peak_mb[8192], 2)} | "
            f"{_fmt_num(r.scaling_state_mb[16384], 2)} | {_fmt_num(r.scaling_peak_mb[16384], 2)} |"
        )

    print("\n### Tablo 3: Bilissel ve Mimari Yetenek Matrisi")
    print(
        "| Mimari | Bellek Karmasikligi | Dinamik Dusunme Butcesi (Test-Time Compute) | "
        "Icsel Dogrulayici (Self-Verification) | Metabilissel Belirsizlik | Cevrimdisi Uyku Konsolidasyonu |"
    )
    print("|---|---|---|---|---|---|")
    print("| SaraConnectome (Refleks & Derin Dusunme) | O(1) Sabit (9.25 MB) | Evet (1..8 adim dinamik) | Evet (InternalVerifierHead + Rollback) | Evet (MetacognitiveLobe + Bus) | Evet (SleepConsolidatorLobe, 64 slot) |")
    print("| Standart Transformer (RoPE+SwiGLU+KV-Cache) | O(N) Lineer Buyuyen | Hayir (Sabit 1 gecis) | Hayir | Hayir | Hayir |")
    print("| Mamba (Selective SSM) | O(1) Sabit (3.28 MB) | Hayir (Sabit 1 gecis) | Hayir | Hayir | Hayir |")


    return 0


if __name__ == "__main__":
    raise SystemExit(main())
