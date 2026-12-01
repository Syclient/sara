"""Sliding-window causal local attention used by SARA's optional hybrid layers.

The branch is deliberately small and self-contained: a standard multi-head
scaled-dot-product attention with a *causal, window-limited* mask and an
$O(W)$ fixed-size KV cache, so a hybrid `SaraBlock` keeps the same
prefill/decode semantics as the pure-SSM blocks (`SaraCache` compatible).

For a query at absolute position `t` and a key at absolute position `s`, the
attention weight is allowed only when

    t - W < s <= t        (causal, at most W tokens back; W = `local_attn_window`)

which is the standard sliding-window ("streaming") attention pattern.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.configuration_sara import SaraLMConfig
from sara.state import LocalAttnState


class SaraLocalAttention(nn.Module):
    """Causal sliding-window multi-head attention with an O(W) KV cache.

    Shapes:
        Input `x`: (B, L, D_model)
        Per-head Q/K/V: (B, H_attn, L, D_head) with H_attn = `config.n_heads`
        Output: (B, L, D_model)

    The module exposes both a sequence path (`forward`, used for training and
    prefill) and a single-token path (`step`), and both update the same
    `LocalAttnState` ring buffer, so `generate()` stays exact.
    """

    def __init__(self, config: SaraLMConfig) -> None:
        """Initialize projections from a `SaraLMConfig`.

        Args:
            config: `SaraLMConfig` providing `d_model`, `n_heads` and
                `local_attn_window`.

        Raises:
            ValueError: If `d_model` is not divisible by `n_heads`.
        """
        super().__init__()
        if config.d_model % config.n_heads != 0:
            raise ValueError(
                f"d_model ({config.d_model}) must be divisible by n_heads "
                f"({config.n_heads}) for hybrid local attention"
            )
        self.d_model = int(config.d_model)
        self.n_heads = int(config.n_heads)
        self.d_head = self.d_model // self.n_heads
        self.window = int(config.local_attn_window)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        # Residual output projection: scaled by 1 / sqrt(2 * n_layers) in _init_weights.
        self.out_proj._sara_residual_scale = True  # type: ignore[attr-defined]

    def _split_heads(self, tensor: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """(B, L, D) -> (B, H, L, P)."""
        return tensor.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        """(B, H, L, P) -> (B, L, D)."""
        return tensor.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)

    @staticmethod
    def _window_mask(
        num_keys: int, num_queries: int, window: int, device: torch.device
    ) -> torch.Tensor:
        """Build the (L_q, L_k) boolean causal sliding-window mask.

        The last `num_queries` key slots are the current tokens; earlier slots are
        cached history. `True` marks keys a query may attend to.
        """
        first_query_pos = num_keys - num_queries
        query_pos = torch.arange(
            first_query_pos, first_query_pos + num_queries, device=device
        )
        key_pos = torch.arange(num_keys, device=device)
        return (key_pos.unsqueeze(0) <= query_pos.unsqueeze(1)) & (
            key_pos.unsqueeze(0) > (query_pos.unsqueeze(1) - window)
        )

    def _trim(self, cache: torch.Tensor) -> torch.Tensor:
        """Keep the newest `window` slots, left-padding with zeros if necessary."""
        trimmed = cache[:, :, -self.window :]
        missing = self.window - trimmed.shape[2]
        if missing > 0:
            trimmed = F.pad(trimmed, (0, 0, missing, 0))
        return trimmed

    def forward(
        self,
        x: torch.Tensor,
        state: LocalAttnState | None = None,
        return_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, LocalAttnState]:
        """Run causal sliding-window attention over a sequence (or a single step).

        Args:
            x: Input hidden states of shape (B, L, D_model).
            state: Optional incoming `LocalAttnState` with the cached window.
            return_state: If True, returns `(y, new_state)`.

        Returns:
            Output of shape (B, L, D_model), or `(y, new_state)` when `return_state`.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"SaraLocalAttention expects (B, L, {self.d_model}), got {tuple(x.shape)}"
            )

        batch_size, seq_len, _ = x.shape
        q = self._split_heads(self.q_proj(x), batch_size, seq_len)
        k = self._split_heads(self.k_proj(x), batch_size, seq_len)
        v = self._split_heads(self.v_proj(x), batch_size, seq_len)

        filled = int(state.filled) if state is not None else 0
        filled = max(0, min(filled, self.window))
        if state is not None and filled > 0:
            k_all = torch.cat([state.k[:, :, self.window - filled :], k], dim=2)
            v_all = torch.cat([state.v[:, :, self.window - filled :], v], dim=2)
        else:
            k_all, v_all = k, v

        num_keys = k_all.shape[2]
        mask = self._window_mask(num_keys, seq_len, self.window, x.device)

        attended = F.scaled_dot_product_attention(
            q,
            k_all,
            v_all,
            attn_mask=mask,
            is_causal=False,
            dropout_p=0.0,
        )  # (B, H, L, P)
        y = self.out_proj(self._merge_heads(attended, batch_size, seq_len))

        new_state = LocalAttnState(
            k=self._trim(k_all),
            v=self._trim(v_all),
            filled=min(self.window, num_keys),
        )
        if return_state:
            return y, new_state
        return y

    def step(
        self, x_t: torch.Tensor, state: LocalAttnState | None = None
    ) -> tuple[torch.Tensor, LocalAttnState]:
        """Run a single-token step, updating the sliding-window KV cache.

        Args:
            x_t: Single-token input of shape (B, D_model).
            state: Optional incoming `LocalAttnState`.

        Returns:
            Tuple `(y_t, new_state)` with `y_t` of shape (B, D_model).
        """
        if x_t.ndim != 2 or x_t.shape[-1] != self.d_model:
            raise ValueError(
                f"SaraLocalAttention.step expects (B, {self.d_model}), got {tuple(x_t.shape)}"
            )
        y, new_state = self.forward(x_t.unsqueeze(1), state=state, return_state=True)
        return y[:, 0, :], new_state


__all__ = ["SaraLocalAttention"]
