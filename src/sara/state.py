"""Recurrent state container for the SARA sequence mixer."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from sara.config import SaraConfig


@dataclass
class LocalAttnState:
    """Fixed-size sliding-window KV cache for a hybrid local-attention branch.

    The buffer always holds exactly `window` slots. While fewer than `window`
    tokens have been seen, the valid entries are right-aligned (the padding sits at
    the front), so `k[:, :, -filled:]` yields the valid history in time order.

    Attributes:
        k: Key cache of shape (B, H_attn, window, d_head).
        v: Value cache of shape (B, H_attn, window, d_head).
        filled: Number of valid entries currently stored (`<= window`).
    """

    k: torch.Tensor
    v: torch.Tensor
    filled: int = 0

    @classmethod
    def zeros(
        cls,
        batch_size: int,
        n_heads: int,
        window: int,
        d_head: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "LocalAttnState":
        """Allocate a zero-initialized sliding-window KV cache."""
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        shape = (batch_size, n_heads, window, d_head)
        return cls(
            k=torch.zeros(shape, device=device, dtype=dtype),
            v=torch.zeros(shape, device=device, dtype=dtype),
            filled=0,
        )

    def clone(self) -> "LocalAttnState":
        """Return a deep copy of this cache."""
        return LocalAttnState(k=self.k.clone(), v=self.v.clone(), filled=self.filled)

    def detach(self) -> "LocalAttnState":
        """Return a copy detached from the autograd graph."""
        return LocalAttnState(k=self.k.detach(), v=self.v.detach(), filled=self.filled)

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "LocalAttnState":
        """Move (and optionally cast) the cache tensors."""
        return LocalAttnState(
            k=self.k.to(device=device, dtype=dtype),
            v=self.v.to(device=device, dtype=dtype),
            filled=self.filled,
        )

    def zero_(self) -> None:
        """Zero the buffers in place and reset the fill counter."""
        self.k.zero_()
        self.v.zero_()
        self.filled = 0

    def num_bytes(self) -> int:
        """Total memory footprint in bytes of the key and value caches."""
        return (
            self.k.element_size() * self.k.nelement()
            + self.v.element_size() * self.v.nelement()
        )


@dataclass
class SaraState:
    """Recurrent inference state for SaraMixer.

    Holds the fast working memory state, slow episodic memory state, and the
    causal depthwise convolution rolling buffer. All tensors have fixed shapes
    that depend only on batch size and model configuration (O(1) in sequence length L).

    Attributes:
        working: Fast working memory state S_t^w of shape (B, H, N, P), where
            N = nb * k is the total state dimension and P is the head dimension.
        episodic: Slow episodic memory state S_t^e of shape (B, H, N, P).
        conv_cache: Causal depthwise convolution state of shape
            (B, D_inner, d_conv - 1) containing the most recent (d_conv - 1)
            pre-convolution inputs \tilde{u}.
        local_attn: Optional fixed-size sliding-window KV cache for a hybrid
            local-attention branch (None for pure-SSM layers).
    """

    working: torch.Tensor
    episodic: torch.Tensor
    conv_cache: torch.Tensor
    local_attn: LocalAttnState | None = None

    @classmethod
    def zeros(
        cls,
        config: SaraConfig,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        local_attn_shape: tuple[int, int, int] | None = None,
    ) -> SaraState:
        """Create a zero-initialized SaraState for a given batch size and config.

        Args:
            config: SaraConfig defining H, N = nb * k, P, D_inner, and d_conv.
            batch_size: Batch dimension B.
            device: Target torch device for the state tensors.
            dtype: Target torch dtype for the state tensors.
            local_attn_shape: Optional `(n_heads, window, d_head)` tuple. When given,
                a zero-initialized `LocalAttnState` is allocated for a hybrid layer.

        Returns:
            Initialized SaraState with:
                - working: (B, H, N, P) zeros
                - episodic: (B, H, N, P) zeros
                - conv_cache: (B, D_inner, max(d_conv - 1, 0)) zeros
                - local_attn: optional (B, H_attn, window, d_head) KV cache
        """
        h = config.n_heads
        n = config.d_state
        p = config.d_head
        d_inner = config.d_inner
        conv_len = max(config.d_conv - 1, 0)

        # Per the design notesDecision (the SSM state always runs in float32
        # (or float64 when explicitly requested), even under bf16/fp16 autocast.
        ssm_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        conv_dtype = ssm_dtype if dtype is None else dtype

        working = torch.zeros((batch_size, h, n, p), device=device, dtype=ssm_dtype)
        episodic = torch.zeros((batch_size, h, n, p), device=device, dtype=ssm_dtype)
        conv_cache = torch.zeros(
            (batch_size, d_inner, conv_len), device=device, dtype=conv_dtype
        )
        local_attn = None
        if local_attn_shape is not None:
            attn_heads, window, attn_head_dim = local_attn_shape
            local_attn = LocalAttnState.zeros(
                batch_size=batch_size,
                n_heads=int(attn_heads),
                window=int(window),
                d_head=int(attn_head_dim),
                device=device,
                dtype=conv_dtype,
            )
        return cls(
            working=working,
            episodic=episodic,
            conv_cache=conv_cache,
            local_attn=local_attn,
        )

    def clone(self) -> SaraState:
        """Return a deep tensor copy of the state.

        Returns:
            New SaraState with cloned working, episodic, and conv_cache tensors.
        """
        return SaraState(
            working=self.working.clone(),
            episodic=self.episodic.clone(),
            conv_cache=self.conv_cache.clone(),
            local_attn=self.local_attn.clone() if self.local_attn is not None else None,
        )

    def detach(self) -> SaraState:
        """Return a new SaraState with all tensors detached from the autograd graph.

        Returns:
            New SaraState with detached tensors.
        """
        return SaraState(
            working=self.working.detach(),
            episodic=self.episodic.detach(),
            conv_cache=self.conv_cache.detach(),
            local_attn=self.local_attn.detach() if self.local_attn is not None else None,
        )

    def num_bytes(self) -> int:
        """Compute total memory footprint in bytes of all state tensors.

        Returns:
            Sum of element_size() * nelement() across working, episodic, conv_cache
            and (when present) the hybrid local-attention KV cache.
        """
        total = (
            self.working.element_size() * self.working.nelement()
            + self.episodic.element_size() * self.episodic.nelement()
            + self.conv_cache.element_size() * self.conv_cache.nelement()
        )
        if self.local_attn is not None:
            total += self.local_attn.num_bytes()
        return total
