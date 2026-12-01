"""Recurrent per-layer state cache (`SaraCache`) for SARA language models."""

from __future__ import annotations

import torch

from sara.configuration_sara import SaraLMConfig
from sara.state import SaraState


class SaraCache:
    """Multi-layer recurrent state cache for `SaraModel` and `SaraForCausalLM`.

    Stores a list of per-layer `SaraState` objects (working memory, episodic
    memory, and short causal conv buffer) plus a `seen_tokens` position counter.
    Memory footprint is strictly $O(1)$ with respect to sequence length $L$.

    Attributes:
        states: List of length `n_layers` containing `SaraState | None` per layer.
        seen_tokens: Total number of tokens processed through the cache so far.
    """

    is_compileable: bool = False
    is_croppable: bool = False

    def __init__(self, n_layers: int) -> None:
        """Initialize an empty `SaraCache` for `n_layers` blocks.

        Args:
            n_layers: Number of `SaraBlock` layers in the model.
        """
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        self.n_layers = n_layers
        self.states: list[SaraState | None] = [None for _ in range(n_layers)]
        self.seen_tokens: int = 0
        # SARA-HORIZON / ponder cycling: frozen prompt anchor per layer (O(1) each) and the
        # hidden state carried between ponder steps.
        self.prompt_anchor: list[torch.Tensor | None] = [None for _ in range(n_layers)]
        self.ponder_hidden: torch.Tensor | None = None

    @classmethod
    def zeros(
        cls,
        config: SaraLMConfig,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SaraCache:
        """Create a pre-allocated zero-initialized `SaraCache` for all layers.

        Hybrid layers (listed in `config.hybrid_local_attn_layers`) additionally get
        a zero-initialized `LocalAttnState` sliding-window KV cache.

        Args:
            config: `SaraLMConfig` instance.
            batch_size: Batch size $B$.
            device: Target torch device.
            dtype: Target torch dtype for conv cache (SSM states are always float32/float64).

        Returns:
            Initialized `SaraCache` with `n_layers` zeroed `SaraState` entries.
        """
        cache = cls(config.n_layers)
        mixer_cfg = config.mixer_config()
        hybrid_layers = set(int(i) for i in config.hybrid_local_attn_layers)
        attn_head_dim = config.d_model // config.n_heads
        for idx in range(config.n_layers):
            local_shape = (
                (config.n_heads, config.local_attn_window, attn_head_dim)
                if idx in hybrid_layers
                else None
            )
            cache.states[idx] = SaraState.zeros(
                mixer_cfg,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
                local_attn_shape=local_shape,
            )
        return cache

    def __len__(self) -> int:
        """Return number of layers in the cache."""
        return self.n_layers

    def __getitem__(self, layer_idx: int) -> SaraState | None:
        """Return the `SaraState` for `layer_idx`."""
        return self.states[layer_idx]

    def __setitem__(self, layer_idx: int, state: SaraState | None) -> None:
        """Update the `SaraState` for `layer_idx`."""
        self.states[layer_idx] = state

    @property
    def is_initialized(self) -> bool:
        """Return True if all layers hold an initialized `SaraState`."""
        return all(state is not None for state in self.states)

    @property
    def batch_size(self) -> int:
        """Return batch size of the cached states, or -1 if uninitialized."""
        for state in self.states:
            if state is not None:
                return state.working.shape[0]
        return -1

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return total number of tokens seen by the cache (for HF GenerationMixin)."""
        return self.seen_tokens

    def get_max_length(self, layer_idx: int | None = None) -> int:
        """Return -1 since recurrent state cache has no maximum sequence length."""
        return -1

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> tuple[int, int]:
        """Return `(kv_length, kv_offset)` for HF generation compatibility."""
        return self.seen_tokens + query_length, 0

    def reset(self) -> SaraCache:
        """Zero out all allocated layer states in-place and reset `seen_tokens` to 0.

        Returns:
            `self` for chaining.
        """
        for state in self.states:
            if state is not None:
                state.working.zero_()
                state.episodic.zero_()
                state.conv_cache.zero_()
                if state.local_attn is not None:
                    state.local_attn.zero_()
        self.seen_tokens = 0
        return self

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SaraCache:
        """Move all layer states to `device` (and optionally cast `conv_cache` to `dtype`).

        Note: `working` and `episodic` SSM states always remain in `float32` (or `float64`
        if already `float64`) per `the design notes` 

        Args:
            device: Target torch device.
            dtype: Optional dtype for `conv_cache`.

        Returns:
            `self` with states moved/cast.
        """
        for idx, state in enumerate(self.states):
            if state is not None:
                ssm_dtype = (
                    torch.float64
                    if (dtype == torch.float64 or state.working.dtype == torch.float64)
                    else torch.float32
                )
                conv_dtype = state.conv_cache.dtype if dtype is None else dtype
                local_attn = (
                    state.local_attn.to(device=device, dtype=conv_dtype)
                    if state.local_attn is not None
                    else None
                )
                self.states[idx] = SaraState(
                    working=state.working.to(device=device, dtype=ssm_dtype),
                    episodic=state.episodic.to(device=device, dtype=ssm_dtype),
                    conv_cache=state.conv_cache.to(device=device, dtype=conv_dtype),
                    local_attn=local_attn,
                )
        return self

    def clone(self) -> SaraCache:
        """Return a deep copy of this `SaraCache`."""
        cloned = SaraCache(self.n_layers)
        cloned.seen_tokens = self.seen_tokens
        cloned.states = [s.clone() if s is not None else None for s in self.states]
        return cloned

    def num_bytes(self) -> int:
        """Compute total byte footprint across all layers in the cache.

        Returns:
            Total bytes allocated by `working`, `episodic`, and `conv_cache` across all layers.
        """
        return sum(s.num_bytes() for s in self.states if s is not None)
