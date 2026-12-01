"""SARA configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class SaraConfig:
    """Configuration for the SARA (Syclient Associative Recall Architecture) mixer.

    Attributes:
        d_model: Model embedding dimension (D).
        expand: Expansion factor for the inner mixer dimension (E).
        n_heads: Number of heads (H). Must divide d_inner = expand * d_model.
        k: Block size for each orthogonal rotation matrix R^{m,j} (default 4).
        nb: Number of k x k blocks per head state (default 8 -> N = nb * k = 32).
        d_conv: Kernel size of the short causal depthwise 1D convolution (default 4).
        working_half_life_range: (min_tokens, max_tokens) half-life initialization
            range for the fast working memory decay bias b_alpha^w.
        episodic_half_life_range: (min_tokens, max_tokens) half-life initialization
            range for the slow episodic memory decay bias b_alpha^e.
        episodic_gate_bias_init: Initial bias b_g for the episodic importance gate
            g_t^e = sigmoid(w_g^T u_t + b_g). Default -2.0.
        write_norm: Write term normalization mode ("none" or "one_minus_alpha").
            When "one_minus_alpha", multiplies the write term by (1 - alpha_t^{m,j})
            per block (folded into B before the scan).
        use_cayley_rotation: lation flag. When False, the Cayley orthogonal
            rotation blocks are pinned to the identity R^{m,j} = I_k (pure scalar
            decay, no block-diagonal rotation). Parameters `cayley_m_*` are retained
            so parameter counts stay identical across variants.
        use_importance_gate: lation flag. When False, the episodic write
            gate is pinned to the input-independent constant
            g_t^e = sigmoid(episodic_gate_bias_init) (= sigma(-2) ~ 0.119) and
            receives no gradient, isolating the contribution of *learned*,
            input-selective writing. `proj_g_e` is retained for parameter parity.
        use_dual_memory: lation flag. When False, the episodic branch is
            re-purposed as a second *fast* scratchpad initialized with the working
            half-life range [16, 64] tokens and driven by an unconditional write
            g_t^e = 1 (single-scale memory). The episodic state tensor, its
            projection layers and the total `state_bytes` are preserved exactly,
            so the comparison is budget-matched.
        use_delta_rule: ag. When True, the memory write becomes the
            error-correcting delta rule
            S_t = A_t S_{t-1} + g_t B_t (x_t - (C_t^T A_t S_{t-1}))^T
            instead of the plain additive outer product, so a new key overwrites
            the value previously stored under it. Default `False` reproduces the
            additive recurrence exactly.
        hybrid_local_attn_layers: ag. Layer indices (0-based) that receive an
            additional O(W) sliding-window causal local-attention branch on top of the
            SSM mixer. Default `()` keeps the model 100% pure SSM. Stored in the mixer
            config only so that `SaraState.zeros` can size the local KV buffers.
        local_attn_window: Sliding-window length W for the hybrid local-attention
            branch (default 64 tokens).
        use_chunkwise: Whether SaraMixer.forward() uses the chunkwise-parallel scan
            (True, default) or the token-by-token reference scan (False).
        chunk_size: Chunk length Lc for the chunkwise-parallel scan (default 64).
        cayley_init_std: Standard deviation for initializing the free parameters M
            of the skew-symmetric matrices K = M - M^T in the Cayley transform.
        proj_init_std: Standard deviation for initializing linear projection weights
            that control gates and decays (w_alpha, w_g).
        rms_norm_eps: Epsilon for the output gated RMSNorm.
        bias: Whether to include bias in input/output linear projections.
        conv_bias: Whether to include bias in the depthwise causal convolution.
    """

    d_model: int = 256
    expand: int = 2
    n_heads: int = 8
    k: int = 4
    nb: int = 8
    d_conv: int = 4
    working_half_life_range: tuple[float, float] = (16.0, 64.0)
    episodic_half_life_range: tuple[float, float] = (2048.0, 8192.0)
    episodic_gate_bias_init: float = -2.0
    write_norm: Literal["none", "one_minus_alpha"] = "none"

    # lation switches. All default to True, i.e. the full SARA model; the
    # defaults therefore reproduce the  architecture bit-for-bit.
    use_cayley_rotation: bool = True
    use_importance_gate: bool = True
    use_dual_memory: bool = True

    # chitectural upgrades (all default OFF -> behaviour preserved).
    use_delta_rule: bool = False
    hybrid_local_attn_layers: tuple[int, ...] = ()
    local_attn_window: int = 64

    use_chunkwise: bool = True
    chunk_size: int = 64
    cayley_init_std: float = 0.02
    proj_init_std: float = 0.02
    rms_norm_eps: float = 1e-5
    bias: bool = False
    conv_bias: bool = True

    def __post_init__(self) -> None:
        """Validate configuration parameters and derived dimensions."""
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.expand <= 0:
            raise ValueError(f"expand must be positive, got {self.expand}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_inner % self.n_heads != 0:
            raise ValueError(
                f"d_inner ({self.d_inner}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.k <= 0 or self.nb <= 0:
            raise ValueError(
                f"k ({self.k}) and nb ({self.nb}) must both be positive integers"
            )
        if self.d_conv < 1:
            raise ValueError(f"d_conv must be >= 1, got {self.d_conv}")
        if self.write_norm not in ("none", "one_minus_alpha"):
            raise ValueError(
                f"write_norm must be 'none' or 'one_minus_alpha', got {self.write_norm!r}"
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.local_attn_window < 1:
            raise ValueError(
                f"local_attn_window must be >= 1, got {self.local_attn_window}"
            )
        if any(int(idx) < 0 for idx in self.hybrid_local_attn_layers):
            raise ValueError(
                "hybrid_local_attn_layers must contain non-negative layer indices, "
                f"got {self.hybrid_local_attn_layers}"
            )
        if (
            self.working_half_life_range[0] <= 0.0
            or self.working_half_life_range[0] > self.working_half_life_range[1]
        ):
            raise ValueError(
                f"Invalid working_half_life_range: {self.working_half_life_range}"
            )
        if (
            self.episodic_half_life_range[0] <= 0.0
            or self.episodic_half_life_range[0] > self.episodic_half_life_range[1]
        ):
            raise ValueError(
                f"Invalid episodic_half_life_range: {self.episodic_half_life_range}"
            )

    @property
    def d_inner(self) -> int:
        """Expanded inner dimension D_inner = expand * d_model = H * P."""
        return self.expand * self.d_model

    @property
    def d_head(self) -> int:
        """Per-head feature dimension P = d_inner // n_heads."""
        return self.d_inner // self.n_heads

    @property
    def d_state(self) -> int:
        """Per-head state dimension N = nb * k."""
        return self.nb * self.k
