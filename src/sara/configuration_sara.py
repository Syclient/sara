"""Hugging Face compatible configuration for SARA language models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal
from transformers import PretrainedConfig

from sara.config import SaraConfig
from sara.horizon.config import HorizonConfig


class SaraLMConfig(PretrainedConfig):
    r"""Configuration class for `SaraModel` and `SaraForCausalLM`.

    Flattens all mixer fields from `SaraConfig` alongside language model fields
    (`vocab_size`, `n_layers`, `use_mlp`, `mlp_ratio`, `tie_word_embeddings`,
    `initializer_range`).

    Attributes:
        vocab_size: Vocabulary size of the token embedding matrix.
        n_layers: Number of stacked `SaraBlock` layers.
        d_model: Hidden state dimension $D_{\text{model}}$.
        expand: Expansion factor $E$ for the inner mixer dimension.
        n_heads: Number of SSM heads $H$.
        k: Orthogonal block size $k$.
        nb: Number of $k \times k$ blocks per head state ($N = n_b \cdot k$).
        d_conv: Short causal depthwise 1D convolution kernel size.
        working_half_life_range: Half-life range `(min, max)` in tokens for working memory.
        episodic_half_life_range: Half-life range `(min, max)` in tokens for episodic memory.
        episodic_gate_bias_init: Initial bias $b_g$ for the episodic write gate.
        write_norm: Write normalization mode (`"none"` or `"one_minus_alpha"`).
        use_cayley_rotation: lation flag; when False the orthogonal rotation
            blocks are pinned to the identity `R = I` (pure scalar decay).
        use_importance_gate: lation flag; when False the episodic write gate
            is pinned to the input-independent constant `sigma(episodic_gate_bias_init)`.
        use_dual_memory: lation flag; when False both memory branches use the
            short working half-life range and unconditional writes (single-scale memory).
        use_delta_rule: ag; when True the memory write is the error-correcting
            delta rule `S_t = A_t S_{t-1} + g_t B_t (x_t - (C_t^T A_t S_{t-1}))^T`.
        hybrid_local_attn_layers: ag; 0-based layer indices that additionally
            run an O(W) sliding-window causal local-attention branch. Default `()` keeps
            the model 100% pure SSM.
        local_attn_window: Sliding-window length W for the hybrid local-attention branch.
        use_chunkwise: Whether `SaraMixer.forward()` uses the chunkwise scan.
        chunk_size: Chunk size $L_c$ for chunkwise-parallel training/prefill.
        cayley_init_std: Standard deviation for Cayley skew-symmetric parameters.
        proj_init_std: Standard deviation for gate/decay projection weights.
        rms_norm_eps: Epsilon for all `RMSNorm` layers.
        bias: Whether linear projections include bias.
        conv_bias: Whether depthwise 1D conv includes bias.
        use_mlp: Whether each `SaraBlock` includes a SwiGLU MLP sublayer.
        mlp_ratio: Ratio of SwiGLU intermediate dimension to `d_model` (default `8 / 3`,
            rounded to the nearest multiple of 64).
        tie_word_embeddings: Whether to tie input and output token embeddings.
        initializer_range: Standard deviation for normal weight initialization (default `0.02`).
        use_cache: Whether the model should return `SaraCache` by default in inference.
    """

    model_type = "sara"

    def __init__(
        self,
        vocab_size: int = 32000,
        n_layers: int = 12,
        d_model: int = 256,
        expand: int = 2,
        n_heads: int = 8,
        k: int = 4,
        nb: int = 8,
        d_conv: int = 4,
        working_half_life_range: tuple[float, float] | list[float] = (16.0, 64.0),
        episodic_half_life_range: tuple[float, float] | list[float] = (2048.0, 8192.0),
        episodic_gate_bias_init: float = -2.0,
        write_norm: Literal["none", "one_minus_alpha"] = "none",
        use_cayley_rotation: bool = True,
        use_importance_gate: bool = True,
        use_dual_memory: bool = True,
        use_delta_rule: bool = False,
        hybrid_local_attn_layers: tuple[int, ...] | list[int] = (),
        local_attn_window: int = 64,
        horizon: dict[str, Any] | HorizonConfig | None = None,
        use_chunkwise: bool = True,
        chunk_size: int = 64,
        cayley_init_std: float = 0.02,
        proj_init_std: float = 0.02,
        rms_norm_eps: float = 1e-5,
        bias: bool = False,
        conv_bias: bool = True,
        use_mlp: bool = True,
        mlp_ratio: float = 8.0 / 3.0,
        tie_word_embeddings: bool = True,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        pad_token_id: int | None = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs: Any,
    ) -> None:
        """Initialize `SaraLMConfig`."""
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.expand = expand
        self.n_heads = n_heads
        self.k = k
        self.nb = nb
        self.d_conv = d_conv
        self.working_half_life_range = (
            float(working_half_life_range[0]),
            float(working_half_life_range[1]),
        )
        self.episodic_half_life_range = (
            float(episodic_half_life_range[0]),
            float(episodic_half_life_range[1]),
        )
        self.episodic_gate_bias_init = float(episodic_gate_bias_init)
        self.write_norm = write_norm
        self.use_cayley_rotation = bool(use_cayley_rotation)
        self.use_importance_gate = bool(use_importance_gate)
        self.use_dual_memory = bool(use_dual_memory)
        self.use_delta_rule = bool(use_delta_rule)
        self.hybrid_local_attn_layers = tuple(
            int(idx) for idx in hybrid_local_attn_layers
        )
        self.local_attn_window = int(local_attn_window)
        self.use_chunkwise = bool(use_chunkwise)
        self.horizon = HorizonConfig.from_dict(horizon)
        self.chunk_size = int(chunk_size)
        self.cayley_init_std = float(cayley_init_std)
        self.proj_init_std = float(proj_init_std)
        self.rms_norm_eps = float(rms_norm_eps)
        self.bias = bool(bias)
        self.conv_bias = bool(conv_bias)
        self.use_mlp = bool(use_mlp)
        self.mlp_ratio = float(mlp_ratio)
        self.initializer_range = float(initializer_range)
        self.use_cache = bool(use_cache)

        # Standard HF aliases for interoperability with HF utilities
        self.hidden_size = d_model
        self.num_hidden_layers = n_layers
        self.num_attention_heads = n_heads

        # Pop non-standard fields if passed in kwargs
        if "d_head" in kwargs:
            self._d_head = kwargs.pop("d_head")
        if "d_inner" in kwargs:
            self._d_inner = kwargs.pop("d_inner")

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # Validate hybrid local-attention layer indices against n_layers.
        bad = [i for i in self.hybrid_local_attn_layers if not (0 <= i < n_layers)]
        if bad:
            raise ValueError(
                f"hybrid_local_attn_layers contains out-of-range indices {bad} for "
                f"n_layers={n_layers}; valid range is [0, {n_layers - 1}]"
            )
        if self.local_attn_window < 1:
            raise ValueError(
                f"local_attn_window must be >= 1, got {self.local_attn_window}"
            )
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads}) for "
                "the hybrid local-attention branch"
            )
        # Validate mixer dimensions early via SaraConfig
        _ = self.mixer_config()

    @property
    def d_inner(self) -> int:
        """Total dimension of the internal recurrent state across all heads."""
        if hasattr(self, "_d_inner") and self._d_inner is not None:
            return self._d_inner
        return self.expand * self.d_model

    @d_inner.setter
    def d_inner(self, val: int | None) -> None:
        self._d_inner = val

    @property
    def d_head(self) -> int:
        """Dimension per head."""
        if hasattr(self, "_d_head") and self._d_head is not None:
            return self._d_head
        return self.d_inner // self.n_heads

    @d_head.setter
    def d_head(self, val: int | None) -> None:
        self._d_head = val

    @property
    def mlp_intermediate_size(self) -> int:
        """Compute SwiGLU MLP intermediate dimension rounded to a multiple of 64."""
        raw = int(round(self.d_model * self.mlp_ratio))
        rounded = ((raw + 32) // 64) * 64
        return max(64, rounded)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the config, expanding the nested `HorizonConfig` to a plain dict."""
        output = super().to_dict()
        horizon = getattr(self, "horizon", None)
        if isinstance(horizon, HorizonConfig):
            output["horizon"] = horizon.to_dict()
        return output

    def mixer_config(self) -> SaraConfig:
        """Construct the standalone `SaraConfig` for `SaraMixer` layers.

        Returns:
            `SaraConfig` populated from this `SaraLMConfig`.
        """
        return SaraConfig(
            d_model=self.d_model,
            expand=self.expand,
            n_heads=self.n_heads,
            k=self.k,
            nb=self.nb,
            d_conv=self.d_conv,
            working_half_life_range=(
                float(self.working_half_life_range[0]),
                float(self.working_half_life_range[1]),
            ),
            episodic_half_life_range=(
                float(self.episodic_half_life_range[0]),
                float(self.episodic_half_life_range[1]),
            ),
            episodic_gate_bias_init=self.episodic_gate_bias_init,
            write_norm=self.write_norm,
            use_cayley_rotation=self.use_cayley_rotation,
            use_importance_gate=self.use_importance_gate,
            use_dual_memory=self.use_dual_memory,
            use_delta_rule=self.use_delta_rule,
            hybrid_local_attn_layers=self.hybrid_local_attn_layers,
            local_attn_window=self.local_attn_window,
            use_chunkwise=self.use_chunkwise,
            chunk_size=self.chunk_size,
            cayley_init_std=self.cayley_init_std,
            proj_init_std=self.proj_init_std,
            rms_norm_eps=self.rms_norm_eps,
            bias=self.bias,
            conv_bias=self.conv_bias,
        )

    @classmethod
    def from_preset(cls, preset_name_or_path: str | Path, **overrides: Any) -> SaraLMConfig:
        """Load a `SaraLMConfig` from a JSON preset name (e.g. `'asm01_tiny'`) or file path.

        Args:
            preset_name_or_path: Preset name inside `configs/` (with or without `.json`)
                or path to a JSON configuration file.
            **overrides: Optional keyword overrides applied on top of the preset.

        Returns:
            Initialized `SaraLMConfig`.
        """
        candidate = Path(preset_name_or_path)
        if not candidate.is_file():
            name = str(preset_name_or_path)
            if not name.endswith(".json"):
                name = f"{name}.json"
            pkg_root = Path(__file__).resolve().parent
            for base_dir in (pkg_root.parent.parent, pkg_root.parent, Path.cwd()):
                probe = base_dir / "configs" / name
                if probe.is_file():
                    candidate = probe
                    break
            else:
                candidate = pkg_root.parent.parent / "configs" / name
        if not candidate.is_file():
            raise FileNotFoundError(f"Could not find SARA config preset at {candidate}")

        with open(candidate, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.update(overrides)
        return cls(**data)
