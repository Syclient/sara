"""Configuration dataclass and parameter presets for Syclient MAG (`SaraMAGModel`)."""

from __future__ import annotations

from dataclasses import dataclass
import math


def _round_up_multiple(value: float, multiple: int = 64) -> int:
    """Round `value` up to the nearest positive multiple of `multiple`."""
    return int(math.ceil(value / multiple) * multiple)


@dataclass
class SaraMAGConfig:
    """Configuration for `SaraMAGModel` (Syclient MAG).

    Architecture overview:
        Token Embeddings -> Prelude (`n_prelude_layers` unique blocks)
        -> Weight-Tied Recurrent Core (`n_core_layers` unique blocks, run for `R` steps
           with `h_0` input injection and Adaptive Halting Gate)
        -> Coda (`n_coda_layers` unique blocks) -> LM Head + Internal Critic Head.

    All blocks use Gated Delta-Rule fast-weight memory with O(1) state size.
    """

    # Core model dimensions (Qwen-compatible default vocab_size=151936)
    vocab_size: int = 151936
    d_model: int = 1280
    n_heads: int = 10
    head_dim_k: int = 128
    head_dim_v: int = 128
    ffn_hidden_size: int | None = None

    # Prelude -> Weight-Tied Recurrent Core -> Coda depth
    n_prelude_layers: int = 2
    n_core_layers: int = 4
    n_coda_layers: int = 2

    # Latent recurrence & Adaptive Halting (ACT / PonderNet)
    default_recurrent_steps: int = 4
    max_recurrent_steps: int = 16
    bptt_depth_steps: int = 4
    use_step_embedding: bool = True
    halt_epsilon: float = 0.01
    halt_bias_init: float = -1.0
    ponder_prior_p: float = 0.25
    ponder_loss_weight: float = 0.01

    # Stage 1: Step-Specific Cognitive Specialization (AdaLN-Zero + StepLoRA)
    use_adaln_zero: bool = True
    adaln_hidden_ratio: float = 0.25
    adaln_gate_init: float = 0.1
    use_step_lora: bool = True
    step_lora_rank: int = 16
    step_lora_alpha: float = 16.0

    # Gated Delta-Rule memory hyperparameters (L1 Fast Working Memory)
    conv_kernel_size: int = 4
    alpha_bias_init: float = 2.5
    beta_bias_init: float = -1.0
    beta_scale: float = 1.0
    qk_norm_eps: float = 1e-6
    chunk_size: int = 64
    use_chunkwise: bool = True

    # Stage 2: L2 Persistent Episodic Memory Bank hyperparameters
    use_episodic_memory: bool = True
    num_episodic_slots: int = 64
    episodic_n_heads: int | None = None
    episodic_head_dim: int | None = None
    episodic_chunk_size: int = 32
    episodic_erase_bias_init: float = -2.0
    episodic_write_bias_init: float = -1.0

    # Internal Critic / Consistency Head & Stage 3 System-2 Latent Search
    critic_hidden_ratio: float = 0.25
    critic_loss_weight: float = 0.0
    latent_search_branches: int = 4
    latent_search_rank: int = 16
    latent_search_steps: int = 2
    critic_search_threshold: float = 0.5
    latent_search_noise_std: float = 0.0
    branch_consistency_loss_weight: float = 0.0

    # Normalization, embeddings, and training utilities
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    bias: bool = False
    conv_bias: bool = True
    initializer_range: float = 0.02
    gradient_checkpointing: bool = True
    pad_token_id: int = 0
    eos_token_id: int = 2

    def __post_init__(self) -> None:
        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = _round_up_multiple((8.0 / 3.0) * self.d_model, 64)
        if self.episodic_n_heads is None:
            self.episodic_n_heads = max(1, self.n_heads // 2)
        if self.episodic_head_dim is None:
            self.episodic_head_dim = self.head_dim_k

        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.head_dim_k <= 0 or self.head_dim_v <= 0:
            raise ValueError(
                f"head_dim_k ({self.head_dim_k}) and head_dim_v ({self.head_dim_v}) must be positive"
            )
        if self.n_prelude_layers < 0 or self.n_coda_layers < 0:
            raise ValueError("n_prelude_layers and n_coda_layers must be >= 0")
        if self.n_core_layers < 1:
            raise ValueError(f"n_core_layers must be >= 1, got {self.n_core_layers}")
        if self.default_recurrent_steps < 1:
            raise ValueError(
                f"default_recurrent_steps must be >= 1, got {self.default_recurrent_steps}"
            )
        if self.max_recurrent_steps < self.default_recurrent_steps:
            raise ValueError(
                f"max_recurrent_steps ({self.max_recurrent_steps}) must be >= "
                f"default_recurrent_steps ({self.default_recurrent_steps})"
            )
        if self.bptt_depth_steps < 1:
            raise ValueError(f"bptt_depth_steps must be >= 1, got {self.bptt_depth_steps}")
        if not (0.0 < self.halt_epsilon < 1.0):
            raise ValueError(f"halt_epsilon must be in (0, 1), got {self.halt_epsilon}")
        if not (0.0 < self.ponder_prior_p < 1.0):
            raise ValueError(f"ponder_prior_p must be in (0, 1), got {self.ponder_prior_p}")
        if not (0.0 < self.beta_scale <= 2.0):
            raise ValueError(
                f"beta_scale must be in (0, 2] for strict contraction, got {self.beta_scale}"
            )
        if self.conv_kernel_size < 1:
            raise ValueError(f"conv_kernel_size must be >= 1, got {self.conv_kernel_size}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.critic_hidden_ratio <= 0.0:
            raise ValueError(
                f"critic_hidden_ratio must be positive, got {self.critic_hidden_ratio}"
            )
        if self.adaln_hidden_ratio <= 0.0:
            raise ValueError(
                f"adaln_hidden_ratio must be positive, got {self.adaln_hidden_ratio}"
            )
        if self.step_lora_rank < 0:
            raise ValueError(f"step_lora_rank must be >= 0, got {self.step_lora_rank}")
        if self.num_episodic_slots < 1:
            raise ValueError(
                f"num_episodic_slots must be >= 1, got {self.num_episodic_slots}"
            )
        if self.episodic_chunk_size < 1:
            raise ValueError(
                f"episodic_chunk_size must be >= 1, got {self.episodic_chunk_size}"
            )
        if self.latent_search_branches < 1:
            raise ValueError(
                f"latent_search_branches must be >= 1, got {self.latent_search_branches}"
            )
        if self.latent_search_rank < 1:
            raise ValueError(
                f"latent_search_rank must be >= 1, got {self.latent_search_rank}"
            )
        if self.latent_search_steps < 0:
            raise ValueError(
                f"latent_search_steps must be >= 0, got {self.latent_search_steps}"
            )
        if not (0.0 <= self.critic_search_threshold <= 1.0):
            raise ValueError(
                f"critic_search_threshold must be in [0, 1], got {self.critic_search_threshold}"
            )

    @property
    def total_unique_layers(self) -> int:
        """Total number of unique `SaraMAGBlock` instances (Prelude + Core + Coda)."""
        return self.n_prelude_layers + self.n_core_layers + self.n_coda_layers

    @property
    def adaln_hidden_size(self) -> int:
        """Hidden width of the AdaLN-Zero step-modulation MLP."""
        return max(32, int(round(self.d_model * self.adaln_hidden_ratio)))

    @property
    def critic_hidden_size(self) -> int:
        """Hidden width of `InternalCriticHead`."""
        return max(16, int(round(self.d_model * self.critic_hidden_ratio)))

    def estimate_unique_params(self) -> int:
        """Analytically compute the exact unique parameter count of `SaraMAGModel`.

        Unique parameters are invariant to `default_recurrent_steps` because the
        recurrent core is strictly weight-tied across depth steps.
        """
        d = self.d_model
        h = self.n_heads
        dk = self.head_dim_k
        dv = self.head_dim_v
        ffn_h = int(self.ffn_hidden_size)
        b_lin = 1 if self.bias else 0
        b_conv = 1 if self.conv_bias else 0

        # Embeddings (+ untied LM head if applicable)
        embed_params = self.vocab_size * d
        lm_head_params = 0 if self.tie_word_embeddings else (self.vocab_size * d)

        # Single GatedDeltaRuleLayer
        qkv_dim = h * (2 * dk + dv)
        v_dim = h * dv
        delta_params = (
            d * qkv_dim + b_lin * qkv_dim  # qkv_proj
            + qkv_dim * (self.conv_kernel_size + b_conv)  # depthwise causal conv
            + d * v_dim + b_lin * v_dim  # g_proj (output SiLU gate)
            + d * h + h  # a_proj (with bias for retention init)
            + d * h + h  # b_proj (with bias for fast-weight LR init)
            + dv  # per-head RMSNorm on output
            + v_dim * d + b_lin * d  # o_proj
        )

        # Single EpisodicMemoryLayer (L2 Persistent Episodic Memory Bank)
        episodic_params = 0
        if self.use_episodic_memory:
            ep_h = int(self.episodic_n_heads)
            ep_d = int(self.episodic_head_dim)
            ep_mem_dim = ep_h * ep_d
            m = self.num_episodic_slots
            episodic_params = (
                3 * (d * ep_mem_dim)  # q_proj, k_proj, v_proj (bias=False)
                + ep_d  # o_norm
                + (ep_mem_dim * d + b_lin * d)  # o_proj
                + 3 * (d * m + m)  # addr_proj, erase_proj, write_proj
                + (d * d + b_lin * d)  # val_proj
            )

        # Single SwiGLUFFN
        ffn_params = (
            2 * (d * ffn_h + b_lin * ffn_h)  # gate_proj, up_proj
            + ffn_h * d + b_lin * d  # down_proj
        )

        # Single SaraMAGBlock (non-core): 2 RMSNorms + L1 DeltaRule + L2 Episodic + SwiGLUFFN
        block_params = 2 * d + delta_params + episodic_params + ffn_params

        # Stage 1 Core-only specialization overhead (per core block)
        core_block_extra = 0
        if self.use_adaln_zero:
            ada_h = self.adaln_hidden_size
            core_block_extra += (d * ada_h + ada_h) + (ada_h * (6 * d) + 6 * d)
        if self.use_step_lora and self.step_lora_rank > 0:
            r_lora = self.step_lora_rank
            r_max = self.max_recurrent_steps
            # gate_proj (d -> ffn_h), up_proj (d -> ffn_h), down_proj (ffn_h -> d)
            core_block_extra += 3 * r_max * r_lora * (d + ffn_h)

        # Recurrent Core input-injection & conditioning overhead
        need_step_embed = self.use_step_embedding or self.use_adaln_zero
        core_overhead = (
            d * d + b_lin * d  # h0_adapter
            + d  # core_in_norm
            + d  # core_residual_scale
            + (self.max_recurrent_steps * d if need_step_embed else 0)
        )

        # AdaptiveHaltingGate: RMSNorm + Linear(d, 1, bias=True)
        halt_params = d + (d * 1 + 1)

        # InternalCriticHead: RMSNorm + Linear(d, c_h) + Linear(c_h, 1)
        c_h = self.critic_hidden_size
        critic_params = d + (d * c_h + c_h) + (c_h * 1 + 1)

        # Stage 3: LatentBranchProposer: RMSNorm + K_max * (2 * d * r_branch + 1)
        k_branches = max(2, self.latent_search_branches)
        r_branch = self.latent_search_rank
        branch_proposer_params = d + k_branches * (2 * d * r_branch + 1)

        # Final RMSNorm before lm_head
        final_norm_params = d

        return (
            embed_params
            + lm_head_params
            + self.total_unique_layers * block_params
            + self.n_core_layers * core_block_extra
            + core_overhead
            + halt_params
            + critic_params
            + branch_proposer_params
            + final_norm_params
        )

    @classmethod
    def proto_350m(
        cls,
        vocab_size: int = 151936,
        tie_word_embeddings: bool = True,
        gradient_checkpointing: bool = True,
    ) -> SaraMAGConfig:
        """~350M-420M unique-parameter prototype preset (Qwen vocab_size=151936)."""
        return cls(
            vocab_size=vocab_size,
            d_model=1280,
            n_heads=10,
            head_dim_k=128,
            head_dim_v=128,
            ffn_hidden_size=2688,
            n_prelude_layers=2,
            n_core_layers=4,
            n_coda_layers=2,
            default_recurrent_steps=4,
            max_recurrent_steps=16,
            bptt_depth_steps=4,
            num_episodic_slots=64,
            tie_word_embeddings=tie_word_embeddings,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def mag_1b(
        cls,
        vocab_size: int = 151936,
        tie_word_embeddings: bool = True,
        gradient_checkpointing: bool = True,
    ) -> SaraMAGConfig:
        """~1.0B unique-parameter target preset (Qwen-compatible vocab_size=151936)."""
        return cls(
            vocab_size=vocab_size,
            d_model=2048,
            n_heads=16,
            head_dim_k=128,
            head_dim_v=128,
            ffn_hidden_size=4352,
            n_prelude_layers=2,
            n_core_layers=6,
            n_coda_layers=2,
            default_recurrent_steps=4,
            max_recurrent_steps=16,
            bptt_depth_steps=4,
            num_episodic_slots=64,
            tie_word_embeddings=tie_word_embeddings,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def tiny(
        cls,
        vocab_size: int = 256,
        d_model: int = 128,
        n_heads: int = 4,
        n_prelude_layers: int = 1,
        n_core_layers: int = 2,
        n_coda_layers: int = 1,
    ) -> SaraMAGConfig:
        """Compact configuration for fast unit tests and CPU/GPU smoke checks."""
        head_dim = d_model // n_heads
        return cls(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
            ffn_hidden_size=d_model * 3,
            n_prelude_layers=n_prelude_layers,
            n_core_layers=n_core_layers,
            n_coda_layers=n_coda_layers,
            default_recurrent_steps=4,
            max_recurrent_steps=8,
            bptt_depth_steps=2,
            chunk_size=16,
            num_episodic_slots=16,
            episodic_chunk_size=16,
            gradient_checkpointing=False,
        )
