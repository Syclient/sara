from dataclasses import dataclass


@dataclass
class SaraBrainConfig:
    """Configuration for Sara-Brain v1 (350M MAG1) Step 1 backbone and future extensions."""

    vocab_size: int = 32768
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    head_dim: int = 64
    state_dim: int = 64
    ffn_hidden_dim: int = 1792
    rms_norm_eps: float = 1e-6
    gate_rank: int = 640
    chunk_size: int = 256
    scan_chunk_size: int = 32
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02
    forget_bias_init: float = 2.0
    input_bias_init: float = -1.0

    # Reserved for Step 2 (synaptic fast weights) and Step 3 (thinking / verifier layers)
    use_fast_weights: bool = True
    fast_bottleneck_dim: int = 128
    fast_key_dim: int = 32
    fast_val_dim: int = 64
    fast_alpha_bias_init: float = -3.0
    fast_lambda_bias_offset: float = 2.0
    fast_eta_max: float = 0.5

    # Step 3: Prefrontal recursive thinking loop & internal verifier
    use_thinking_loop: bool = True
    think_start_layer: int = 20
    max_think_steps: int = 8
    halting_eps: float = 0.01
    halting_hidden_dim: int = 128
    halting_bias_init: float = -1.0
    verifier_hidden_dim: int = 448
    verifier_threshold: float = 0.45
    ponder_loss_weight: float = 0.01
    verifier_loss_weight: float = 0.05

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0:
            raise ValueError(f"n_heads must be positive, got {self.n_heads}")
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {self.state_dim}")
        if self.ffn_hidden_dim <= 0:
            raise ValueError(f"ffn_hidden_dim must be positive, got {self.ffn_hidden_dim}")
        if self.gate_rank <= 0:
            raise ValueError(f"gate_rank must be positive, got {self.gate_rank}")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.scan_chunk_size <= 0:
            raise ValueError(f"scan_chunk_size must be positive, got {self.scan_chunk_size}")
        if self.fast_bottleneck_dim <= 0:
            raise ValueError(f"fast_bottleneck_dim must be positive, got {self.fast_bottleneck_dim}")
        if self.fast_key_dim <= 0:
            raise ValueError(f"fast_key_dim must be positive, got {self.fast_key_dim}")
        if self.fast_val_dim <= 0:
            raise ValueError(f"fast_val_dim must be positive, got {self.fast_val_dim}")
        if not (0 <= self.think_start_layer < self.n_layers):
            raise ValueError(
                f"think_start_layer must be in [0, {self.n_layers - 1}], got {self.think_start_layer}"
            )
        if self.max_think_steps < 1:
            raise ValueError(f"max_think_steps must be >= 1, got {self.max_think_steps}")
        if not (0.0 < self.halting_eps < 1.0):
            raise ValueError(f"halting_eps must be in (0, 1), got {self.halting_eps}")
        if self.halting_hidden_dim <= 0:
            raise ValueError(f"halting_hidden_dim must be positive, got {self.halting_hidden_dim}")
        if self.verifier_hidden_dim <= 0:
            raise ValueError(f"verifier_hidden_dim must be positive, got {self.verifier_hidden_dim}")
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim must equal d_model ({self.d_model}), "
                f"got {self.n_heads} * {self.head_dim} = {self.n_heads * self.head_dim}"
            )
        if self.n_heads * self.fast_val_dim != self.d_model:
            raise ValueError(
                f"n_heads * fast_val_dim must equal d_model ({self.d_model}), "
                f"got {self.n_heads} * {self.fast_val_dim} = {self.n_heads * self.fast_val_dim}"
            )
