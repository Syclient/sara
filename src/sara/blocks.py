"""Pre-norm residual block (`SaraBlock`) and SwiGLU MLP for SARA language models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.attention import SaraLocalAttention
from sara.configuration_sara import SaraLMConfig
from sara.mixer import SaraMixer
from sara.state import SaraState


class SaraSwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network used inside `SaraBlock`.

    Computes:
        SwiGLU(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))
    where the intermediate dimension `d_mlp` is `round(mlp_ratio * d_model)`
    rounded to the nearest multiple of 64.
    """

    def __init__(self, config: SaraLMConfig) -> None:
        """Initialize `SaraSwiGLUMLP` from `SaraLMConfig`.

        Args:
            config: `SaraLMConfig` specifying `d_model`, `mlp_intermediate_size`, and `bias`.
        """
        super().__init__()
        self.d_model = config.d_model
        self.intermediate_size = config.mlp_intermediate_size

        self.gate_proj = nn.Linear(self.d_model, self.intermediate_size, bias=config.bias)
        self.up_proj = nn.Linear(self.d_model, self.intermediate_size, bias=config.bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.d_model, bias=config.bias)
        self.down_proj._sara_residual_scale = True  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU MLP to `x`.

        Args:
            x: Input tensor of shape `(..., D_model)`.

        Returns:
            Output tensor of shape `(..., D_model)`.
        """
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SaraBlock(nn.Module):
    """Pre-norm residual block combining `SaraMixer` and an optional `SaraSwiGLUMLP`.

    Formulation:
        h = x + Mixer(RMSNorm(x))
        y = h + SwiGLU_MLP(RMSNorm(h))   (if config.use_mlp is True, else y = h)

    When `layer_idx` is listed in `config.hybrid_local_attn_layers`, an additional
    O(W) sliding-window causal local-attention branch runs in parallel with the SSM:

        h = x + Mixer(RMSNorm(x)) + LocalAttn(RMSNorm(h))

    The branch is hybrid (SSM + local attention), it does not replace the mixer, so
    every block keeps its `SaraState` and `state_bytes` accounting; the only extra
    memory is the O(W) KV cache carried inside `SaraState.local_attn`.
    """

    def __init__(self, config: SaraLMConfig, layer_idx: int) -> None:
        """Initialize `SaraBlock`.

        Args:
            config: `SaraLMConfig` instance.
            layer_idx: Index of this layer in `[0, config.n_layers - 1]`.
        """
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.mixer_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mixer = SaraMixer(config.mixer_config())

        # Optional hybrid local-attention branch (Default: absent, i.e. pure SSM.
        self.is_hybrid = int(layer_idx) in set(config.hybrid_local_attn_layers)
        if self.is_hybrid:
            self.local_attn_norm: nn.RMSNorm | None = nn.RMSNorm(
                config.d_model, eps=config.rms_norm_eps
            )
            self.local_attn: SaraLocalAttention | None = SaraLocalAttention(config)
        else:
            self.local_attn_norm = None
            self.local_attn = None

        self.use_mlp = config.use_mlp
        if self.use_mlp:
            self.mlp_norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)
            self.mlp: SaraSwiGLUMLP | None = SaraSwiGLUMLP(config)
        else:
            self.mlp_norm = None
            self.mlp = None

    def step(
        self, x_t: torch.Tensor, state: SaraState | None = None, freeze_conv: bool = False
    ) -> tuple[torch.Tensor, SaraState]:
        """Run a single-token recurrent inference step through this block.

        Args:
            x_t: Input hidden state at step $t$ of shape `(B, D_model)`.
            state: Optional previous `SaraState` for this layer.

        Returns:
            Tuple `(y_t, new_state)` where `y_t` has shape `(B, D_model)` and
            `new_state` is the updated `SaraState`.
        """
        normed_x = self.mixer_norm(x_t)
        mixer_out, new_state = self.mixer.step(normed_x, state=state, freeze_conv=freeze_conv)
        h_t = x_t + mixer_out

        if self.local_attn is not None and self.local_attn_norm is not None:
            attn_state = state.local_attn if state is not None else None
            attn_out, new_attn_state = self.local_attn.step(
                self.local_attn_norm(h_t), state=attn_state
            )
            h_t = h_t + attn_out
            new_state.local_attn = new_attn_state

        if self.use_mlp and self.mlp is not None and self.mlp_norm is not None:
            y_t = h_t + self.mlp(self.mlp_norm(h_t))
        else:
            y_t = h_t

        return y_t, new_state

    def forward(
        self,
        x: torch.Tensor,
        state: SaraState | None = None,
        return_state: bool = False,
        use_step_for_single_token: bool = False,
        freeze_conv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, SaraState]:
        """Run forward pass through the block over a sequence of length $L$.

        Args:
            x: Input hidden states of shape `(B, L, D_model)`.
            state: Optional incoming `SaraState` for this layer.
            return_state: Whether to return `(y, new_state)`.
            use_step_for_single_token: If True and `L == 1` and `state is not None`,
                uses the fast single-token `step()` path.

        Returns:
            Output tensor `y` of shape `(B, L, D_model)` or `(y, new_state)` if
            `return_state` is True.
        """
        if use_step_for_single_token and x.shape[1] == 1 and state is not None:
            y_t, new_state = self.step(x[:, 0, :], state=state, freeze_conv=freeze_conv)
            y = y_t.unsqueeze(1)
            return (y, new_state) if return_state else y

        normed_x = self.mixer_norm(x)
        if return_state:
            mixer_out, new_state = self.mixer(
                normed_x, state=state, return_state=True, freeze_conv=freeze_conv
            )
        else:
            mixer_out = self.mixer(
                normed_x, state=state, return_state=False, freeze_conv=freeze_conv
            )
            new_state = None

        h = x + mixer_out

        if self.local_attn is not None and self.local_attn_norm is not None:
            attn_state = state.local_attn if state is not None else None
            if return_state:
                attn_out, new_attn_state = self.local_attn(
                    self.local_attn_norm(h), state=attn_state, return_state=True
                )
                assert new_state is not None
                new_state.local_attn = new_attn_state
            else:
                attn_out = self.local_attn(
                    self.local_attn_norm(h), state=attn_state, return_state=False
                )
            h = h + attn_out

        if self.use_mlp and self.mlp is not None and self.mlp_norm is not None:
            y = h + self.mlp(self.mlp_norm(h))
        else:
            y = h

        if return_state:
            assert new_state is not None
            return y, new_state
        return y
