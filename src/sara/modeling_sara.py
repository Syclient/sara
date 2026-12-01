"""Hugging Face compatible `SaraModel` and `SaraForCausalLM` implementations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.utils import ModelOutput

from sara.blocks import SaraBlock, SaraSwiGLUMLP
from sara.cache import SaraCache
from sara.configuration_sara import SaraLMConfig
from sara.horizon import ESLHead, compute_lambda_t, esl_loss
from sara.mixer import SaraMixer


def validate_no_left_padding(attention_mask: torch.Tensor | None) -> None:
    """Verify that `attention_mask` does not use left-padding.

    Left-padding is detected when any sequence in the batch has a masked (`0`)
    token followed later by an unmasked (`1`) token (`(mask[:, :-1] == 0) & (mask[:, 1:] == 1)`).

    Args:
        attention_mask: 2D attention mask of shape `(B, L)` with `1` for valid
            tokens and `0` for padded tokens, or `None`.

    Raises:
        ValueError: If left-padding (or non-contiguous internal padding) is detected.
    """
    if attention_mask is None:
        return
    if attention_mask.ndim != 2:
        raise ValueError(
            f"attention_mask must be 2D of shape (B, L), got shape {tuple(attention_mask.shape)}"
        )
    if attention_mask.shape[1] > 1:
        zero_then_one = (attention_mask[:, :-1] == 0) & (attention_mask[:, 1:] != 0)
        if torch.any(zero_then_one):
            raise ValueError(
                "Left-padding is not supported by SARA recurrent state-space models "
                "(leading pad tokens would advance and pollute the recurrent SSM state). "
                "Please use right-padding (padding_side='right') or unpadded inputs."
            )


@dataclass
class SaraModelOutput(ModelOutput):
    """Output type of `SaraModel`.

    Attributes:
        last_hidden_state: Final RMSNorm-normalized hidden states of shape `(B, L, D_model)`.
        cache: Updated `SaraCache` (when `use_cache=True`).
        past_key_values: Alias for `cache` for Hugging Face `GenerationMixin` compatibility.
        hidden_states: Optional tuple of per-layer hidden states when `output_hidden_states=True`.
    """

    last_hidden_state: torch.FloatTensor | None = None
    cache: SaraCache | None = None
    past_key_values: SaraCache | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None


@dataclass
class SaraCausalLMOutput(ModelOutput):
    """CausalLMOutput-style return object of `SaraForCausalLM`.

    Attributes:
        loss: Next-token cross-entropy loss of shape `()` when `labels` is provided.
        logits: Vocabulary prediction scores of shape `(B, L, vocab_size)`.
        cache: Updated `SaraCache` (when `use_cache=True`).
        past_key_values: Alias for `cache` for Hugging Face `GenerationMixin` compatibility.
        hidden_states: Optional tuple of per-layer hidden states when `output_hidden_states=True`.
    """

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    cache: SaraCache | None = None
    past_key_values: SaraCache | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    horizon: dict[str, Any] | None = None


class SaraPreTrainedModel(PreTrainedModel):
    """Base `PreTrainedModel` class for SARA models."""

    config_class = SaraLMConfig
    base_model_prefix = "model"
    _no_split_modules = ["SaraBlock"]
    _is_stateful = True

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        """Disable HF's default `DynamicCache` instantiation so `SaraCache` is used."""
        return False

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize weights following the design notes.5.

        - Embeddings and Linear layers: normal(0, initializer_range=0.02), zero bias.
        - Residual output projections (`SaraMixer.out_proj`, `SaraSwiGLUMLP.down_proj`):
          normal(0, initializer_range / sqrt(2 * n_layers)).
        - Preserves `SaraMixer`'s special initializations (`bias_alpha_w`, `bias_alpha_e`,
          `cayley_m_w`, `cayley_m_e`, `bias_g_e`, `d_skip`, `proj_alpha_*`, `proj_g_e`).
        """
        if getattr(module, "_no_reinit", False):
            return

        std = float(getattr(self.config, "initializer_range", 0.02))
        n_layers = int(getattr(self.config, "n_layers", 1))
        res_scale = 1.0 / math.sqrt(2.0 * max(n_layers, 1))

        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Linear):
            target_std = (
                std * res_scale
                if getattr(module, "_sara_residual_scale", False)
                else std
            )
            nn.init.normal_(module.weight, mean=0.0, std=target_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.RMSNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
        elif isinstance(module, SaraMixer):
            for proj in (module.proj_alpha_w, module.proj_alpha_e, module.proj_g_e):
                proj.weight._is_hf_initialized = False
                nn.init.normal_(proj.weight, mean=0.0, std=module.config.proj_init_std)
            module.out_proj.weight._is_hf_initialized = False
            nn.init.normal_(
                module.out_proj.weight, mean=0.0, std=std * res_scale
            )
            if module.out_proj.bias is not None:
                module.out_proj.bias.zero_()


class SaraModel(SaraPreTrainedModel):
    """Bare SARA language model backbone outputting raw hidden states."""

    def __init__(self, config: SaraLMConfig) -> None:
        """Initialize `SaraModel`.

        Args:
            config: `SaraLMConfig` instance.
        """
        super().__init__(config)
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        # Activation checkpointing is opt-in per module; HF flips this flag on enable().
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList(
            [SaraBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm = nn.RMSNorm(config.d_model, eps=config.rms_norm_eps)

        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the token embedding module."""
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        """Set the token embedding module."""
        self.embed_tokens = value

    def init_cache(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SaraCache:
        """Allocate a zero-initialized `SaraCache` for this model."""
        if device is None:
            device = self.embed_tokens.weight.device
        if dtype is None:
            dtype = self.embed_tokens.weight.dtype
        return SaraCache.zeros(
            self.config, batch_size=batch_size, device=device, dtype=dtype
        )

    def step(
        self,
        input_ids: torch.LongTensor | None = None,
        cache: SaraCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
    ) -> tuple[torch.Tensor, SaraCache]:
        """Run a single-token recurrent step across all `SaraBlock` layers.

        Args:
            input_ids: Token IDs of shape `(B, 1)` or `(B,)`.
            cache: Optional `SaraCache` from previous steps.
            inputs_embeds: Optional pre-computed embeddings of shape `(B, 1, D_model)` or `(B, D_model)`.

        Returns:
            Tuple `(hidden_states_t, cache)` where `hidden_states_t` has shape `(B, 1, D_model)`.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            assert input_ids is not None
            if input_ids.ndim == 2:
                if input_ids.shape[1] != 1:
                    raise ValueError(
                        f"step() expects a single token (L=1), got shape {tuple(input_ids.shape)}"
                    )
                input_ids_t = input_ids[:, 0]
            elif input_ids.ndim == 1:
                input_ids_t = input_ids
            else:
                raise ValueError(f"Invalid input_ids shape for step(): {tuple(input_ids.shape)}")
            hidden_t = self.embed_tokens(input_ids_t)  # (B, D_model)
        else:
            if inputs_embeds.ndim == 3:
                if inputs_embeds.shape[1] != 1:
                    raise ValueError(
                        f"step() expects L=1, got inputs_embeds shape {tuple(inputs_embeds.shape)}"
                    )
                hidden_t = inputs_embeds[:, 0, :]
            elif inputs_embeds.ndim == 2:
                hidden_t = inputs_embeds
            else:
                raise ValueError(f"Invalid inputs_embeds shape: {tuple(inputs_embeds.shape)}")

        bsz = hidden_t.shape[0]
        if cache is None:
            cache = self.init_cache(bsz, device=hidden_t.device, dtype=hidden_t.dtype)

        for idx, block in enumerate(self.layers):
            hidden_t, new_layer_state = block.step(hidden_t, state=cache[idx])
            cache[idx] = new_layer_state

        cache.seen_tokens += 1
        hidden_t = self.norm(hidden_t)
        if getattr(self, "ponder_enabled", False) and cache is not None:
            # Keep the ponder entry point in sync with single-token decoding.
            cache.ponder_hidden = hidden_t
        return hidden_t.unsqueeze(1), cache

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        cache: SaraCache | None = None,
        past_key_values: SaraCache | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        capture_anchor: bool | None = None,
        **kwargs: Any,
    ) -> SaraModelOutput | tuple[Any, ...]:
        """Forward pass of `SaraModel`.

        Args:
            input_ids: Token indices of shape `(B, L)`.
            attention_mask: Optional right-padded mask of shape `(B, L)`.
                Raises `ValueError` if left-padding is detected.
            inputs_embeds: Optional embeddings of shape `(B, L, D_model)`.
            cache: Optional `SaraCache` carrying recurrent states per layer.
            past_key_values: Alias for `cache` (used by HF `generate()`).
            use_cache: Whether to return updated `SaraCache`.
            output_hidden_states: Whether to collect per-layer hidden states.
            return_dict: Whether to return a `SaraModelOutput`.

        Returns:
            `SaraModelOutput` or tuple of outputs.
        """
        validate_no_left_padding(attention_mask)

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else getattr(self.config, "output_hidden_states", False)
        )
        use_cache = (
            use_cache
            if use_cache is not None
            else (self.config.use_cache if not self.training else False)
        )
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        active_cache = cache if cache is not None else past_key_values

        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_tokens(input_ids)

        bsz, seq_len, _ = inputs_embeds.shape
        if use_cache and active_cache is None:
            active_cache = self.init_cache(
                bsz, device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )

        hidden_states = inputs_embeds
        all_hidden_states: tuple[torch.Tensor, ...] | None = (
            () if output_hidden_states else None
        )

        # When decoding a single token with an already-populated cache, use block.step()
        is_single_token_decode = (
            seq_len == 1
            and active_cache is not None
            and active_cache.seen_tokens > 0
        )

        for idx, block in enumerate(self.layers):
            if output_hidden_states and all_hidden_states is not None:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_state = active_cache[idx] if active_cache is not None else None
            if use_cache or active_cache is not None:
                hidden_states, new_layer_state = block(
                    hidden_states,
                    state=layer_state,
                    return_state=True,
                    use_step_for_single_token=is_single_token_decode,
                )
                if active_cache is not None:
                    active_cache[idx] = new_layer_state
            else:
                if getattr(self, "gradient_checkpointing", False) and self.training:
                    from torch.utils.checkpoint import checkpoint

                    hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
                else:
                    hidden_states = block(
                        hidden_states,
                        state=None,
                        return_state=False,
                    )

        if active_cache is not None:
            active_cache.seen_tokens += seq_len
            # ponder cycling: freeze the per-layer episodic state reached at the end of the
            # prompt. Detached, so it can never carry gradient into the prefill.
            if getattr(self, "ponder_enabled", False):
                force = capture_anchor is True
                for idx in range(len(self.layers)):
                    layer_state = active_cache[idx]
                    if layer_state is None:
                        continue
                    # S_P belongs to the *prompt*: capture it once (first prefill), never
                    # overwrite it from filler/continuation passes unless explicitly asked.
                    if not force and active_cache.prompt_anchor[idx] is not None:
                        continue
                    active_cache.prompt_anchor[idx] = layer_state.episodic.detach().clone()
                    self.layers[idx].mixer.set_prompt_anchor(active_cache.prompt_anchor[idx])

        hidden_states = self.norm(hidden_states)
        if output_hidden_states and all_hidden_states is not None:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if active_cache is not None and getattr(self, "ponder_enabled", False):
            # Carry the last real hidden state so the ponder loop can continue from it.
            active_cache.ponder_hidden = hidden_states[:, -1, :]

        out_cache = active_cache if use_cache else None

        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, out_cache, all_hidden_states]
                if v is not None
            )

        return SaraModelOutput(
            last_hidden_state=hidden_states,
            cache=out_cache,
            past_key_values=out_cache,
            hidden_states=all_hidden_states,
        )


class SaraForCausalLM(SaraPreTrainedModel, GenerationMixin):
    """SARA causal language model with tied (or untied) `lm_head` and HF generation support."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    supports_gradient_checkpointing = True

    def __init__(self, config: SaraLMConfig) -> None:
        """Initialize `SaraForCausalLM`.

        Args:
            config: `SaraLMConfig` instance.
        """
        super().__init__(config)
        self.config = config
        self.model = SaraModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.post_init()
        self._init_horizon(config)

    def _init_horizon(self, config: SaraLMConfig) -> None:
        """Create the SARA-HORIZON head when enabled (no-op otherwise)."""
        self.horizon_head: ESLHead | None = None
        self._horizon_input: torch.Tensor | None = None
        self.horizon_step = 0
        self.horizon_total_steps = 0
        self.horizon_layer_idx = -1
        self.ponder_token_id: int | None = None

        horizon_cfg = getattr(config, "horizon", None)
        if horizon_cfg is None or not horizon_cfg.enabled:
            return

        idx = horizon_cfg.layer if horizon_cfg.layer >= 0 else config.n_layers - 1
        if not 0 <= idx < config.n_layers:
            raise ValueError(
                f"horizon.layer={horizon_cfg.layer} is out of range for n_layers={config.n_layers}"
            )
        self.horizon_layer_idx = int(idx)
        # Build under a forked RNG: enabling the feature must not shift the global RNG
        # stream (otherwise the data order changes and A/B runs are not comparable).
        with torch.random.fork_rng(devices=[]):
            self.horizon_head = ESLHead(
                config.d_inner, config.d_model, horizon_cfg.esl_deltas,
                detach_input=horizon_cfg.esl_detach_input,
                freeze_unembedding=horizon_cfg.esl_freeze_unembedding,
            )
        # Zero start for the FiLM pair and the projection; alpha stays at identity so the
        # head has a live gradient path (see the note in `sara/horizon/esl.py`).
        with torch.no_grad():
            self.horizon_head.film_gamma.zero_()
            self.horizon_head.film_beta.zero_()
            self.horizon_head.proj.weight.zero_()
            self.horizon_head.alpha.fill_(1.0)
        self.model.layers[self.horizon_layer_idx].register_forward_pre_hook(
            self._capture_horizon_input, with_kwargs=True
        )

        # ---- ponder cycling: Latent Ponder Cycling ----
        self.ponder_token_id: int | None = None
        if horizon_cfg.ponder_enabled:
            for block in self.model.layers:
                block.mixer.enable_ponder(horizon_cfg.ponder_beta_max)
            ponder_id = horizon_cfg.ponder_token_id
            if ponder_id is None:
                ponder_id = config.vocab_size - 1
            if not 0 <= int(ponder_id) < config.vocab_size:
                raise ValueError(
                    f"ponder_token_id={ponder_id} is outside [0, {config.vocab_size - 1}]; "
                    "the vocabulary is never enlarged"
                )
            self.ponder_token_id = int(ponder_id)
            self.model.ponder_enabled = True

    def _capture_horizon_input(self, module: nn.Module, args: tuple, kwargs: dict) -> None:
        """Forward pre-hook: keep the block input that feeds the horizon read."""
        self._horizon_input = args[0] if args else kwargs.get("x")

    def set_horizon_progress(self, step: int, total_steps: int) -> None:
        """Set the training progress used by the ``lambda_t`` ramp."""
        self.horizon_step = int(step)
        self.horizon_total_steps = int(total_steps)

    def _horizon_ramp(self) -> float:
        cfg = getattr(self.config, "horizon", None)
        if cfg is None or self.horizon_total_steps <= 0:
            return 1.0
        horizon = cfg.ramp_frac * self.horizon_total_steps
        if horizon <= 0:
            return 1.0
        return float(min(1.0, self.horizon_step / horizon))

    def ponder(
        self,
        cache: SaraCache,
        *,
        max_steps: int | None = None,
        entropy_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run the Latent Ponder Cycling inner loop (ponder cycling).

        Extra body passes run on the previous hidden state instead of a token embedding,
        so **no token is emitted** while pondering. The local convolution cache is frozen
        for the whole loop (``freeze_conv=True``) so the last real tokens keep their
        convolution window intact.

        Args:
            cache: Prefilled `SaraCache` (must hold ``ponder_hidden``).
            max_steps: Override for ``horizon.ponder_max_steps``.
            entropy_threshold: Override for ``horizon.ponder_entropy_threshold``.

        Returns:
            Dict with ``logits`` (B, V), ``steps`` used, per-step ``entropy``,
            ``cost`` (``ponder_step_penalty * steps``) and ``stopped_early``.

        Raises:
            RuntimeError: If Latent Ponder Cycling is not enabled.
            ValueError: If the cache has no hidden state to continue from.
        """
        horizon_cfg = getattr(self.config, "horizon", None)
        if horizon_cfg is None or not horizon_cfg.ponder_enabled:
            raise RuntimeError("ponder() requires horizon.ponder_enabled=True")

        steps_limit = int(horizon_cfg.ponder_max_steps if max_steps is None else max_steps)
        threshold = float(
            horizon_cfg.ponder_entropy_threshold if entropy_threshold is None else entropy_threshold
        )
        hidden = getattr(cache, "ponder_hidden", None)
        if hidden is None:
            raise ValueError("cache.ponder_hidden is empty; run a prefill forward first")

        vocab = self.config.vocab_size
        log_v = float(torch.log(torch.tensor(float(vocab))))
        entropies: list[float] = []
        logits = hidden.new_zeros((hidden.shape[0], vocab))

        for _ in range(max(steps_limit, 1)):
            h = hidden
            for idx, block in enumerate(self.model.layers):
                y, new_state = block(
                    h.unsqueeze(1),
                    state=cache[idx],
                    return_state=True,
                    use_step_for_single_token=True,
                    freeze_conv=True,          # conv window stays at the last real token
                )
                cache[idx] = new_state
                h = y[:, -1, :]
            h = self.model.norm(h)
            logits = self.lm_head(h)
            with torch.no_grad():
                probs = torch.softmax(logits.float(), dim=-1)
                entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
                normalised = float((entropy / log_v).mean().item())
            entropies.append(normalised)
            hidden = h
            if normalised < threshold:
                break

        cache.ponder_hidden = hidden
        steps_used = len(entropies)
        return {
            "logits": logits,
            "steps": steps_used,
            "entropy": entropies,
            "cost": horizon_cfg.ponder_step_penalty * steps_used,
            "stopped_early": entropies[-1] < threshold if entropies else False,
        }

    def get_input_embeddings(self) -> nn.Embedding:
        """Return input token embeddings."""
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        """Set input token embeddings."""
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Linear:
        """Return the language modeling output head (`lm_head`)."""
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        """Set the language modeling output head (`lm_head`)."""
        self.lm_head = new_embeddings

    def init_cache(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> SaraCache:
        """Allocate a zero-initialized `SaraCache`."""
        return self.model.init_cache(batch_size=batch_size, device=device, dtype=dtype)

    def step(
        self,
        input_ids: torch.LongTensor,
        cache: SaraCache | None = None,
    ) -> tuple[torch.Tensor, SaraCache]:
        """Run a single-token recurrent decoding step returning `(logits_t, cache)`.

        Args:
            input_ids: Single-step token IDs of shape `(B, 1)` or `(B,)`.
            cache: Optional `SaraCache` from prefill or previous step.

        Returns:
            Tuple `(logits_t, cache)` where `logits_t` has shape `(B, 1, vocab_size)`
            if `input_ids` is 2D, or `(B, vocab_size)` if 1D.
        """
        is_1d = input_ids.ndim == 1
        hidden_t, cache = self.model.step(input_ids=input_ids, cache=cache)
        logits_t = self.lm_head(hidden_t)  # (B, 1, vocab_size)
        if is_1d:
            return logits_t[:, 0, :], cache
        return logits_t, cache

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: SaraCache | None = None,
        cache: SaraCache | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = True,
        is_first_iteration: bool | None = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare inputs for Hugging Face `GenerationMixin.generate()`.

        Validates that `attention_mask` does not use left-padding, initializes
        `SaraCache` on the first iteration when `use_cache=True`, and slices
        `input_ids` to the last token `input_ids[:, -1:]` once the cache is populated.
        """
        validate_no_left_padding(attention_mask)

        active_cache = cache if cache is not None else past_key_values
        if use_cache:
            if active_cache is None:
                bsz = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
                active_cache = self.init_cache(
                    batch_size=bsz,
                    device=self.device,
                    dtype=self.dtype,
                )
            elif active_cache.seen_tokens > 0 and not is_first_iteration:
                # Cache already contains context; feed only the newest token
                input_ids = input_ids[:, -1:].contiguous()
                attention_mask = None

        model_inputs: dict[str, Any] = {
            "input_ids": input_ids if (inputs_embeds is None or not is_first_iteration) else None,
            "inputs_embeds": inputs_embeds if (inputs_embeds is not None and is_first_iteration) else None,
            "past_key_values": active_cache,
            "use_cache": use_cache,
            "attention_mask": attention_mask,
        }
        return model_inputs

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        cache: SaraCache | None = None,
        past_key_values: SaraCache | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        capture_anchor: bool | None = None,
        **kwargs: Any,
    ) -> SaraCausalLMOutput | tuple[Any, ...]:
        """Forward pass of `SaraForCausalLM`.

        Args:
            input_ids: Token IDs of shape `(B, L)`.
            attention_mask: Optional right-padded mask of shape `(B, L)`.
            inputs_embeds: Optional embeddings of shape `(B, L, D_model)`.
            labels: Optional next-token target IDs of shape `(B, L)`. Shifted
                internally (`logits[:, :-1]` predicts `labels[:, 1:]`) with
                `ignore_index=-100`.
            cache: Optional `SaraCache`.
            past_key_values: Alias for `cache`.
            use_cache: Whether to return the updated `SaraCache`.
            output_hidden_states: Whether to return per-layer hidden states.
            return_dict: Whether to return a `SaraCausalLMOutput`.
            logits_to_keep: If `> 0` (and `labels is None`), only compute logits
                for the last `logits_to_keep` positions.

        Returns:
            `SaraCausalLMOutput` with `loss`, `logits`, `cache`, `past_key_values`,
            and `hidden_states`.
        """
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        if self.horizon_head is not None:
            self._horizon_input = None

        # A fresh prompt (or an explicit re-capture) must be evaluated *without* the old
        # anchor, otherwise the state we capture next is already biased by it.
        if self.ponder_token_id is not None:
            incoming = cache if cache is not None else past_key_values
            stale = (
                capture_anchor is True
                or incoming is None
                or all(a is None for a in getattr(incoming, "prompt_anchor", [None]))
            )
            if stale:
                for block in self.model.layers:
                    block.mixer.set_prompt_anchor(None)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache=cache,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            capture_anchor=capture_anchor,
        )

        hidden_states = outputs.last_hidden_state
        assert hidden_states is not None

        if labels is None and isinstance(logits_to_keep, int) and logits_to_keep > 0:
            hidden_for_logits = hidden_states[:, -logits_to_keep:, :]
        elif labels is None and isinstance(logits_to_keep, torch.Tensor):
            hidden_for_logits = hidden_states[:, logits_to_keep, :]
        else:
            hidden_for_logits = hidden_states

        logits = self.lm_head(hidden_for_logits)

        loss: torch.Tensor | None = None
        if labels is not None:
            # Standard causal LM shift: token t predicts token t + 1
            if logits.shape[1] > 1:
                shift_logits = logits[:, :-1, :].contiguous().float()
                shift_labels = labels[:, 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, self.config.vocab_size),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            else:
                loss = logits.new_zeros((), dtype=torch.float32, requires_grad=True)

        loss_lm = loss
        horizon_stats: dict[str, Any] | None = None
        if (
            self.horizon_head is not None
            and labels is not None
            and self._horizon_input is not None
            and loss is not None
        ):
            horizon_cfg = self.config.horizon
            mixer = self.model.layers[self.horizon_layer_idx].mixer
            reads, gate = mixer.horizon_reads(
                self._horizon_input,
                horizon_cfg.esl_deltas,
                grad_scale_rho=horizon_cfg.esl_grad_scale,
                decay=horizon_cfg.esl_decay,
                chunk_size=horizon_cfg.chunk_size or self.config.chunk_size,
            )
            hidden_by_delta = self.horizon_head(reads)
            if horizon_cfg.esl_freeze_unembedding:
                # Auxiliary probe: reuse the vocabulary matrix as a frozen readout so the
                # ESL loss cannot move the head that produces the main t+1 logits.
                weight = self.lm_head.weight.detach()
                logits_by_delta = {
                    d: torch.nn.functional.linear(h, weight)
                    for d, h in hidden_by_delta.items()
                }
            else:
                logits_by_delta = {d: self.lm_head(h) for d, h in hidden_by_delta.items()}
            lambda_t, lambda_stats = compute_lambda_t(
                logits,
                gate,
                lambda_max=horizon_cfg.lambda_max,
                kappa=horizon_cfg.kappa,
                eps=horizon_cfg.eps,
                ramp=self._horizon_ramp(),
            )
            loss_esl, per_delta = esl_loss(logits_by_delta, labels, lambda_t)
            loss = loss + loss_esl

            # Teacher-forced horizon accuracy (diagnostic only, never in the loss).
            acc_by_delta: dict[str, float] = {}
            with torch.no_grad():
                seq = labels.shape[1]
                for delta, z in logits_by_delta.items():
                    if delta >= seq:
                        continue
                    target = labels[:, delta:]
                    mask = target != -100
                    if not bool(mask.any()):
                        continue
                    pred = z[:, : seq - delta, :].argmax(dim=-1)
                    acc_by_delta[str(delta)] = float(
                        ((pred == target) & mask).sum().item() / mask.sum().item()
                    )
            horizon_stats = {
                "loss_lm": float(loss_lm.detach().float().item()),
                "loss_esl": float(loss_esl.detach().float().item()),
                "lambda_mean": float(lambda_stats["lambda_mean"].item()),
                "entropy_mean": float(lambda_stats["entropy_mean"].item()),
                "gate_mean": float(lambda_stats["gate_mean"].item()),
                "ramp": self._horizon_ramp(),
                "ce_by_delta": {k: float(v.detach().item()) for k, v in per_delta.items()},
                "acc_by_delta": acc_by_delta,
            }

        if not return_dict:
            out_tuple = (logits, outputs.cache, outputs.hidden_states)
            out_tuple = tuple(v for v in out_tuple if v is not None)
            return ((loss,) + out_tuple) if loss is not None else out_tuple

        return SaraCausalLMOutput(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            past_key_values=outputs.cache,
            hidden_states=outputs.hidden_states,
            horizon=horizon_stats,
        )


# Register SARA with Hugging Face Auto classes
AutoConfig.register("sara", SaraLMConfig, exist_ok=True)
AutoModel.register(SaraLMConfig, SaraModel, exist_ok=True)
AutoModelForCausalLM.register(SaraLMConfig, SaraForCausalLM, exist_ok=True)
