"""Self-contained autoregressive generation loop using chunkwise prefill + recurrent step()."""

from __future__ import annotations

import torch
import math

import torch.nn.functional as F

from sara.cache import SaraCache
from sara.modeling_sara import SaraForCausalLM, validate_no_left_padding


def _sample_next_token(
    logits: torch.Tensor,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.LongTensor:
    """Select the next token from vocabulary logits `(B, vocab_size)`.

    Args:
        logits: Unnormalized vocabulary logits of shape `(B, vocab_size)`.
        do_sample: If False, uses greedy `argmax`. If True, samples from filtered
            softmax distribution.
        temperature: Softmax temperature (`> 0`).
        top_k: If `> 0`, keep only the `top_k` highest-scoring tokens.
        top_p: If `< 1.0`, nucleus sampling keeping the smallest set of tokens
            with cumulative probability `>= top_p`.
        generator: Optional `torch.Generator` for reproducible sampling.
        ponder: Whether to run the internal ponder loop when the model has it enabled.
            ``None`` follows the model configuration. When active, the loop runs once
            before the first emitted token if the prefill entropy is above the threshold,
            and again whenever the sampled token is the designated ``<ponder>`` id (that
            id is never emitted).

    Returns:
        Selected token IDs of shape `(B, 1)`.
    """
    if not do_sample or temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")

    scaled_logits = logits.float() / temperature

    if top_k > 0:
        k = min(top_k, scaled_logits.shape[-1])
        topk_vals, _ = torch.topk(scaled_logits, k, dim=-1)
        min_topk = topk_vals[:, -1].unsqueeze(-1)
        scaled_logits = torch.where(
            scaled_logits < min_topk,
            torch.full_like(scaled_logits, -torch.inf),
            scaled_logits,
        )

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            scaled_logits, descending=True, dim=-1
        )
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Mask tokens where cumulative probability prior to this token exceeds top_p
        sorted_mask = (cumulative_probs - sorted_probs) >= top_p
        sorted_logits = sorted_logits.masked_fill(sorted_mask, -torch.inf)
        scaled_logits = torch.zeros_like(scaled_logits).scatter(
            dim=-1, index=sorted_indices, src=sorted_logits
        )

    probs = F.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: SaraForCausalLM,
    input_ids: torch.LongTensor,
    max_new_tokens: int = 20,
    attention_mask: torch.Tensor | None = None,
    cache: SaraCache | None = None,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
    return_cache: bool = False,
    generator: torch.Generator | None = None,
    ponder: bool | None = None,
) -> torch.LongTensor | tuple[torch.LongTensor, SaraCache]:
    """Generate tokens autoregressively using chunkwise prefill followed by recurrent `step()`.

    Args:
        model: `SaraForCausalLM` instance.
        input_ids: Prompt token IDs of shape `(B, L_prompt)`.
        max_new_tokens: Number of new tokens to generate (`>= 0`).
        attention_mask: Optional 2D mask of shape `(B, L_prompt)`. Left-padding is
            rejected with a `ValueError`.
        cache: Optional pre-existing `SaraCache`. If None, initialized fresh.
        do_sample: Whether to use multinomial sampling (`True`) or greedy argmax (`False`).
        temperature: Sampling temperature (`> 0`).
        top_k: Top-k sampling filter (`0` disables).
        top_p: Nucleus (top-p) sampling filter (`1.0` disables).
        eos_token_id: Optional EOS token ID to stop generation early.
        pad_token_id: Optional pad token ID used after EOS for finished batch items.
        return_cache: If True, returns `(sequences, cache)`; else returns `sequences`.
        generator: Optional `torch.Generator` for reproducible sampling.
        ponder: Whether to run the internal ponder loop when the model has it enabled.
            ``None`` follows the model configuration. When active, the loop runs once
            before the first emitted token if the prefill entropy is above the threshold,
            and again whenever the sampled token is the designated ``<ponder>`` id (that
            id is never emitted).

    Returns:
        Generated token sequence of shape `(B, L_prompt + L_gen)` (or tuple
        `(sequences, cache)` when `return_cache=True`).
    """
    validate_no_left_padding(attention_mask)
    if attention_mask is not None and torch.any(attention_mask[:, -1] == 0):
        raise ValueError(
            "Batch contains right-padded sequences of unequal lengths in generate(). "
            "Recurrent state after prefill would include trailing pad positions; "
            "please pass unpadded prompts or batch prompts of equal length."
        )

    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError(
            f"input_ids must be 2D of shape (B, L_prompt >= 1), got {tuple(input_ids.shape)}"
        )

    was_training = model.training
    model.eval()

    try:
        bsz = input_ids.shape[0]
        if pad_token_id is None:
            pad_token_id = (
                model.config.pad_token_id if model.config.pad_token_id is not None else 0
            )

        if max_new_tokens <= 0:
            if cache is None:
                cache = model.init_cache(bsz, device=input_ids.device, dtype=model.dtype)
            return (input_ids, cache) if return_cache else input_ids

        # 1. Chunkwise prefill over the prompt
        prefill_out = model(
            input_ids=input_ids,
            cache=cache,
            use_cache=True,
            return_dict=True,
            logits_to_keep=1,
        )
        active_cache = prefill_out.cache
        assert active_cache is not None
        assert prefill_out.logits is not None

        next_logits = prefill_out.logits[:, -1, :]  # (B, vocab_size)

        ponder_enabled = model.ponder_token_id is not None if ponder is None else bool(ponder)
        ponder_steps = 0

        def _ponder_if_needed(logits: torch.Tensor, forced: bool) -> torch.Tensor:
            """Run the internal loop when asked or when the model is uncertain."""
            nonlocal ponder_steps
            if not ponder_enabled:
                return logits
            cfg = model.config.horizon
            with torch.no_grad():
                probs = torch.softmax(logits.float(), dim=-1)
                entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
                normalised = float((entropy / math.log(logits.shape[-1])).mean())
            if not forced and normalised <= cfg.ponder_entropy_threshold:
                return logits
            result = model.ponder(active_cache, max_steps=cfg.ponder_max_steps)
            ponder_steps += int(result["steps"])
            return result["logits"]

        next_logits = _ponder_if_needed(next_logits, forced=False)
        next_token = _sample_next_token(
            next_logits,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )  # (B, 1)

        unfinished = torch.ones((bsz, 1), dtype=torch.bool, device=input_ids.device)
        if eos_token_id is not None:
            unfinished = unfinished & (next_token != eos_token_id)

        generated = [input_ids, next_token]

        # 2. Recurrent step-by-step decoding for remaining tokens
        for _ in range(max_new_tokens - 1):
            if not torch.any(unfinished):
                break
            if ponder_enabled and model.ponder_token_id is not None:
                # A <ponder> sample triggers an internal thinking loop instead of a token.
                if bool((next_token == model.ponder_token_id).any()):
                    next_logits = _ponder_if_needed(next_logits, forced=True)
                    candidate = _sample_next_token(
                        next_logits,
                        do_sample=do_sample,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        generator=generator,
                    )
                    if eos_token_id is not None:
                        next_token = torch.where(
                            unfinished, candidate, torch.full_like(candidate, pad_token_id)
                        )
                        unfinished = unfinished & (next_token != eos_token_id)
                    else:
                        next_token = candidate
                    generated.append(next_token)
                    continue
            logits_t, active_cache = model.step(next_token, cache=active_cache)
            next_logits = logits_t[:, -1, :]  # (B, vocab_size)
            candidate = _sample_next_token(
                next_logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
            if eos_token_id is not None:
                next_token = torch.where(
                    unfinished, candidate, torch.full_like(candidate, pad_token_id)
                )
                unfinished = unfinished & (next_token != eos_token_id)
            else:
                next_token = candidate

            generated.append(next_token)

        sequences = torch.cat(generated, dim=1)
        if return_cache:
            return sequences, active_cache
        return sequences
    finally:
        if was_training:
            model.train()
