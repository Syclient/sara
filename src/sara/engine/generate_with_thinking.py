"""Inference thinking engine entry point for SaraConnectome and SaraBrainForCausalLM."""

from __future__ import annotations

from typing import Any, Optional, Union

import torch

from sara.connectome import SaraConnectome
from sara.core.modeling_sara import SaraBrainForCausalLM

sample_next_token = SaraBrainForCausalLM._sample_next_token


@torch.no_grad()
def generate_with_thinking(
    model: Union[SaraConnectome, SaraBrainForCausalLM],
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_p: float = 0.9,
    eos_token_id: int = 2,
    enable_rollback: bool = True,
    connectome: Optional[SaraConnectome] = None,
    sleep_every_tokens: int = 0,
) -> dict[str, Any]:
    """Generate tokens autoregressively with O(1) state and dynamic PrefrontalThinkingLoop.

    Accepts either a :class:`SaraConnectome` instance directly or a
    :class:`SaraBrainForCausalLM` core model (optionally paired with ``connectome``).
    """
    if isinstance(model, SaraConnectome):
        return model.generate_with_thinking(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
            enable_rollback=enable_rollback,
            sleep_every_tokens=sleep_every_tokens,
        )
    if isinstance(model, SaraBrainForCausalLM):
        return model.generate_with_thinking(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
            enable_rollback=enable_rollback,
            connectome=connectome,
            sleep_every_tokens=sleep_every_tokens,
        )
    raise TypeError(
        f"Expected SaraConnectome or SaraBrainForCausalLM, got {type(model).__name__}"
    )


__all__ = [
    "generate_with_thinking",
    "sample_next_token",
]
