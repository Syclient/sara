"""Extensible evaluation registry and evaluation routines for SARA."""

from __future__ import annotations

import math
from typing import Any, Callable, Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sara.data.dataset import TaskDataset, collate_right_padded


@runtime_checkable
class EvaluatorProtocol(Protocol):
    """Protocol for SARA evaluation routines."""

    def __call__(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        device: torch.device,
        autocast_context: Any = None,
    ) -> dict[str, float]:
        """Run evaluation and return metric dictionary."""
        ...


_EVALUATOR_REGISTRY: dict[str, Callable[..., dict[str, float]]] = {}


def register_evaluator(name: str) -> Callable[[Callable[..., dict[str, float]]], Callable[..., dict[str, float]]]:
    """Decorator to register a custom evaluation routine."""

    def decorator(fn: Callable[..., dict[str, float]]) -> Callable[..., dict[str, float]]:
        _EVALUATOR_REGISTRY[name] = fn
        return fn

    return decorator


def get_evaluator(name: str) -> Callable[..., dict[str, float]]:
    """Look up an evaluator from the registry."""
    if name not in _EVALUATOR_REGISTRY:
        raise KeyError(
            f"Evaluator '{name}' not found. Available: {sorted(_EVALUATOR_REGISTRY.keys())}"
        )
    return _EVALUATOR_REGISTRY[name]


@register_evaluator("perplexity")
@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    autocast_context: Any = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Compute validation cross-entropy loss and perplexity.

    Tokens with `labels == -100` are excluded from the loss calculation.
    Perplexity is computed as `exp(total_weighted_loss / total_tokens)`.

    Args:
        model: Model to evaluate (`SaraForCausalLM`).
        data_loader: DataLoader yielding batches with `'input_ids'`, `'labels'`.
        device: Evaluation target device.
        autocast_context: Optional autocast context manager (`torch.autocast`).
        max_batches: Optional ceiling on evaluation batches.

    Returns:
        Dictionary `{'eval_loss': float, 'eval_perplexity': float, 'eval_tokens': float}`.
    """
    model.eval()
    total_loss_sum = 0.0
    total_token_count = 0
    batch_count = 0

    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device, non_blocking=True)

        if autocast_context is not None:
            with autocast_context:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
        else:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )

        logits = outputs.logits  # (B, L, V)
        # Shift: logits[:, :-1] predicts labels[:, 1:]
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()

        valid_mask = shift_labels != -100
        n_valid = int(valid_mask.sum().item())
        if n_valid > 0:
            sum_loss = loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).item()
            total_loss_sum += sum_loss
            total_token_count += n_valid

        batch_count += 1
        if max_batches is not None and batch_count >= max_batches:
            break

    if total_token_count == 0:
        return {
            "eval_loss": float("nan"),
            "eval_perplexity": float("nan"),
            "eval_tokens": 0.0,
        }

    mean_loss = total_loss_sum / total_token_count
    try:
        ppl = math.exp(min(mean_loss, 100.0))
    except OverflowError:
        ppl = float("inf")

    return {
        "eval_loss": float(mean_loss),
        "eval_perplexity": float(ppl),
        "eval_tokens": float(total_token_count),
    }
