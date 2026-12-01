"""Configuration for the SARA-HORIZON extension (all features OFF by default)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class HorizonConfig:
    """Multi-horizon ESL supervision settings.

    The extension is inert while ``enabled=False``: the model's forward pass does not
    touch any new module, so a given seed produces bit-identical losses.

    Attributes:
        enabled: Master switch. ``False`` (default) reproduces the sealed model.
        esl_deltas: Horizon offsets ``Delta`` to supervise (token ``t+Delta`` predicted
            from the episodic state at ``t``). Default ``(2, 3, 4)``.
        esl_grad_scale: Gradient multiplier ``rho`` for everything the ESL loss sends
            back into the backbone (forward is the identity). Default ``0.3``.
        esl_decay: ``"full"`` applies ``Lambda^Delta`` (query-time decays) in addition to
            the query rotation; ``"none"`` applies the rotation only.
        lambda_max: Upper bound of the per-token ESL weight ``lambda_t``.
        kappa: Sharpness of the entropy term in ``lambda_t``.
        eps: Floor of the ``lambda_t`` bracket (keeps a minimum weight).
        ramp_frac: Fraction of training over which ``lambda_t`` ramps from 0 to 1.
        esl_detach_input: Detach the read that enters the head, so the ESL loss trains
            *only* the head and can never disturb the main t+1 prediction (izolasyon sözleşmesi).
            When ``False`` the read reaches the backbone with ``esl_grad_scale``.
        esl_freeze_unembedding: Use the model's (tied) unembedding as a *frozen* readout
            for the ESL logits, so the auxiliary objective cannot move the vocabulary
            matrix that produces the main t+1 prediction. ``False`` restores the shared,
            trainable head.
        ponder_enabled: Enable Latent Ponder Cycling (ponder cycling). Requires
            ``enabled=True``; the model then accepts a ``<ponder>`` token that triggers
            extra body passes without emitting tokens.
        ponder_token_id: Token id that triggers the ponder loop. ``None`` -> ``vocab_size - 1``
            (an existing special slot; the vocabulary is **not** enlarged).
        ponder_max_steps: Maximum extra body passes per ponder trigger.
        ponder_entropy_threshold: Stop early when the normalised entropy of the current
            prediction falls below this value.
        ponder_step_penalty: Cost added per ponder step (training regulariser).
        ponder_beta_max: Upper bound of the per-head anchor gate ``beta`` (starts at 0).
        layer: Index of the block whose episodic mixer feeds the ESL head (``-1`` = last).
        chunk_size: Chunk length used by the horizon read (must divide the training
            chunking; defaults to ``None`` -> reuse ``SaraConfig.chunk_size``).
    """

    enabled: bool = False
    esl_deltas: tuple[int, ...] = (2, 3, 4)
    esl_grad_scale: float = 0.3
    esl_decay: Literal["full", "none"] = "full"
    lambda_max: float = 0.2
    kappa: float = 4.0
    eps: float = 0.05
    ramp_frac: float = 0.1
    esl_detach_input: bool = True
    esl_freeze_unembedding: bool = True
    ponder_enabled: bool = False
    ponder_token_id: int | None = None
    ponder_max_steps: int = 8
    ponder_entropy_threshold: float = 0.25
    ponder_step_penalty: float = 0.01
    ponder_beta_max: float = 1.0
    layer: int = -1
    chunk_size: int | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the configuration and normalise the delta tuple."""
        self.esl_deltas = tuple(int(d) for d in self.esl_deltas)
        if not self.esl_deltas:
            raise ValueError("esl_deltas must contain at least one horizon")
        if any(d < 1 for d in self.esl_deltas):
            raise ValueError(f"esl_deltas must all be >= 1, got {self.esl_deltas}")
        if len(set(self.esl_deltas)) != len(self.esl_deltas):
            raise ValueError(f"esl_deltas contains duplicates: {self.esl_deltas}")
        if self.esl_decay not in ("full", "none"):
            raise ValueError(f"esl_decay must be 'full' or 'none', got {self.esl_decay!r}")
        if not 0.0 <= self.esl_grad_scale <= 1.0:
            raise ValueError(f"esl_grad_scale must be in [0, 1], got {self.esl_grad_scale}")
        if self.lambda_max < 0.0:
            raise ValueError(f"lambda_max must be >= 0, got {self.lambda_max}")
        if not 0.0 <= self.eps <= 1.0:
            raise ValueError(f"eps must be in [0, 1], got {self.eps}")
        if not 0.0 <= self.ramp_frac <= 1.0:
            raise ValueError(f"ramp_frac must be in [0, 1], got {self.ramp_frac}")
        if self.kappa < 0.0:
            raise ValueError(f"kappa must be >= 0, got {self.kappa}")
        if self.chunk_size is not None and int(self.chunk_size) < 1:
            raise ValueError(f"chunk_size must be >= 1 or None, got {self.chunk_size}")
        if self.ponder_max_steps < 1:
            raise ValueError(f"ponder_max_steps must be >= 1, got {self.ponder_max_steps}")
        if not 0.0 <= self.ponder_entropy_threshold <= 1.0:
            raise ValueError(
                f"ponder_entropy_threshold must be in [0, 1], got {self.ponder_entropy_threshold}"
            )
        if self.ponder_step_penalty < 0.0:
            raise ValueError(f"ponder_step_penalty must be >= 0, got {self.ponder_step_penalty}")
        if self.ponder_beta_max < 0.0:
            raise ValueError(f"ponder_beta_max must be >= 0, got {self.ponder_beta_max}")
        if self.ponder_token_id is not None and int(self.ponder_token_id) < 0:
            raise ValueError(f"ponder_token_id must be >= 0 or None, got {self.ponder_token_id}")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "enabled": self.enabled,
            "esl_deltas": list(self.esl_deltas),
            "esl_grad_scale": self.esl_grad_scale,
            "esl_decay": self.esl_decay,
            "lambda_max": self.lambda_max,
            "kappa": self.kappa,
            "eps": self.eps,
            "ramp_frac": self.ramp_frac,
            "esl_detach_input": self.esl_detach_input,
            "esl_freeze_unembedding": self.esl_freeze_unembedding,
            "ponder_enabled": self.ponder_enabled,
            "ponder_token_id": self.ponder_token_id,
            "ponder_max_steps": self.ponder_max_steps,
            "ponder_entropy_threshold": self.ponder_entropy_threshold,
            "ponder_step_penalty": self.ponder_step_penalty,
            "ponder_beta_max": self.ponder_beta_max,
            "layer": self.layer,
            "chunk_size": self.chunk_size,
            **self.extras,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | "HorizonConfig" | None) -> "HorizonConfig":
        """Build a config from a dict (or pass a config through unchanged)."""
        if data is None:
            return cls()
        if isinstance(data, HorizonConfig):
            return data
        known = {
            "enabled", "esl_deltas", "esl_grad_scale", "esl_decay", "lambda_max",
            "kappa", "eps", "ramp_frac", "esl_detach_input",
            "esl_freeze_unembedding", "ponder_enabled", "ponder_token_id",
            "ponder_max_steps", "ponder_entropy_threshold", "ponder_step_penalty",
            "ponder_beta_max", "layer", "chunk_size",
        }
        payload = {k: v for k, v in data.items() if k in known}
        extras = {k: v for k, v in data.items() if k not in known}
        return cls(**payload, extras=extras)
