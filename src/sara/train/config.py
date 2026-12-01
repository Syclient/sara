"""Training configuration dataclass (`TrainConfig`) with YAML/JSON parsing and dotted overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal
import yaml


@dataclass
class TrainConfig:
    """Configuration for SARA model training."""

    # Model configuration
    model_preset: str | None = "asm01_tiny"
    model_config_path: str | None = None
    override_model_config: dict[str, Any] = field(default_factory=dict)

    # Data configuration
    data_dir: str | None = None
    val_data_dir: str | None = None
    dataset_mode: Literal["packed", "pad_per_doc"] = "packed"
    seq_len: int = 128
    tokenizer_path: str | None = "byte"
    val_tokens_limit: int | None = 200_000

    # Optimization
    learning_rate: float = 3e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    max_steps: int = 1000
    stop_at_step: int | None = None
    batch_size: int = 4
    grad_accum_steps: int = 1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    lr_mult: dict[str, float] = field(default_factory=dict)

    # Precision & Execution
    device: str = "cpu"
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    torch_compile: bool = False

    # Checkpoints & Evaluation
    output_dir: str = "runs/run_001"
    save_interval: int = 250
    eval_interval: int = 100
    keep_last_k: int = 2
    resume_from: str | None = None

    # Logging & Guards
    log_interval: int = 10
    log_state_interval: int = 50
    max_consecutive_nan_skips: int = 5
    use_wandb: bool = False
    wandb_project: str = "sara-training"
    wandb_run_name: str | None = None

    # Reproducibility
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {self.seq_len}")
        if self.max_consecutive_nan_skips < 1:
            raise ValueError(
                f"max_consecutive_nan_skips must be >= 1, got {self.max_consecutive_nan_skips}"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        """Construct `TrainConfig` from a dictionary."""
        valid_fields = set(cls.__dataclass_fields__.keys())  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "betas" in filtered and isinstance(filtered["betas"], list):
            filtered["betas"] = tuple(filtered["betas"])
        return cls(**filtered)

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        """Load `TrainConfig` from a `.yaml`, `.yml`, or `.json` file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            raw = yaml.safe_load(text) or {}
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        """Convert `TrainConfig` to dictionary."""
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Save `TrainConfig` to a `.yaml` or `.json` file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if target.suffix.lower() == ".json":
            target.write_text(json.dumps(data, indent=2), encoding="utf-8")
        else:
            target.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return target

    def apply_overrides(self, dotted_overrides: Sequence[str]) -> TrainConfig:
        """Apply CLI dotted overrides in `key=value` format (e.g., `learning_rate=1e-3`)."""
        data = self.to_dict()
        for item in dotted_overrides:
            if "=" not in item:
                raise ValueError(f"Expected override in 'key=value' format, got '{item}'")
            key, val_str = item.split("=", 1)
            key = key.strip()
            val_str = val_str.strip()

            # Parse primitive type
            parsed_val: Any
            try:
                parsed_val = json.loads(val_str)
            except Exception:
                if val_str.lower() == "true":
                    parsed_val = True
                elif val_str.lower() == "false":
                    parsed_val = False
                elif val_str.lower() in ("none", "null"):
                    parsed_val = None
                else:
                    parsed_val = val_str

            # Apply nested/dotted assignment
            parts = key.split(".")
            target_dict = data
            for part in parts[:-1]:
                if part not in target_dict or not isinstance(target_dict[part], dict):
                    target_dict[part] = {}
                target_dict = target_dict[part]
            target_dict[parts[-1]] = parsed_val

        return TrainConfig.from_dict(data)
