"""SARA Trainer: clean, resumable, GPU-ready PyTorch training loop."""

from __future__ import annotations

from contextlib import nullcontext
import fnmatch
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from sara.configuration_sara import SaraLMConfig
from sara.data.dataset import PackedDataset, PadPerDocDataset, TaskDataset, collate_right_padded
from sara.modeling_sara import SaraForCausalLM
from sara.train.config import TrainConfig
from sara.train.evaluator import evaluate_perplexity, get_evaluator


def create_param_groups(
    model: nn.Module,
    weight_decay: float = 0.1,
    lr_mult: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups according to the design notes.1 and 9.2.

    Rules:
      - `weight_decay = 0.0` for:
          (a) every 1-D parameter (`ndim <= 1`, biases, vectors),
          (b) all RMSNorm weights (`mixer_norm`, `mlp_norm`, `out_norm`, `norm`),
          (c) Cayley rotation generators (`cayley_m_*`), decay biases (`bias_alpha_*`),
              gate bias (`bias_g_e`), skip connection (`d_skip`),
          (d) token embeddings (`embed_tokens.weight`, tied `lm_head.weight`).
      - Decay applied only to 2-D linear projection and MLP matrices.
      - Per-group LR multiplier determined by pattern matching against `lr_mult`.
      - Every parameter belongs to exactly one group.
    """
    lr_mult = lr_mult or {}

    def get_multiplier(name: str) -> float:
        for pattern, mult in lr_mult.items():
            if fnmatch.fnmatch(name, pattern) or pattern in name:
                return float(mult)
        return 1.0

    groups_map: dict[tuple[bool, float], list[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_no_decay = False

        # (a) Every 1-D or scalar parameter
        if param.ndim <= 1:
            is_no_decay = True

        # (b) All RMSNorm weights
        norm_indicators = ("norm.weight", "mixer_norm.weight", "mlp_norm.weight", "out_norm.weight")
        if any(name.endswith(ind) or ind in name for ind in norm_indicators):
            is_no_decay = True

        # (c) Special SSM parameters
        ssm_special = ("cayley_m_w", "cayley_m_e", "bias_alpha_w", "bias_alpha_e", "bias_g_e", "d_skip")
        if any(ind in name for ind in ssm_special):
            is_no_decay = True

        # (d) Embeddings and tied lm_head
        if "embed_tokens.weight" in name or name.endswith("lm_head.weight"):
            is_no_decay = True

        multiplier = get_multiplier(name)
        key = (not is_no_decay, multiplier)
        if key not in groups_map:
            groups_map[key] = []
        groups_map[key].append(param)

    param_groups: list[dict[str, Any]] = []
    for (has_decay, mult), params in sorted(groups_map.items()):
        param_groups.append(
            {
                "params": params,
                "weight_decay": float(weight_decay if has_decay else 0.0),
                "lr_mult": float(mult),
            }
        )
    return param_groups


def compute_scheduled_lr(
    step: int,
    base_lr: float,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float,
) -> float:
    """Compute learning rate using linear warmup and cosine decay."""
    if step < warmup_steps:
        return base_lr * float(step) / float(max(1, warmup_steps))
    if step >= max_steps:
        return base_lr * min_lr_ratio

    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)


class Trainer:
    """SARA training orchestrator supporting single-device and DDP (Gloo/NCCL)."""

    def __init__(
        self,
        config: TrainConfig,
        model: SaraForCausalLM | None = None,
        train_dataset: Dataset | None = None,
        val_dataset: Dataset | None = None,
    ) -> None:
        """Initialize the SARA Trainer."""
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._init_distributed()
        self._set_seed(self.config.seed + self.rank)

        # Device & precision setup
        self.device = self._resolve_device(self.config.device)
        self.autocast_context = self._setup_autocast(self.config.precision)

        # Model initialization
        if model is not None:
            self.model = model
        else:
            self.model = self._build_model()
        self.model.to(self.device)

        # Optional compilation
        if self.config.torch_compile:
            try:
                self.model = torch.compile(self.model)  # type: ignore[assignment]
            except Exception as e:
                if self.is_main:
                    print(f"[Trainer] torch.compile failed ({e}); proceeding uncompiled.")

        # DDP wrap if distributed
        if self.is_distributed:
            self.dist_model = DDP(
                self.model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
            )
        else:
            self.dist_model = self.model

        # Parameter groups & Optimizer
        param_groups = create_param_groups(
            self.model,
            weight_decay=self.config.weight_decay,
            lr_mult=self.config.lr_mult,
        )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.config.learning_rate,
            betas=self.config.betas,
            eps=self.config.eps,
        )

        # Datasets & Loaders
        self.train_dataset = train_dataset or self._build_dataset(is_val=False)
        self.val_dataset = val_dataset or (
            self._build_dataset(is_val=True) if self.config.val_data_dir else None
        )

        self.train_loader = self._build_dataloader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,  # Partitioning and epoch shuffling handled inside dataset
        )

        if self.val_dataset is not None:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                collate_fn=collate_right_padded,
            )
        else:
            self.val_loader = None

        # State tracking
        self.step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.tokens_seen = 0
        self.consecutive_nan_skips = 0
        self.total_nan_skips = 0
        self.best_eval_loss = float("inf")

        self.jsonl_path = self.output_dir / "train_metrics.jsonl"
        self._init_wandb()

        if self.config.resume_from is not None:
            self.load_checkpoint(self.config.resume_from)

    def _init_distributed(self) -> None:
        """Initialize distributed environment if launched via torchrun."""
        if dist.is_available() and dist.is_initialized():
            self.is_distributed = True
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        else:
            self.is_distributed = False
            self.rank = 0
            self.world_size = 1
            self.local_rank = 0
        self.is_main = self.rank == 0

    def _set_seed(self, seed: int) -> None:
        """Set random seeds for reproducibility."""
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _resolve_device(self, requested: str) -> torch.device:
        """Resolve torch device."""
        if requested == "cuda" and not torch.cuda.is_available():
            if self.is_main:
                print("[Trainer] CUDA requested but unavailable. Falling back to CPU.")
            return torch.device("cpu")
        if requested == "cuda" and self.is_distributed:
            return torch.device(f"cuda:{self.local_rank}")
        return torch.device(requested)

    def _setup_autocast(self, precision: str) -> Any:
        """Create autocast context for mixed precision."""
        if precision == "bf16":
            if self.device.type == "cuda":
                return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
        elif precision == "fp16":
            if self.device.type == "cuda":
                return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _build_model(self) -> SaraForCausalLM:
        """Build `SaraForCausalLM` from preset or config file."""
        if self.config.model_config_path:
            cfg = SaraLMConfig.from_json_file(self.config.model_config_path)
        elif self.config.model_preset:
            cfg = SaraLMConfig.from_preset(self.config.model_preset)
        else:
            cfg = SaraLMConfig.from_preset("asm01_tiny")

        for k, v in self.config.override_model_config.items():
            setattr(cfg, k, v)
        return SaraForCausalLM(cfg)

    def _build_dataset(self, is_val: bool = False) -> Dataset:
        """Build PackedDataset or PadPerDocDataset from shards."""
        target_dir = self.config.val_data_dir if is_val else self.config.data_dir
        if target_dir is None:
            raise ValueError(f"data_dir must be specified (is_val={is_val}).")

        if self.config.dataset_mode == "pad_per_doc":
            return PadPerDocDataset(
                data_dir=target_dir,
                seq_len=self.config.seq_len,
                seed=self.config.seed,
                rank=self.rank,
                world_size=self.world_size,
                shuffle=not is_val,
            )
        return PackedDataset(
            data_dir=target_dir,
            seq_len=self.config.seq_len,
            seed=self.config.seed,
            rank=self.rank,
            world_size=self.world_size,
            random_offset=not is_val,
        )

    def _build_dataloader(self, dataset: Dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
        """Create DataLoader with right-padding collate."""
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_right_padded,
            drop_last=True,
        )

    def _init_wandb(self) -> None:
        """Optionally initialize Weights & Biases (disabled by default)."""
        if self.config.use_wandb and self.is_main:
            try:
                import wandb  # type: ignore[import-not-found]

                wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.wandb_run_name,
                    config=self.config.to_dict(),
                )
            except Exception as e:
                print(f"[Trainer] Wandb initialization skipped: {e}")

    def update_learning_rate(self) -> float:
        """Update optimizer param groups with warmup + cosine decay."""
        base_lr = compute_scheduled_lr(
            step=self.step,
            base_lr=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            max_steps=self.config.max_steps,
            min_lr_ratio=self.config.min_lr_ratio,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = base_lr * group.get("lr_mult", 1.0)
        return base_lr

    def get_raw_model(self) -> SaraForCausalLM:
        """Retrieve unwrapped model instance."""
        if isinstance(self.dist_model, DDP):
            return self.dist_model.module  # type: ignore[no-any-return]
        return self.model

    @torch.no_grad()
    def inspect_state_metrics(self) -> dict[str, float]:
        """Compute per-layer working/episodic state metrics and episodic gate means."""
        metrics: dict[str, float] = {}
        raw = self.get_raw_model()
        for idx, block in enumerate(raw.model.layers):
            mixer = block.mixer
            # Cayley rotation spectral sanity
            r_w, r_e = mixer.get_orthogonal_blocks()
            diff_w = (r_w.transpose(-1, -2) @ r_w - torch.eye(mixer.config.k, device=r_w.device)).norm()
            metrics[f"layer_{idx}/r_w_ortho_err"] = float(diff_w.item())
            metrics[f"layer_{idx}/bias_g_e_mean"] = float(mixer.bias_g_e.mean().item())
            metrics[f"layer_{idx}/bias_alpha_w_mean"] = float(mixer.bias_alpha_w.mean().item())
            metrics[f"layer_{idx}/bias_alpha_e_mean"] = float(mixer.bias_alpha_e.mean().item())
        return metrics

    def train_step(self, batch: dict[str, torch.Tensor]) -> tuple[float | None, float]:
        """Execute one forward, backward, gradient clipping and optimizer step."""
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        labels = batch["labels"].to(self.device, non_blocking=True)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device, non_blocking=True)

        with self.autocast_context:
            outputs = self.dist_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            raw_loss = outputs.loss
            loss = raw_loss / self.config.grad_accum_steps

        # NaN / Inf Loss check
        if not torch.isfinite(loss):
            return None, 0.0

        loss.backward()

        grad_norm = 0.0
        # If reached gradient accumulation boundary, clip and step
        if (self._micro_step + 1) % self.config.grad_accum_steps == 0:
            grad_norm = float(
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip).item()
            )
            if not math.isfinite(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                return None, 0.0

            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

        return float(raw_loss.item()), grad_norm

    def train(self) -> None:
        """Run the main training loop."""
        raw_model = self.get_raw_model()
        self.model.train()
        self._micro_step = 0
        data_iter = iter(self.train_loader)

        # If resumed, advance iterator to saved position
        if self.batch_in_epoch > 0:
            for _ in range(self.batch_in_epoch):
                try:
                    next(data_iter)
                except StopIteration:
                    break

        t_start = time.perf_counter()
        t_last_log = t_start
        tokens_last_log = 0

        target_max_steps = (
            min(self.config.max_steps, self.config.stop_at_step)
            if self.config.stop_at_step is not None
            else self.config.max_steps
        )

        if self.is_main:
            print(
                f"[Trainer] Starting training on {self.device} (ranks={self.world_size}): "
                f"preset={self.config.model_preset}, max_steps={self.config.max_steps}, "
                f"batch_size={self.config.batch_size}, accum={self.config.grad_accum_steps}"
            )

        while self.step < target_max_steps:
            # Refresh iterator on epoch rollover
            try:
                batch = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                if hasattr(self.train_dataset, "set_epoch"):
                    self.train_dataset.set_epoch(self.epoch)
                self.train_loader = self._build_dataloader(
                    self.train_dataset,
                    batch_size=self.config.batch_size,
                    shuffle=False,
                )
                data_iter = iter(self.train_loader)
                batch = next(data_iter)
                self.batch_in_epoch = 1

            cur_lr = self.update_learning_rate()

            loss_val, grad_norm = self.train_step(batch)
            self._micro_step += 1

            # Check for NaN skips
            if loss_val is None:
                self.consecutive_nan_skips += 1
                self.total_nan_skips += 1
                if self.is_main:
                    print(
                        f"[Trainer] WARNING: Non-finite loss/grad at step {self.step}. "
                        f"Consecutive skips: {self.consecutive_nan_skips}/{self.config.max_consecutive_nan_skips}"
                    )
                if self.consecutive_nan_skips >= self.config.max_consecutive_nan_skips:
                    raise RuntimeError(
                        f"Aborting training: exceeded max_consecutive_nan_skips="
                        f"{self.config.max_consecutive_nan_skips} at step {self.step}."
                    )
                continue

            self.consecutive_nan_skips = 0

            # Count valid tokens seen
            batch_tokens = int(batch["input_ids"].numel()) * self.world_size
            self.tokens_seen += batch_tokens
            tokens_last_log += batch_tokens

            if self._micro_step % self.config.grad_accum_steps == 0:
                self.step += 1

                # Periodic Logging
                if self.step % self.config.log_interval == 0 and self.is_main:
                    now = time.perf_counter()
                    dt = max(1e-6, now - t_last_log)
                    tok_per_sec = float(tokens_last_log / dt)
                    t_last_log = now
                    tokens_last_log = 0

                    metrics = {
                        "step": self.step,
                        "epoch": self.epoch,
                        "train_loss": loss_val,
                        "lr": cur_lr,
                        "grad_norm": grad_norm,
                        "tokens_per_sec": tok_per_sec,
                        "total_tokens": self.tokens_seen,
                        "total_nan_skips": self.total_nan_skips,
                    }

                    if self.step % self.config.log_state_interval == 0:
                        metrics.update(self.inspect_state_metrics())

                    print(
                        f"Step {self.step:5d}/{self.config.max_steps} | "
                        f"Loss: {loss_val:.4f} | LR: {cur_lr:.2e} | "
                        f"Grad: {grad_norm:.3f} | {tok_per_sec:7.1f} tok/s"
                    )

                    with self.jsonl_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(metrics) + "\n")

                # Periodic Evaluation
                if (
                    self.val_loader is not None
                    and self.step % self.config.eval_interval == 0
                    and self.is_main
                ):
                    eval_res = evaluate_perplexity(
                        self.model,
                        self.val_loader,
                        self.device,
                        autocast_context=self.autocast_context,
                    )
                    eval_loss = eval_res["eval_loss"]
                    eval_ppl = eval_res["eval_perplexity"]
                    print(
                        f"--> [EVAL Step {self.step}] Loss: {eval_loss:.4f} | "
                        f"Perplexity: {eval_ppl:.2f}"
                    )
                    eval_record = {"step": self.step, **eval_res}
                    with (self.output_dir / "eval_metrics.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(eval_record) + "\n")

                    if eval_loss < self.best_eval_loss:
                        self.best_eval_loss = eval_loss
                        self.save_checkpoint("best")

                    self.model.train()

                # Periodic Checkpoint Saving
                if self.step % self.config.save_interval == 0 and self.is_main:
                    self.save_checkpoint(f"step_{self.step:06d}")

        if self.is_main:
            self.save_checkpoint("final")
            print(f"[Trainer] Training finished at step {self.step}. Checkpoints in {self.output_dir}")

    def save_checkpoint(self, tag: str) -> Path:
        """Atomically save checkpoint (model, optimizer, scheduler, step, RNG)."""
        ckpt_dir = self.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_file = ckpt_dir / f"checkpoint_{tag}.pt"
        tmp_file = ckpt_dir / f".tmp_{tag}_{time.time_ns()}.pt"

        raw_model = self.get_raw_model()
        payload = {
            "step": self.step,
            "epoch": self.epoch,
            "batch_in_epoch": self.batch_in_epoch,
            "tokens_seen": self.tokens_seen,
            "best_eval_loss": self.best_eval_loss,
            "config": self.config.to_dict(),
            "model_state": raw_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(payload, tmp_file)
        shutil.move(str(tmp_file), str(final_file))

        # Manage keep_last_k
        if tag.startswith("step_") and self.config.keep_last_k > 0:
            step_ckpts = sorted(ckpt_dir.glob("checkpoint_step_*.pt"))
            if len(step_ckpts) > self.config.keep_last_k:
                for doomed in step_ckpts[: -self.config.keep_last_k]:
                    doomed.unlink(missing_ok=True)

        return final_file

    def load_checkpoint(self, path_or_tag: str | Path) -> None:
        """Resume training state from a checkpoint file."""
        target = Path(path_or_tag)
        if not target.exists():
            candidate = self.output_dir / "checkpoints" / f"checkpoint_{path_or_tag}.pt"
            if candidate.exists():
                target = candidate
            else:
                raise FileNotFoundError(f"Checkpoint not found: {path_or_tag}")

        payload = torch.load(target, map_location=self.device)
        raw_model = self.get_raw_model()
        raw_model.load_state_dict(payload["model_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.step = int(payload.get("step", 0))
        self.epoch = int(payload.get("epoch", 0))
        self.batch_in_epoch = int(payload.get("batch_in_epoch", 0))
        self.tokens_seen = int(payload.get("tokens_seen", 0))
        self.best_eval_loss = float(payload.get("best_eval_loss", float("inf")))

        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        if "cuda_rng" in payload and payload["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["cuda_rng"])

        if self.is_main:
            print(f"[Trainer] Resumed from {target} at step {self.step} (epoch {self.epoch})")
