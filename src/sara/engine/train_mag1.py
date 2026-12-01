"""Training and checkpoint engine for Sara-Brain v1 (350M MAG1)."""

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import sys
from typing import Any, Optional

import torch

from sara.connectome import ConnectomeState, SaraConnectome
from sara.core.config import SaraBrainConfig
from sara.core.modeling_sara import SaraBrainForCausalLM
from sara.core.tokenizer_sara import SaraMathTokenizer


DEFAULT_DRIVE_CKPT_DIR = Path("/content/drive/MyDrive/MAG1/checkpoints")
DEFAULT_LOCAL_CKPT_DIR = Path("./checkpoints")

SYNTHETIC_EQUATIONS: list[str] = [
    "<bos> Soru: Bir cisim v = 12 m/s hizla ve m = 5 kg kutleyle hareket ediyor. Kinetik enerji E_k = \\frac{1}{2} * m * v^2. "
    "<think> E_k = 0.5 * 5 * 144 = 360 J. </think> <ans> 360 J </ans> <eos>",
    "<bos> Soru: F = m * a denkleminde m = 25 kg ve a = 9.81 m/s^2 ise kuvvet nedir? "
    "<think> F = 25 * 9.81 = 245.25 N. </think> <ans> 245.25 N </ans> <eos>",
    "<bos> Soru: E = m * c^2 bagintisinda c \\approx 299792458 m/s olarak alinir. "
    "<think> Enerji kutle esdegerligi c^2 ile carpilir. </think> <ans> E = m * c^2 </ans> <eos>",
    "<bos> Soru: \\int_{0}^{4} x^2 dx integralinin degeri nedir? "
    "<think> \\frac{x^3}{3} sinirlarda 64 / 3 olur. </think> <ans> \\frac{64}{3} </ans> <eos>",
]


def resolve_checkpoint_path(checkpoint_dir: Optional[str | Path] = None) -> Path:
    """Resolve checkpoint path, preferring Google Drive on Colab and falling back locally."""
    if checkpoint_dir is not None:
        base_dir = Path(checkpoint_dir)
    elif Path("/content/drive/MyDrive").exists():
        base_dir = DEFAULT_DRIVE_CKPT_DIR
    else:
        base_dir = DEFAULT_LOCAL_CKPT_DIR
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / "mag1_latest.pt"


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create linear warmup followed by cosine decay learning rate scheduler."""
    def lr_lambda(current_step: int) -> float:
        if max_steps <= 0:
            return 1.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    config: SaraBrainConfig,
    tokenizer_vocab_size: int,
) -> Path:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, SaraConnectome):
        return model.save_connectome_checkpoint(
            ckpt_path=ckpt_path,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            vocab_size=tokenizer_vocab_size,
        )
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": int(step),
        "config": config,
        "vocab_size": int(tokenizer_vocab_size),
    }
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    load_optimizer: bool = True,
    use_connectome: bool = False,
) -> dict[str, Any]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    config: SaraBrainConfig = payload["config"]
    core_model = SaraBrainForCausalLM(config).to(device=device, dtype=dtype)
    if use_connectome or "connectome_state_dict" in payload:
        connectome = SaraConnectome(core=core_model).to(device=device, dtype=dtype)
        connectome.load_core_checkpoint(payload, strict=False, map_location=device)
        model: torch.nn.Module = connectome
    else:
        core_model.load_state_dict(payload["model_state_dict"], strict=True)
        if config.tie_word_embeddings:
            core_model.lm_head.weight = core_model.embed_tokens.weight
        model = core_model

    result: dict[str, Any] = {
        "model": model,
        "config": config,
        "step": int(payload["step"]),
        "vocab_size": int(payload.get("vocab_size", config.vocab_size)),
    }
    if load_optimizer:
        result["optimizer_state_dict"] = payload.get("optimizer_state_dict")
        result["scheduler_state_dict"] = payload.get("scheduler_state_dict")
    return result


def build_dry_run_batches(
    tokenizer: SaraMathTokenizer,
    batch_size: int,
    seq_len: int,
    num_batches: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Build synthetic math/physics token batches for dry-run verification."""
    stream_ids: list[int] = []
    target_len = batch_size * seq_len * max(num_batches, 1) + 16
    idx = 0
    while len(stream_ids) < target_len:
        sample = SYNTHETIC_EQUATIONS[idx % len(SYNTHETIC_EQUATIONS)]
        stream_ids.extend(tokenizer.encode(sample))
        idx += 1

    batches: list[torch.Tensor] = []
    offset = 0
    for _ in range(num_batches):
        chunk = stream_ids[offset:offset + batch_size * seq_len]
        offset += batch_size * seq_len
        tensor = torch.tensor(chunk, dtype=torch.long, device=device).view(batch_size, seq_len)
        batches.append(tensor)
    return batches


def load_text_batches(
    data_path: str | Path,
    tokenizer: SaraMathTokenizer,
    batch_size: int,
    seq_len: int,
    num_batches: int,
    device: torch.device,
) -> list[torch.Tensor]:
    """Load plain-text or JSONL corpus and pack into fixed-length causal LM batches."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Training data path not found: {path}")

    stream_ids: list[int] = []
    target_tokens = batch_size * seq_len * max(num_batches, 1)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stream_ids.extend(tokenizer.encode(line, add_bos=True, add_eos=True))
            if len(stream_ids) >= target_tokens:
                break

    if len(stream_ids) < batch_size * seq_len:
        repeat_count = (batch_size * seq_len // max(len(stream_ids), 1)) + 1
        stream_ids = (stream_ids * repeat_count)[:batch_size * seq_len * max(num_batches, 1)]

    batches: list[torch.Tensor] = []
    for step_idx in range(num_batches):
        start = (step_idx * batch_size * seq_len) % max(len(stream_ids) - batch_size * seq_len + 1, 1)
        chunk = stream_ids[start:start + batch_size * seq_len]
        batches.append(torch.tensor(chunk, dtype=torch.long, device=device).view(batch_size, seq_len))
    return batches


def run_training(
    dry_run: bool = False,
    data_path: Optional[str] = None,
    batch_size: int = 1,
    seq_len: int = 128,
    max_steps: int = 10,
    warmup_steps: int = 2,
    grad_accum: int = 1,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    checkpoint_dir: Optional[str] = None,
    resume: bool = False,
    save_every: int = 10,
    dtype_str: str = "bf16",
    keep_model: bool = False,
    cpu_offload: bool = False,
    use_connectome: bool = False,
    aux_pred_weight: float = 0.1,
    sleep_every_steps: int = 0,
    gradient_checkpointing: bool = True,
    config: Optional[SaraBrainConfig] = None,
) -> dict[str, Any]:
    """Execute training loop with AdamW, cosine decay, grad clipping, and checkpointing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cpu_offload = cpu_offload and device.type == "cuda"
    if dtype_str == "bf16":
        model_dtype = torch.bfloat16
    elif dtype_str == "fp16":
        model_dtype = torch.float16 if use_cpu_offload else torch.float32
    else:
        model_dtype = torch.float32

    config = SaraBrainConfig() if config is None else config
    tokenizer = SaraMathTokenizer(vocab_size=config.vocab_size)
    if len(tokenizer) != config.vocab_size:
        raise ValueError(f"Tokenizer vocab {len(tokenizer)} != config.vocab_size {config.vocab_size}")

    ckpt_path = resolve_checkpoint_path(checkpoint_dir)
    start_step = 0

    if resume and ckpt_path.exists():
        loaded = load_checkpoint(
            ckpt_path,
            device=device,
            dtype=model_dtype,
            load_optimizer=True,
            use_connectome=use_connectome,
        )
        model: torch.nn.Module = loaded["model"]
        start_step = loaded["step"]
    else:
        loaded = None
        core_model = SaraBrainForCausalLM(config).to(device=device, dtype=model_dtype)
        if use_connectome:
            model = SaraConnectome(core=core_model).to(device=device, dtype=model_dtype)
        else:
            model = core_model

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    model_params = list(model.parameters())
    master_params: Optional[list[torch.Tensor]] = None

    if use_cpu_offload:
        master_params = [
            p.detach().to(device="cpu", dtype=torch.float32).requires_grad_(True)
            for p in model_params
        ]
        optimizer = torch.optim.AdamW(
            master_params,
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            model_params,
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=weight_decay,
            foreach=False,
        )
    scheduler = build_cosine_scheduler(optimizer, warmup_steps=warmup_steps, max_steps=max_steps)

    if loaded is not None:
        if loaded.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(loaded["optimizer_state_dict"])
        if loaded.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(loaded["scheduler_state_dict"])

    total_micro_batches = max_steps * grad_accum
    if dry_run or data_path is None:
        batches = build_dry_run_batches(
            tokenizer=tokenizer,
            batch_size=batch_size,
            seq_len=seq_len,
            num_batches=total_micro_batches,
            device=device,
        )
    else:
        batches = load_text_batches(
            data_path=data_path,
            tokenizer=tokenizer,
            batch_size=batch_size,
            seq_len=seq_len,
            num_batches=total_micro_batches,
            device=device,
        )

    model.train()
    losses: list[float] = []
    predictive_losses: list[float] = []
    sleep_reports: list[Any] = []
    grad_norms: list[float] = []
    nan_count = 0
    inf_count = 0
    use_amp_fp16 = device.type == "cuda" and dtype_str == "fp16" and (not use_cpu_offload)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_amp_fp16)

    if device.type == "cuda" and dtype_str == "bf16":
        amp_ctx: Any = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    elif device.type == "cuda" and dtype_str == "fp16":
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16)
    else:
        amp_ctx = nullcontext()

    brain_state: Optional[ConnectomeState] = (
        model.init_brain_state(batch_size=batch_size, device=device, dtype=model_dtype)
        if use_connectome and isinstance(model, SaraConnectome)
        else None
    )

    for step_idx in range(start_step, max_steps):
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_pred_loss = 0.0

        for micro_idx in range(grad_accum):
            batch_tensor = batches[(step_idx * grad_accum + micro_idx) % len(batches)]
            with amp_ctx:
                if use_connectome and isinstance(model, SaraConnectome):
                    out = model.forward_step(
                        batch_tensor,
                        state=brain_state,
                        labels=batch_tensor,
                        aux_pred_weight=aux_pred_weight,
                        allow_replay_push=(sleep_every_steps > 0),
                    )
                    brain_state = out.state.detach()
                    loss = out.loss / float(grad_accum)
                    accum_pred_loss += float(out.predictive_loss.detach().item()) / float(grad_accum)
                else:
                    out = model(batch_tensor, labels=batch_tensor, use_cache=False)
                    loss = out.loss / float(grad_accum)
            if use_amp_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += float(loss.detach().item())

        if use_amp_fp16:
            scaler.unscale_(optimizer)

        for param in model_params:
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    nan_count += 1
                if torch.isinf(param.grad).any():
                    inf_count += 1

        if use_cpu_offload and master_params is not None:
            for p_gpu, p_cpu in zip(model_params, master_params):
                p_cpu.grad = (
                    p_gpu.grad.detach().to(device="cpu", dtype=torch.float32)
                    if p_gpu.grad is not None
                    else None
                )
            model.zero_grad(set_to_none=True)
            total_norm = torch.nn.utils.clip_grad_norm_(master_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                for p_gpu, p_cpu in zip(model_params, master_params):
                    p_gpu.data.copy_(p_cpu.data)
                    p_cpu.grad = None
        else:
            total_norm = torch.nn.utils.clip_grad_norm_(model_params, max_norm=1.0)
            if use_amp_fp16:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()

        if (
            use_connectome
            and isinstance(model, SaraConnectome)
            and sleep_every_steps > 0
            and ((step_idx + 1) % sleep_every_steps == 0)
        ):
            sleep_rep = model.trigger_sleep_consolidation(
                optimizer=None if use_cpu_offload else optimizer,
                lr_scale=0.05,
                replay_batch_size=16,
            )
            sleep_reports.append(sleep_rep)
            if use_cpu_offload and master_params is not None:
                with torch.no_grad():
                    for p_gpu, p_cpu in zip(model_params, master_params):
                        p_cpu.data.copy_(p_gpu.data)

        losses.append(accum_loss)
        if use_connectome:
            predictive_losses.append(accum_pred_loss)
        grad_norms.append(float(total_norm.item()))
        print(
            f"  [step {step_idx + 1:03d}/{max_steps:03d}] "
            f"loss={accum_loss:.4f} | lr={scheduler.get_last_lr()[0]:.6e} | "
            f"grad_norm={float(total_norm.item()):.4f}"
        )

        if save_every > 0 and ((step_idx + 1) % save_every == 0 or (step_idx + 1) == max_steps):
            save_checkpoint(
                ckpt_path=ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step_idx + 1,
                config=config,
                tokenizer_vocab_size=len(tokenizer),
            )

    if not ckpt_path.exists():
        save_checkpoint(
            ckpt_path=ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=max_steps,
            config=config,
            tokenizer_vocab_size=len(tokenizer),
        )

    result: dict[str, Any] = {
        "checkpoint_path": ckpt_path,
        "losses": losses,
        "predictive_losses": predictive_losses,
        "sleep_reports": sleep_reports,
        "grad_norms": grad_norms,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "tokenizer": tokenizer,
        "config": config,
    }
    if keep_model:
        result["model"] = model
    else:
        del optimizer, scheduler, model, brain_state
        if master_params is not None:
            del master_params
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Sara-Brain v1 (350M MAG1)")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic math/physics dry-run")
    parser.add_argument("--data-path", type=str, default=None, help="Path to plain text training data")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--dtype", type=str, choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--cpu-offload", action="store_true", help="Keep fp32 AdamW states on CPU")
    parser.add_argument("--use-connectome", action="store_true", help="Enable SaraConnectome lobes")
    parser.add_argument("--aux-pred-weight", type=float, default=0.1, help="Predictive coding loss weight")
    parser.add_argument("--sleep-every-steps", type=int, default=0, help="Trigger sleep consolidation every N steps")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable layer-level gradient checkpointing (default: True)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for Sara-Brain MAG1 training."""
    args = parse_args(argv)
    run_training(
        dry_run=args.dry_run,
        data_path=args.data_path,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        save_every=args.save_every,
        dtype_str=args.dtype,
        cpu_offload=args.cpu_offload,
        use_connectome=args.use_connectome,
        aux_pred_weight=args.aux_pred_weight,
        sleep_every_steps=args.sleep_every_steps,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
