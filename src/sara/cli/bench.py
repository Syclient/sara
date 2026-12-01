"""``sara-bench`` - O(1) state-memory and throughput benchmark for Sara.

Two independent stages:

1. **Constant state memory.** Streams ``512`` up to ``--max-seq-len`` tokens through
   :class:`~sara.connectome.SaraConnectome` chunk by chunk while carrying the
   recurrent state, and reports the state footprint (MiB) plus throughput (tok/s)
   at every context length. The state footprint is a property of the architecture,
   not of the sequence length, so growth must be ``0.00 MiB``.
2. **CUDA peak VRAM & throughput.** Either runs a ``SaraConnectome`` forward +
   backward step, or - with ``--hf-model Qwen/Qwen2.5-1.5B`` - loads a Hugging Face
   checkpoint, routes it through :func:`sara.patch_vpu2`, and measures peak VRAM
   and tok/s. On a CPU-only box this stage reports ``SKIPPED`` and exits ``0``.

Run ``sara-bench --max-seq-len 16384`` for the reference configuration.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from sara.connectome import SaraConnectome
from sara.core.config import SaraBrainConfig
from sara.vpu2 import patch_vpu2

MIB = 1024.0 * 1024.0

#: Context lengths swept in stage 1 (filtered down to ``--max-seq-len``).
CONTEXT_LADDER: tuple[int, ...] = (512, 4096, 16384, 32768)

#: Compact default architecture: identical code path to the released checkpoints,
#: small enough to sweep 32K tokens on a laptop CPU in seconds.
COMPACT_PRESET: dict[str, int] = {
    "vocab_size": 4096,
    "d_model": 256,
    "n_layers": 4,
    "n_heads": 4,
    "head_dim": 64,
    "state_dim": 64,
    "ffn_hidden_dim": 688,
    "gate_rank": 160,
    "chunk_size": 256,
    "scan_chunk_size": 32,
    "think_start_layer": 2,
    "verifier_hidden_dim": 128,
}

#: The released ~350M Sara-Brain v1 shape (9.0-9.25 MiB O(1) state). Streaming 32K
#: tokens through it on CPU takes minutes, so it is opt-in via ``--preset release``.
RELEASE_PRESET: dict[str, int] = {
    "vocab_size": 32768,
    "d_model": 1024,
    "n_layers": 24,
    "n_heads": 16,
    "head_dim": 64,
    "state_dim": 64,
    "ffn_hidden_dim": 1792,
    "gate_rank": 640,
    "chunk_size": 256,
    "scan_chunk_size": 32,
    "think_start_layer": 20,
    "verifier_hidden_dim": 448,
}

PRESETS: dict[str, dict[str, int]] = {
    "compact": COMPACT_PRESET,
    "release": RELEASE_PRESET,
}

#: Optional per-dimension CLI overrides applied on top of the chosen preset.
OVERRIDE_KEYS: tuple[str, ...] = (
    "vocab_size",
    "d_model",
    "n_layers",
    "n_heads",
    "state_dim",
    "ffn_hidden_dim",
)


def build_config(args: argparse.Namespace) -> SaraBrainConfig:
    """Build the benchmark :class:`SaraBrainConfig` from the preset and CLI overrides."""
    fields = dict(PRESETS[args.preset])
    for key in OVERRIDE_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            fields[key] = value

    # Restore the two hard architectural invariants after any override:
    # n_heads * head_dim == d_model and n_heads * fast_val_dim == d_model.
    fields["head_dim"] = fields["d_model"] // fields["n_heads"]
    fast_val_dim = fields["d_model"] // fields["n_heads"]
    fields["think_start_layer"] = max(
        0, min(fields["n_layers"] - 1, fields["think_start_layer"])
    )
    return SaraBrainConfig(fast_val_dim=fast_val_dim, **fields)


def resolve_device(requested: str) -> torch.device:
    """Resolve ``auto`` to CUDA when available, otherwise CPU."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def build_connectome(config: SaraBrainConfig, device: torch.device) -> SaraConnectome:
    """Instantiate and patch a :class:`SaraConnectome` for benchmarking."""
    connectome = SaraConnectome(config=config)
    report = patch_vpu2(connectome, device=device)
    connectome.eval()
    print(f"  {report.summary()}", flush=True)
    return connectome


def _ladder(max_seq_len: int) -> list[int]:
    """Return the context-length sweep, always including ``max_seq_len``."""
    lengths = [length for length in CONTEXT_LADDER if length <= max_seq_len]
    if max_seq_len not in lengths:
        lengths.append(max_seq_len)
    return sorted(set(lengths))


@torch.inference_mode()
def warmup(connectome: SaraConnectome, device: torch.device, chunk_size: int) -> None:
    """Run one short stream so lazy kernels and allocations stay out of the timings."""
    state = connectome.init_brain_state(batch_size=1, device=device)
    tokens = torch.randint(
        0, connectome.config.vocab_size, (1, chunk_size), device=device, dtype=torch.long
    )
    connectome.forward_step(
        input_ids=tokens, state=state, enable_rollback=False, allow_replay_push=False
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure_state_scaling(
    connectome: SaraConnectome,
    lengths: Sequence[int],
    chunk_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Stream each context length through the connectome and record state MiB + tok/s."""
    vocab_size = connectome.config.vocab_size
    rows: list[dict[str, Any]] = []

    for length in lengths:
        state = connectome.init_brain_state(batch_size=1, device=device)
        tokens = torch.randint(
            0, vocab_size, (1, length), device=device, dtype=torch.long
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for start in range(0, length, chunk_size):
            chunk = tokens[:, start : start + chunk_size]
            out = connectome.forward_step(
                input_ids=chunk,
                state=state,
                enable_rollback=False,
                allow_replay_push=False,
            )
            state = out.state
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started

        state_mib = connectome.total_state_nbytes(state) / MIB
        rows.append(
            {
                "seq_len": length,
                "state_mib": state_mib,
                "tok_per_s": length / elapsed if elapsed > 0 else float("inf"),
                "elapsed_s": elapsed,
                "chunks": (length + chunk_size - 1) // chunk_size,
            }
        )
        del state, tokens
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return rows


def print_state_table(rows: Sequence[dict[str, Any]]) -> None:
    """Print the O(1) state-memory table and the constant-memory verdict."""
    print("\nStage 1 - O(1) state memory & streaming throughput")
    header = f"  {'seq_len':>9} | {'state MiB':>10} | {'tok/s':>12} | {'elapsed s':>10} | {'chunks':>7}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in rows:
        print(
            f"  {row['seq_len']:>9,} | {row['state_mib']:>10.2f} | "
            f"{row['tok_per_s']:>12,.1f} | {row['elapsed_s']:>10.3f} | {row['chunks']:>7,}"
        )

    if rows:
        state_values = [row["state_mib"] for row in rows]
        growth = max(state_values) - min(state_values)
        verdict = "O(1) VERIFIED" if growth < 1e-3 else "NON-CONSTANT STATE"
        print(
            f"\n  state growth across {rows[0]['seq_len']:,} -> {rows[-1]['seq_len']:,} tokens: "
            f"{growth:.2f} MiB - {verdict}"
        )


def _peak_vram_mib(device: torch.device) -> float:
    """Return peak allocated VRAM in MiB for the given CUDA device."""
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / MIB


def run_sara_train_step(
    config: SaraBrainConfig,
    device: torch.device,
    seq_len: int,
    warmup_iters: int,
    iters: int,
) -> dict[str, Any]:
    """Measure a SaraConnectome forward + backward training step on CUDA."""
    connectome = build_connectome(config, device)
    connectome.train()

    tokens = torch.randint(
        0, config.vocab_size, (1, seq_len), device=device, dtype=torch.long
    )
    labels = tokens[:, 1:].contiguous()

    def _step() -> torch.Tensor:
        out = connectome.forward_step(
            input_ids=tokens, enable_rollback=False, allow_replay_push=False
        )
        logits = out.logits
        assert logits is not None
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels.reshape(-1))

    for _ in range(warmup_iters):
        loss = _step()
        loss.backward()
        connectome.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)

    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for _ in range(iters):
        loss = _step()
        loss.backward()
        connectome.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    peak_mib = _peak_vram_mib(device)
    del connectome, tokens, labels
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "task": "SaraConnectome fwd+bwd",
        "seq_len": seq_len,
        "tok_per_s": seq_len * iters / elapsed if elapsed > 0 else float("inf"),
        "peak_mib": peak_mib,
    }


def run_hf_model(
    model_id: str, device: torch.device, seq_len: int, warmup_iters: int, iters: int
) -> dict[str, Any]:
    """Load a Hugging Face causal LM, patch it with ``patch_vpu2``, and benchmark it."""
    try:
        from transformers import AutoConfig as HFAutoConfig
        from transformers import AutoModelForCausalLM
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise RuntimeError(
            'Hugging Face benchmarks need the optional extra: pip install "sara[hf]"'
        ) from exc

    hf_config = HFAutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    report = patch_vpu2(model, device=device)
    print(f"  {report.summary()}", flush=True)

    max_positions = int(getattr(hf_config, "max_position_embeddings", seq_len) or seq_len)
    actual_len = int(min(seq_len, max_positions, 32768))
    vocab_size = int(getattr(hf_config, "vocab_size", 32000))
    tokens = torch.randint(0, vocab_size, (1, actual_len), device=device, dtype=torch.long)

    with torch.inference_mode():
        for _ in range(warmup_iters):
            model(input_ids=tokens)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for _ in range(iters):
            model(input_ids=tokens)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started

    peak_mib = _peak_vram_mib(device)
    del model, tokens
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "task": f"patch_vpu2({model_id}) fwd",
        "seq_len": actual_len,
        "tok_per_s": actual_len * iters / elapsed if elapsed > 0 else float("inf"),
        "peak_mib": peak_mib,
    }


def print_cuda_table(row: Optional[dict[str, Any]], device: torch.device) -> None:
    """Print the stage-2 CUDA result table, or a clear skip notice."""
    print("\nStage 2 - CUDA peak VRAM & throughput")
    if device.type != "cuda":
        print("  SKIPPED: benchmark device is CPU (pass --device cuda for stage 2).")
        return

    props = torch.cuda.get_device_properties(device)
    print(
        f"  GPU: {props.name} ({props.total_memory / (1024**3):.1f} GiB, "
        f"sm_{props.major}{props.minor})"
    )
    if row is None:
        print("  SKIPPED: no workload selected.")
        return
    print(f"  workload : {row['task']}")
    print(f"  seq_len  : {row['seq_len']:,} tokens")
    print(f"  peak VRAM: {row['peak_mib']:,.0f} MiB")
    print(f"  tok/s    : {row['tok_per_s']:,.1f}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse ``sara-bench`` command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="sara-bench",
        description="Benchmark Sara's O(1) state memory, throughput, and CUDA VRAM.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=32768,
        help="Largest context length to sweep in stage 1 (default: 32768).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Tokens streamed per forward_step during the sweep (default: 256).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Benchmark device (default: auto).",
    )
    parser.add_argument(
        "--preset",
        default="compact",
        choices=sorted(PRESETS),
        help="Architecture preset: 'compact' (fast, default) or 'release' (~350M, slow on CPU).",
    )
    parser.add_argument("--d-model", type=int, default=None, help="Override d_model.")
    parser.add_argument("--n-layers", type=int, default=None, help="Override n_layers.")
    parser.add_argument("--n-heads", type=int, default=None, help="Override n_heads.")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocab_size.")
    parser.add_argument(
        "--hf-model",
        default=None,
        help="Hugging Face model id for stage 2, e.g. Qwen/Qwen2.5-1.5B (requires sara[hf]).",
    )
    parser.add_argument("--steps", type=int, default=3, help="Timed stage-2 iterations (default: 3).")
    parser.add_argument("--warmup", type=int, default=1, help="Stage-2 warmup iterations (default: 1).")
    parser.add_argument(
        "--json",
        default=None,
        help="Optional path to dump the collected benchmark metrics as JSON.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Torch RNG seed (default: 0).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the ``sara-bench`` console script."""
    args = parse_args(argv)
    if args.max_seq_len < 1:
        print("sara-bench: --max-seq-len must be positive", file=sys.stderr)
        return 2
    if args.chunk_size < 1:
        print("sara-bench: --chunk-size must be positive", file=sys.stderr)
        return 2

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    config = build_config(args)

    print("sara-bench - O(1) neural runtime")
    print(
        f"  device={device.type} | d_model={config.d_model} | n_layers={config.n_layers} | "
        f"n_heads={config.n_heads} | max_seq_len={args.max_seq_len:,} | chunk={args.chunk_size}"
    )

    connectome = build_connectome(config, device)
    warmup(connectome, device, min(args.chunk_size, args.max_seq_len))
    lengths = _ladder(args.max_seq_len)
    rows = measure_state_scaling(connectome, lengths, args.chunk_size, device)
    print_state_table(rows)

    stage2: Optional[dict[str, Any]] = None
    if device.type == "cuda":
        seq_len = min(args.max_seq_len, 2048)
        if args.hf_model:
            stage2 = run_hf_model(args.hf_model, device, seq_len, args.warmup, args.steps)
        else:
            stage2 = run_sara_train_step(config, device, seq_len, args.warmup, args.steps)
    print_cuda_table(stage2, device)

    if args.json:
        payload = {
            "device": device.type,
            "config": {
                "vocab_size": config.vocab_size,
                "d_model": config.d_model,
                "n_layers": config.n_layers,
                "n_heads": config.n_heads,
                "head_dim": config.head_dim,
                "state_dim": config.state_dim,
            },
            "state_scaling": rows,
            "cuda": stage2,
        }
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"\n  metrics written to {args.json}")

    print("\nsara-bench: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
