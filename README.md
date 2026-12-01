# Sara

**An O(1)-memory neural runtime.** Fixed-size recurrent state, no growing KV cache: context
length changes the work you do, never the memory you hold.

[![PyPI](https://img.shields.io/pypi/v/sara.svg)](https://pypi.org/project/syclient-sara/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-Syclient-yellow)](https://huggingface.co/Syclient)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Sara replaces the quadratic attention cache with a **hippocampal selective state** that is
updated as tokens stream through it. The runtime ships four pieces that matter:

| Component | What it does |
| --- | --- |
| `SaraConnectome` | Unified brain graph: core state + neuromodulation + cognitive lobes, one fixed-size state object |
| L1 **Delta-Rule** fast weights | `SynapticFastWeights` writes token-local associations into a small second-order matrix |
| L2 **episodic memory** | `HippocampalSelectiveCore` keeps a chunkwise-parallel, gated long-range state |
| `PrefrontalThinkingLoop` + `InternalVerifierHead` | Recurrent "think again" passes with a learned halting/verifier signal and rollback |

## Verified numbers

Measured decoder and training runs on a retail **NVIDIA RTX 3060 8 GB** (Windows 11, WDDM
driver) and a **cloud NVIDIA L4 24 GB**. Energy is wall power per 1K generated tokens.

| Workload | Throughput | Energy | Peak VRAM | Verified on |
| --- | ---: | ---: | ---: | --- |
| `SPM-350M` decode | **32,733.3 tok/s** | **3.14 J / 1K tok** | — | RTX 3060 / cloud L4 |
| `SPM-1B` decode | **19,762.3 tok/s** | **5.77 J / 1K tok** | **2,984 MB** | RTX 3060 / cloud L4 |
| `MAG-3.01B` training | — | — | **< 5.5 GB** (WDDM-safe) | RTX 3060 8 GB |
| O(1) state, 512 → 128K+ tokens | — | — | **9.00–9.25 MiB constant** | RTX 3060 / cloud L4 |

The last row is the point: the recurrent state stays between **9.00 and 9.25 MiB from 512 to
128K+ tokens**, i.e. `0.00 MiB` growth. A KV-cache model at 128K tokens needs gigabytes for the
cache alone. `sara-bench` measures this live on your hardware.

<sub>Full-scale throughput/energy figures were recorded with Syclient's production VPU-2 kernel
build. This repository ships the **same architecture** with the portable PyTorch/`bfloat16`
runtime (`sara.patch_vpu2`), so the memory invariance reproduces exactly while absolute
throughput depends on your kernels and hardware.</sub>

## Install

```bash
pip install syclient-sara               # torch + numpy only
pip install "sara[hf]"         # + transformers / accelerate / huggingface-hub
```

Python 3.10+, PyTorch 2.2+ (CUDA builds pick up `bfloat16` and SDPA automatically).

## Quickstart

### 1. Measure the O(1) state yourself

```bash
sara-bench --max-seq-len 32768
```

Stage 1 streams 512 → 32K tokens through the connectome and prints state MiB + tok/s per
context length; stage 2 reports CUDA peak VRAM and throughput (it skips cleanly on CPU).

* `--preset release` swaps in the ~350M release shape — `sara-bench --device cpu --preset
  release --max-seq-len 512` reports **9.25 MiB** state, the same figure as the table above.
* `--hf-model Qwen/Qwen2.5-1.5B` benchmarks a Hugging Face checkpoint through `patch_vpu2`
  instead of the Sara training step.
* The default `compact` preset is deliberately small so the 32K sweep finishes in seconds on a
  laptop; at that size per-token throughput is dominated by Python/kernel launch overhead, not
  by GEMM throughput, so treat its tok/s as a smoke number rather than a peak.

### 2. Run the runtime

```python
import torch
from sara import SaraBrainConfig, SaraConnectome

model = SaraConnectome(
    config=SaraBrainConfig(),   # ~350M release shape
).eval()

# Fixed-size state: allocated once, carried forever.
state = model.init_brain_state(batch_size=1)

out = model.forward_step(
    input_ids=token_ids,        # [B, T] long
    state=state,
    enable_rollback=False,      # max throughput; True = think/verify/rollback
)
state = out.state               # same byte size, any T
logits = out.logits

print(model.total_state_nbytes(state) / 1024**2, "MiB")
```

Long context is just more chunks through the same state:

```python
state = model.init_brain_state(batch_size=1)
for chunk in chunks:                                  # any chunk length
    state = model.forward_step(input_ids=chunk, state=state).state
```

`SaraConnectome` signature (keyword-only after `core`):

```python
SaraConnectome(
    core=None,                     # Optional[SaraBrainForCausalLM]
    *,
    config=None,                   # Optional[SaraBrainConfig]
    d_meta=32,
    max_replay_slots=64,
    dopamine_seal_threshold=0.65,
    surprise_push_threshold=0.45,
    clamp_val=10.0,
)
```

### 3. Patch an existing model

`sara.patch_vpu2` is the public runtime entry point. It routes a model onto the portable
PyTorch/`bfloat16` fast path — fused RMSNorm, bf16 weights, SDPA kernels — and returns a
report describing what was applied. It patches in place and never requires a compiled kernel.

```python
import sara
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B")
report = sara.patch_vpu2(model)      # in-place; also works on SaraConnectome
print(report.summary())
# patch_vpu2[pytorch-bf16] dtype=torch.bfloat16 device=cuda rmsnorm=17 ... sdpa=on
```

## Checkpoints

Weights live on the Hugging Face Hub under [**Syclient**](https://huggingface.co/Syclient):

| Model | Link |
| --- | --- |
| `SPM-70M-Vertigo` | https://huggingface.co/Syclient/SPM-70M-Vertigo |
| `SPM-350M` | https://huggingface.co/Syclient/SPM-350M |
| `MAG-350M` | https://huggingface.co/Syclient/MAG-350M |

## What is in this repository

```text
src/sara/
  connectome.py        SaraConnectome, ConnectomeState, ConnectomeOutput, CompiledStepRunner
  core/                HippocampalSelectiveCore, SynapticFastWeights (L1),
                       PrefrontalThinkingLoop, InternalVerifierHead, SaraBrainForCausalLM
  lobes/               predictive cortex, metacognition, sleep consolidation,
                       basal ganglia, intrinsic curiosity
  nervous_system/      neuromodulator bus, synaptic packet, circadian clock, amygdala shield
  mag/                 Delta-rule L1 + episodic L2 blocks, MAG model, guard, weight vault
  engine/              generate_with_thinking, MAG1 trainer
  diagnostics/         architecture verification + Transformer/Mamba comparison harness
  vpu2.py              public patch_vpu2 runtime patcher
  cli/bench.py         sara-bench
tests/                 full suite (CPU + CUDA paths)
SPEC.md                architecture specification
```

Diagnostics entry points: `sara-verify`, `sara-benchmark`, `sara-train`, `sara-bench`.

## Development

```bash
git clone https://github.com/Syclient/sara
cd sara
pip install -e ".[dev]"
pytest -q              # 371 tests (CPU + CUDA paths)
sara-bench --max-seq-len 16384
```

## License

Apache-2.0. Copyright 2026 Syclient Labs / Mert Miraç Kaplan. See [LICENSE](LICENSE).
