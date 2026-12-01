"""Public ``patch_vpu2`` open-core runtime patcher.

Sara's production VPU-2 builds ship hand-written, closed-source GPU kernels (fused
cross entropy, quantised optimizer state, warp-scheduled GEMV decode). Those
internals stay private. This module preserves the **public** ``sara.patch_vpu2``
entry point and routes the model onto the portable PyTorch / ``bfloat16`` runtime
instead, so the same call works out of the box on any CUDA or CPU box:

* fused RMSNorm through :func:`torch.nn.functional.rms_norm` when the installed
  PyTorch provides it (no kernel compilation, no extra dependency),
* ``bfloat16`` weights on CUDA targets with reduced-precision reductions enabled,
* Flash / memory-efficient / math SDPA kernels enabled for attention paths,
* SDPA attention selected on Hugging Face checkpoints that expose an attention
  implementation switch.

The patcher never imports a private module and never fails when an optimisation is
unavailable: it degrades to plain eager PyTorch and reports what it actually did
through :class:`Vpu2PatchReport`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sara.core.modeling_sara import RMSNorm, SaraBrainBlock, SaraBrainForCausalLM

__all__ = ["Vpu2PatchReport", "patch_vpu2", "vpu2_backend"]


def vpu2_backend() -> str:
    """Return the runtime backend identifier used by the open-core ``patch_vpu2``."""
    return "pytorch-bf16"


@dataclass
class Vpu2PatchReport:
    """What :func:`patch_vpu2` actually installed on a model."""

    backend: str = field(default_factory=vpu2_backend)
    dtype: str = "float32"
    device: str = "cpu"
    rmsnorm_patched: int = 0
    sara_blocks: int = 0
    sdpa_enabled: bool = False
    hf_attention: str = "unchanged"

    def as_dict(self) -> dict[str, Any]:
        """Return the report as a plain JSON-serialisable dictionary."""
        return {
            "backend": self.backend,
            "dtype": self.dtype,
            "device": self.device,
            "rmsnorm_patched": self.rmsnorm_patched,
            "sara_blocks": self.sara_blocks,
            "sdpa_enabled": self.sdpa_enabled,
            "hf_attention": self.hf_attention,
        }

    def summary(self) -> str:
        """Return a single human-readable summary line."""
        return (
            f"patch_vpu2[{self.backend}] dtype={self.dtype} device={self.device} "
            f"rmsnorm={self.rmsnorm_patched} sara_blocks={self.sara_blocks} "
            f"sdpa={'on' if self.sdpa_enabled else 'off'} hf_attention={self.hf_attention}"
        )


def _enable_sdp_kernels() -> bool:
    """Enable every SDPA kernel PyTorch exposes, returning whether any was toggled."""
    if not torch.cuda.is_available():
        return False
    enabled = False
    for name in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_math_sdp"):
        fn = getattr(torch.backends.cuda, name, None)
        if fn is None:
            continue
        try:
            fn(True)
            enabled = True
        except Exception:  # pragma: no cover - backend support varies per build
            continue
    return enabled


def _patch_rmsnorm(module: nn.Module) -> int:
    """Replace ``RMSNorm.forward`` with the fused native op when PyTorch provides it."""
    if not hasattr(F, "rms_norm"):
        return 0

    def _fused_forward(self_m: RMSNorm, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self_m.weight.shape[0],), self_m.weight, self_m.eps)

    patched = 0
    for mod in module.modules():
        if isinstance(mod, RMSNorm) and not getattr(mod, "_vpu2_fused", False):
            mod.forward = _fused_forward.__get__(mod, RMSNorm)  # type: ignore[method-assign]
            mod._vpu2_fused = True  # type: ignore[attr-defined]
            patched += 1
    return patched


def patch_vpu2(
    model: nn.Module,
    *,
    dtype: Optional[torch.dtype] = torch.bfloat16,
    device: Optional[torch.device | str] = None,
    fused_rmsnorm: bool = True,
    sdpa: bool = True,
) -> Vpu2PatchReport:
    """Patch ``model`` onto the open-core VPU-2 (PyTorch / bfloat16) runtime.

    Args:
        model: A :class:`~sara.core.modeling_sara.SaraBrainForCausalLM`, a
            :class:`~sara.connectome.SaraConnectome`, or any ``nn.Module`` such as a
            Hugging Face causal LM.
        dtype: Target floating dtype. ``bfloat16`` is applied only on CUDA, because
            eager CPU bf16 kernels are slower than fp32 for these shapes.
        device: Optional device to move the model to before patching.
        fused_rmsnorm: Install the native fused RMSNorm fast path when available.
        sdpa: Enable SDPA kernels and select SDPA on Hugging Face checkpoints.

    Returns:
        A :class:`Vpu2PatchReport` describing the applied optimisations.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"patch_vpu2 expects an nn.Module, got {type(model).__name__}")

    if device is not None:
        model = model.to(torch.device(device))

    report = Vpu2PatchReport()

    # 1. Weight dtype: bf16 only pays off on CUDA for these kernels.
    target_device = _infer_device(model)
    report.device = str(target_device)
    if dtype is not None and dtype.is_floating_point and target_device.type == "cuda":
        if _first_float_dtype(model) != dtype:
            model.to(dtype=dtype)
    report.dtype = str(_first_float_dtype(model))

    # 2. Fused RMSNorm fast path (Sara models only).
    if fused_rmsnorm:
        report.rmsnorm_patched = _patch_rmsnorm(model)

    # 3. SDPA / matmul precision backends.
    if target_device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        if sdpa:
            report.sdpa_enabled = _enable_sdp_kernels()

    # 4. Hugging Face attention implementation (best effort, never fatal).
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "_attn_implementation"):
        try:
            config._attn_implementation = "sdpa"
            report.hf_attention = "sdpa"
        except Exception:  # pragma: no cover - frozen configs
            report.hf_attention = "unchanged"

    # 5. Bookkeeping for Sara backbones (count each block exactly once).
    backbone = model if isinstance(model, SaraBrainForCausalLM) else None
    if backbone is None:
        core = getattr(model, "core", None)
        if isinstance(core, SaraBrainForCausalLM):
            backbone = core
    if backbone is not None:
        report.sara_blocks = len(backbone.layers)
    else:
        report.sara_blocks = sum(1 for m in model.modules() if isinstance(m, SaraBrainBlock))

    return report


def _infer_device(model: nn.Module) -> torch.device:
    """Return the device of the first parameter, falling back to CPU."""
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


def _first_float_dtype(model: nn.Module) -> torch.dtype:
    """Return the dtype of the first floating-point parameter, falling back to float32."""
    for param in model.parameters():
        if param.is_floating_point():
            return param.dtype
    return torch.float32
