"""SARA — Unified Sara Artificial Brain & Syclient Associative Recall Architecture.

This package exposes the verified Sara-Brain v1 core, 9 synaptic/cognitive
nervous-system & lobe modules, the unified ``SaraConnectome``, the thinking
generation & MAG1 training engine, and CLI diagnostics tools, while preserving
backward-compatible access to the SARA SSM architecture SDK.
"""

from __future__ import annotations

import importlib
from typing import Any

from sara.connectome import (
    CompiledStepRunner,
    ConnectomeOutput,
    ConnectomeState,
    SaraConnectome,
)
from sara.core.config import SaraBrainConfig
from sara.core.modeling_sara import (
    HippocampalSelectiveCore,
    InternalVerifierHead,
    PrefrontalThinkingLoop,
    RMSNorm,
    SaraBrainBlock,
    SaraBrainForCausalLM,
    SaraBrainModel,
    SaraBrainOutput,
    SwiGLUFFN,
    SynapticFastWeights,
)
from sara.core.tokenizer_sara import SaraMathTokenizer
from sara.engine.generate_with_thinking import generate_with_thinking
from sara.lobes import (
    BasalGangliaLobe,
    BasalGangliaOutput,
    CognitiveAction,
    CuriosityOutput,
    IntrinsicCuriosityLobe,
    MetacognitiveLobe,
    MetacognitiveOutput,
    PredictiveCortexLobe,
    PredictiveCortexOutput,
    SleepConsolidatorLobe,
    SleepCycleReport,
)
from sara.nervous_system import (
    AmygdalaHomeostaticShield,
    BusRMSNorm,
    CircadianTemporalClock,
    NeuromodulatorBus,
    ShieldOutput,
    SynapticPacket,
    TemporalClockOutput,
)
from sara.vpu2 import Vpu2PatchReport, patch_vpu2, vpu2_backend

__version__ = "0.1.0"
__author__ = "Syclient Labs"

_LEGACY_SSM_EXPORTS: dict[str, tuple[str, str]] = {
    "SaraConfig": ("sara.config", "SaraConfig"),
    "SaraLMConfig": ("sara.configuration_sara", "SaraLMConfig"),
    "SaraMixer": ("sara.mixer", "SaraMixer"),
    "SaraBlock": ("sara.blocks", "SaraBlock"),
    "SaraSwiGLUMLP": ("sara.blocks", "SaraSwiGLUMLP"),
    "SaraLocalAttention": ("sara.attention", "SaraLocalAttention"),
    "SaraState": ("sara.state", "SaraState"),
    "LocalAttnState": ("sara.state", "LocalAttnState"),
    "SaraCache": ("sara.cache", "SaraCache"),
    "SaraPreTrainedModel": ("sara.modeling_sara", "SaraPreTrainedModel"),
    "SaraModel": ("sara.modeling_sara", "SaraModel"),
    "SaraForCausalLM": ("sara.modeling_sara", "SaraForCausalLM"),
    "SaraModelOutput": ("sara.modeling_sara", "SaraModelOutput"),
    "SaraCausalLMOutput": ("sara.modeling_sara", "SaraCausalLMOutput"),
    "validate_no_left_padding": ("sara.modeling_sara", "validate_no_left_padding"),
    "generate": ("sara.generate", "generate"),
    "ssm_scan_chunkwise": ("sara.scan", "ssm_scan_chunkwise"),
    "ssm_scan_reference": ("sara.scan", "ssm_scan_reference"),
    "ssm_scan_delta": ("sara.scan", "ssm_scan_delta"),
    "compute_rotation_powers": ("sara.scan", "compute_rotation_powers"),
    "build_block_diagonal": ("sara.utils", "build_block_diagonal"),
    "cayley": ("sara.utils", "cayley"),
    "init_half_life_bias": ("sara.utils", "init_half_life_bias"),
    "inv_softplus": ("sara.utils", "inv_softplus"),
}


def __getattr__(name: str) -> Any:
    if name in _LEGACY_SSM_EXPORTS:
        module_path, attr_name = _LEGACY_SSM_EXPORTS[name]
        module = importlib.import_module(module_path)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'sara' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(_LEGACY_SSM_EXPORTS))


__all__ = [
    "__author__",
    "__version__",
    # Sara Artificial Brain Core
    "SaraBrainConfig",
    "SaraBrainForCausalLM",
    "SaraBrainModel",
    "SaraBrainOutput",
    "SaraMathTokenizer",
    "RMSNorm",
    "SwiGLUFFN",
    "HippocampalSelectiveCore",
    "SynapticFastWeights",
    "InternalVerifierHead",
    "PrefrontalThinkingLoop",
    "SaraBrainBlock",
    # Connectome & Engine
    "SaraConnectome",
    "ConnectomeState",
    "ConnectomeOutput",
    "CompiledStepRunner",
    "generate_with_thinking",
    # Public VPU-2 open-core runtime API
    "patch_vpu2",
    "vpu2_backend",
    "Vpu2PatchReport",
    # Nervous System
    "SynapticPacket",
    "BusRMSNorm",
    "NeuromodulatorBus",
    "CircadianTemporalClock",
    "TemporalClockOutput",
    "AmygdalaHomeostaticShield",
    "ShieldOutput",
    # Cognitive Lobes
    "CognitiveAction",
    "BasalGangliaLobe",
    "BasalGangliaOutput",
    "IntrinsicCuriosityLobe",
    "CuriosityOutput",
    "MetacognitiveLobe",
    "MetacognitiveOutput",
    "PredictiveCortexLobe",
    "PredictiveCortexOutput",
    "SleepConsolidatorLobe",
    "SleepCycleReport",
    # Legacy SARA SSM SDK (lazy-resolved via __getattr__)
    "SaraConfig",
    "SaraLMConfig",
    "SaraMixer",
    "SaraBlock",
    "SaraSwiGLUMLP",
    "SaraLocalAttention",
    "SaraState",
    "LocalAttnState",
    "SaraCache",
    "SaraPreTrainedModel",
    "SaraModel",
    "SaraForCausalLM",
    "SaraModelOutput",
    "SaraCausalLMOutput",
    "validate_no_left_padding",
    "generate",
    "ssm_scan_chunkwise",
    "ssm_scan_reference",
    "ssm_scan_delta",
    "compute_rotation_powers",
    "build_block_diagonal",
    "cayley",
    "init_half_life_bias",
    "inv_softplus",
]
