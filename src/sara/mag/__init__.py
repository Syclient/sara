"""Syclient MAG (`SaraMAGModel`) — Fixed-Parameter Recurrent Reasoning Architecture."""

from sara.mag.blocks import (
    AdaLNZeroModulator,
    AdaptiveHaltingGate,
    BlockState,
    InternalCriticHead,
    LatentBranchProposer,
    SaraMAGBlock,
    StepLoRALinear,
    SwiGLUFFN,
)
from sara.mag.config import SaraMAGConfig
from sara.mag.delta_rule import DeltaRuleState, GatedDeltaRuleLayer
from sara.mag.episodic_memory import EpisodicMemoryLayer, EpisodicState
from sara.mag.guard import (
    AuthenticationError,
    PublicGenerateResponse,
    RateLimitExceeded,
    SaraInferenceGuard,
    SaraSecurityPolicy,
    SecurityPolicyViolation,
)
from sara.mag.model import (
    LatentSearchStepOutput,
    SaraMAGGenerateOutput,
    SaraMAGModel,
    SaraMAGOutput,
    SaraMAGState,
)
from sara.mag.vault import SaraWeightVault, VaultIntegrityError

__all__ = [
    "AdaLNZeroModulator",
    "AdaptiveHaltingGate",
    "AuthenticationError",
    "BlockState",
    "DeltaRuleState",
    "EpisodicMemoryLayer",
    "EpisodicState",
    "GatedDeltaRuleLayer",
    "InternalCriticHead",
    "LatentBranchProposer",
    "LatentSearchStepOutput",
    "PublicGenerateResponse",
    "RateLimitExceeded",
    "SaraInferenceGuard",
    "SaraMAGBlock",
    "SaraMAGConfig",
    "SaraMAGGenerateOutput",
    "SaraMAGModel",
    "SaraMAGOutput",
    "SaraMAGState",
    "SaraSecurityPolicy",
    "SaraWeightVault",
    "SecurityPolicyViolation",
    "StepLoRALinear",
    "SwiGLUFFN",
    "VaultIntegrityError",
]
