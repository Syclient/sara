"""Diagnostics and benchmarking tools for SaraConnectome."""

from sara.diagnostics.benchmark_architectures import (
    ArchBenchResult,
    MambaSelectiveSSMLM,
    StandardTransformerLM,
    main as benchmark_main,
)
from sara.diagnostics.verify_sara_brain import (
    main as verify_main,
    test_1_parameter_and_architecture_audit,
    test_cpu_architecture_and_cognitive_smoke,
)

__all__ = [
    "ArchBenchResult",
    "MambaSelectiveSSMLM",
    "StandardTransformerLM",
    "benchmark_main",
    "test_1_parameter_and_architecture_audit",
    "test_cpu_architecture_and_cognitive_smoke",
    "verify_main",
]
