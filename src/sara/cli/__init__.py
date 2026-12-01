"""Command-line entry points for Sara verification, benchmarking, and training."""

from __future__ import annotations

from typing import Optional


def verify_main(argv: Optional[list[str]] = None) -> int:
    """Run SaraConnectome architecture verification (auto-selects CPU or CUDA)."""
    from sara.diagnostics.verify_sara_brain import main as verify_main_impl

    return int(verify_main_impl(argv))


def benchmark_main(argv: Optional[list[str]] = None) -> int:
    """Run SaraConnectome vs Transformer vs Mamba architecture benchmark."""
    from sara.diagnostics.benchmark_architectures import main as benchmark_main_impl

    return int(benchmark_main_impl(argv))


def train_main(argv: Optional[list[str]] = None) -> int:
    """Run Sara-Brain MAG1 training CLI."""
    from sara.engine.train_mag1 import main as train_main_impl

    return int(train_main_impl(argv))


__all__ = [
    "benchmark_main",
    "train_main",
    "verify_main",
]
