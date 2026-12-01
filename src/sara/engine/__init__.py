"""Sara inference thinking and MAG1 training engine."""

from sara.engine.generate_with_thinking import generate_with_thinking, sample_next_token
from sara.engine.train_mag1 import (
    DEFAULT_DRIVE_CKPT_DIR,
    DEFAULT_LOCAL_CKPT_DIR,
    SYNTHETIC_EQUATIONS,
    build_cosine_scheduler,
    build_dry_run_batches,
    load_checkpoint,
    load_text_batches,
    main as train_main,
    parse_args,
    resolve_checkpoint_path,
    run_training,
    save_checkpoint,
)

__all__ = [
    "DEFAULT_DRIVE_CKPT_DIR",
    "DEFAULT_LOCAL_CKPT_DIR",
    "SYNTHETIC_EQUATIONS",
    "build_cosine_scheduler",
    "build_dry_run_batches",
    "generate_with_thinking",
    "load_checkpoint",
    "load_text_batches",
    "parse_args",
    "resolve_checkpoint_path",
    "run_training",
    "sample_next_token",
    "save_checkpoint",
    "train_main",
]
