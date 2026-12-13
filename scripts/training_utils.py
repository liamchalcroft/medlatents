"""Shared utilities for training scripts."""

import glob
import random
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader, Dataset

from medlatents.common.schedules import get_cosine_schedule_with_warmup

_MmapMode = Literal["r+", "r", "w+", "c"] | None


class NpyDataset(Dataset):
    """One sample per ``.npy`` file matching a glob pattern (memory-mapped on access)."""

    def __init__(self, file_pattern: str, mmap_mode: _MmapMode = "r"):
        self.files = sorted(glob.glob(file_pattern))
        if len(self.files) == 0:
            raise ValueError(f"No files found matching pattern: {file_pattern}")
        self.mmap_mode: _MmapMode = mmap_mode

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        data = np.load(self.files[idx], mmap_mode=self.mmap_mode)
        return torch.from_numpy(np.ascontiguousarray(data)).long().flatten()


def seed_worker(worker_id: int) -> None:
    """Seed random/numpy in a DataLoader worker from its per-epoch torch seed."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def get_loaders(
    train_pattern: str,
    val_pattern: str,
    batch_size: int,
    num_workers: int = 4,
    seed: int | None = None,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> tuple[DataLoader, DataLoader]:
    """Create training and validation data loaders.

    Args:
        seed: Optional base seed for deterministic shuffling and worker seeding.
        persistent_workers: Keep workers alive between epochs (reduces overhead).
        prefetch_factor: Number of batches to prefetch per worker.
    """
    if seed is not None and not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed)}")
    # Separate streams so validation never perturbs the training shuffle order.
    train_gen = torch.Generator().manual_seed(seed) if seed is not None else None
    val_gen = torch.Generator().manual_seed(seed + 1) if seed is not None else None

    use_persistent = persistent_workers and num_workers > 0

    train_loader = DataLoader(
        NpyDataset(train_pattern),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        generator=train_gen,
        worker_init_fn=seed_worker,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        NpyDataset(val_pattern),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        generator=val_gen,
        worker_init_fn=seed_worker,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
    return train_loader, val_loader


def get_lr(step: int, args, steps_per_epoch: int) -> float:
    """Cosine-with-warmup LR at micro-batch ``step``, scheduled in optimizer steps.

    ``args`` needs lr, min_lr, lr_warmup_epochs, epochs and gradient_accumulation_steps;
    ``steps_per_epoch`` is the number of micro-batches per epoch.
    """
    accum = args.gradient_accumulation_steps
    opt_steps_per_epoch = steps_per_epoch // accum
    return get_cosine_schedule_with_warmup(
        step=step // accum,
        warmup_steps=args.lr_warmup_epochs * opt_steps_per_epoch,
        total_steps=args.epochs * opt_steps_per_epoch,
        max_lr=args.lr,
        min_lr=args.min_lr,
    )


def validate_file_pattern(pattern: str, description: str = "pattern") -> None:
    """Validate that a file pattern matches at least one file.

    Args:
        pattern: Glob pattern to validate
        description: Description for error messages

    Raises:
        ValueError: If no files match the pattern
    """
    files = glob.glob(pattern)
    if len(files) == 0:
        raise ValueError(f"No files found matching {description}: {pattern}")


def validate_checkpoint_path(path: str) -> None:
    """Validate that a checkpoint path exists.

    Args:
        path: Path to checkpoint file

    Raises:
        FileNotFoundError: If checkpoint doesn't exist
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")


def add_common_training_args(parser) -> None:
    """Add common training arguments to an argument parser.

    Args:
        parser: argparse.ArgumentParser instance
    """
    # Required arguments
    parser.add_argument("--name", type=str, required=True, help="Name of the run")
    parser.add_argument(
        "--train_pattern",
        type=str,
        required=True,
        help="Glob pattern for training data",
    )
    parser.add_argument(
        "--val_pattern",
        type=str,
        required=True,
        help="Glob pattern for validation data",
    )
    parser.add_argument("--vocab_size", type=int, required=True, help="Size of vocabulary")
    parser.add_argument("--seq_length", type=int, required=True, help="Length of sequence")

    # Model configuration
    parser.add_argument(
        "--model_size",
        type=str,
        default="nano",
        choices=["nano", "small", "base", "large", "xl"],
        help="Model size configuration",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=None,
        help="Chunk size for sequence processing (None for no chunking)",
    )

    # Training parameters
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)

    # Optimization parameters
    parser.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum learning rate")
    parser.add_argument(
        "--lr_warmup_epochs",
        type=int,
        default=5,
        help="Number of epochs for learning rate warmup",
    )
    parser.add_argument("--grad_clip", type=float, default=1.0)

    # System parameters
    parser.add_argument("--logdir", type=str, default="./checkpoints")
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="WandB entity (team or username). If not set, uses default.",
    )

    # Flags
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--resume_best", action="store_true", help="Resume from best checkpoint")
    parser.add_argument(
        "--reset_wandb", action="store_true", help="Reset WandB run ID when resuming"
    )


def validate_training_args(args) -> None:
    """Validate common training arguments.

    Args:
        args: Parsed arguments namespace

    Raises:
        ValueError: If arguments are invalid
    """
    if args.min_lr > args.lr:
        raise ValueError("min_lr should be less than lr")
    if args.lr_warmup_epochs < 0:
        raise ValueError("lr_warmup_epochs should be non-negative")

    # Validate file patterns
    validate_file_pattern(args.train_pattern, "training data")
    validate_file_pattern(args.val_pattern, "validation data")


def get_wandb_init_kwargs(args, checkpoint=None) -> dict:
    """Get WandB initialization kwargs.

    Args:
        args: Parsed arguments with wandb_entity, resume, resume_best, reset_wandb, name
        checkpoint: Optional checkpoint dict with 'wandb' key

    Returns:
        Dict of kwargs for wandb.init or accelerator.init_trackers
    """
    should_resume = (args.resume or args.resume_best) and not args.reset_wandb

    kwargs = {
        "name": args.name,
        "settings": wandb.Settings(start_method="fork"),
        "resume": "must" if should_resume else None,
        "id": checkpoint["wandb"] if should_resume and checkpoint else None,
    }

    if args.wandb_entity:
        kwargs["entity"] = args.wandb_entity

    return kwargs


def create_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    use_fused = (
        torch.cuda.is_available() and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    )
    return torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=betas,
        fused=use_fused,
    )


# Re-exported for the per-model training scripts.
from medlatents.configs import MODEL_CONFIGS  # noqa: E402, F401
from medlatents.training import enable_cuda_optimizations  # noqa: E402, F401
