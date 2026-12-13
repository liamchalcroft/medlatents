"""Train generation models on 3D MedMNIST tokenized data.

Supports all model types with both discrete and continuous tokenizers:

Discrete tokenizers (VQ, FSQ, LFQ, RESFSQ):
- transformer: Autoregressive transformer (causal, left-to-right)
- maskgit: MaskGIT bidirectional transformer (parallel, iterative)
- flow: Discrete flow matching (continuous-time discrete flows)
- d3pm: D3PM discrete diffusion (absorbing/uniform transitions)
- bayesian_flow: Bayesian Flow Networks (information-theoretic)

Continuous tokenizers (VAE):
- diffusion: Continuous Gaussian diffusion

Usage:
    # Autoregressive transformer on 3D tokens
    python examples/train_medmnist3d_tokens.py \
        --tokens_path /path/to/tokenized_organmnist3d.npz \
        --model transformer \
        --vocab_size 512 --seq_len 512 --spatial_shape 8 8 8 --epochs 100

    # D3PM on 3D tokens
    python examples/train_medmnist3d_tokens.py \
        --tokens_path /path/to/tokenized_organmnist3d.npz \
        --model d3pm \
        --vocab_size 512 --seq_len 512 --epochs 100

    # Continuous diffusion on 3D VAE latents
    python examples/train_medmnist3d_tokens.py \
        --tokens_path /path/to/continuous_organmnist3d.npz \
        --model diffusion \
        --latent_channels 4 --latent_shape 4 8 8 8 --epochs 200
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Literal

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_medmnist2d_tokens as base  # noqa: E402
from train_medmnist2d_tokens import (  # noqa: E402
    _infer_discrete_data_contract,
    _peek_sample,
    create_continuous_model,
    create_discrete_model,
    run_training,
)

DISCRETE_MODELS = ["transformer", "maskgit", "flow", "d3pm", "bayesian_flow"]
CONTINUOUS_MODELS = ["diffusion"]


class MedMNIST3DTokenDataset(Dataset):
    """Dataset for loading pre-tokenized MedMNIST 3D data from NPZ files."""

    def __init__(
        self,
        npz_path: str,
        split: str = "train",
        token_type: Literal["discrete", "continuous"] = "discrete",
    ):
        self.split = split
        self.token_type = token_type
        self.max_token: int | None = None

        data = np.load(npz_path)
        if split == "train":
            self.tokens = torch.from_numpy(data["train_tokens"])
        elif split == "val":
            self.tokens = torch.from_numpy(data["val_tokens"])
        elif split == "test":
            self.tokens = torch.from_numpy(data["test_tokens"])
        else:
            raise ValueError(f"Unknown split: {split}")

        if token_type == "continuous":
            self.tokens = self.tokens.float()
        else:
            self.tokens = self.tokens.long()
            if self.tokens.numel() > 0:
                self.max_token = int(self.tokens.max().item())

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int):
        token = self.tokens[idx]
        if self.token_type == "discrete" and token.ndim > 1:
            token = token.reshape(-1)
        return token


class MedMNIST3DContinuousDataset(Dataset):
    """Dataset for loading continuous latents from NPZ files."""

    def __init__(self, npz_path: str, split: str = "train"):
        self.split = split

        data = np.load(npz_path)
        if split == "train":
            self.latents = torch.from_numpy(data["train_latents"])
        elif split == "val":
            self.latents = torch.from_numpy(data["val_latents"])
        elif split == "test":
            self.latents = torch.from_numpy(data["test_latents"])
        else:
            raise ValueError(f"Unknown split: {split}")

        self.latents = self.latents.float()

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.latents[idx]


def sequence_to_indices_3d(seq: torch.Tensor, H: int, W: int, D: int) -> torch.Tensor:
    """Convert flattened sequence (B, H*W*D) back to 3D indices (B, H, W, D)."""
    B, _ = seq.shape
    return seq.view(B, H, W, D)


class _Volume:
    """Mixin: reshape token samples to volumes and log their middle slice."""

    def _to_grid(self, seq):
        return sequence_to_indices_3d(seq, *self.args.spatial_shape)

    def _preview(self, grid):
        return grid[0, grid.shape[1] // 2]


TRAINERS = {
    name: type(f"{cls.__name__}3D", (_Volume, cls), {})
    for name, cls in base.TRAINERS.items()
    if name in DISCRETE_MODELS + CONTINUOUS_MODELS
}


def get_trainer(model, train_loader, val_loader, args, accelerator) -> base.BaseTrainer:
    if args.model not in TRAINERS:
        raise ValueError(f"Unknown model type: {args.model}")
    return TRAINERS[args.model](model, train_loader, val_loader, args, accelerator)


def parse_args():
    parser = argparse.ArgumentParser(description="Train generation models on 3D MedMNIST tokens")

    parser.add_argument(
        "--tokens_path", type=str, required=True, help="Path to NPZ file with tokenized data"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["transformer", "maskgit", "flow", "d3pm", "bayesian_flow", "diffusion"],
        default="transformer",
        help="Model type to train",
    )

    # Discrete model parameters
    parser.add_argument("--vocab_size", type=int, default=512)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--spatial_shape", type=int, nargs="+", default=[8, 8, 8])

    # Continuous model parameters
    parser.add_argument("--latent_channels", type=int, default=4)
    parser.add_argument("--latent_shape", type=int, nargs="+", default=[4, 8, 8, 8])

    # Training parameters
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    # Validation and sampling
    parser.add_argument("--val_interval", type=int, default=5)
    parser.add_argument("--generate_samples_every", type=int, default=None)

    # Model architecture
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=float, default=4.0)

    # General settings
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use_ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Exponential Moving Average weights",
    )
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument(
        "--use_wandb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Weights & Biases logging",
    )
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--project_name", type=str, default="medmnist3d-tokens")

    # Checkpointing
    parser.add_argument("--logdir", type=str, default="checkpoints")
    parser.add_argument("--name", type=str, default="medmnist3d")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume_best", action="store_true")

    # Continuous diffusion parameters
    parser.add_argument("--diffusion_steps", type=int, default=1000)
    parser.add_argument("--diffusion_schedule", type=str, default="cosine")

    # MaskGIT parameters
    parser.add_argument(
        "--use_curriculum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use progressive mask-ratio curriculum for MaskGIT training",
    )

    # Flow matching parameters
    parser.add_argument("--mask_schedule", type=str, default="cosine")
    parser.add_argument("--scheduler_type", type=str, default="polynomial")
    parser.add_argument("--scheduler_power", type=float, default=2.0)
    parser.add_argument("--source_dist", type=str, default="uniform", choices=["uniform", "mask"])
    parser.add_argument("--flow_loss_type", type=str, default="cross_entropy")
    parser.add_argument("--time_eps", type=float, default=1e-3)

    # D3PM parameters
    parser.add_argument("--d3pm_transition", type=str, default="absorbing")
    parser.add_argument("--d3pm_loss_type", type=str, default="hybrid")
    parser.add_argument("--d3pm_hybrid_coeff", type=float, default=0.001)

    # Bayesian Flow parameters
    parser.add_argument("--bfn_beta", type=float, default=1.0)
    parser.add_argument("--bfn_num_steps", type=int, default=1000)
    parser.add_argument("--bfn_loss_type", type=str, default="discrete")

    # System
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--train_samples", type=int, default=None)
    parser.add_argument("--val_samples", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument(
        "--pin_memory",
        action=argparse.BooleanOptionalAction,
        default=torch.cuda.is_available(),
        help="Enable pinned host memory for DataLoader",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision if args.mixed_precision != "none" else None,
        log_with="wandb" if args.use_wandb else None,
    )

    os.makedirs(os.path.join(args.logdir, args.name), exist_ok=True)

    is_discrete = args.model in DISCRETE_MODELS

    if is_discrete:
        train_dataset = MedMNIST3DTokenDataset(
            args.tokens_path, split="train", token_type="discrete"
        )
        val_dataset = MedMNIST3DTokenDataset(args.tokens_path, split="val", token_type="discrete")

        if args.train_samples:
            train_dataset = torch.utils.data.Subset(
                train_dataset, range(min(args.train_samples, len(train_dataset)))
            )
        if args.val_samples:
            val_dataset = torch.utils.data.Subset(
                val_dataset, range(min(args.val_samples, len(val_dataset)))
            )

        inferred_seq_len, inferred_vocab_size = _infer_discrete_data_contract(
            train_dataset, val_dataset
        )
        if inferred_seq_len != args.seq_len:
            print(
                f"[info] Overriding --seq_len from {args.seq_len} to inferred dataset length {inferred_seq_len}"
            )
            args.seq_len = inferred_seq_len
        if args.vocab_size < inferred_vocab_size:
            print(
                f"[info] Increasing --vocab_size from {args.vocab_size} to inferred minimum {inferred_vocab_size}"
            )
            args.vocab_size = inferred_vocab_size

        base_train = (
            train_dataset.dataset
            if isinstance(train_dataset, torch.utils.data.Subset)
            else train_dataset
        )
        token_shape = getattr(base_train, "tokens", None)
        if token_shape is not None and base_train.tokens.ndim >= 4:
            inferred_spatial_shape = list(base_train.tokens.shape[1:])
            if len(inferred_spatial_shape) == 3 and args.spatial_shape != inferred_spatial_shape:
                print(
                    f"[info] Overriding --spatial_shape from {args.spatial_shape} "
                    f"to inferred dataset shape {inferred_spatial_shape}"
                )
                args.spatial_shape = inferred_spatial_shape

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )

        model = create_discrete_model(args)
    else:
        train_dataset = MedMNIST3DContinuousDataset(args.tokens_path, split="train")
        val_dataset = MedMNIST3DContinuousDataset(args.tokens_path, split="val")

        if args.train_samples:
            train_dataset = torch.utils.data.Subset(
                train_dataset, range(min(args.train_samples, len(train_dataset)))
            )
        if args.val_samples:
            val_dataset = torch.utils.data.Subset(
                val_dataset, range(min(args.val_samples, len(val_dataset)))
            )

        sample_latent = _peek_sample(train_dataset)
        if sample_latent.ndim == 4:
            inferred_latent_shape = list(sample_latent.shape)
            if args.latent_shape != inferred_latent_shape:
                print(
                    f"[info] Overriding --latent_shape from {args.latent_shape} "
                    f"to inferred dataset shape {inferred_latent_shape}"
                )
                args.latent_shape = inferred_latent_shape
            args.latent_channels = inferred_latent_shape[0]

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )

        model = create_continuous_model(args)

    trainer = get_trainer(model, train_loader, val_loader, args, accelerator)
    run_training(trainer, args, accelerator)


if __name__ == "__main__":
    main()
