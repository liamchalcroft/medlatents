"""Train generation models on 2D MedMNIST tokenized data.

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
    # Autoregressive transformer
    python examples/train_medmnist2d_tokens.py \
        --tokens_path /path/to/tokenized_chestmnist.npz \
        --model transformer \
        --vocab_size 512 --seq_len 64 --epochs 50

    # MaskGIT
    python examples/train_medmnist2d_tokens.py \
        --tokens_path /path/to/tokenized_chestmnist.npz \
        --model maskgit \
        --vocab_size 512 --seq_len 64 --epochs 50

    # Discrete flow matching
    python examples/train_medmnist2d_tokens.py \
        --tokens_path /path/to/tokenized_chestmnist.npz \
        --model flow \
        --vocab_size 512 --seq_len 64 --epochs 50

    # D3PM discrete diffusion
    python examples/train_medmnist2d_tokens.py \
        --tokens_path /path/to/tokenized_chestmnist.npz \
        --model d3pm \
        --vocab_size 512 --seq_len 64 --epochs 50

    # Bayesian Flow Networks
    python examples/train_medmnist2d_tokens.py \
        --tokens_path /path/to/tokenized_chestmnist.npz \
        --model bayesian_flow \
        --vocab_size 512 --seq_len 64 --epochs 50

    # Continuous diffusion on VAE latents
    python examples/train_medmnist2d_tokens.py \
        --tokens_path /path/to/continuous_chestmnist.npz \
        --model diffusion \
        --latent_channels 4 --latent_shape 4 8 8 --epochs 200
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from medlatents.autoregressive import AutoregressiveTransformer
from medlatents.bayesian_flow import BayesianFlowTransformer
from medlatents.common.schedules import get_cosine_schedule_with_warmup
from medlatents.diffusion.continuous import ContinuousGaussianDiffusion
from medlatents.diffusion.d3pm import D3PM
from medlatents.diffusion.sedd import SEDD
from medlatents.flow_matching.continuous import RectifiedFlow
from medlatents.flow_matching.discrete import (
    get_loss_function,
    get_path,
    get_source_distribution,
)
from medlatents.maskgit import MaskGIT
from medlatents.networks.diffusion_transformer import ContinuousDiT, DiscreteDiT
from medlatents.training.discrete import (
    _check_loss_finite,
    autoregressive_loss,
    masked_token_loss,
    sample_mask_ratio,
)
from medlatents.utils import SpecialTokenIds, load_state_dict_compat

# Model types that use discrete tokens
DISCRETE_MODELS = ["transformer", "maskgit", "flow", "d3pm", "sedd", "bayesian_flow"]
# Model types that use continuous latents
CONTINUOUS_MODELS = ["diffusion", "continuous_flow"]


class MedMNISTTokenDataset(Dataset):
    """Dataset for loading pre-tokenized MedMNIST 2D data from NPZ files."""

    def __init__(
        self,
        npz_path: str,
        split: str = "train",
        token_type: Literal["discrete", "continuous"] = "discrete",
        return_labels: bool = False,
    ):
        self.split = split
        self.token_type = token_type
        self.return_labels = return_labels
        self.max_token: int | None = None

        # Support directory (per-split NPZ files) or single-file format
        if os.path.isdir(npz_path):
            split_file = os.path.join(npz_path, f"{split}.npz")
            data = np.load(split_file)
            for key in ("codes", "tokens"):
                if key in data:
                    self.tokens = torch.from_numpy(data[key].astype(np.int64))
                    break
            else:
                raise ValueError(
                    f"No 'codes' or 'tokens' key in {split_file}; available: {list(data.keys())}"
                )
            self.labels = data.get("labels")
        else:
            data = np.load(npz_path)
            if split == "train":
                self.tokens = torch.from_numpy(data["train_tokens"])
                self.labels = data.get("train_labels")
            elif split == "val":
                self.tokens = torch.from_numpy(data["val_tokens"])
                self.labels = data.get("val_labels")
            elif split == "test":
                self.tokens = torch.from_numpy(data["test_tokens"])
                self.labels = data.get("test_labels")
            else:
                raise ValueError(f"Unknown split: {split}")

        if token_type == "continuous":
            self.tokens = self.tokens.float()
        else:
            self.tokens = self.tokens.long()
            if self.tokens.numel() > 0:
                self.max_token = int(self.tokens.max().item())

        if self.labels is not None and return_labels:
            self.labels = (
                torch.from_numpy(self.labels)
                if isinstance(self.labels, np.ndarray)
                else self.labels
            )

    def __len__(self) -> int:
        return len(self.tokens)

    def __getitem__(self, idx: int):
        token = self.tokens[idx]
        if self.token_type == "discrete" and token.ndim > 1:
            token = token.reshape(-1)

        if self.return_labels and self.labels is not None:
            return token, self.labels[idx]
        return token


class MedMNISTContinuousDataset(Dataset):
    """Dataset for loading continuous latents from NPZ files."""

    def __init__(
        self,
        npz_path: str,
        split: str = "train",
        flatten: bool = False,
        normalize: bool = False,
        mean: float | None = None,
        std: float | None = None,
    ):
        self.split = split
        self.flatten = flatten

        # Support directory (per-split NPZ files) or single-file format
        if os.path.isdir(npz_path):
            split_file = os.path.join(npz_path, f"{split}.npz")
            data = np.load(split_file)
            if "latents" in data:
                self.latents = torch.from_numpy(data["latents"].astype(np.float32))
            else:
                raise ValueError(
                    f"No 'latents' key in {split_file}; available: {list(data.keys())}"
                )
        else:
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

        # Normalize to zero-mean unit-variance (needed for AE latents)
        if normalize:
            if mean is not None and std is not None:
                self.latent_mean = mean
                self.latent_std = std
            else:
                self.latent_mean = float(self.latents.mean())
                self.latent_std = float(self.latents.std())
            self.latents = (self.latents - self.latent_mean) / (self.latent_std + 1e-6)
        else:
            self.latent_mean = 0.0
            self.latent_std = 1.0

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, idx: int) -> torch.Tensor:
        latent = self.latents[idx]
        if self.flatten:
            latent = latent.flatten()
        return latent


def indices_to_sequence_2d(indices: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Convert 2D indices (B, H, W) to flattened sequence (B, H*W)."""
    B, h, w = indices.shape
    assert h == H and w == W, f"Expected ({H}, {W}), got ({h}, {w})"
    return indices.view(B, -1)


def sequence_to_indices_2d(seq: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Convert flattened sequence (B, H*W) back to 2D indices (B, H, W)."""
    B, _ = seq.shape
    return seq.view(B, H, W)


def _load_metadata(tokens_path: str) -> dict | None:
    """Try to load tokenizer metadata.json from alongside the tokens data.

    Looks for metadata in these locations (in order):
    - Directory format: ``{tokens_path}/metadata.json``
    - Single-file format: ``{tokens_path_stem}_metadata.json``

    Handles both the medlatents format (top-level ``vocab_size``) and the
    medtokenizers format (``config.num_embeddings``, ``config.levels``, etc.)
    and normalises to a dict with ``vocab_size`` at the top level.
    """
    if os.path.isdir(tokens_path):
        meta_path = os.path.join(tokens_path, "metadata.json")
    else:
        meta_path = os.path.splitext(tokens_path)[0] + "_metadata.json"

    if not os.path.exists(meta_path):
        return None

    with open(meta_path) as f:
        meta = json.load(f)

    # Already has top-level vocab_size (medlatents format) -- return as-is.
    if "vocab_size" in meta:
        return meta

    # Try to extract vocab_size from medtokenizers config block.
    config = meta.get("config", {})
    quantizer = config.get("quantizer", "")
    vocab_size = None

    if quantizer == "VQ" and "num_embeddings" in config:
        vocab_size = int(config["num_embeddings"])
    elif quantizer == "FSQ" and "levels" in config:
        v = 1
        for lv in config["levels"]:
            v *= int(lv)
        vocab_size = v
    elif quantizer == "LFQ":
        if "codebook_size" in config:
            vocab_size = int(config["codebook_size"])
        elif "codebook_dim" in config:
            vocab_size = 2 ** int(config["codebook_dim"])
    elif quantizer in ("RESFSQ", "MCQ"):
        if "levels" in config:
            v = 1
            for lv in config["levels"]:
                v *= int(lv)
            vocab_size = v
        elif "codebook_size" in config:
            vocab_size = int(config["codebook_size"])

    if vocab_size is not None:
        meta["vocab_size"] = vocab_size

    return meta


def _peek_sample(dataset: Dataset) -> torch.Tensor:
    """Get first sample tensor from Dataset or Subset."""
    if len(dataset) == 0:
        raise ValueError("Dataset is empty")
    sample = dataset[0]
    if isinstance(sample, tuple):
        sample = sample[0]
    return sample


def _dataset_max_token(dataset: Dataset) -> int:
    base_dataset = dataset.dataset if isinstance(dataset, torch.utils.data.Subset) else dataset
    max_token = getattr(base_dataset, "max_token", None)
    if max_token is not None:
        return int(max_token)
    sample = _peek_sample(dataset)
    return int(sample.max().item())


def _infer_discrete_data_contract(
    train_dataset: Dataset,
    val_dataset: Dataset,
    metadata: dict | None = None,
) -> tuple[int, int]:
    """Infer sequence length and minimum required vocab size from datasets.

    If *metadata* is provided (from a ``metadata.json`` written by the
    tokenization script), ``vocab_size`` is taken from it -- this avoids the
    silent bug where rare unused codes cause ``max(tokens) + 1`` to
    undercount the true vocabulary.
    """
    train_sample = _peek_sample(train_dataset)
    if train_sample.ndim != 1:
        raise ValueError(
            f"Expected flattened discrete tokens [seq_len], got shape {tuple(train_sample.shape)}"
        )
    seq_len = int(train_sample.numel())

    max_token = _dataset_max_token(train_dataset)
    val_sample = _peek_sample(val_dataset)
    if val_sample.ndim != 1:
        raise ValueError(
            f"Expected flattened discrete tokens [seq_len], got shape {tuple(val_sample.shape)}"
        )
    max_token = max(max_token, _dataset_max_token(val_dataset))

    if metadata and "vocab_size" in metadata:
        vocab_size = int(metadata["vocab_size"])
        if max_token >= vocab_size:
            raise ValueError(
                f"Observed token value {max_token} >= metadata vocab_size {vocab_size}. "
                "The metadata.json does not match the tokenized data."
            )
        if metadata.get("seq_len") and int(metadata["seq_len"]) != seq_len:
            print(
                f"[warn] metadata seq_len={metadata['seq_len']} != observed {seq_len}; "
                "using observed value"
            )
        return seq_len, vocab_size

    # Fallback: infer from data (may undercount if rare codes are unused).
    inferred_vocab = max_token + 1
    return seq_len, inferred_vocab


def _resolve_2d_spatial_shape(args) -> tuple[int, int]:
    if args.spatial_shape is not None:
        if len(args.spatial_shape) != 2:
            raise ValueError(f"--spatial_shape must be [H W], got {args.spatial_shape}")
        return int(args.spatial_shape[0]), int(args.spatial_shape[1])

    side = int(args.seq_len**0.5)
    if side * side != args.seq_len:
        raise ValueError(
            f"Cannot infer square spatial shape from seq_len={args.seq_len}. "
            "Provide --spatial_shape H W explicitly."
        )
    return side, side


def parse_args():
    parser = argparse.ArgumentParser(description="Train generation models on 2D MedMNIST tokens")

    parser.add_argument(
        "--tokens_path",
        type=str,
        required=True,
        help="Path to tokenized data: directory with {train,val,test}.npz or single NPZ file",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=[
            "transformer",
            "maskgit",
            "flow",
            "d3pm",
            "sedd",
            "bayesian_flow",
            "diffusion",
            "continuous_flow",
        ],
        default="transformer",
        help="Model type to train",
    )

    # Discrete model parameters
    parser.add_argument(
        "--vocab_size", type=int, default=512, help="Vocabulary size for discrete tokens"
    )
    parser.add_argument(
        "--seq_len", type=int, default=64, help="Sequence length for discrete tokens"
    )
    parser.add_argument(
        "--spatial_shape",
        type=int,
        nargs="+",
        default=None,
        help="Optional token grid shape [H W] for sample visualization",
    )

    # Continuous model parameters
    parser.add_argument(
        "--latent_channels", type=int, default=4, help="Latent channels for continuous tokens"
    )
    parser.add_argument(
        "--latent_shape", type=int, nargs="+", default=[4, 8, 8], help="Shape of latents (C, H, W)"
    )
    parser.add_argument(
        "--normalize_latents",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Normalize continuous latents to zero-mean unit-variance (recommended for AE)",
    )

    # Training parameters
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    # Validation and sampling
    parser.add_argument("--val_interval", type=int, default=5)
    parser.add_argument("--generate_samples_every", type=int, default=None)
    parser.add_argument("--sample_interval", type=int, default=10)

    # Model architecture
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=float, default=4.0)

    # General training settings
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
    parser.add_argument("--project_name", type=str, default="medmnist-tokens")

    # Checkpointing
    parser.add_argument("--logdir", type=str, default="checkpoints")
    parser.add_argument("--name", type=str, default="medmnist2d")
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
    parser.add_argument("--mask_schedule", type=str, default="cosine")

    # Flow matching parameters
    parser.add_argument("--scheduler_type", type=str, default="polynomial")
    parser.add_argument("--scheduler_power", type=float, default=2.0)
    parser.add_argument("--source_dist", type=str, default="uniform", choices=["uniform", "mask"])
    parser.add_argument(
        "--flow_loss_type",
        type=str,
        default="cross_entropy",
        choices=["cross_entropy", "generalized_kl"],
    )
    parser.add_argument("--time_eps", type=float, default=1e-3)

    # D3PM parameters
    parser.add_argument(
        "--d3pm_transition",
        type=str,
        default="absorbing",
        choices=["absorbing", "uniform", "gaussian"],
    )
    parser.add_argument(
        "--d3pm_loss_type",
        type=str,
        default="hybrid",
        choices=["hybrid", "vb", "cross_entropy"],
    )
    parser.add_argument("--d3pm_hybrid_coeff", type=float, default=0.001)

    # SEDD: --d3pm_transition picks the graph (absorbing or uniform); sampling uses
    # --diffusion_steps steps of the Tweedie tau-leaping sampler.

    # Continuous flow parameters
    parser.add_argument(
        "--base_std", type=float, default=1.0, help="Base distribution std for rectified flow"
    )
    parser.add_argument(
        "--flow_num_steps", type=int, default=100, help="ODE steps for flow matching sampling"
    )

    # Bayesian Flow parameters
    parser.add_argument(
        "--bfn_beta",
        type=float,
        default=None,
        help="BFN accuracy schedule beta. If not set, auto-computed from vocab_size "
        "using sqrt(2 * ln(vocab_size)) (Graves 2023 heuristic).",
    )
    parser.add_argument("--bfn_num_steps", type=int, default=1000)
    parser.add_argument(
        "--bfn_loss_type", type=str, default="discrete", choices=["discrete", "continuous"]
    )

    # System
    parser.add_argument("--use_fsdp", action="store_true")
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


def create_discrete_model(args, special_tokens: SpecialTokenIds | None = None) -> nn.Module:
    """Create discrete generation model based on model type."""
    if args.model == "transformer":
        model = AutoregressiveTransformer(
            seq_length=args.seq_len,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            special_tokens=special_tokens,
            gradient_checkpointing=True,
        )
    elif args.model == "maskgit":
        model = MaskGIT(
            seq_length=args.seq_len,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            special_tokens=special_tokens,
            gradient_checkpointing=True,
        )
    elif args.model == "flow":
        # Flow matching uses DiscreteDiT; enable masked vocab when source distribution includes mask token.
        model = DiscreteDiT(
            seq_length=args.seq_len,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            masked=args.source_dist == "mask",
            gradient_checkpointing=True,
            allow_dynamic_seq_length=True,
        )
    elif args.model == "d3pm":
        # D3PM with absorbing transitions requires an extra mask-token output class.
        model = DiscreteDiT(
            seq_length=args.seq_len,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            masked=args.d3pm_transition == "absorbing",
            gradient_checkpointing=True,
            allow_dynamic_seq_length=True,
        )
    elif args.model == "sedd":
        model = DiscreteDiT(
            seq_length=args.seq_len,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            masked=args.d3pm_transition == "absorbing",
            gradient_checkpointing=True,
            allow_dynamic_seq_length=True,
        )
    elif args.model == "bayesian_flow":
        if args.bfn_beta is None:
            # Graves 2023 heuristic: β ≈ sqrt(2 ln K) ensures the posterior
            # concentrates on the correct class by t=1 for vocab size K.
            args.bfn_beta = math.sqrt(2.0 * math.log(args.vocab_size))
            print(
                f"[info] Auto-computed bfn_beta={args.bfn_beta:.2f} for vocab_size={args.vocab_size}"
            )
        model = BayesianFlowTransformer(
            seq_length=args.seq_len,
            vocab_size=args.vocab_size,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            num_steps=args.bfn_num_steps,
            beta=args.bfn_beta,
            gradient_checkpointing=True,
            special_tokens=special_tokens,
        )
    else:
        raise ValueError(f"Unknown discrete model: {args.model}")

    return model


def create_continuous_model(args) -> nn.Module:
    """Create continuous generation model (diffusion)."""
    model = ContinuousDiT(
        seq_length=math.prod(args.latent_shape[1:]),
        in_channels=args.latent_channels,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        gradient_checkpointing=True,
    )

    return model


class BaseTrainer:
    """Shared optimisation loop; subclasses define ``compute_loss`` and ``sample``.

    ``compute_loss(batch, train)`` returns a scalar loss or ``(loss, metrics)``.
    ``sample(num_samples)`` returns token indices ``[N, H, W]`` (logged as an image)
    or continuous latents (logged as summary statistics).
    """

    caption = "samples"

    def __init__(self, model, train_loader, val_loader, args, accelerator):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.args = args
        self.accelerator = accelerator
        self.global_step = 0

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        self.use_ema = args.use_ema
        if self.use_ema:
            from torch_ema import ExponentialMovingAverage

            self.ema = ExponentialMovingAverage(model.parameters(), decay=args.ema_decay)

        self.model, self.optimizer, self.train_loader, self.val_loader = accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )
        if self.use_ema:
            self.ema.to(accelerator.device)

    @property
    def unwrapped_model(self) -> nn.Module:
        return self.accelerator.unwrap_model(self.model)

    def _get_lr(self) -> float:
        """Cosine schedule with 5% linear warmup, in optimizer steps."""
        accum = self.accelerator.gradient_accumulation_steps
        total_steps = self.args.epochs * (len(self.train_loader) // accum)
        return get_cosine_schedule_with_warmup(
            step=self.global_step // accum,
            warmup_steps=total_steps // 20,
            total_steps=total_steps,
            max_lr=self.args.lr,
            min_lr=self.args.min_lr,
        )

    def compute_loss(self, batch, train: bool = True):
        raise NotImplementedError

    def sample(self, num_samples: int) -> torch.Tensor:
        raise NotImplementedError

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        progress = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            disable=not self.accelerator.is_local_main_process,
        )
        progress.set_description(f"Epoch {epoch}")

        epoch_loss = 0.0
        for step, batch in progress:
            self.global_step = epoch * len(self.train_loader) + step

            with self.accelerator.accumulate(self.model):
                out = self.compute_loss(batch, train=True)
                loss, metrics = out if isinstance(out, tuple) else (out, {})

                _check_loss_finite(loss, self.global_step, "training")
                self.accelerator.backward(loss)

                lr = self._get_lr()
                if self.accelerator.sync_gradients:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = lr

                self.optimizer.step()
                self.optimizer.zero_grad()

                if self.use_ema and self.accelerator.sync_gradients:
                    self.ema.update()

            loss_value = loss.item()
            epoch_loss += loss_value
            log = {"train/loss": loss_value, "train/lr": lr}
            log.update({f"train/{k}": v for k, v in metrics.items()})
            self.accelerator.log(log, step=self.global_step)
            progress.set_postfix({"loss": f"{loss_value:.4f}", "lr": f"{lr:.6f}"})

        return epoch_loss / max(len(self.train_loader), 1)

    @contextlib.contextmanager
    def _eval_weights(self):
        """Evaluate with EMA weights (if enabled) in eval mode, restoring afterwards."""
        if self.use_ema:
            self.ema.store()
            self.ema.copy_to()
        self.model.eval()
        try:
            yield
        finally:
            if self.use_ema:
                self.ema.restore()
            self.model.train()

    @torch.inference_mode()
    def validate(self) -> float:
        """Mean validation loss with EMA weights.

        The RNG is re-seeded with ``args.seed`` so every validation pass draws the same
        noise levels / masks, making losses comparable across epochs for
        best-checkpoint selection.
        """
        device = self.accelerator.device
        fork_devices = [device] if device.type == "cuda" else []
        total = torch.zeros(2, device=device)
        with self._eval_weights(), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(self.args.seed)
            for batch in self.val_loader:
                out = self.compute_loss(batch, train=False)
                loss = out[0] if isinstance(out, tuple) else out
                total += torch.stack([loss.float() * len(batch), total.new_tensor(len(batch))])
        total = self.accelerator.reduce(total, reduction="sum")
        return (total[0] / total[1].clamp(min=1)).item()

    @torch.inference_mode()
    def generate_samples(self, epoch: int, num_samples: int = 4) -> torch.Tensor:
        with self._eval_weights():
            samples = self.sample(num_samples)

        if self.accelerator.is_main_process and self.args.use_wandb:
            if samples.dtype == torch.long:
                log = {
                    f"samples/epoch_{epoch}": wandb.Image(
                        self._preview(samples).cpu().numpy(),
                        caption=f"{self.caption} epoch {epoch}",
                    )
                }
            else:
                log = {
                    f"samples/epoch_{epoch}_mean": samples.mean().item(),
                    f"samples/epoch_{epoch}_std": samples.std().item(),
                }
            wandb.log(log)
        return samples

    def _to_grid(self, seq: torch.Tensor) -> torch.Tensor:
        """Token sequence [N, L] -> spatial grid (overridden for 3D)."""
        H, W = _resolve_2d_spatial_shape(self.args)
        return sequence_to_indices_2d(seq, H, W)

    def _preview(self, grid: torch.Tensor) -> torch.Tensor:
        """2D image of the first sample, for logging (overridden for 3D)."""
        return grid[0]

    def save_checkpoint(self, epoch: int, is_best: bool, metric: float):
        """Save ``checkpoint.pt`` or ``checkpoint_best.pt``; ``metric`` is the best val loss."""
        checkpoint = {
            "net": self.accelerator.get_state_dict(self.model),
            "opt": self.optimizer.state_dict(),
            "epoch": epoch,
            "metric": metric,
            "global_step": self.global_step,
            "args": vars(self.args),
        }
        if self.use_ema:
            checkpoint["ema"] = self.ema.state_dict()

        if self.accelerator.is_main_process:
            output_dir = os.path.join(self.args.logdir, self.args.name)
            os.makedirs(output_dir, exist_ok=True)
            filename = "checkpoint_best.pt" if is_best else "checkpoint.pt"
            torch.save(checkpoint, os.path.join(output_dir, filename))


class TransformerTrainer(BaseTrainer):
    """Autoregressive transformer: next-token prediction after a BOS token."""

    caption = "Transformer samples"

    def __init__(self, model, train_loader, val_loader, args, accelerator):
        self.bos_token = model.special_tokens.bos
        super().__init__(model, train_loader, val_loader, args, accelerator)

    def compute_loss(self, batch, train=True):
        return autoregressive_loss(self.model, batch, self.bos_token)

    def sample(self, num_samples):
        prompt = torch.full(
            (num_samples, 1), self.bos_token, dtype=torch.long, device=self.accelerator.device
        )
        seq = self.unwrapped_model.generate(
            prompt, max_length=self.args.seq_len + 1, temperature=0.9
        )
        return self._to_grid(seq[:, 1:])


class MaskGITTrainer(BaseTrainer):
    """MaskGIT: cross-entropy on masked positions.

    Training mask ratio follows a linear 0.15 -> 0.6 curriculum (``--use_curriculum``)
    or is drawn per sample from ``--mask_schedule``; validation always uses the
    per-sample cosine distribution so losses are comparable across epochs.
    """

    caption = "MaskGIT samples"

    def compute_loss(self, batch, train=True):
        if train and self.args.use_curriculum:
            progress = self.global_step / (self.args.epochs * len(self.train_loader))
            mask_ratio = 0.15 + 0.45 * progress
        else:
            schedule = self.args.mask_schedule if train else "cosine"
            mask_ratio = sample_mask_ratio(batch.shape[0], schedule, batch.device)
        loss = masked_token_loss(self.model, batch, mask_ratio)
        return loss, {"mask_ratio": float(torch.as_tensor(mask_ratio).float().mean())}

    def sample(self, num_samples):
        model = self.unwrapped_model
        x = torch.full(
            (num_samples, self.args.seq_len),
            model.mask_token,
            dtype=torch.long,
            device=self.accelerator.device,
        )
        return self._to_grid(model.generate(x, num_steps=12, temperature=0.9))


class FlowMatchingTrainer(BaseTrainer):
    """Discrete flow matching on a DiscreteDiT."""

    caption = "Flow samples"

    def __init__(self, model, train_loader, val_loader, args, accelerator):
        super().__init__(model, train_loader, val_loader, args, accelerator)
        self.path = get_path(args.scheduler_type, args.scheduler_power)
        self.loss_fn = get_loss_function(args.flow_loss_type, self.path)
        self.source_dist = get_source_distribution(args.source_dist, args.vocab_size)

    def compute_loss(self, batch, train=True):
        with torch.no_grad():
            x_0 = self.source_dist.sample_like(batch)
            t = torch.rand(batch.shape[0], device=batch.device) * (1.0 - self.args.time_eps)
            path_sample = self.path.sample(t=t, x_0=x_0, x_1=batch)

        logits = self.model(x=path_sample.x_t, t=t)
        if isinstance(self.loss_fn, nn.CrossEntropyLoss):
            loss = self.loss_fn(logits.flatten(0, 1), batch.flatten(0, 1))
        else:
            loss = self.loss_fn(logits=logits, x_1=batch, x_t=path_sample.x_t, t=t)
        return loss.mean()

    def sample(self, num_samples):
        from medlatents.flow_matching.core import MixtureDiscreteEulerSolver, ModelWrapper

        class WrappedModel(ModelWrapper):
            def forward(self, x, t, **extras):
                # Raw logits; the solver applies the softmax.
                return self.model(x=x, t=t, **extras).float()

        add_token = 1 if getattr(self.source_dist, "masked", False) else 0
        solver = MixtureDiscreteEulerSolver(
            model=WrappedModel(model=self.unwrapped_model),
            path=self.path,
            vocabulary_size=self.args.vocab_size + add_token,
        )
        x_init = self.source_dist.sample((num_samples, self.args.seq_len), self.accelerator.device)
        samples = solver.sample(x_init=x_init, step_size=1 / 100, verbose=False)
        return self._to_grid(samples)


class D3PMTrainer(BaseTrainer):
    """D3PM discrete diffusion on a DiscreteDiT."""

    caption = "D3PM samples"

    def __init__(self, model, train_loader, val_loader, args, accelerator):
        super().__init__(model, train_loader, val_loader, args, accelerator)
        self.d3pm = D3PM(
            num_classes=args.vocab_size,
            num_timesteps=args.diffusion_steps,
            schedule_type=args.diffusion_schedule,
            transition_type=args.d3pm_transition,
            hybrid_loss_coeff=args.d3pm_hybrid_coeff,
            device=accelerator.device,
        )

    def compute_loss(self, batch, train=True):
        return self.d3pm.compute_loss(self.model, batch, loss_type=self.args.d3pm_loss_type)

    def sample(self, num_samples):
        samples = self.d3pm.sample(
            self.unwrapped_model, (num_samples, self.args.seq_len), temperature=0.9
        )
        return self._to_grid(samples)


class SEDDTrainer(BaseTrainer):
    """Score entropy discrete diffusion (Lou et al., 2024): the DSE loss and its own sampler."""

    caption = "SEDD samples"

    def __init__(self, model, train_loader, val_loader, args, accelerator):
        super().__init__(model, train_loader, val_loader, args, accelerator)
        graph = "absorbing" if args.d3pm_transition == "absorbing" else "uniform"
        self.sedd = SEDD(args.vocab_size, graph=graph)

    def compute_loss(self, batch, train=True):
        return self.sedd.compute_loss(self.model, batch)

    def sample(self, num_samples):
        samples = self.sedd.sample(
            self.unwrapped_model,
            (num_samples, self.args.seq_len),
            num_steps=self.args.diffusion_steps,
            device=self.accelerator.device,
        )
        return self._to_grid(samples)


class BayesianFlowTrainer(BaseTrainer):
    """Bayesian Flow Networks."""

    caption = "BFN samples"

    def compute_loss(self, batch, train=True):
        return self.model.compute_loss(batch, loss_type=self.args.bfn_loss_type)

    def sample(self, num_samples):
        samples = self.unwrapped_model.sample(
            (num_samples, self.args.seq_len), num_steps=self.args.bfn_num_steps, temperature=0.9
        )
        return self._to_grid(samples)


def _flatten_latents(batch: torch.Tensor) -> torch.Tensor:
    """[B, C, *spatial] latents -> [B, prod(spatial), C] sequence for ContinuousDiT."""
    if batch.ndim >= 4:
        return batch.flatten(2).transpose(1, 2)
    return batch


class ContinuousDiffusionTrainer(BaseTrainer):
    """Gaussian latent diffusion on a ContinuousDiT."""

    def __init__(self, model, train_loader, val_loader, args, accelerator):
        super().__init__(model, train_loader, val_loader, args, accelerator)
        self.diffusion = ContinuousGaussianDiffusion(
            num_timesteps=args.diffusion_steps,
            schedule_type=args.diffusion_schedule,
            device=accelerator.device,
        )

    def compute_loss(self, batch, train=True):
        return self.diffusion.compute_loss(self.model, _flatten_latents(batch))

    def sample(self, num_samples):
        shape = (num_samples, math.prod(self.args.latent_shape[1:]), self.args.latent_channels)
        return self.diffusion.sample(self.unwrapped_model, shape, temperature=0.9)


class ContinuousFlowTrainer(BaseTrainer):
    """Rectified flow on a ContinuousDiT."""

    def __init__(self, model, train_loader, val_loader, args, accelerator):
        super().__init__(model, train_loader, val_loader, args, accelerator)
        self.flow = RectifiedFlow(
            latent_shape=(math.prod(args.latent_shape[1:]), args.latent_channels),
            base_std=args.base_std,
            device=accelerator.device,
        )

    def compute_loss(self, batch, train=True):
        return self.flow.compute_loss(self.model, _flatten_latents(batch))

    def sample(self, num_samples):
        return self.flow.sample(
            self.unwrapped_model, num_samples, num_steps=self.args.flow_num_steps
        )


TRAINERS: dict[str, type[BaseTrainer]] = {
    "transformer": TransformerTrainer,
    "maskgit": MaskGITTrainer,
    "flow": FlowMatchingTrainer,
    "d3pm": D3PMTrainer,
    "sedd": SEDDTrainer,
    "bayesian_flow": BayesianFlowTrainer,
    "diffusion": ContinuousDiffusionTrainer,
    "continuous_flow": ContinuousFlowTrainer,
}


def get_trainer(model, train_loader, val_loader, args, accelerator) -> BaseTrainer:
    """Get appropriate trainer based on model type."""
    if args.model not in TRAINERS:
        raise ValueError(f"Unknown model type: {args.model}")
    return TRAINERS[args.model](model, train_loader, val_loader, args, accelerator)


def load_checkpoint(checkpoint_dir: str, best: bool = False) -> dict | None:
    """Load checkpoint if exists."""
    filename = "checkpoint_best.pt" if best else "checkpoint.pt"
    path = os.path.join(checkpoint_dir, filename)
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def run_training(trainer: BaseTrainer, args, accelerator: Accelerator) -> None:
    """Resume (optionally), then train/validate/checkpoint/sample for ``args.epochs``."""
    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume or args.resume_best:
        checkpoint = load_checkpoint(os.path.join(args.logdir, args.name), best=args.resume_best)
        if checkpoint is not None:
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_val_loss = checkpoint.get("metric", best_val_loss)
            load_state_dict_compat(trainer.model, checkpoint["net"])
            trainer.optimizer.load_state_dict(checkpoint["opt"])
            trainer.global_step = checkpoint.get("global_step", 0)
            if args.use_ema and "ema" in checkpoint:
                trainer.ema.load_state_dict(checkpoint["ema"])
            accelerator.print(f"Resumed from epoch {start_epoch}")
        else:
            accelerator.print("No checkpoint found, starting from scratch")

    if args.use_wandb:
        accelerator.init_trackers(
            args.project_name,
            config=vars(args),
            init_kwargs={
                "wandb": {
                    "entity": args.wandb_entity,
                    "name": args.name,
                    "settings": wandb.Settings(start_method="fork"),
                }
            },
        )

    for epoch in range(start_epoch, args.epochs):
        train_loss = trainer.train_epoch(epoch)

        if (epoch + 1) % args.val_interval == 0:
            val_loss = trainer.validate()
            accelerator.log(
                {"epoch": epoch, "train/epoch_loss": train_loss, "val/loss": val_loss},
                step=trainer.global_step,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                trainer.save_checkpoint(epoch, is_best=True, metric=best_val_loss)
                accelerator.print(f"New best validation loss: {val_loss:.4f}")
            trainer.save_checkpoint(epoch, is_best=False, metric=best_val_loss)

        if args.generate_samples_every and (epoch + 1) % args.generate_samples_every == 0:
            try:
                trainer.generate_samples(epoch)
            except (ValueError, RuntimeError) as e:
                accelerator.print(f"[warn] Sample generation skipped: {e}")

    accelerator.end_training()
    accelerator.print(f"Training complete. Best val loss: {best_val_loss:.4f}")


def main():
    args = parse_args()

    set_seed(args.seed)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision if args.mixed_precision != "none" else None,
        log_with="wandb" if args.use_wandb else None,
    )

    os.makedirs(os.path.join(args.logdir, args.name), exist_ok=True)

    # Determine token type based on model
    is_discrete = args.model in DISCRETE_MODELS

    if is_discrete:
        train_dataset = MedMNISTTokenDataset(args.tokens_path, split="train", token_type="discrete")
        val_dataset = MedMNISTTokenDataset(args.tokens_path, split="val", token_type="discrete")

        if args.train_samples:
            train_dataset = torch.utils.data.Subset(
                train_dataset, range(min(args.train_samples, len(train_dataset)))
            )
        if args.val_samples:
            val_dataset = torch.utils.data.Subset(
                val_dataset, range(min(args.val_samples, len(val_dataset)))
            )

        metadata = _load_metadata(args.tokens_path)
        inferred_seq_len, inferred_vocab_size = _infer_discrete_data_contract(
            train_dataset,
            val_dataset,
            metadata=metadata,
        )
        if metadata and "vocab_size" in metadata:
            print(f"[info] Using vocab_size={inferred_vocab_size} from metadata.json")
        if inferred_seq_len != args.seq_len:
            print(
                f"[info] Overriding --seq_len from {args.seq_len} to inferred dataset length {inferred_seq_len}"
            )
            args.seq_len = inferred_seq_len
        if inferred_vocab_size != args.vocab_size:
            if args.vocab_size < inferred_vocab_size:
                print(
                    f"[info] Increasing --vocab_size from {args.vocab_size} to {inferred_vocab_size}"
                )
            elif metadata and "vocab_size" in metadata:
                # Metadata is authoritative -- override even if CLI was higher
                print(
                    f"[info] Setting --vocab_size from {args.vocab_size} to metadata value {inferred_vocab_size}"
                )
            else:
                # CLI value is higher than data-inferred; keep CLI value (user may
                # know the true vocab is larger than what appears in this split)
                inferred_vocab_size = args.vocab_size
            args.vocab_size = inferred_vocab_size

        base_train = (
            train_dataset.dataset
            if isinstance(train_dataset, torch.utils.data.Subset)
            else train_dataset
        )
        if getattr(base_train, "tokens", None) is not None and base_train.tokens.ndim >= 3:
            inferred_spatial_shape = list(base_train.tokens.shape[1:])
            if args.spatial_shape != inferred_spatial_shape:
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

    else:  # continuous
        train_dataset = MedMNISTContinuousDataset(
            args.tokens_path,
            split="train",
            normalize=args.normalize_latents,
        )
        # Use train-split statistics for val/test normalization
        val_dataset = MedMNISTContinuousDataset(
            args.tokens_path,
            split="val",
            normalize=args.normalize_latents,
            mean=train_dataset.latent_mean,
            std=train_dataset.latent_std,
        )

        # Store normalization parameters in args for checkpoint serialization
        args.latent_mean = train_dataset.latent_mean
        args.latent_std = train_dataset.latent_std

        if args.normalize_latents:
            print(
                f"[info] Normalizing latents with mean={train_dataset.latent_mean:.4f}, "
                f"std={train_dataset.latent_std:.4f}"
            )

        if args.train_samples:
            train_dataset = torch.utils.data.Subset(
                train_dataset, range(min(args.train_samples, len(train_dataset)))
            )
        if args.val_samples:
            val_dataset = torch.utils.data.Subset(
                val_dataset, range(min(args.val_samples, len(val_dataset)))
            )

        sample_latent = _peek_sample(train_dataset)
        if sample_latent.ndim == 3:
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
