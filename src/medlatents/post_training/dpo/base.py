"""DPO loss and the training loop shared by the model-specific DPO trainers.

References:
- DPO: "Direct Preference Optimization" (Rafailov et al., 2023)
- IPO: "A General Theoretical Paradigm" (Azar et al., 2023)
- KTO: "Kahneman-Tversky Optimization" (Ethayarajh et al., 2024)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import Tensor
from torch.utils.data import DataLoader
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

from .._common import build_accelerator, warmup_cosine_lr_scale
from ..configs import PostTrainingConfig
from ..preference.data import PreferenceDataset, collate_preference_pairs


@dataclass
class DPOOutput:
    """Output from DPO loss computation.

    Attributes:
        loss: The total DPO loss
        chosen_rewards: Implicit rewards for chosen samples (log-prob ratio)
        rejected_rewards: Implicit rewards for rejected samples
        accuracy: Fraction where chosen_reward > rejected_reward
        reward_margin: Mean (chosen_reward - rejected_reward)
    """

    loss: Tensor
    chosen_rewards: Tensor
    rejected_rewards: Tensor
    accuracy: Tensor
    reward_margin: Tensor

    def to_dict(self) -> dict[str, float]:
        """Convert to logging dictionary."""
        return {
            "loss": self.loss.item(),
            "accuracy": self.accuracy.item(),
            "reward_margin": self.reward_margin.item(),
            "chosen_rewards": self.chosen_rewards.mean().item(),
            "rejected_rewards": self.rejected_rewards.mean().item(),
        }


class DPOLoss(nn.Module):
    """Pairwise preference loss on policy/reference sequence log-probabilities.

    With log-ratios ``h_w = log pi(y_w) - log pi_ref(y_w)`` (and ``h_l`` likewise),
    implicit rewards are ``r = beta * h`` and ``loss_type`` selects:

    - ``sigmoid``: DPO, ``-log sigmoid(r_w - r_l)``; ``label_smoothing`` eps gives
      conservative DPO, ``-(1-eps) log sigmoid(d) - eps log sigmoid(-d)``.
    - ``hinge``: ``relu(1 - (r_w - r_l))`` (SLiC-style).
    - ``ipo``: IPO, ``(h_w - h_l - 1/(2 beta))^2``.
    - ``kto``: paired KTO, ``1 - sigmoid(beta (h_w - z_l))`` and
      ``1 - sigmoid(beta (z_w - h_l))`` where ``z`` is the batch-mean log-ratio,
      clamped at 0 and detached (the KL reference point).
    - ``disco``: kept for backward compatibility; identical to ``sigmoid``.

    ``margin`` (one value in [0, 1] per pair, from ``PreferencePair.margin``)
    multiplies ``r_w - r_l`` before the loss, so weak preferences give weaker
    gradients; it is ignored by ``kto``. With ``reference_free=True`` the
    reference log-probs are taken to be 0.
    """

    def __init__(
        self,
        beta: float = 0.1,
        loss_type: Literal["sigmoid", "hinge", "ipo", "kto", "disco"] = "sigmoid",
        label_smoothing: float = 0.0,
        reference_free: bool = False,
        kto_desirable_weight: float = 1.0,
        kto_undesirable_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.beta = beta
        self.loss_type = loss_type
        self.label_smoothing = label_smoothing
        self.reference_free = reference_free
        self.kto_desirable_weight = kto_desirable_weight
        self.kto_undesirable_weight = kto_undesirable_weight

    def forward(
        self,
        chosen_logprobs: Tensor,
        rejected_logprobs: Tensor,
        ref_chosen_logprobs: Tensor | None = None,
        ref_rejected_logprobs: Tensor | None = None,
        margin: Tensor | None = None,
    ) -> DPOOutput:
        """Compute the loss from per-sequence log-probs of shape [batch]."""
        if self.reference_free:
            chosen_logratios = chosen_logprobs
            rejected_logratios = rejected_logprobs
        else:
            if ref_chosen_logprobs is None or ref_rejected_logprobs is None:
                raise ValueError("Reference log probs required when reference_free=False")
            chosen_logratios = chosen_logprobs - ref_chosen_logprobs
            rejected_logratios = rejected_logprobs - ref_rejected_logprobs

        chosen_rewards = self.beta * chosen_logratios
        rejected_rewards = self.beta * rejected_logratios
        logits = chosen_rewards - rejected_rewards
        if margin is not None:
            logits = margin * logits

        if self.loss_type in ("sigmoid", "disco"):
            eps = self.label_smoothing
            loss = -(1 - eps) * F.logsigmoid(logits) - eps * F.logsigmoid(-logits)
        elif self.loss_type == "hinge":
            loss = F.relu(1.0 - logits)
        elif self.loss_type == "ipo":
            loss = (logits / self.beta - 0.5 / self.beta).pow(2)
        elif self.loss_type == "kto":
            chosen_kl = chosen_logratios.detach().mean().clamp(min=0)
            rejected_kl = rejected_logratios.detach().mean().clamp(min=0)
            loss = torch.cat(
                [
                    self.kto_desirable_weight
                    * (1 - torch.sigmoid(self.beta * (chosen_logratios - rejected_kl))),
                    self.kto_undesirable_weight
                    * (1 - torch.sigmoid(self.beta * (chosen_kl - rejected_logratios))),
                ]
            )
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        with torch.no_grad():
            accuracy = (chosen_rewards > rejected_rewards).float().mean()
            reward_margin = (chosen_rewards - rejected_rewards).mean()

        return DPOOutput(
            loss=loss.mean(),
            chosen_rewards=chosen_rewards,
            rejected_rewards=rejected_rewards,
            accuracy=accuracy,
            reward_margin=reward_margin,
        )


class BaseDPOTrainer(ABC):
    """DPO training loop shared by all model types.

    Subclasses implement :meth:`compute_logprobs` (a per-sequence log-likelihood
    or a surrogate such as a negative ELBO) and may override
    :meth:`prepare_batch`. ``ref_model`` is frozen; with ``ref_model=None`` or
    ``config.reference_free`` the loss is reference-free.

    Stochastic estimators (masking, timestep and noise sampling) are evaluated
    with common random numbers: within one step the policy and the reference,
    on both the chosen and the rejected sample, see the same random draws, as
    in Diffusion-DPO. Otherwise ``log pi - log pi_ref`` is dominated by
    estimator noise rather than by the difference between the two models.
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        accelerator: Accelerator | None = None,
    ) -> None:
        self.model = model
        self.ref_model = ref_model
        self.config = config
        self.reference_free = ref_model is None or config.reference_free
        self.accelerator = accelerator or build_accelerator(config)

        if config.seed is not None:
            set_seed(config.seed)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.ema = None
        if config.use_ema:
            self.ema = ExponentialMovingAverage(model.parameters(), decay=config.ema_decay)

        self.loss_fn = DPOLoss(
            beta=config.beta,
            loss_type=config.loss_type,
            label_smoothing=config.label_smoothing,
            reference_free=self.reference_free,
        )

        if self.ref_model is not None:
            self.ref_model.eval()
            self.ref_model.requires_grad_(False)

        self.model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)
        if self.ref_model is not None:
            self.ref_model = self.accelerator.prepare(self.ref_model)
        if self.ema is not None:
            self.ema.to(self.accelerator.device)

        self.global_step = 0
        self.best_accuracy = 0.0

    @abstractmethod
    def compute_logprobs(self, model: nn.Module, samples: Tensor, **kwargs: Any) -> Tensor:
        """Log-probability (or surrogate) of each sample in ``samples`` [batch, seq] -> [batch]."""
        raise NotImplementedError

    def prepare_batch(self, batch: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        """Return (chosen, rejected, margin, extra model kwargs) on the training device."""
        chosen = batch["chosen"].to(self.accelerator.device)
        rejected = batch["rejected"].to(self.accelerator.device)
        margin = batch["margin"].to(self.accelerator.device)
        return chosen, rejected, margin, {}

    @contextmanager
    def _common_random_numbers(self, seed: int) -> Iterator[None]:
        """Run the body with the RNG seeded to ``seed``, restoring the RNG afterwards."""
        device = self.accelerator.device
        cuda_devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(seed)
            for d in cuda_devices:
                with torch.cuda.device(d):
                    torch.cuda.manual_seed(seed)
            yield

    def _logprobs(
        self, model: nn.Module, samples: Tensor, seed: int, extra_kwargs: dict[str, Any]
    ) -> Tensor:
        with self._common_random_numbers(seed):
            return self.compute_logprobs(model, samples, **extra_kwargs)

    def _policy_and_ref_logprobs(
        self, chosen: Tensor, rejected: Tensor, extra_kwargs: dict[str, Any]
    ) -> dict[str, Tensor | None]:
        """Policy and (gradient-free) reference log-probs for a batch, on shared randomness."""
        seed = int(torch.randint(0, 2**62, (1,)).item())
        out: dict[str, Tensor | None] = {
            "chosen_logprobs": self._logprobs(self.model, chosen, seed, extra_kwargs),
            "rejected_logprobs": self._logprobs(self.model, rejected, seed, extra_kwargs),
            "ref_chosen_logprobs": None,
            "ref_rejected_logprobs": None,
        }
        if not self.reference_free:
            with torch.no_grad():
                out["ref_chosen_logprobs"] = self._logprobs(
                    self.ref_model, chosen, seed, extra_kwargs
                )
                out["ref_rejected_logprobs"] = self._logprobs(
                    self.ref_model, rejected, seed, extra_kwargs
                )
        return out

    def train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        """One optimisation step on a collated preference batch; returns metrics."""
        chosen, rejected, margin, extra_kwargs = self.prepare_batch(batch)
        output = self.loss_fn(
            **self._policy_and_ref_logprobs(chosen, rejected, extra_kwargs), margin=margin
        )

        self.accelerator.backward(output.loss)
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        if self.ema is not None:
            self.ema.update()

        return output.to_dict()

    def train(
        self,
        dataset: PreferenceDataset,
        val_dataset: PreferenceDataset | None = None,
    ) -> dict[str, list[float]]:
        """Run full training loop.

        Args:
            dataset: Training preference dataset
            val_dataset: Optional validation dataset

        Returns:
            Dictionary of training history
        """
        # Create dataloaders
        train_loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_preference_pairs,
            drop_last=True,
        )
        if len(train_loader) == 0:
            raise ValueError(
                f"Dataset has {len(dataset)} pairs, fewer than batch_size={self.config.batch_size}"
            )
        train_loader = self.accelerator.prepare(train_loader)

        val_loader = None
        if val_dataset is not None:
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                collate_fn=collate_preference_pairs,
            )
            val_loader = self.accelerator.prepare(val_loader)

        # Initialize wandb if configured
        if self.config.wandb_project:
            self.accelerator.init_trackers(
                project_name=self.config.wandb_project,
                config=self.config.to_dict(),
                init_kwargs={
                    "wandb": {
                        "entity": self.config.wandb_entity,
                        "name": self.config.run_name,
                    }
                },
            )

        # Create log directory
        os.makedirs(self.config.logdir, exist_ok=True)

        # Training history
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
        }

        # Learning rate schedule
        total_steps = self.config.max_steps
        warmup_steps = self.config.warmup_steps

        # Training loop
        self.model.train()
        pbar = tqdm(total=total_steps, desc="DPO Training")

        while self.global_step < total_steps:
            for batch in train_loader:
                if self.global_step >= total_steps:
                    break

                lr_scale = warmup_cosine_lr_scale(self.global_step, warmup_steps, total_steps)
                lr = self.config.lr * lr_scale
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                # Training step
                with self.accelerator.accumulate(self.model):
                    metrics = self.train_step(batch)

                self.global_step += 1

                # Logging
                if self.global_step % self.config.log_every == 0:
                    metrics["lr"] = lr
                    if self.accelerator.is_main_process:
                        self.accelerator.log(metrics, step=self.global_step)
                    pbar.set_postfix(
                        loss=f"{metrics['loss']:.4f}",
                        acc=f"{metrics['accuracy']:.4f}",
                    )
                    history["train_loss"].append(metrics["loss"])
                    history["train_accuracy"].append(metrics["accuracy"])

                # Validation
                if val_loader and self.global_step % self.config.eval_every == 0:
                    val_metrics = self.validate(val_loader)
                    history["val_accuracy"].append(val_metrics["accuracy"])

                    if val_metrics["accuracy"] > self.best_accuracy:
                        self.best_accuracy = val_metrics["accuracy"]
                        self.save_checkpoint("best")

                # Checkpointing
                if self.global_step % self.config.save_every == 0:
                    self.save_checkpoint("latest")

                pbar.update(1)

        pbar.close()

        if self.config.wandb_project:
            self.accelerator.end_training()

        return history

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> dict[str, float]:
        """Preference accuracy and reward margin on ``val_loader`` (EMA weights if enabled)."""
        self.model.eval()

        # Use EMA weights if available
        if self.ema is not None:
            self.ema.store()
            self.ema.copy_to()

        total_accuracy = 0.0
        total_margin = 0.0
        num_batches = 0

        for batch in val_loader:
            chosen, rejected, margin, extra_kwargs = self.prepare_batch(batch)
            output = self.loss_fn(
                **self._policy_and_ref_logprobs(chosen, rejected, extra_kwargs), margin=margin
            )
            total_accuracy += output.accuracy.item()
            total_margin += output.reward_margin.item()
            num_batches += 1

        # Restore original weights
        if self.ema is not None:
            self.ema.restore()

        self.model.train()

        metrics = {
            "accuracy": total_accuracy / max(num_batches, 1),
            "reward_margin": total_margin / max(num_batches, 1),
        }

        if self.accelerator.is_main_process:
            self.accelerator.log(
                {f"val/{k}": v for k, v in metrics.items()},
                step=self.global_step,
            )

        return metrics

    def save_checkpoint(self, name: str = "latest") -> None:
        """Save training checkpoint.

        Args:
            name: Checkpoint name (e.g., "latest", "best", "step_1000")
        """
        checkpoint_path = os.path.join(self.config.logdir, f"checkpoint_{name}.pt")

        # Unwrap model for saving
        unwrapped_model = self.accelerator.unwrap_model(self.model)

        checkpoint = {
            "model": unwrapped_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.global_step,
            "config": self.config.to_dict(),
            "best_accuracy": self.best_accuracy,
        }

        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()

        self.accelerator.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint.

        Args:
            path: Path to checkpoint file
        """
        # save_checkpoint stores only state_dicts/ints/floats and config.to_dict()
        # (a primitives dict), so the checkpoint contains no arbitrary Python objects.
        checkpoint = torch.load(path, map_location=self.accelerator.device, weights_only=True)

        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["step"]
        self.best_accuracy = checkpoint.get("best_accuracy", 0.0)

        if self.ema is not None and "ema" in checkpoint:
            self.ema.load_state_dict(checkpoint["ema"])


__all__ = [
    "DPOLoss",
    "DPOOutput",
    "BaseDPOTrainer",
]
