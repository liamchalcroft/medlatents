"""Self-Play Fine-Tuning (SPIN).

Each iteration freezes a copy of the current model (the "opponent" p_{theta_t}),
samples synthetic data from it, and trains the model with a DPO-style loss to
prefer real data over the opponent's samples, using the opponent as reference:

    L = loss(beta * [log p_theta(y)/p_t(y) - log p_theta(y')/p_t(y')]),  y real, y' ~ p_t

Reference:
- "Self-Play Fine-Tuning Converts Weak LMs to Strong LMs" (Chen et al., 2024)
"""

from __future__ import annotations

import copy
import logging
import math
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import Tensor
from torch.utils.data import DataLoader
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

from .._common import build_accelerator
from ..configs import PostTrainingConfig
from ..dpo.base import DPOLoss

logger = logging.getLogger(__name__)


class SPINTrainer:
    """SPIN trainer: iterative DPO of real data (chosen) against samples from a
    frozen copy of the model from the start of the iteration (rejected).

    Log-likelihoods: ``model_type="maskgit"`` uses a masked pseudo-likelihood over a
    random subset of positions (the same positions for model and opponent);
    otherwise ``model(x=y, t=0)`` is scored, which is only meaningful for models that
    accept clean input at t=0.

    Example:
        >>> trainer = SPINTrainer(model=model, config=config, vocab_size=1024)
        >>> trainer.train(data_loader, num_iterations=3)
    """

    def __init__(
        self,
        model: nn.Module,
        config: PostTrainingConfig,
        accelerator: Accelerator | None = None,
        vocab_size: int | None = None,
        generate_fn: Callable[[nn.Module, int, int], Tensor] | None = None,
        num_generation_steps: int = 50,
        model_type: str = "maskgit",
    ) -> None:
        """Initialize SPIN trainer.

        Args:
            model: Model to train
            config: Training configuration
            accelerator: Optional accelerator
            vocab_size: Vocabulary size
            generate_fn: Custom generation function (model, batch_size, seq_len) -> samples
            num_generation_steps: Steps for generation
            model_type: Model type for default generation
        """
        self.model = model
        self.config = config
        self.model_type = model_type
        self.num_generation_steps = num_generation_steps
        self.generate_fn = generate_fn

        if vocab_size is None:
            if hasattr(model, "vocab_size"):
                vocab_size = model.vocab_size
            else:
                raise ValueError("vocab_size must be provided")
        self.vocab_size = vocab_size

        self.accelerator = accelerator or build_accelerator(config)

        if config.seed is not None:
            set_seed(config.seed)

        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        # Setup EMA
        self.ema = None
        if config.use_ema:
            self.ema = ExponentialMovingAverage(model.parameters(), decay=config.ema_decay)

        # The opponent (frozen previous iterate) is the DPO reference.
        self.dpo_loss = DPOLoss(beta=config.beta, loss_type=config.loss_type)
        self.opponent: nn.Module | None = None

        # Prepare
        self.model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)

        if self.ema is not None:
            self.ema.to(self.accelerator.device)

        # State
        self.global_step = 0
        self.iteration = 0

    def refresh_opponent(self) -> None:
        """Freeze a copy of the current model as the opponent (sampler and DPO reference)."""
        opponent = copy.deepcopy(self.accelerator.unwrap_model(self.model))
        opponent.eval()
        for param in opponent.parameters():
            param.requires_grad = False
        self.opponent = opponent

    @torch.no_grad()
    def _generate_samples(
        self,
        batch_size: int,
        seq_length: int,
        model: nn.Module | None = None,
    ) -> Tensor:
        """Sample from ``model`` (default: the opponent, else the current model)."""
        device = self.accelerator.device
        if model is None:
            model = self.opponent if self.opponent is not None else self.model

        if self.generate_fn is not None:
            return self.generate_fn(self.accelerator.unwrap_model(model), batch_size, seq_length)

        was_training = model.training
        model.eval()
        mask_token = getattr(model, "mask_token", self.vocab_size)
        x = torch.full((batch_size, seq_length), mask_token, dtype=torch.long, device=device)

        if self.model_type == "maskgit":
            if hasattr(model, "generate"):
                x = model.generate(x, num_steps=self.num_generation_steps)
            else:
                # Confidence-ordered unmasking that finishes within num_generation_steps.
                for step in range(self.num_generation_steps):
                    masked = x == mask_token
                    num_masked = int(masked[0].sum())
                    if num_masked == 0:
                        break
                    probs = F.softmax(model(x), dim=-1)
                    sampled = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view_as(x)
                    confidence = torch.gather(probs, -1, sampled.unsqueeze(-1)).squeeze(-1)
                    confidence = confidence.masked_fill(~masked, -1.0)
                    k = math.ceil(num_masked / (self.num_generation_steps - step))
                    idx = confidence.topk(k, dim=-1).indices
                    commit = torch.zeros_like(masked).scatter_(1, idx, True)
                    x = torch.where(commit, sampled, x)
        else:
            # Resample every token from the model's prediction at t = k/N.
            for step in range(self.num_generation_steps):
                t = torch.full((batch_size,), step / self.num_generation_steps, device=device)
                probs = F.softmax(model(x=x, t=t), dim=-1)
                x = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view_as(x)

        model.train(was_training)
        return x

    def _compute_log_probs(
        self,
        samples: Tensor,
        model: nn.Module | None = None,
        positions: Tensor | None = None,
    ) -> Tensor:
        """Log-likelihood estimate of ``samples`` [B] under ``model`` (default: policy).

        For maskgit, ``positions`` selects the masked positions of the pseudo-likelihood
        (default: up to 16 random positions); pass the same positions when comparing
        two models.
        """
        model = self.model if model is None else model
        batch_size, seq_length = samples.shape

        if self.model_type == "maskgit":
            if positions is None:
                positions = torch.randperm(seq_length)[: min(16, seq_length)]
            mask_token = getattr(model, "mask_token", self.vocab_size)
            total_log_prob = torch.zeros(batch_size, device=samples.device)
            for pos in positions:
                masked = samples.clone()
                masked[:, pos] = mask_token
                mask = torch.zeros_like(samples, dtype=torch.bool)
                mask[:, pos] = True
                logits = model(masked, mask=mask)
                log_probs = F.log_softmax(logits[:, pos], dim=-1)
                total_log_prob = total_log_prob + torch.gather(
                    log_probs, -1, samples[:, pos : pos + 1]
                ).squeeze(-1)
            return total_log_prob * (seq_length / len(positions))

        t = torch.zeros(batch_size, device=samples.device)
        log_probs = F.log_softmax(model(x=samples, t=t), dim=-1)
        return torch.gather(log_probs, -1, samples.unsqueeze(-1)).squeeze(-1).sum(dim=-1)

    def train_step(
        self,
        real_data: Tensor,
    ) -> dict[str, float]:
        """One SPIN step: real data is chosen, an opponent sample is rejected."""
        if self.opponent is None:
            self.refresh_opponent()
        batch_size, seq_length = real_data.shape

        synthetic = self._generate_samples(batch_size, seq_length)

        positions = None
        if self.model_type == "maskgit":
            positions = torch.randperm(seq_length)[: min(16, seq_length)]

        real_log_probs = self._compute_log_probs(real_data, positions=positions)
        synthetic_log_probs = self._compute_log_probs(synthetic, positions=positions)
        with torch.no_grad():
            ref_real = self._compute_log_probs(real_data, self.opponent, positions)
            ref_synthetic = self._compute_log_probs(synthetic, self.opponent, positions)

        output = self.dpo_loss(
            chosen_logprobs=real_log_probs,
            rejected_logprobs=synthetic_log_probs,
            ref_chosen_logprobs=ref_real,
            ref_rejected_logprobs=ref_synthetic,
        )

        self.accelerator.backward(output.loss)

        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

        self.optimizer.step()
        self.optimizer.zero_grad()

        if self.ema is not None:
            self.ema.update()

        self.global_step += 1

        return output.to_dict()

    def train_iteration(
        self,
        data_loader: DataLoader,
        num_steps: int | None = None,
    ) -> dict[str, list[float]]:
        """Run one SPIN iteration against a freshly frozen opponent.

        Args:
            data_loader: DataLoader with ground truth data
            num_steps: Steps for this iteration

        Returns:
            Training history
        """
        num_steps = num_steps or (self.config.max_steps // self.config.num_self_play_iterations)

        self.refresh_opponent()
        data_loader = self.accelerator.prepare(data_loader)
        self.model.train()

        history = {"loss": [], "accuracy": []}

        pbar = tqdm(range(num_steps), desc=f"SPIN Iteration {self.iteration + 1}")
        data_iter = iter(data_loader)

        for step in pbar:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(data_loader)
                batch = next(data_iter)

            if isinstance(batch, (list, tuple)):
                batch = batch[0]

            with self.accelerator.accumulate(self.model):
                metrics = self.train_step(batch)

            if step % self.config.log_every == 0:
                pbar.set_postfix(
                    loss=f"{metrics['loss']:.4f}",
                    acc=f"{metrics['accuracy']:.4f}",
                )
                history["loss"].append(metrics["loss"])
                history["accuracy"].append(metrics["accuracy"])

        self.iteration += 1
        return history

    def train(
        self,
        data_loader: DataLoader,
        num_iterations: int | None = None,
    ) -> dict[str, Any]:
        """Run full SPIN training with multiple iterations.

        Args:
            data_loader: DataLoader with ground truth data
            num_iterations: Number of self-play iterations

        Returns:
            Complete training history
        """
        num_iterations = num_iterations or self.config.num_self_play_iterations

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

        os.makedirs(self.config.logdir, exist_ok=True)

        all_history = {"iterations": []}

        for i in range(num_iterations):
            logger.info(f"\n=== SPIN Iteration {i + 1}/{num_iterations} ===")
            history = self.train_iteration(data_loader)
            all_history["iterations"].append(history)

            self.save_checkpoint(f"spin_iter_{i + 1}")

        if self.config.wandb_project:
            self.accelerator.end_training()

        return all_history

    def save_checkpoint(self, name: str = "latest") -> None:
        """Save checkpoint."""
        checkpoint_path = os.path.join(self.config.logdir, f"spin_checkpoint_{name}.pt")

        unwrapped = self.accelerator.unwrap_model(self.model)

        checkpoint = {
            "model": unwrapped.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.global_step,
            "iteration": self.iteration,
            "config": self.config.to_dict(),
        }

        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()

        self.accelerator.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, path: str) -> None:
        """Load checkpoint."""
        # save_checkpoint stores only state_dicts/ints and config.to_dict() (a
        # primitives dict), so the checkpoint contains no arbitrary Python objects.
        checkpoint = torch.load(path, map_location=self.accelerator.device, weights_only=True)

        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["step"]
        self.iteration = checkpoint.get("iteration", 0)

        if self.ema is not None and "ema" in checkpoint:
            self.ema.load_state_dict(checkpoint["ema"])


__all__ = [
    "SPINTrainer",
]
