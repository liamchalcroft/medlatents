"""Consistency training and distillation.

A consistency model f(x, sigma) maps any point of a probability-flow ODE
trajectory to its origin, enabling one- or few-step sampling. It is trained so
that f at adjacent noise levels sigma_{i+1} > sigma_i agree (the lower one given
by an EMA target network), with f(x, sigma_min) = x built into the
parameterisation.

References:
- "Consistency Models" (Song et al., 2023)
- "Improved Techniques for Consistency Training" (Song & Dhariwal, 2023)
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import Tensor
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

from .._common import build_accelerator, move_diffusion_to_device
from ..configs import PostTrainingConfig


def pseudo_huber_loss(x: Tensor, y: Tensor, c: float = 0.00054) -> Tensor:
    """Pseudo-Huber loss for consistency training.

    More robust than MSE for high-dimensional data.
    L(x, y) = sqrt((x - y)^2 + c^2) - c

    Args:
        x: Predictions
        y: Targets
        c: Huber constant (controls transition from L2 to L1)

    Returns:
        Loss value
    """
    return (((x - y) ** 2 + c**2).sqrt() - c).mean()


def get_discretization_schedule(
    total_steps: int,
    s0: int = 10,
    s1: int = 1280,
    rho: float = 7.0,
) -> Callable[[int], int]:
    """Number of discretization intervals N(k) at training step k (iCT curriculum).

    N(k) = min(s0 * 2^floor(k / K'), s1) + 1 with K' = floor(K / (log2(floor(s1/s0)) + 1))
    (Song & Dhariwal, 2023, "Improved Techniques for Training Consistency Models").

    Args:
        total_steps: Total training steps K
        s0: Initial number of intervals
        s1: Maximum number of intervals
        rho: Unused; kept for backwards compatibility (the Karras rho of the noise
            levels themselves is fixed at 7 in ``ConsistencyTrainer``).
    """
    k_prime = max(1, math.floor(total_steps / (math.log2(max(s1 // s0, 1)) + 1)))

    def schedule(step: int) -> int:
        return min(s0 * 2 ** (step // k_prime), s1) + 1

    return schedule


def get_ema_decay_schedule(
    total_steps: int,
    s0: int = 10,
    s1: int = 1280,
    mu0: float = 0.95,
) -> Callable[[int], float]:
    """Target-network EMA decay mu(k) = exp(s0 * log(mu0) / N(k)) (Song et al., 2023),
    with N(k) from :func:`get_discretization_schedule`."""
    n_schedule = get_discretization_schedule(total_steps, s0, s1)

    def schedule(step: int) -> float:
        return math.exp(s0 * math.log(mu0) / n_schedule(step))

    return schedule


class ConsistencyTrainer:
    """Consistency training/distillation for diffusion models.

    Supports two modes:
    1. Consistency Training (CT): Train from scratch with self-consistency
    2. Consistency Distillation (CD): Distill from a pretrained teacher

    Example:
        >>> # Consistency Distillation
        >>> trainer = ConsistencyTrainer(
        ...     student=student_model,
        ...     teacher=teacher_model,
        ...     config=config,
        ...     mode="distillation",
        ... )
        >>> trainer.train(train_loader)
        >>>
        >>> # Consistency Training
        >>> trainer = ConsistencyTrainer(
        ...     student=model,
        ...     config=config,
        ...     mode="training",
        ... )
        >>> trainer.train(train_loader)
    """

    def __init__(
        self,
        student: nn.Module,
        config: PostTrainingConfig,
        teacher: nn.Module | None = None,
        diffusion: Any | None = None,
        accelerator: Accelerator | None = None,
        mode: Literal["training", "distillation"] = "distillation",
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        sigma_data: float = 0.5,
        s0: int = 10,
        s1: int = 1280,
        huber_c: float | None = None,
    ) -> None:
        """Initialize consistency trainer.

        Args:
            student: Model to train
            config: Training configuration
            teacher: Teacher model for distillation (required if mode="distillation")
            diffusion: D3PM for discrete models
            accelerator: Optional accelerator
            mode: "training" or "distillation"
            sigma_min: Minimum noise level
            sigma_max: Maximum noise level
            sigma_data: Data standard deviation
            s0: Initial discretization steps
            s1: Final discretization steps
            huber_c: Pseudo-Huber constant
        """
        self.student = student
        self.teacher = teacher
        self.config = config
        self.diffusion = diffusion
        self.mode = mode

        if mode == "distillation" and teacher is None:
            raise ValueError("Teacher model required for distillation mode")

        # Noise schedule parameters
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.s0 = s0
        self.s1 = s1
        self.huber_c = huber_c if huber_c is not None else config.huber_c

        self.accelerator = accelerator or build_accelerator(config)
        if diffusion is not None:
            move_diffusion_to_device(diffusion, self.accelerator.device)

        if config.seed is not None:
            set_seed(config.seed)

        # Setup optimizer
        self.optimizer = torch.optim.AdamW(
            student.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        # Setup EMA for target network (in consistency training)
        self.ema = ExponentialMovingAverage(
            student.parameters(),
            decay=0.9999,  # Will be updated during training
        )

        # Freeze teacher
        if self.teacher is not None:
            self.teacher.eval()
            for param in self.teacher.parameters():
                param.requires_grad = False

        # Prepare with accelerator
        self.student, self.optimizer = self.accelerator.prepare(self.student, self.optimizer)
        if self.teacher is not None:
            self.teacher = self.accelerator.prepare(self.teacher)

        self.ema.to(self.accelerator.device)

        # Schedules
        self.discretization_schedule = get_discretization_schedule(config.max_steps, s0, s1)
        self.ema_schedule = get_ema_decay_schedule(config.max_steps, s0, s1)

        # State
        self.global_step = 0

    def _get_sigma_schedule(self, n: int) -> Tensor:
        """Karras noise levels sigma_1 = sigma_min < ... < sigma_n = sigma_max (rho = 7)."""
        rho = 7.0
        i = torch.arange(n, device=self.accelerator.device) / (n - 1)
        lo, hi = self.sigma_min ** (1 / rho), self.sigma_max ** (1 / rho)
        return (lo + i * (hi - lo)) ** rho

    def _c_skip(self, sigma: Tensor) -> Tensor:
        """Skip scaling; equals 1 at sigma_min so that f(x, sigma_min) = x."""
        return self.sigma_data**2 / ((sigma - self.sigma_min) ** 2 + self.sigma_data**2)

    def _c_out(self, sigma: Tensor) -> Tensor:
        """Output scaling; equals 0 at sigma_min."""
        return (sigma - self.sigma_min) * self.sigma_data / (sigma**2 + self.sigma_data**2).sqrt()

    def _c_in(self, sigma: Tensor) -> Tensor:
        """Input scaling."""
        return 1 / (sigma**2 + self.sigma_data**2).sqrt()

    @staticmethod
    def _bcast(v: Tensor, x: Tensor) -> Tensor:
        """Reshape per-sample ``v`` [B] to broadcast against ``x`` [B, ...]."""
        return v.view(-1, *([1] * (x.dim() - 1)))

    def _add_noise(self, x: Tensor, sigma: Tensor) -> Tensor:
        """Add Gaussian noise to continuous data."""
        return x.float() + torch.randn_like(x.float()) * self._bcast(sigma, x)

    def _sigma_to_timestep(self, sigma: Tensor) -> Tensor:
        """Map a noise level to a D3PM timestep (linear in sigma / sigma_max)."""
        t = (sigma / self.sigma_max * self.diffusion.num_timesteps).long()
        return t.clamp(0, self.diffusion.num_timesteps - 1)

    def _consistency_function(
        self,
        model: nn.Module,
        x: Tensor,
        sigma: Tensor,
        t: Tensor | None = None,
    ) -> Tensor:
        """Consistency function f(x, sigma).

        Continuous: c_skip * x + c_out * model(c_in * x, t), so f(x, sigma_min) = x.
        Discrete (``diffusion`` set): the model's x_0 logits [B, L, C].
        """
        if self.diffusion is not None:
            if t is None:
                t = self._sigma_to_timestep(sigma)
            return model(x=x, t=t)

        if t is None:
            t = sigma
        model_out = model(x=x * self._bcast(self._c_in(sigma), x), t=t)
        return (
            self._bcast(self._c_skip(sigma), x) * x + self._bcast(self._c_out(sigma), x) * model_out
        )

    def _sample_adjacent_sigmas(self, batch_size: int) -> tuple[int, Tensor, Tensor]:
        """Current N and a pair of adjacent noise levels sigma_{i+1} > sigma_i per sample."""
        n = self.discretization_schedule(self.global_step)
        sigmas = self._get_sigma_schedule(n)
        idx = torch.randint(1, n, (batch_size,), device=self.accelerator.device)
        return n, sigmas[idx], sigmas[idx - 1]

    def _consistency_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        if self.diffusion is not None:
            return F.cross_entropy(pred.reshape(-1, pred.shape[-1]), target.argmax(-1).reshape(-1))
        return pseudo_huber_loss(pred, target, c=self.huber_c)

    def _optimizer_step(self, loss: Tensor, n: int) -> dict[str, float]:
        self.accelerator.backward(loss)
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.student.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()

        ema_decay = self.ema_schedule(self.global_step)
        self.ema.decay = ema_decay
        self.ema.update()
        return {"loss": loss.item(), "n": n, "ema_decay": ema_decay}

    def train_step_distillation(
        self,
        batch: Tensor,
    ) -> dict[str, float]:
        """One consistency-distillation step.

        x_{i+1} ~ data + sigma_{i+1} noise; the frozen teacher takes one Euler step
        to sigma_i; the loss matches f_student(x_{i+1}, sigma_{i+1}) to the EMA
        target f_ema(x_i, sigma_i). Continuous teachers must predict the noise eps
        (so dx/dsigma = eps). For discrete models the teacher step is approximated by
        the teacher's argmax x_0 prediction.
        """
        n, sigma, sigma_prev = self._sample_adjacent_sigmas(batch.shape[0])

        if self.diffusion is not None:
            t, t_prev = self._sigma_to_timestep(sigma), self._sigma_to_timestep(sigma_prev)
            x_t = self.diffusion.q_sample(batch, t)
        else:
            x_t = self._add_noise(batch, sigma)
            t, t_prev = sigma, sigma_prev

        with torch.no_grad():
            if self.diffusion is not None:
                x_teacher = self.teacher(x=x_t, t=t).argmax(dim=-1)
            else:
                eps = self.teacher(x=x_t, t=t)
                x_teacher = x_t + self._bcast(sigma_prev - sigma, x_t) * eps
            with self.ema.average_parameters():
                target = self._consistency_function(self.student, x_teacher, sigma_prev, t_prev)

        pred = self._consistency_function(self.student, x_t, sigma, t)
        return self._optimizer_step(self._consistency_loss(pred, target), n)

    def train_step_training(
        self,
        batch: Tensor,
    ) -> dict[str, float]:
        """One consistency-training step (no teacher): the same noise draw at two
        adjacent levels; f_student(x + sigma_{i+1} z) is matched to the EMA target
        f_ema(x + sigma_i z)."""
        n, sigma, sigma_prev = self._sample_adjacent_sigmas(batch.shape[0])

        if self.diffusion is not None:
            t, t_prev = self._sigma_to_timestep(sigma), self._sigma_to_timestep(sigma_prev)
            x_t = self.diffusion.q_sample(batch, t)
            x_t_prev = self.diffusion.q_sample(batch, t_prev)
        else:
            noise = torch.randn_like(batch.float())
            x_t = batch.float() + self._bcast(sigma, batch) * noise
            x_t_prev = batch.float() + self._bcast(sigma_prev, batch) * noise
            t, t_prev = sigma, sigma_prev

        with torch.no_grad(), self.ema.average_parameters():
            target = self._consistency_function(self.student, x_t_prev, sigma_prev, t_prev)

        pred = self._consistency_function(self.student, x_t, sigma, t)
        return self._optimizer_step(self._consistency_loss(pred, target), n)

    def train(
        self,
        train_loader: Any,
    ) -> dict[str, list[float]]:
        """Run consistency training loop.

        Args:
            train_loader: DataLoader for training data

        Returns:
            Training history
        """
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

        history = {"loss": [], "n": []}

        train_loader = self.accelerator.prepare(train_loader)
        self.student.train()

        pbar = tqdm(range(self.config.max_steps), desc="Consistency Training")
        data_iter = iter(train_loader)

        for self.global_step in pbar:
            # Get batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            if isinstance(batch, (list, tuple)):
                batch = batch[0]

            # Training step
            with self.accelerator.accumulate(self.student):
                if self.mode == "distillation":
                    metrics = self.train_step_distillation(batch)
                else:
                    metrics = self.train_step_training(batch)

            # Logging
            if self.global_step % self.config.log_every == 0:
                if self.accelerator.is_main_process:
                    self.accelerator.log(metrics, step=self.global_step)
                pbar.set_postfix(
                    loss=f"{metrics['loss']:.4f}",
                    n=metrics["n"],
                )
                history["loss"].append(metrics["loss"])
                history["n"].append(metrics["n"])

            # Checkpointing
            if self.global_step % self.config.save_every == 0:
                self.save_checkpoint("latest")

        pbar.close()

        if self.config.wandb_project:
            self.accelerator.end_training()

        return history

    def save_checkpoint(self, name: str = "latest") -> None:
        """Save checkpoint."""
        checkpoint_path = os.path.join(self.config.logdir, f"consistency_checkpoint_{name}.pt")

        unwrapped = self.accelerator.unwrap_model(self.student)

        checkpoint = {
            "model": unwrapped.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema": self.ema.state_dict(),
            "step": self.global_step,
            "config": self.config.to_dict(),
        }

        self.accelerator.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, path: str) -> None:
        """Load checkpoint."""
        # save_checkpoint stores only state_dicts/ints and config.to_dict() (a
        # primitives dict), so the checkpoint contains no arbitrary Python objects.
        checkpoint = torch.load(path, map_location=self.accelerator.device, weights_only=True)

        self.student.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.ema.load_state_dict(checkpoint["ema"])
        self.global_step = checkpoint["step"]


__all__ = [
    "ConsistencyTrainer",
    "pseudo_huber_loss",
    "get_discretization_schedule",
    "get_ema_decay_schedule",
]
