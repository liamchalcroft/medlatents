"""Discrete flow matching with mixture probability paths.

A minimal re-implementation of the parts of Meta's ``flow_matching`` library
used here (Gat et al., "Discrete Flow Matching", NeurIPS 2024): the mixture path
``p_t(x|x_0,x_1) = (1-kappa_t) delta_{x_0} + kappa_t delta_{x_1}``, its
generalized-KL training loss, and the Euler sampler for that path.

Time runs from the source (t=0) to the data (t=1).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

logger = logging.getLogger(__name__)


class PolynomialConvexScheduler:
    """kappa(t) = t**n."""

    def __init__(self, n: float = 1.0) -> None:
        if n <= 0:
            raise ValueError("PolynomialConvexScheduler requires n > 0")
        self.n = float(n)

    def kappa(self, t: Tensor) -> Tensor:
        t = torch.as_tensor(t, dtype=torch.float32)
        return t.clamp(0.0, 1.0) ** self.n

    def d_kappa(self, t: Tensor) -> Tensor:
        t = torch.as_tensor(t, dtype=torch.float32)
        return self.n * t.clamp(0.0, 1.0) ** (self.n - 1.0)

    def kappa_inverse(self, k: Tensor) -> Tensor:
        k = torch.as_tensor(k, dtype=torch.float32)
        return k.clamp(0.0, 1.0) ** (1.0 / self.n)


@dataclass
class PathSample:
    x_t: Tensor
    mask: Tensor


class MixtureDiscreteProbPath:
    """Per-token Bernoulli(kappa_t) mixture between source and target tokens."""

    def __init__(self, scheduler: PolynomialConvexScheduler) -> None:
        self.scheduler = scheduler

    def sample(self, t: Tensor, x_0: Tensor, x_1: Tensor) -> PathSample:
        if x_0.shape != x_1.shape:
            raise ValueError("x_0 and x_1 must share the same shape")

        device = x_0.device
        t = torch.as_tensor(t, dtype=torch.float32, device=device)
        if t.ndim == 0:
            t = t.expand(x_0.size(0))

        probs = self.scheduler.kappa(t).clamp(0.0, 1.0)
        while probs.ndim < x_0.ndim:
            probs = probs.unsqueeze(-1)

        mask = torch.bernoulli(probs.expand(x_0.shape)).bool()
        x_t = torch.where(mask, x_1, x_0)
        return PathSample(x_t=x_t, mask=mask)


class ModelWrapper(nn.Module):
    """Adapts a model to the ``model(x=..., t=...)`` call used by the solver."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: Tensor, t: Tensor, **extras) -> Tensor:
        return self.model(x=x, t=t, **extras)


class MixturePathGeneralizedKL(nn.Module):
    """Generalized KL loss for mixture paths (Gat et al., 2024).

    For posterior logits ``logits = log p_{1|t}(.|x_t)``::

        loss = -kappa'(t) / (1 - kappa(t)) * [p_{1|t}(x_t) - delta(x_1, x_t)
                                             + (1 - delta(x_1, x_t)) log p_{1|t}(x_1)]

    which is zero when the posterior is a point mass on ``x_1``. Averaged over
    ``t ~ U(0, 1)`` with a linear scheduler it is an ELBO on ``-log p(x_1)``.
    """

    def __init__(self, path: MixtureDiscreteProbPath, reduction: str = "mean") -> None:
        super().__init__()
        self.path = path
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be 'mean', 'sum', or 'none'")
        self.reduction = reduction

    def forward(self, logits: Tensor, x_1: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        t = torch.as_tensor(t, dtype=logits.dtype, device=logits.device)
        scheduler = self.path.scheduler
        jump_coefficient = scheduler.d_kappa(t) / (1.0 - scheduler.kappa(t)).clamp_min(1e-6)
        while jump_coefficient.ndim < x_1.ndim:
            jump_coefficient = jump_coefficient.unsqueeze(-1)

        log_p = logits.float().log_softmax(dim=-1)
        log_p_x1 = log_p.gather(-1, x_1.unsqueeze(-1)).squeeze(-1)
        p_xt = log_p.gather(-1, x_t.unsqueeze(-1)).squeeze(-1).exp()
        delta = (x_t == x_1).to(log_p.dtype)

        loss = -jump_coefficient * (p_xt - delta + (1.0 - delta) * log_p_x1)

        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return loss.sum()
        return loss.mean()


def create_time_grid(
    num_steps: int,
    device: torch.device,
    schedule: Literal["uniform", "quadratic", "cosine"] = "uniform",
) -> Tensor:
    """Return ``num_steps + 1`` times from 0 to 1.

    ``quadratic`` (t = u^2) puts more steps near t=0; ``cosine``
    (t = (1 - cos(pi u)) / 2) puts more steps near both ends.
    """
    u = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
    if schedule == "uniform":
        return u
    if schedule == "quadratic":
        return u.pow(2)
    if schedule == "cosine":
        return 0.5 * (1 - torch.cos(math.pi * u))
    raise ValueError(f"Unknown schedule: {schedule}")


class MixtureDiscreteEulerSolver:
    """Euler sampler for a mixture discrete path.

    ``model(x=x_t, t=t)`` must return logits of the posterior ``p_{1|t}(x_1 | x_t)``.
    At each step a candidate ``x_1`` is sampled from the posterior and each token
    jumps to it with probability ``1 - exp(-h * kappa'(t) / (1 - kappa(t)))``;
    on the last step every token takes its candidate.
    """

    def __init__(
        self,
        model: nn.Module | Callable[..., Tensor],
        path: MixtureDiscreteProbPath,
        vocabulary_size: int,
    ) -> None:
        self.model = model
        self.path = path
        self.vocabulary_size = vocabulary_size

    def sample(
        self,
        x_init: Tensor,
        step_size: float | None,
        time_grid: Tensor | None = None,
        time_schedule: Literal["uniform", "quadratic", "cosine"] = "uniform",
        temperature: float = 1.0,
        top_k: int | None = None,
        dtype_categorical: torch.dtype = torch.float32,
        verbose: bool = False,
    ) -> Tensor:
        """Integrate from ``x_init`` at ``time_grid[0]`` to ``time_grid[-1]``.

        Args:
            x_init: Source tokens.
            step_size: If given, ``[time_grid[0], time_grid[-1]]`` (default ``[0, 1]``)
                is split into ``ceil(length / step_size)`` steps spaced by
                ``time_schedule``. If ``None``, ``time_grid`` is used as the grid.
            time_grid: Integration interval or explicit grid (see ``step_size``).
            time_schedule: Spacing of the automatic grid.
            temperature: Softmax temperature for the posterior.
            top_k: Optional top-k filtering of the posterior.
            dtype_categorical: Precision of the posterior probabilities.
            verbose: Log every step.
        """
        device = x_init.device
        if time_grid is None:
            time_grid = torch.tensor([0.0, 1.0], device=device)
        time_grid = time_grid.to(device=device, dtype=torch.float32)
        if step_size is not None:
            t_init, t_final = float(time_grid[0]), float(time_grid[-1])
            num_steps = max(math.ceil((t_final - t_init) / step_size - 1e-6), 1)
            time_grid = t_init + (t_final - t_init) * create_time_grid(
                num_steps, device, time_schedule
            )
        elif time_grid.numel() < 2:
            raise ValueError("time_grid needs at least two points when step_size is None")

        scheduler = self.path.scheduler
        num_steps = len(time_grid) - 1
        x = x_init.clone()

        was_training = getattr(self.model, "training", False)
        if was_training:
            self.model.eval()
        try:
            for i in range(num_steps):
                t, h = time_grid[i], time_grid[i + 1] - time_grid[i]
                if verbose:
                    logger.info(f"[FlowSolver] step {i + 1}/{num_steps} | t={float(t):.3f}")

                t_batch = t.expand(x.size(0))
                logits = self.model(x=x, t=t_batch)
                if temperature != 1.0:
                    logits = logits / temperature
                if top_k is not None and top_k > 0:
                    top_k_logits, top_k_indices = logits.topk(top_k, dim=-1)
                    logits = torch.full_like(logits, float("-inf"))
                    logits.scatter_(-1, top_k_indices, top_k_logits)

                probs = torch.softmax(logits.to(dtype_categorical), dim=-1)
                x_1 = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view_as(x)

                if i == num_steps - 1:
                    x = x_1
                    continue
                rate = scheduler.d_kappa(t) / (1.0 - scheduler.kappa(t)).clamp_min(1e-6)
                p_jump = 1.0 - torch.exp(-h * rate)
                jump = torch.rand(x.shape, device=device) < p_jump
                x = torch.where(jump, x_1, x)
        finally:
            if was_training:
                self.model.train()

        return x


class DiscreteFlowTrainer:
    """Helper for discrete flow matching training with configurable timestep sampling.

    This wraps the training loop logic for discrete flow matching,
    providing easy integration of different timestep sampling strategies.
    """

    def __init__(
        self,
        path: MixtureDiscreteProbPath,
        timestep_sampler: Callable[[int, torch.device], Tensor] | None = None,
    ) -> None:
        """Initialize the trainer.

        Args:
            path: The discrete probability path for interpolation
            timestep_sampler: Optional custom timestep sampler function.
                Should take (batch_size, device) and return timesteps.
                If None, uses uniform sampling.
        """
        self.path = path
        self.timestep_sampler = timestep_sampler

    def sample_timesteps(self, batch_size: int, device: torch.device) -> Tensor:
        """Sample timesteps for training."""
        if self.timestep_sampler is not None:
            return self.timestep_sampler(batch_size, device)
        return torch.rand(batch_size, device=device)

    def compute_loss(
        self,
        model: nn.Module,
        x_0: Tensor,
        x_1: Tensor,
        loss_fn: nn.Module | None = None,
    ) -> Tensor:
        """Compute discrete flow matching loss.

        Args:
            model: Model that takes (x, t) and returns logits
            x_0: Source tokens (from source distribution)
            x_1: Target tokens (data)
            loss_fn: Loss function (default: cross-entropy)

        Returns:
            Training loss
        """
        batch_size = x_0.size(0)
        device = x_0.device

        # Sample timesteps
        t = self.sample_timesteps(batch_size, device)

        # Interpolate along path
        path_sample = self.path.sample(t, x_0, x_1)
        x_t = path_sample.x_t

        # Get model predictions
        logits = model(x=x_t, t=t)

        # Compute loss (predict x_1 from x_t)
        if loss_fn is not None:
            return loss_fn(logits, x_1, x_t, t)

        # Default: cross-entropy loss
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            x_1.reshape(-1),
        )


__all__ = [
    "PolynomialConvexScheduler",
    "MixtureDiscreteProbPath",
    "MixturePathGeneralizedKL",
    "MixtureDiscreteEulerSolver",
    "ModelWrapper",
    "PathSample",
    "create_time_grid",
    "DiscreteFlowTrainer",
]
