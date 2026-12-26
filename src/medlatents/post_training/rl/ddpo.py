"""Denoising Diffusion Policy Optimization (DDPO) for discrete diffusion and flow models.

The reverse process is treated as an MDP: each denoising step x_t -> x_{t-1} is an
action, the reward arrives at the end, and the policy is updated with the PPO
clipped surrogate on per-step importance ratios.

Reference:
- "Training Diffusion Models with Reinforcement Learning" (Black et al., 2023)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch.nn as nn
from accelerate import Accelerator
from torch import Tensor

from ...diffusion.d3pm import D3PM
from .._common import move_diffusion_to_device
from ..configs import PostTrainingConfig
from .base import BaseRLTrainer, Trajectory


class DDPOTrainer(BaseRLTrainer):
    """DDPO for D3PM models.

    Rollouts run the full D3PM reverse chain (t = T-1..0, as ``D3PM.sample`` does)
    and record log p_theta(x_{t-1} | x_t) for each transition taken. Advantages come
    from the batch-normalised final reward (or GAE with ``value_model``).

    Example:
        >>> d3pm = D3PM(num_classes=1024, num_timesteps=100)
        >>> trainer = DDPOTrainer(model=backbone, reward_fn=reward_fn, config=config, diffusion=d3pm)
        >>> trainer.train(seq_length=256)
    """

    def __init__(
        self,
        model: nn.Module,
        reward_fn: Callable[[Tensor], Tensor],
        config: PostTrainingConfig,
        diffusion: D3PM,
        ref_model: nn.Module | None = None,
        value_model: nn.Module | None = None,
        accelerator: Accelerator | None = None,
        num_inference_steps: int | None = None,
        clip_range: float | None = None,
        kl_coeff: float | None = None,
    ) -> None:
        """Initialize DDPO trainer.

        Args:
            model: D3PM backbone, ``model(x=x_t, t=t) -> x_0 logits``
            reward_fn: Maps final samples [B, L] to rewards [B]
            config: Training configuration
            diffusion: D3PM process
            ref_model: Reference model for the KL penalty
            value_model: Optional value function ``value_model(states, timesteps)``
            accelerator: Optional accelerator
            num_inference_steps: Must be None or ``diffusion.num_timesteps``; D3PM has
                no strided reverse step, so the full chain is always sampled.
            clip_range: PPO clipping range (default ``config.clip_range``)
            kl_coeff: KL penalty coefficient (default ``config.kl_coeff``)
        """
        if num_inference_steps not in (None, diffusion.num_timesteps):
            raise ValueError(
                f"num_inference_steps={num_inference_steps} is not supported: D3PM samples "
                f"the full chain of {diffusion.num_timesteps} steps"
            )
        super().__init__(
            model=model,
            reward_fn=reward_fn,
            config=config,
            ref_model=ref_model,
            value_model=value_model,
            accelerator=accelerator,
        )

        self.diffusion = diffusion
        self.num_inference_steps = diffusion.num_timesteps
        self.clip_range = clip_range if clip_range is not None else config.clip_range
        self.kl_coeff = kl_coeff if kl_coeff is not None else config.kl_coeff
        move_diffusion_to_device(self.diffusion, self.accelerator.device)

    def generate_trajectories(
        self,
        batch_size: int,
        seq_length: int,
        **kwargs: Any,
    ) -> list[Trajectory]:
        """Sample full reverse-diffusion trajectories."""
        return self._rollout_d3pm(batch_size, seq_length)

    def compute_policy_loss(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[Tensor, dict[str, float]]:
        """PPO loss ``-min(r*A, clip(r, 1-eps, 1+eps)*A)`` + 0.5 * value loss + kl_coeff * KL."""
        return self._clipped_surrogate_loss(trajectories, self.clip_range, self.kl_coeff)


class DDPODiscreteFlowTrainer(BaseRLTrainer):
    """DDPO for x_1-predicting discrete flow models.

    Rollouts use the simplified sampler in ``BaseRLTrainer._rollout_resample``
    (resample every token from the model's prediction at t = k/N), not the
    flow-matching solver, so the policy being optimised is that sampler.
    """

    def __init__(
        self,
        model: nn.Module,
        reward_fn: Callable[[Tensor], Tensor],
        config: PostTrainingConfig,
        path: Any = None,
        source_distribution: Any | None = None,
        ref_model: nn.Module | None = None,
        accelerator: Accelerator | None = None,
        vocab_size: int | None = None,
        num_inference_steps: int = 50,
    ) -> None:
        """Initialize discrete-flow DDPO.

        Args:
            path: Unused; kept for API compatibility.
            source_distribution: Optional object with ``sample(shape)`` for the initial
                state; default is all mask tokens.
        """
        super().__init__(
            model=model,
            reward_fn=reward_fn,
            config=config,
            ref_model=ref_model,
            accelerator=accelerator,
        )
        self.model_type = "flow"
        self.path = path
        self.source_distribution = source_distribution
        self.num_inference_steps = num_inference_steps

        if vocab_size is None:
            if not hasattr(model, "vocab_size"):
                raise ValueError("vocab_size must be provided")
            vocab_size = model.vocab_size
        self.vocab_size = vocab_size
        self.mask_token = getattr(model, "mask_token", vocab_size)

    def generate_trajectories(
        self,
        batch_size: int,
        seq_length: int,
        **kwargs: Any,
    ) -> list[Trajectory]:
        """Sample trajectories with the resampling sampler."""
        x_init = None
        if self.source_distribution is not None:
            x_init = self.source_distribution.sample((batch_size, seq_length))
        return self._rollout_resample(
            batch_size, seq_length, self.num_inference_steps, x_init=x_init
        )

    def compute_policy_loss(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[Tensor, dict[str, float]]:
        """PPO clipped surrogate (+ KL to ``ref_model`` if given)."""
        return self._clipped_surrogate_loss(
            trajectories, self.config.clip_range, self.config.kl_coeff
        )


__all__ = [
    "DDPOTrainer",
    "DDPODiscreteFlowTrainer",
]
