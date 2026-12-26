"""Reward-thresholded policy gradient with an adaptive KL coefficient ("GARDO").

Loss, over trajectories whose final reward is at least ``reward_threshold``:
    L = mean_i [ -r_i * log pi(tau_i) ] + kl_coeff * mean_i KL_k3(pi || pi_ref)
After each batch ``kl_coeff`` is nudged up when the measured KL exceeds
1.5 * ``kl_target`` and down when it is below 0.5 * ``kl_target`` (clamped to
[0.01, 1]).

This is an in-house method: it does not reproduce a published algorithm, and no
gradient-alignment term is computed despite the historical name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from accelerate import Accelerator
from torch import Tensor

from .._common import move_diffusion_to_device
from ..configs import PostTrainingConfig
from .base import BaseRLTrainer, Trajectory


class GARDOTrainer(BaseRLTrainer):
    """Reward-thresholded REINFORCE with adaptive KL penalty.

    Example:
        >>> trainer = GARDOTrainer(model, reward_fn, config, model_type="maskgit")
        >>> trainer.train(seq_length=256)
    """

    def __init__(
        self,
        model: nn.Module,
        reward_fn: Callable[[Tensor], Tensor],
        config: PostTrainingConfig,
        ref_model: nn.Module | None = None,
        accelerator: Accelerator | None = None,
        reward_threshold: float | None = None,
        distance_penalty: float | None = None,
        vocab_size: int | None = None,
        num_inference_steps: int = 50,
        model_type: str = "diffusion",
        diffusion: Any | None = None,
        adaptive_kl: bool = True,
        kl_target: float = 0.1,
    ) -> None:
        """Initialize trainer.

        Args:
            model: Model to train
            reward_fn: Maps final samples [B, L] to rewards [B]
            config: Training configuration
            ref_model: Reference model for the KL penalty
            accelerator: Optional accelerator
            reward_threshold: Trajectories with lower final reward are skipped. Rewards
                are batch-normalised first when ``config.normalize_rewards`` is set.
            distance_penalty: Initial KL coefficient
            vocab_size: Vocabulary size
            num_inference_steps: Sampler steps for "flow"/"maskgit"
            model_type: "diffusion" (with ``diffusion``), "flow", or "maskgit"
            diffusion: D3PM process for ``model_type="diffusion"``
            adaptive_kl: Whether to adapt the KL coefficient
            kl_target: Target KL for adaptation
        """
        super().__init__(
            model=model,
            reward_fn=reward_fn,
            config=config,
            ref_model=ref_model,
            accelerator=accelerator,
        )

        self.reward_threshold = (
            reward_threshold if reward_threshold is not None else config.reward_threshold
        )
        self.distance_penalty = (
            distance_penalty if distance_penalty is not None else config.distance_penalty
        )
        self.num_inference_steps = num_inference_steps
        self.model_type = model_type
        self.diffusion = diffusion if model_type == "diffusion" else None
        self.adaptive_kl = adaptive_kl
        self.kl_target = kl_target
        self.kl_coeff = self.distance_penalty

        if vocab_size is None:
            if hasattr(model, "vocab_size"):
                vocab_size = model.vocab_size
            elif diffusion is not None:
                vocab_size = diffusion.effective_num_classes
            else:
                raise ValueError("vocab_size must be provided")
        self.vocab_size = vocab_size

        if self.diffusion is not None:
            move_diffusion_to_device(self.diffusion, self.accelerator.device)

    def generate_trajectories(
        self,
        batch_size: int,
        seq_length: int,
        **kwargs: Any,
    ) -> list[Trajectory]:
        """Sample trajectories with the sampler matching ``model_type``."""
        if self.diffusion is not None:
            return self._rollout_d3pm(batch_size, seq_length)
        if self.model_type == "maskgit":
            return self._rollout_maskgit(batch_size, seq_length, self.num_inference_steps)
        return self._rollout_resample(batch_size, seq_length, self.num_inference_steps)

    def _update_kl_coefficient(self, kl_value: float) -> None:
        """Move ``kl_coeff`` towards keeping the measured KL near ``kl_target``."""
        if not self.adaptive_kl:
            return
        if kl_value > self.kl_target * 1.5:
            self.kl_coeff = min(1.0, self.kl_coeff * 1.05)
        elif kl_value < self.kl_target * 0.5:
            self.kl_coeff = max(0.01, self.kl_coeff * 0.95)

    def compute_policy_loss(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[Tensor, dict[str, float]]:
        """Reward-weighted log-likelihood on kept trajectories plus adaptive k3 KL."""
        device = self.accelerator.device

        reward_terms, kl_terms = [], []
        num_filtered = 0
        for traj in trajectories:
            reward = traj.rewards[-1]
            if reward.item() < self.reward_threshold:
                num_filtered += 1
                continue

            token_lp = self.trajectory_log_probs(self.model, traj)
            reward_terms.append(-reward * token_lp.sum())

            if self.ref_model is not None:
                with torch.no_grad():
                    ref_lp = self.trajectory_log_probs(self.ref_model, traj)
                kl_terms.append(self.compute_kl_penalty(token_lp, ref_lp))

        zero = torch.zeros((), device=device)
        reward_loss = torch.stack(reward_terms).mean() if reward_terms else zero
        kl_loss = torch.stack(kl_terms).mean() if kl_terms else zero
        total_loss = reward_loss + self.kl_coeff * kl_loss

        metrics = {
            "loss": total_loss.item(),
            "reward_loss": reward_loss.item(),
            "kl_loss": kl_loss.item(),
            "kl_coeff": self.kl_coeff,
            "avg_kl": kl_loss.item(),
            "num_valid": len(reward_terms),
            "num_filtered": num_filtered,
        }
        self._update_kl_coefficient(kl_loss.item())
        return total_loss, metrics


__all__ = [
    "GARDOTrainer",
]
