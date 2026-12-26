"""Group Relative Policy Optimization (GRPO).

GRPO drops PPO's value network: several samples are drawn per group (same initial
state / prompt) and each sample's advantage is its reward standardised within the
group. The policy is updated with the PPO clipped surrogate on per-token ratios
against the sampling policy, plus a k3 KL penalty to a frozen reference model.

Reference:
- "DeepSeekMath: Pushing the Limits of Mathematical Reasoning" (Shao et al., 2024)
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
from .base import BaseRLTrainer, Trajectory, normalize_advantages


class GRPOTrainer(BaseRLTrainer):
    """Group Relative Policy Optimization trainer.

    Loss per group of G samples with rewards r_i:
        A_i = (r_i - mean(r)) / std(r)
        L = -mean_tokens min(rho * A_i, clip(rho, 1-eps, 1+eps) * A_i) + kl_coeff * KL_k3
    where rho = pi_theta(token) / pi_old(token) and pi_old is the policy that sampled
    the trajectory.

    Example:
        >>> trainer = GRPOTrainer(model, reward_fn, config, model_type="maskgit")
        >>> trainer.train(seq_length=256)
    """

    def __init__(
        self,
        model: nn.Module,
        reward_fn: Callable[[Tensor], Tensor],
        config: PostTrainingConfig,
        ref_model: nn.Module | None = None,
        accelerator: Accelerator | None = None,
        num_samples_per_prompt: int | None = None,
        vocab_size: int | None = None,
        num_inference_steps: int = 50,
        model_type: str = "diffusion",
        diffusion: Any | None = None,
        flow_path: Any | None = None,
    ) -> None:
        """Initialize GRPO trainer.

        Args:
            model: Model to train
            reward_fn: Maps final samples [B, L] to rewards [B]
            config: Training configuration (``clip_range``, ``kl_coeff``)
            ref_model: Reference model for the KL penalty
            accelerator: Optional accelerator
            num_samples_per_prompt: Group size (default ``config.num_samples_per_prompt``)
            vocab_size: Vocabulary size (default ``model.vocab_size``)
            num_inference_steps: Sampler steps for "flow"/"maskgit" (D3PM always runs
                its full chain)
            model_type: "diffusion" (requires ``diffusion``), "flow", or "maskgit"
            diffusion: D3PM process for ``model_type="diffusion"``
            flow_path: Unused; kept for API compatibility
        """
        super().__init__(
            model=model,
            reward_fn=reward_fn,
            config=config,
            ref_model=ref_model,
            accelerator=accelerator,
        )

        self.num_samples = num_samples_per_prompt or config.num_samples_per_prompt
        self.num_inference_steps = num_inference_steps
        self.model_type = model_type
        self.diffusion = diffusion if model_type == "diffusion" else None
        self.flow_path = flow_path

        if model_type == "diffusion" and diffusion is None:
            raise ValueError('model_type="diffusion" requires a D3PM `diffusion`')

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
        """Sample ``batch_size // num_samples`` groups; samples in a group share an initial state."""
        actual_batch = max(1, batch_size // self.num_samples) * self.num_samples
        if self.model_type == "diffusion":
            return self._rollout_d3pm(actual_batch, seq_length, group_size=self.num_samples)
        if self.model_type == "maskgit":
            return self._rollout_maskgit(
                actual_batch, seq_length, self.num_inference_steps, group_size=self.num_samples
            )
        return self._rollout_resample(
            actual_batch, seq_length, self.num_inference_steps, group_size=self.num_samples
        )

    def compute_policy_loss(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[Tensor, dict[str, float]]:
        """GRPO loss with group-relative advantages (groups keyed by ``traj.prompt``)."""
        device = self.accelerator.device

        groups: dict[Any, list[Trajectory]] = {}
        for traj in trajectories:
            groups.setdefault(traj.prompt, []).append(traj)

        clip = self.config.clip_range
        total_loss = torch.zeros((), device=device)
        total_kl = torch.zeros((), device=device)

        for group_trajs in groups.values():
            group_rewards = torch.stack([t.rewards[-1] for t in group_trajs]).float()
            if len(group_rewards) > 1:
                advantages = normalize_advantages(group_rewards)
            else:
                advantages = torch.zeros_like(group_rewards)

            for traj, advantage in zip(group_trajs, advantages):
                traj.advantages = advantage.expand(len(traj.states))

                token_lp = self.trajectory_log_probs(self.model, traj)  # [T, L]
                if traj.action_mask is not None:
                    valid = traj.action_mask.to(token_lp.dtype)
                else:
                    valid = torch.ones_like(token_lp)

                # pi_old: the policy that sampled the trajectory. Without stored
                # per-token values this is the on-policy case (ratio == 1, gradient
                # A * grad log pi).
                if traj.token_log_probs is not None:
                    old_lp = traj.token_log_probs
                else:
                    old_lp = token_lp.detach()

                ratio = torch.exp(token_lp - old_lp)
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1 - clip, 1 + clip) * advantage
                per_token = -torch.min(surr1, surr2) * valid
                total_loss = total_loss + per_token.sum() / valid.sum().clamp_min(1)

                if self.ref_model is not None:
                    with torch.no_grad():
                        ref_lp = self.trajectory_log_probs(self.ref_model, traj)
                    kl = self.compute_kl_penalty(token_lp[valid.bool()], ref_lp[valid.bool()])
                    total_kl = total_kl + kl
                    total_loss = total_loss + self.config.kl_coeff * kl

        n = max(len(trajectories), 1)
        total_loss = total_loss / n
        total_kl = total_kl / n

        return total_loss, {
            "loss": total_loss.item(),
            "kl": total_kl.item(),
            "num_groups": len(groups),
        }


__all__ = [
    "GRPOTrainer",
]
