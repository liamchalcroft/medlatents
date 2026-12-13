"""Shared infrastructure for RL post-training: trajectories, rollouts, advantages.

A trajectory is one run of the sampler. Step ``k`` takes ``states[k]`` (at time
``timesteps[k]``) to the next state by sampling ``actions[k]``; ``log_probs[k]`` is
the log-probability of that action under the policy that sampled it, summed over
the positions in ``action_mask[k]`` (all positions when the mask is None).
Policy losses recompute the same quantity with :meth:`BaseRLTrainer.trajectory_log_probs`,
so the importance ratio is exactly 1 for the sampling policy.

References:
- DDPO: "Training Diffusion Models with Reinforcement Learning" (Black et al., 2023)
- GRPO: "DeepSeekMath" (Shao et al., 2024)
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import Tensor
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

from .._common import LOG_EPS, build_accelerator, d3pm_reverse_probs, warmup_cosine_lr_scale
from ..configs import PostTrainingConfig

_EPS = 1e-12


@dataclass
class Trajectory:
    """One sampled generation trajectory.

    Attributes:
        states: State before each step [T, L]
        actions: Sampled action at each step [T, L]
        timesteps: Time of each step [T]
        log_probs: Log-prob of each step's action under the sampling policy [T]
        rewards: Per-step rewards [T] (usually only the last is non-zero)
        final_sample: The generated sample [L]
        prompt: Conditioning or group id
        advantages: Per-step advantages [T]
        returns: Per-step returns [T]
        action_mask: Positions whose tokens were committed at each step [T, L]
            (None = every position)
        token_log_probs: Per-token log-probs under the sampling policy [T, L]
            (zero outside ``action_mask``)
    """

    states: Tensor
    actions: Tensor
    timesteps: Tensor
    log_probs: Tensor
    rewards: Tensor
    final_sample: Tensor
    prompt: Any = None
    advantages: Tensor | None = None
    returns: Tensor | None = None
    action_mask: Tensor | None = None
    token_log_probs: Tensor | None = None

    def to(self, device: torch.device) -> Trajectory:
        """Move trajectory to device."""

        def _opt(x: Tensor | None) -> Tensor | None:
            return x.to(device) if x is not None else None

        return Trajectory(
            states=self.states.to(device),
            actions=self.actions.to(device),
            timesteps=self.timesteps.to(device),
            log_probs=self.log_probs.to(device),
            rewards=self.rewards.to(device),
            final_sample=self.final_sample.to(device),
            prompt=self.prompt,
            advantages=_opt(self.advantages),
            returns=_opt(self.returns),
            action_mask=_opt(self.action_mask),
            token_log_probs=_opt(self.token_log_probs),
        )


@dataclass
class RLBatch:
    """Batch of trajectories for RL training."""

    trajectories: list[Trajectory]
    batch_rewards: Tensor
    batch_advantages: Tensor | None = None

    def __len__(self) -> int:
        return len(self.trajectories)


class TrajectoryBuffer:
    """Bounded trajectory store; evicts the lowest-priority entry when full."""

    def __init__(
        self,
        max_size: int = 10000,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.max_size = max_size
        self.device = device
        self.buffer: list[Trajectory] = []
        self.priorities: list[float] = []

    def add(self, trajectory: Trajectory, priority: float = 1.0) -> None:
        """Add a trajectory to the buffer."""
        if len(self.buffer) >= self.max_size:
            min_idx = self.priorities.index(min(self.priorities))
            self.buffer.pop(min_idx)
            self.priorities.pop(min_idx)

        self.buffer.append(trajectory)
        self.priorities.append(priority)

    def sample(self, batch_size: int, prioritized: bool = False) -> list[Trajectory]:
        """Sample up to ``batch_size`` trajectories (proportional to priority if asked)."""
        if len(self.buffer) == 0:
            return []

        batch_size = min(batch_size, len(self.buffer))

        if prioritized:
            probs = torch.tensor(self.priorities)
            probs = probs / probs.sum()
            indices = torch.multinomial(probs, batch_size, replacement=False)
        else:
            indices = torch.randperm(len(self.buffer))[:batch_size]

        return [self.buffer[i] for i in indices]

    def clear(self) -> None:
        """Clear the buffer."""
        self.buffer = []
        self.priorities = []

    def __len__(self) -> int:
        return len(self.buffer)


def compute_advantages_gae(
    rewards: Tensor,
    values: Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """Generalized Advantage Estimation for one episode that terminates after the last step.

    Returns:
        (advantages [T], returns [T])
    """
    T = len(rewards)
    advantages = torch.zeros_like(rewards)
    returns = torch.zeros_like(rewards)

    last_gae = 0
    for t in reversed(range(T)):
        next_value = 0 if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        advantages[t] = last_gae = delta + gamma * lam * last_gae
        returns[t] = advantages[t] + values[t]

    return advantages, returns


def compute_advantages_monte_carlo(
    rewards: Tensor,
    gamma: float = 0.99,
) -> Tensor:
    """Discounted returns G_t = r_t + gamma * G_{t+1} [T]."""
    T = len(rewards)
    returns = torch.zeros_like(rewards)

    running_return = 0
    for t in reversed(range(T)):
        running_return = rewards[t] + gamma * running_return
        returns[t] = running_return

    return returns


def normalize_advantages(advantages: Tensor, eps: float = 1e-6) -> Tensor:
    """Standardise to zero mean and unit variance (over all elements)."""
    return (advantages - advantages.mean()) / (advantages.std() + eps)


def move_diffusion_to_device(diffusion: Any, device: torch.device) -> None:
    """Move a D3PM's schedule tensors to ``device`` in place (absorbing D3PMs have no Q matrices)."""
    diffusion.device = device
    for name in (
        "betas",
        "alphas",
        "alphas_cumprod",
        "alphas_cumprod_prev",
        "Q_t",
        "Q_bar_t",
        "Q_bar_t_minus_1",
    ):
        tensor = getattr(diffusion, name, None)
        if isinstance(tensor, Tensor):
            setattr(diffusion, name, tensor.to(device))


def d3pm_reverse_log_probs(diffusion: Any, logits: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
    """log p_theta(x_{t-1} | x_t) [B, L, C]; see :func:`d3pm_reverse_probs`."""
    return d3pm_reverse_probs(diffusion, logits, x_t, t).clamp_min(LOG_EPS).log()


class BaseRLTrainer(ABC):
    """Base class for RL post-training of discrete generative models.

    Subclasses implement ``generate_trajectories`` (usually via one of the
    ``_rollout_*`` samplers below) and ``compute_policy_loss``. ``model_type``
    selects the model calling convention: ``"maskgit"`` calls ``model(x)``,
    anything else calls ``model(x=x, t=t)``. If ``self.diffusion`` (a D3PM) is set,
    actions are reverse-process transitions x_t -> x_{t-1}.
    """

    model_type: str = "diffusion"
    diffusion: Any = None

    def __init__(
        self,
        model: nn.Module,
        reward_fn: Callable[[Tensor], Tensor],
        config: PostTrainingConfig,
        ref_model: nn.Module | None = None,
        value_model: nn.Module | None = None,
        accelerator: Accelerator | None = None,
    ) -> None:
        """Initialize RL trainer.

        Args:
            model: Policy model to train
            reward_fn: Maps final samples [B, L] to rewards [B]
            config: Training configuration
            ref_model: Optional reference model for the KL penalty (frozen here)
            value_model: Optional value function ``value_model(states, timesteps) -> [T]``
            accelerator: Optional pre-configured accelerator
        """
        self.model = model
        self.reward_fn = reward_fn
        self.config = config
        self.ref_model = ref_model
        self.value_model = value_model

        self.accelerator = accelerator or build_accelerator(config)

        if config.seed is not None:
            set_seed(config.seed)

        params = list(model.parameters())
        if value_model is not None:
            params += list(value_model.parameters())

        self.optimizer = torch.optim.AdamW(
            params,
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        self.ema = None
        if config.use_ema:
            self.ema = ExponentialMovingAverage(model.parameters(), decay=config.ema_decay)

        if self.ref_model is not None:
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False

        self.model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)
        if self.ref_model is not None:
            self.ref_model = self.accelerator.prepare(self.ref_model)
        if self.value_model is not None:
            self.value_model = self.accelerator.prepare(self.value_model)

        if self.ema is not None:
            self.ema.to(self.accelerator.device)

        self.buffer = TrajectoryBuffer(device=self.accelerator.device)
        self.global_step = 0

    @abstractmethod
    def generate_trajectories(
        self,
        batch_size: int,
        seq_length: int,
        **kwargs: Any,
    ) -> list[Trajectory]:
        """Sample ``batch_size`` trajectories of sequence length ``seq_length``."""
        raise NotImplementedError

    @abstractmethod
    def compute_policy_loss(
        self,
        trajectories: list[Trajectory],
    ) -> tuple[Tensor, dict[str, float]]:
        """Return (loss, metrics) for a batch of trajectories with rewards/advantages set."""
        raise NotImplementedError

    def compute_kl_penalty(
        self,
        log_probs: Tensor,
        ref_log_probs: Tensor,
    ) -> Tensor:
        """KL(pi || pi_ref) estimate from log-probs of samples drawn from pi.

        Uses the non-negative, unbiased k3 estimator ``exp(d) - d - 1`` with
        ``d = log pi_ref - log pi`` (Schulman 2020; used by GRPO), averaged over
        elements. Unlike the naive ``log pi - log pi_ref``, its gradient does not
        vanish in expectation, so it actually regularises when used as a loss.
        Pass per-token log-probs: the estimator is applied elementwise.
        """
        d = ref_log_probs - log_probs
        return (torch.exp(d) - d - 1).mean()

    # ------------------------------------------------------------------ #
    # Log-probabilities of trajectory actions
    # ------------------------------------------------------------------ #
    def _forward(self, model: nn.Module, x: Tensor, t: Tensor) -> Tensor:
        if self.model_type == "maskgit":
            return model(x)
        return model(x=x, t=t)

    def _action_log_probs(
        self,
        model: nn.Module,
        x: Tensor,
        t: Tensor,
        actions: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Per-position action distribution at (x, t), and the log-prob of ``actions``.

        Returns (log_probs [B, L, C], action_log_probs [B, L]). If ``actions`` is None
        they are sampled from the distribution.
        """
        logits = self._forward(model, x, t)
        if self.diffusion is not None:
            log_probs = d3pm_reverse_log_probs(self.diffusion, logits, x, t.long())
        else:
            log_probs = F.log_softmax(logits, dim=-1)
        if actions is None:
            flat = log_probs.detach().exp().reshape(-1, log_probs.shape[-1])
            actions = torch.multinomial(flat, 1).view(x.shape)
        token_lp = torch.gather(log_probs, -1, actions.unsqueeze(-1)).squeeze(-1)
        return actions, token_lp

    def trajectory_log_probs(self, model: nn.Module, traj: Trajectory) -> Tensor:
        """Per-token log-probs [T, L] of the trajectory's actions under ``model``.

        Positions outside ``traj.action_mask`` are zero. ``.sum(-1)`` gives the
        per-step log-probs stored in ``traj.log_probs`` at sampling time.
        """
        _, token_lp = self._action_log_probs(model, traj.states, traj.timesteps, traj.actions)
        if traj.action_mask is not None:
            token_lp = token_lp * traj.action_mask.to(token_lp.dtype)
        return token_lp

    # ------------------------------------------------------------------ #
    # Samplers that record (state, action, log-prob) for every step
    # ------------------------------------------------------------------ #
    def _initial_state(
        self, batch_size: int, seq_length: int, group_size: int, fill: int | None
    ) -> Tensor:
        """Initial states; each run of ``group_size`` consecutive samples shares one."""
        device = self.accelerator.device
        num_groups = batch_size // group_size
        if fill is None:
            x = torch.randint(
                0, self.diffusion.num_classes, (num_groups, seq_length), device=device
            )
        else:
            x = torch.full((num_groups, seq_length), fill, dtype=torch.long, device=device)
        return x.repeat_interleave(group_size, dim=0)

    def _pack(
        self,
        states: list[Tensor],
        actions: list[Tensor],
        timesteps: list[Tensor],
        token_log_probs: list[Tensor],
        final: Tensor,
        masks: list[Tensor] | None = None,
        group_size: int | None = None,
    ) -> list[Trajectory]:
        """Turn per-step batch tensors into one Trajectory per sample."""
        S = torch.stack(states, dim=1)
        A = torch.stack(actions, dim=1)
        T = torch.stack(timesteps, dim=1)
        TL = torch.stack(token_log_probs, dim=1)
        M = torch.stack(masks, dim=1) if masks is not None else None
        trajectories = []
        for b in range(S.shape[0]):
            trajectories.append(
                Trajectory(
                    states=S[b],
                    actions=A[b],
                    timesteps=T[b],
                    log_probs=TL[b].sum(-1),
                    rewards=torch.zeros(S.shape[1], device=S.device),
                    final_sample=final[b],
                    prompt=b // group_size if group_size else None,
                    action_mask=M[b] if M is not None else None,
                    token_log_probs=TL[b],
                )
            )
        return trajectories

    @torch.no_grad()
    def _rollout_d3pm(
        self, batch_size: int, seq_length: int, group_size: int = 1
    ) -> list[Trajectory]:
        """Full D3PM reverse chain t = T-1..0; action k is the sampled x_{t-1}."""
        device = self.accelerator.device
        d = self.diffusion
        fill = d.mask_token if d.transition_type == "absorbing" else None
        x_t = self._initial_state(batch_size, seq_length, group_size, fill)

        states, actions, timesteps, log_probs = [], [], [], []
        self.model.eval()
        for t_val in reversed(range(d.num_timesteps)):
            t = torch.full((batch_size,), t_val, dtype=torch.long, device=device)
            x_prev, token_lp = self._action_log_probs(self.model, x_t, t)
            states.append(x_t)
            actions.append(x_prev)
            timesteps.append(t)
            log_probs.append(token_lp)
            x_t = x_prev
        self.model.train()
        return self._pack(states, actions, timesteps, log_probs, x_t, group_size=group_size)

    @torch.no_grad()
    def _rollout_resample(
        self,
        batch_size: int,
        seq_length: int,
        num_steps: int,
        group_size: int = 1,
        x_init: Tensor | None = None,
    ) -> list[Trajectory]:
        """Simple sampler for x_1-predicting flow models: start from ``x_init`` (default
        all mask tokens) and at each t = k/num_steps resample every token from the
        model's prediction."""
        device = self.accelerator.device
        if x_init is None:
            mask_token = getattr(self.model, "mask_token", self.vocab_size)
            x_t = self._initial_state(batch_size, seq_length, group_size, mask_token)
        else:
            x_t = x_init.to(device)

        states, actions, timesteps, log_probs = [], [], [], []
        self.model.eval()
        for k in range(num_steps):
            t = torch.full((batch_size,), k / num_steps, device=device)
            x_next, token_lp = self._action_log_probs(self.model, x_t, t)
            states.append(x_t)
            actions.append(x_next)
            timesteps.append(t)
            log_probs.append(token_lp)
            x_t = x_next
        self.model.train()
        return self._pack(states, actions, timesteps, log_probs, x_t, group_size=group_size)

    @torch.no_grad()
    def _rollout_maskgit(
        self, batch_size: int, seq_length: int, num_steps: int, group_size: int = 1
    ) -> list[Trajectory]:
        """MaskGIT-style unmasking: each step samples every masked position and commits
        the most confident ones. Only committed positions count as actions."""
        device = self.accelerator.device
        mask_token = getattr(self.model, "mask_token", self.vocab_size)
        x_t = self._initial_state(batch_size, seq_length, group_size, mask_token)

        states, actions, timesteps, log_probs, masks = [], [], [], [], []
        self.model.eval()
        for k in range(num_steps):
            masked = x_t == mask_token
            num_masked = int(masked[0].sum())
            if num_masked == 0:
                break
            t = torch.full((batch_size,), k / num_steps, device=device)
            sampled, token_lp = self._action_log_probs(self.model, x_t, t)
            n_commit = math.ceil(num_masked / (num_steps - k))
            confidence = token_lp.masked_fill(~masked, -float("inf"))
            commit_idx = confidence.topk(n_commit, dim=-1).indices
            commit = torch.zeros_like(masked).scatter_(1, commit_idx, True)

            states.append(x_t)
            actions.append(sampled)
            timesteps.append(t)
            masks.append(commit)
            log_probs.append(token_lp * commit)
            x_t = torch.where(commit, sampled, x_t)
        self.model.train()
        return self._pack(
            states, actions, timesteps, log_probs, x_t, masks=masks, group_size=group_size
        )

    # ------------------------------------------------------------------ #
    # Losses shared by the PPO-style trainers
    # ------------------------------------------------------------------ #
    def _clipped_surrogate_loss(
        self,
        trajectories: list[Trajectory],
        clip_range: float,
        kl_coeff: float,
    ) -> tuple[Tensor, dict[str, float]]:
        """PPO clipped surrogate over denoising steps (DDPO), plus optional k3 KL to
        ``ref_model`` and value regression to ``traj.returns``."""
        device = self.accelerator.device
        policy_terms, value_terms, kl_terms = [], [], []

        for traj in trajectories:
            token_lp = self.trajectory_log_probs(self.model, traj)  # [T, L]
            advantages = (
                traj.advantages if traj.advantages is not None else torch.zeros_like(traj.log_probs)
            )
            ratio = torch.exp(token_lp.sum(-1) - traj.log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages
            policy_terms.append(-torch.min(surr1, surr2))

            if self.ref_model is not None:
                with torch.no_grad():
                    ref_lp = self.trajectory_log_probs(self.ref_model, traj)
                kl_terms.append(self.compute_kl_penalty(token_lp, ref_lp))

            if self.value_model is not None and traj.returns is not None:
                values = self.value_model(traj.states, traj.timesteps).reshape(-1)
                value_terms.append(F.mse_loss(values, traj.returns, reduction="none"))

        zero = torch.zeros((), device=device)
        policy_loss = torch.cat(policy_terms).mean() if policy_terms else zero
        value_loss = torch.cat(value_terms).mean() if value_terms else zero
        kl = torch.stack(kl_terms).mean() if kl_terms else zero
        loss = policy_loss + 0.5 * value_loss + kl_coeff * kl
        return loss, {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "kl": kl.item(),
        }

    # ------------------------------------------------------------------ #
    # Training loop
    # ------------------------------------------------------------------ #
    def train_step(self, seq_length: int) -> dict[str, float]:
        """Sample trajectories, score them, compute advantages, take one optimizer step."""
        batch_size = self.config.batch_size * self.config.num_samples_per_prompt
        trajectories = self.generate_trajectories(batch_size, seq_length)

        with torch.no_grad():
            final_samples = torch.stack([t.final_sample for t in trajectories])
            rewards = self.reward_fn(final_samples).float().reshape(-1)
            if self.config.normalize_rewards:
                rewards = normalize_advantages(rewards)

            all_advantages = []
            for i, traj in enumerate(trajectories):
                traj.rewards[-1] = rewards[i]
                if self.value_model is not None:
                    values = self.value_model(traj.states, traj.timesteps).reshape(-1)
                    advantages, returns = compute_advantages_gae(
                        traj.rewards, values, lam=self.config.gae_lambda
                    )
                else:
                    returns = compute_advantages_monte_carlo(traj.rewards)
                    advantages = returns
                traj.returns = returns
                all_advantages.append(advantages)

            # Normalise over the whole batch so that trajectories with higher reward
            # keep larger advantages than those with lower reward.
            all_advantages = normalize_advantages(torch.stack(all_advantages))
            for traj, adv in zip(trajectories, all_advantages):
                traj.advantages = adv

        loss, metrics = self.compute_policy_loss(trajectories)

        metrics["reward/mean"] = rewards.mean().item()
        metrics["reward/std"] = rewards.std().item()
        metrics["reward/max"] = rewards.max().item()
        metrics["reward/min"] = rewards.min().item()

        self.accelerator.backward(loss)
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()

        if self.ema is not None:
            self.ema.update()

        return metrics

    def train(self, seq_length: int = 256) -> dict[str, list[float]]:
        """Run ``config.max_steps`` RL steps with warmup + cosine learning-rate schedule."""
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

        history: dict[str, list[float]] = {"loss": [], "reward_mean": []}

        self.model.train()
        pbar = tqdm(range(self.config.max_steps), desc="RL Training")

        for self.global_step in pbar:
            lr = self.config.lr * warmup_cosine_lr_scale(
                self.global_step, self.config.warmup_steps, self.config.max_steps
            )
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            with self.accelerator.accumulate(self.model):
                metrics = self.train_step(seq_length)

            if self.global_step % self.config.log_every == 0:
                metrics["lr"] = lr
                if self.accelerator.is_main_process:
                    self.accelerator.log(metrics, step=self.global_step)
                pbar.set_postfix(
                    loss=f"{metrics.get('loss', 0):.4f}",
                    reward=f"{metrics.get('reward/mean', 0):.4f}",
                )
                history["loss"].append(metrics.get("loss", 0))
                history["reward_mean"].append(metrics.get("reward/mean", 0))

            if self.global_step % self.config.save_every == 0:
                self.save_checkpoint("latest")

        pbar.close()

        if self.config.wandb_project:
            self.accelerator.end_training()

        return history

    def save_checkpoint(self, name: str = "latest") -> None:
        """Save training checkpoint."""
        checkpoint_path = os.path.join(self.config.logdir, f"rl_checkpoint_{name}.pt")

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        checkpoint = {
            "model": unwrapped_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.global_step,
            "config": self.config.to_dict(),
        }

        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()

        if self.value_model is not None:
            unwrapped_value = self.accelerator.unwrap_model(self.value_model)
            checkpoint["value_model"] = unwrapped_value.state_dict()

        self.accelerator.save(checkpoint, checkpoint_path)

    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint."""
        # save_checkpoint stores only state_dicts/ints and config.to_dict() (a
        # primitives dict), so the checkpoint contains no arbitrary Python objects.
        checkpoint = torch.load(path, map_location=self.accelerator.device, weights_only=True)

        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["step"]

        if self.ema is not None and "ema" in checkpoint:
            self.ema.load_state_dict(checkpoint["ema"])

        if self.value_model is not None and "value_model" in checkpoint:
            self.value_model.load_state_dict(checkpoint["value_model"])


__all__ = [
    "Trajectory",
    "RLBatch",
    "TrajectoryBuffer",
    "BaseRLTrainer",
    "compute_advantages_gae",
    "compute_advantages_monte_carlo",
    "normalize_advantages",
]
