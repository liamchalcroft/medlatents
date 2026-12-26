"""Step-by-step Preference Optimization (SPO) for iterative discrete generators.

At each generation step SPO samples K candidate next states from a shared
current state x_t, ranks them with a frozen step-aware preference model, and
applies DPO to log p_theta(x_next | x_t) of the best vs the worst candidate.
Generation then continues from a randomly chosen candidate.

Reference:
- "Aesthetic Post-Training Diffusion Models from Generic Preferences with
  Step-by-step Preference Optimization" (Liang et al., CVPR 2025)
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch import Tensor
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

from .._common import (
    LOG_EPS,
    build_accelerator,
    d3pm_reverse_probs,
    move_diffusion_to_device,
    warmup_cosine_lr_scale,
)
from ..configs import PostTrainingConfig
from .base import DPOLoss


@dataclass
class SPOStepOutput:
    """Output from a single SPO step (not produced by :class:`SPOTrainer` itself)."""

    step_idx: int
    timestep: float
    loss: Tensor
    chosen_state: Tensor
    accuracy: float


class StepPreferenceModel(nn.Module):
    """A timestep-aware :class:`RewardModel` scoring intermediate states: (x, t) -> [batch, 1]."""

    def __init__(
        self,
        hidden_size: int = 512,
        depth: int = 4,
        num_heads: int = 8,
        vocab_size: int | None = None,
        seq_length: int = 256,
    ) -> None:
        super().__init__()
        from ..preference.reward_model import RewardModel

        self.reward_model = RewardModel(
            vocab_size=vocab_size,
            seq_length=seq_length,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            timestep_aware=True,
        )

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.reward_model(x, t)


class SPOTrainer:
    """Step-by-step Preference Optimization for D3PM, MaskGIT and discrete flow models.

    The generator type is ``"flow"`` if ``flow_path`` is given, ``"diffusion"``
    if ``diffusion`` (a :class:`D3PM`) is given, and ``"maskgit"`` if the model
    has a ``mask_token``.

    Transitions x_t -> x_next whose log-probability is optimised:

    - diffusion: one D3PM reverse step, x_next ~ p_theta(x_{t-1} | x_t). All T
      timesteps are sampled; the SPO loss is applied at ``num_steps`` of them,
      evenly spaced.
    - maskgit / flow: ``num_steps`` unmasking steps from an all-mask state. At
      step k, each still-masked position is revealed with probability
      1 / (num_steps - k) (the linear mixture-path schedule, flow time t = k /
      num_steps), using the same revealed positions for all K candidates, and
      revealed tokens are drawn from the model's softmax. The log-probability is
      the sum of the revealed tokens' log-probs; the reveal choice does not
      depend on the model and cancels against the reference.

    Models are called as ``model(x=x_t, t=t)`` (diffusion, flow) or
    ``model(x_t, mask=x_t == mask_token)`` (maskgit), returning logits.

    ``step_scorer`` is frozen. It must accept intermediate states, including
    the mask token. If omitted, an untrained :class:`StepPreferenceModel` is
    created and a warning is issued: its preferences are arbitrary.
    ``ref_model`` (frozen) is the DPO reference; without it the loss is
    reference-free.
    """

    def __init__(
        self,
        model: nn.Module,
        config: PostTrainingConfig,
        diffusion: Any | None = None,
        flow_path: Any | None = None,
        step_scorer: nn.Module | None = None,
        accelerator: Accelerator | None = None,
        vocab_size: int | None = None,
        num_candidates: int | None = None,
        num_steps: int = 50,
        ref_model: nn.Module | None = None,
    ) -> None:
        self.config = config
        self.diffusion = diffusion
        self.flow_path = flow_path
        self.num_candidates = (
            num_candidates if num_candidates is not None else config.num_candidates
        )
        self.num_steps = num_steps

        self.model_type: Literal["diffusion", "flow", "maskgit"]
        if flow_path is not None:
            self.model_type = "flow"
        elif diffusion is not None:
            self.model_type = "diffusion"
        elif hasattr(model, "mask_token"):
            self.model_type = "maskgit"
        else:
            raise ValueError("SPOTrainer needs diffusion=, flow_path= or a model with mask_token")

        if vocab_size is None:
            if hasattr(model, "vocab_size"):
                vocab_size = model.vocab_size
            elif diffusion is not None:
                vocab_size = diffusion.effective_num_classes
            else:
                raise ValueError("vocab_size must be provided")
        self.vocab_size = vocab_size

        if self.model_type == "diffusion":
            self.mask_token = getattr(diffusion, "mask_token", None)
        elif self.model_type == "maskgit":
            self.mask_token = model.mask_token
        else:
            self.mask_token = vocab_size

        self.accelerator = accelerator or build_accelerator(config)
        if diffusion is not None:
            move_diffusion_to_device(diffusion, self.accelerator.device)
        if config.seed is not None:
            set_seed(config.seed)
        device = self.accelerator.device

        if step_scorer is None:
            warnings.warn(
                "SPOTrainer: no step_scorer given; using an untrained StepPreferenceModel, "
                "whose preferences are arbitrary.",
                stacklevel=2,
            )
            state_vocab = vocab_size + 1 if self.mask_token == vocab_size else vocab_size
            step_scorer = StepPreferenceModel(
                vocab_size=state_vocab, seq_length=getattr(model, "seq_length", 256)
            )
        self.step_scorer = step_scorer.to(device).eval().requires_grad_(False)
        self.ref_model = None
        if ref_model is not None:
            self.ref_model = ref_model.to(device).eval().requires_grad_(False)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.ema = None
        if config.use_ema:
            self.ema = ExponentialMovingAverage(model.parameters(), decay=config.ema_decay)
        self.dpo_loss = DPOLoss(
            beta=config.beta,
            loss_type=config.loss_type,
            label_smoothing=config.label_smoothing,
            reference_free=self.ref_model is None,
        )

        self.model, self.optimizer = self.accelerator.prepare(model, self.optimizer)
        if self.ema is not None:
            self.ema.to(device)

        self.global_step = 0
        self.best_accuracy = 0.0

    # ------------------------------------------------------------------ #
    # Transition kernel
    # ------------------------------------------------------------------ #
    def _get_initial_state(self, batch_size: int, seq_length: int) -> Tensor:
        device = self.accelerator.device
        if self.mask_token is not None:
            return torch.full(
                (batch_size, seq_length), self.mask_token, dtype=torch.long, device=device
            )
        # Uniform-transition D3PM starts from uniform noise.
        return torch.randint(0, self.diffusion.num_classes, (batch_size, seq_length), device=device)

    def _log_probs(self, model: nn.Module, x_t: Tensor, t: Tensor) -> Tensor:
        """Per-position log-probabilities [batch, seq, classes] of the next state's tokens."""
        if self.model_type == "diffusion":
            probs = d3pm_reverse_probs(self.diffusion, model(x=x_t, t=t), x_t, t)
            return probs.clamp_min(LOG_EPS).log()
        if self.model_type == "maskgit":
            logits = model(x_t, mask=x_t == self.mask_token)
        else:
            logits = model(x=x_t, t=t)
        if 0 <= self.mask_token < logits.shape[-1]:
            # Never "reveal" a position as the mask token.
            logits = logits.masked_fill(
                F.one_hot(torch.tensor(self.mask_token), logits.shape[-1]).bool().to(logits.device),
                float("-inf"),
            )
        return F.log_softmax(logits, dim=-1)

    def _sequence_logprob(self, log_probs: Tensor, x_t: Tensor, x_next: Tensor) -> Tensor:
        """log p(x_next | x_t) [batch] from per-position log-probs."""
        if self.model_type == "diffusion":
            return log_probs.gather(-1, x_next.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
        # Only newly revealed positions were sampled from the model. Unrevealed
        # positions hold the mask token, which may lie outside the logits.
        revealed = (x_t == self.mask_token) & (x_next != x_t)
        index = torch.where(revealed, x_next, torch.zeros_like(x_next))
        token_lp = log_probs.gather(-1, index.unsqueeze(-1)).squeeze(-1)
        return token_lp.masked_fill(~revealed, 0.0).sum(dim=-1)

    def _transition_logprobs(
        self, model: nn.Module, x_t: Tensor, t: Tensor, x_next: Tensor
    ) -> Tensor:
        """log p_model(x_next | x_t) [batch]."""
        return self._sequence_logprob(self._log_probs(model, x_t, t), x_t, x_next)

    def _sample_candidates(
        self, log_probs: Tensor, x_t: Tensor, num_candidates: int, reveal_prob: float
    ) -> Tensor:
        """Draw ``num_candidates`` next states [batch, K, seq] from shared x_t."""
        batch_size, seq_len, num_classes = log_probs.shape
        tokens = torch.multinomial(
            log_probs.detach().exp().reshape(-1, num_classes), num_candidates, replacement=True
        )
        tokens = tokens.view(batch_size, seq_len, num_candidates).permute(0, 2, 1)
        if self.model_type == "diffusion":
            return tokens
        reveal = (x_t == self.mask_token) & (torch.rand_like(x_t, dtype=torch.float) < reveal_prob)
        return torch.where(reveal.unsqueeze(1), tokens, x_t.unsqueeze(1))

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def _spo_step(
        self, x_t: Tensor, t: Tensor, reveal_prob: float = 1.0
    ) -> tuple[Tensor, Tensor, float]:
        """SPO loss at one step from shared state ``x_t``; returns (loss, next state, accuracy)."""
        batch_size = x_t.shape[0]
        k = self.num_candidates
        log_probs = self._log_probs(self.model, x_t, t)
        candidates = self._sample_candidates(log_probs, x_t, k, reveal_prob)  # [B, K, L]

        with torch.no_grad():
            scores = self.step_scorer(candidates.flatten(0, 1), t.repeat_interleave(k))
        scores = scores.view(batch_size, k)
        rows = torch.arange(batch_size, device=x_t.device)
        chosen = candidates[rows, scores.argmax(dim=1)]
        rejected = candidates[rows, scores.argmin(dim=1)]

        ref_chosen = ref_rejected = None
        if self.ref_model is not None:
            with torch.no_grad():
                ref_log_probs = self._log_probs(self.ref_model, x_t, t)
                ref_chosen = self._sequence_logprob(ref_log_probs, x_t, chosen)
                ref_rejected = self._sequence_logprob(ref_log_probs, x_t, rejected)

        output = self.dpo_loss(
            chosen_logprobs=self._sequence_logprob(log_probs, x_t, chosen),
            rejected_logprobs=self._sequence_logprob(log_probs, x_t, rejected),
            ref_chosen_logprobs=ref_chosen,
            ref_rejected_logprobs=ref_rejected,
        )
        next_state = candidates[rows, torch.randint(0, k, (batch_size,), device=x_t.device)]
        return output.loss, next_state, output.accuracy.item()

    def _schedule(self, batch_size: int) -> list[tuple[Tensor, float, bool]]:
        """(t, reveal_prob, apply_spo_loss) for each generation step."""
        device = self.accelerator.device
        if self.model_type == "diffusion":
            num_timesteps = self.diffusion.num_timesteps
            spo_steps = set(
                torch.linspace(num_timesteps - 1, 0, min(self.num_steps, num_timesteps))
                .round()
                .long()
                .tolist()
            )
            return [
                (torch.full((batch_size,), t, dtype=torch.long, device=device), 1.0, t in spo_steps)
                for t in range(num_timesteps - 1, -1, -1)
            ]
        return [
            (
                torch.full((batch_size,), k / self.num_steps, device=device),
                1.0 / (self.num_steps - k),
                True,
            )
            for k in range(self.num_steps)
        ]

    def train_step(self, seq_length: int) -> dict[str, float]:
        """Generate one batch with SPO losses along the trajectory and take an optimiser step."""
        batch_size = self.config.batch_size
        x_t = self._get_initial_state(batch_size, seq_length)
        losses, accuracies = [], []

        for t, reveal_prob, apply_loss in self._schedule(batch_size):
            if apply_loss:
                loss, x_t, accuracy = self._spo_step(x_t, t, reveal_prob)
                losses.append(loss)
                accuracies.append(accuracy)
            else:
                with torch.no_grad():
                    log_probs = self._log_probs(self.model, x_t, t)
                    x_t = self._sample_candidates(log_probs, x_t, 1, reveal_prob)[:, 0]

        avg_loss = torch.stack(losses).mean()
        self.accelerator.backward(avg_loss)
        if self.accelerator.sync_gradients:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        if self.ema is not None:
            self.ema.update()

        return {
            "loss": avg_loss.item(),
            "accuracy": sum(accuracies) / len(accuracies),
            "steps_computed": len(losses),
        }

    def train(self, seq_length: int = 256) -> dict[str, list[float]]:
        """Run ``config.max_steps`` SPO steps; returns the logged loss/accuracy history."""
        if self.config.wandb_project:
            self.accelerator.init_trackers(
                project_name=self.config.wandb_project,
                config=self.config.to_dict(),
                init_kwargs={
                    "wandb": {"entity": self.config.wandb_entity, "name": self.config.run_name}
                },
            )
        os.makedirs(self.config.logdir, exist_ok=True)
        history: dict[str, list[float]] = {"train_loss": [], "train_accuracy": []}

        self.model.train()
        pbar = tqdm(range(self.config.max_steps), desc="SPO Training")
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
                pbar.set_postfix(loss=f"{metrics['loss']:.4f}", acc=f"{metrics['accuracy']:.4f}")
                history["train_loss"].append(metrics["loss"])
                history["train_accuracy"].append(metrics["accuracy"])

            if self.global_step % self.config.save_every == 0:
                self.save_checkpoint("latest")

        pbar.close()
        if self.config.wandb_project:
            self.accelerator.end_training()
        return history

    def save_checkpoint(self, name: str = "latest") -> None:
        checkpoint = {
            "model": self.accelerator.unwrap_model(self.model).state_dict(),
            "step_scorer": self.step_scorer.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.global_step,
            "config": self.config.to_dict(),
        }
        if self.ema is not None:
            checkpoint["ema"] = self.ema.state_dict()
        self.accelerator.save(
            checkpoint, os.path.join(self.config.logdir, f"spo_checkpoint_{name}.pt")
        )

    def load_checkpoint(self, path: str) -> None:
        # The checkpoint holds only state_dicts, ints and a primitives dict.
        checkpoint = torch.load(path, map_location=self.accelerator.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model"])
        self.step_scorer.load_state_dict(checkpoint["step_scorer"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["step"]
        if self.ema is not None and "ema" in checkpoint:
            self.ema.load_state_dict(checkpoint["ema"])


__all__ = [
    "SPOTrainer",
    "StepPreferenceModel",
    "SPOStepOutput",
]
