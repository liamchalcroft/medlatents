"""MaskGIT sampling: Gumbel sampling helpers and ``MaskGITScheduler``."""

import math

import torch
import torch.nn.functional as F

from .compile import sample_with_gumbel, step_final_kernel, step_normal_kernel
from .schedules import (
    adaptive_masking,
    confidence_based_schedule,
    halton_schedule_1d,
    mask_schedule_value,
)


def _ensure_finite_positive(value: float, name: str) -> None:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float, got {type(value)}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def gumbel_max_sampling(
    logits: torch.Tensor,
    temperature: float = 1.0,
    hard: bool = True,
) -> torch.Tensor:
    """Gumbel-max sampling (``hard=True``) or Gumbel-softmax relaxation (``hard=False``).

    Args:
        logits: ``[batch, seq_len, vocab]`` unnormalised logits.
        temperature: For ``hard=True``, samples follow ``softmax(logits / temperature)``;
            for ``hard=False`` it is the Gumbel-softmax temperature.
        hard: Return indices ``[batch, seq_len]`` if True, else relaxed one-hot
            ``[batch, seq_len, vocab]``.
    """
    _ensure_finite_positive(temperature, "temperature")
    if hard:
        return sample_with_gumbel(logits, temperature)
    u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
    return F.softmax((logits - torch.log(-torch.log(u))) / temperature, dim=-1)


def sample_with_reranking(
    logits: torch.Tensor,
    num_samples: int = 4,
    rerank_by: str = "entropy",
    temperature: float = 1.0,
) -> torch.Tensor:
    """Draw ``num_samples`` independent completions and return the best per batch row.

    With ``p_i`` the probability of the token drawn at position ``i``, ``"confidence"``
    maximises ``mean_i p_i`` and ``"entropy"`` maximises ``sum_i p_i log p_i``.

    Args:
        logits: ``[batch, seq_len, vocab]`` model predictions.
        num_samples: Number of completions to draw.
        rerank_by: ``"entropy"`` or ``"confidence"``.
        temperature: Sampling temperature.

    Returns:
        ``[batch, seq_len]`` best completion.
    """
    if logits.dim() != 3:
        raise ValueError(
            f"logits must have shape [batch, seq_len, vocab], got {tuple(logits.shape)}"
        )
    if num_samples <= 0:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if rerank_by not in {"entropy", "confidence"}:
        raise ValueError(f"Unknown reranking criterion: {rerank_by}")
    _ensure_finite_positive(temperature, "temperature")

    batch_size, seq_len, vocab_size = logits.shape

    probs = F.softmax(logits / temperature, dim=-1)
    samples = []
    scores = []

    for _ in range(num_samples):
        sample = torch.multinomial(probs.view(-1, vocab_size), num_samples=1).view(
            batch_size, seq_len
        )
        samples.append(sample)

        if rerank_by == "entropy":
            sample_probs = torch.gather(probs, dim=-1, index=sample.unsqueeze(-1)).squeeze(-1)
            entropy = -(sample_probs * torch.log(sample_probs.clamp(min=1e-6))).sum(dim=-1)
            score = -entropy
        elif rerank_by == "confidence":
            sample_probs = torch.gather(probs, dim=-1, index=sample.unsqueeze(-1)).squeeze(-1)
            score = sample_probs.mean(dim=-1)
        else:
            raise ValueError(f"Unknown reranking criterion: {rerank_by}")

        scores.append(score)

    samples = torch.stack(samples, dim=0)
    scores = torch.stack(scores, dim=0)

    best_indices = scores.argmax(dim=0)
    best_sample = samples[best_indices, torch.arange(batch_size)]

    return best_sample


class MaskGITScheduler:
    """Iterative-decoding schedule for MaskGIT (Chang et al., 2022).

    ``get_mask_ratio(s)`` is the fraction of the initially masked tokens still masked
    *after* step ``s`` (0-indexed), i.e. ``gamma((s + 1) / num_steps)``; it is 0 after the
    last step. ``mask_schedule`` picks ``gamma``: ``"cosine_legacy"`` is the paper's
    ``cos(pi r / 2)``; ``"cosine"`` is ``(1 + cos(pi r)) / 2``; also ``"linear"``,
    ``"sqrt"``, ``"power"`` (``1 - r**schedule_power``) and ``"halton"``.

    Args:
        num_steps: Number of decoding steps (alias: ``num_iterations``).
        mask_schedule: Masking schedule name (alias: ``schedule``).
        temp_schedule: ``"constant"``, ``"linear"`` or ``"cosine"`` from ``start_temp`` to
            ``end_temp``.
        confidence_weight: Only used by :meth:`get_mask`.
        max_unmask_per_step: Optional cap on the fraction of ``seq_len`` committed in a
            single non-final step (leftovers are committed on the last step). ``None``
            follows the schedule exactly.
    """

    def __init__(
        self,
        num_steps: int | None = None,
        mask_schedule: str | None = None,
        temp_schedule: str = "cosine",
        start_temp: float = 1.0,
        end_temp: float = 0.7,
        confidence_weight: float = 0.3,
        schedule_power: float = 2.0,
        halton_base: int = 2,
        max_unmask_per_step: float | None = None,
        num_iterations: int | None = None,
        schedule: str | None = None,
    ):
        if num_steps is not None:
            resolved_steps = num_steps
        elif num_iterations is not None:
            resolved_steps = num_iterations
        else:
            resolved_steps = 12
        if resolved_steps <= 0:
            raise ValueError(f"num_steps must be > 0, got {resolved_steps}")
        if schedule_power <= 0:
            raise ValueError(f"schedule_power must be > 0, got {schedule_power}")
        if halton_base < 2:
            raise ValueError(f"halton_base must be >= 2, got {halton_base}")
        if not (0.0 <= confidence_weight <= 1.0):
            raise ValueError(f"confidence_weight must be between 0 and 1, got {confidence_weight}")
        if max_unmask_per_step is not None and not (0.0 < max_unmask_per_step <= 1.0):
            raise ValueError(
                f"max_unmask_per_step must be in (0, 1] or None, got {max_unmask_per_step}"
            )
        _ensure_finite_positive(start_temp, "start_temp")
        _ensure_finite_positive(end_temp, "end_temp")

        self.num_steps = resolved_steps
        self.mask_schedule = mask_schedule or schedule or "cosine"
        self.temp_schedule = temp_schedule
        self.start_temp = start_temp
        self.end_temp = end_temp
        self.confidence_weight = confidence_weight
        self.schedule_power = schedule_power
        self.halton_base = halton_base
        self.max_unmask_per_step = max_unmask_per_step

    @property
    def num_iterations(self) -> int:
        return self.num_steps

    def step(
        self,
        logits: torch.Tensor,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        step: int,
        temperature: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run decoding step ``step``.

        Args:
            logits: ``[batch, seq_len, vocab]`` model output.
            tokens: ``[batch, seq_len]`` current tokens.
            mask: ``[batch, seq_len]`` True where still masked.
            step: Step index in ``[0, num_steps)``; the last step commits everything.
            temperature: Overrides the temperature schedule.
            generator: Optional RNG for reproducible sampling.

        Returns:
            ``(tokens, mask)`` after the step.
        """
        if step < 0 or step >= self.num_steps:
            raise ValueError(f"step must be in [0, {self.num_steps - 1}], got {step}")
        if logits.dim() != 3:
            raise ValueError(
                f"logits must have shape [batch, seq_len, vocab], got {tuple(logits.shape)}"
            )
        if tokens.dim() != 2 or tokens.shape != mask.shape:
            raise ValueError(
                f"tokens and mask must both have shape [batch, seq_len], got "
                f"{tuple(tokens.shape)} and {tuple(mask.shape)}"
            )
        if logits.shape[:2] != tokens.shape:
            raise ValueError(
                f"logits batch/seq dims must match tokens, got {tuple(logits.shape[:2])} and {tuple(tokens.shape)}"
            )

        temp = temperature if temperature is not None else self.get_temperature(step)
        if step == self.num_steps - 1:
            return step_final_kernel(logits, tokens, mask, temp, generator)
        return step_normal_kernel(
            logits,
            tokens,
            mask,
            self.keep_fraction(step),
            temp,
            self.max_unmask(tokens.shape[1]),
            generator,
        )

    def keep_fraction(self, step: int) -> float:
        """Fraction of the tokens masked before ``step`` that stay masked after it."""
        before = 1.0 if step == 0 else self.get_mask_ratio(step - 1)
        if before <= 0.0:
            return 0.0
        return min(1.0, self.get_mask_ratio(step) / before)

    def max_unmask(self, seq_len: int) -> int:
        """Fixed ``topk`` size for a step over ``seq_len`` positions."""
        if self.max_unmask_per_step is None:
            return seq_len
        return max(1, int(self.max_unmask_per_step * seq_len + 0.5))

    def get_mask_ratio(self, step: int) -> float:
        """Fraction of the initially masked tokens still masked after ``step``."""
        if step >= self.num_steps - 1:
            return 0.0
        if self.mask_schedule == "halton":
            return halton_schedule_1d(step, self.num_steps, base=self.halton_base)
        progress = (step + 1) / self.num_steps
        return mask_schedule_value(self.mask_schedule, progress, self.schedule_power)

    def get_temperature(self, step: int) -> float:
        progress = step / max(self.num_steps - 1, 1)

        if self.temp_schedule == "constant":
            return self.start_temp
        elif self.temp_schedule == "linear":
            return self.start_temp + (self.end_temp - self.start_temp) * progress
        elif self.temp_schedule == "cosine":
            return self.end_temp + (self.start_temp - self.end_temp) * 0.5 * (
                1 + math.cos(math.pi * progress)
            )
        else:
            raise ValueError(f"Unknown temp schedule: {self.temp_schedule}")

    def get_mask(
        self,
        logits: torch.Tensor,
        current_tokens: torch.Tensor,
        mask_token: int,
        step: int,
    ) -> torch.Tensor:
        """Confidence-based mask for ``step`` (see :func:`adaptive_masking`)."""
        temperature = self.get_temperature(step)

        if self.confidence_weight > 0:
            return adaptive_masking(
                logits=logits,
                current_tokens=current_tokens,
                mask_token=mask_token,
                step=step,
                total_steps=self.num_steps,
                base_schedule=self.mask_schedule,
                confidence_weight=self.confidence_weight,
                temperature=temperature,
                schedule_power=self.schedule_power,
                halton_base=self.halton_base,
            )
        return confidence_based_schedule(
            logits=logits,
            current_tokens=current_tokens,
            mask_token=mask_token,
            target_mask_ratio=self.get_mask_ratio(step),
            temperature=temperature,
        )


__all__ = [
    "gumbel_max_sampling",
    "sample_with_reranking",
    "MaskGITScheduler",
]
