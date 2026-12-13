"""Running-confidence remasking (RCR) for MaskGIT decoding."""

import torch
import torch.nn.functional as F

from .sampling import MaskGITScheduler


def _validate_probability(value: float, name: str, *, strict_upper: bool = True) -> None:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float, got {type(value)}")
    upper_ok = value < 1.0 if strict_upper else value <= 1.0
    if not (value >= 0.0 and upper_ok):
        bound = "[0, 1)" if strict_upper else "[0, 1]"
        raise ValueError(f"{name} must be in {bound}, got {value}")


class RunningConfidenceRemasker:
    """Re-masks committed tokens whose running confidence is low.

    For every committed position the probability the model assigns to the committed token
    is tracked as an exponential moving average (started fresh when a token is
    committed). After ``min_steps_before_remask`` updates, committed tokens whose running
    confidence is below the ``remask_threshold`` quantile (over the batch) are re-masked,
    at most ``max_remask_per_step * seq_len`` per row (lowest confidence first).

    Args:
        decay: EMA decay (0.9 = 90% old, 10% new).
        remask_threshold: Quantile of running confidence below which tokens are re-masked.
        min_steps_before_remask: Number of updates before re-masking may happen.
        max_remask_per_step: Per-row cap as a fraction of ``seq_len``.
    """

    def __init__(
        self,
        decay: float = 0.9,
        remask_threshold: float = 0.1,
        min_steps_before_remask: int = 2,
        max_remask_per_step: float = 0.1,
    ):
        if not (0.0 < decay <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay}")
        _validate_probability(remask_threshold, "remask_threshold", strict_upper=False)
        if not isinstance(min_steps_before_remask, int) or min_steps_before_remask < 0:
            raise ValueError(
                f"min_steps_before_remask must be non-negative int, got {min_steps_before_remask}"
            )
        _validate_probability(max_remask_per_step, "max_remask_per_step", strict_upper=False)

        self.decay = decay
        self.remask_threshold = remask_threshold
        self.min_steps_before_remask = min_steps_before_remask
        self.max_remask_per_step = max_remask_per_step
        self.reset()

    def reset(self):
        """Reset running statistics for new generation."""
        self.running_confidence: torch.Tensor | None = None
        self._tracked: torch.Tensor | None = None
        self.step_count = 0

    def update(
        self,
        confidence: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Update statistics and return which committed positions to re-mask.

        Args:
            confidence: ``[batch, seq_len]`` model probability of the token currently at
                each position (only committed positions are used).
            mask: ``[batch, seq_len]`` True where still masked.
        """
        committed = ~mask
        if self.running_confidence is None:
            self.running_confidence = confidence.clone()
            self._tracked = torch.zeros_like(mask)
        ema = self.decay * self.running_confidence + (1 - self.decay) * confidence
        self.running_confidence = torch.where(self._tracked & committed, ema, confidence)
        self._tracked = committed.clone()
        self.step_count += 1

        no_remask = torch.zeros_like(mask)
        if self.step_count < max(2, self.min_steps_before_remask) or not committed.any():
            return no_remask

        threshold = torch.quantile(self.running_confidence[committed], self.remask_threshold)
        should_remask = (self.running_confidence < threshold) & committed

        max_remask = int(mask.shape[1] * self.max_remask_per_step)
        scores = self.running_confidence.masked_fill(~should_remask, float("inf"))
        rank = torch.empty_like(scores, dtype=torch.long)
        order = scores.argsort(dim=1)
        rank.scatter_(1, order, torch.arange(mask.shape[1], device=mask.device).expand_as(order))
        return should_remask & (rank < max_remask)


class RunningConfidenceScheduler(MaskGITScheduler):
    """``MaskGITScheduler`` that re-masks low-running-confidence tokens before each step.

    Positions re-masked by this scheduler keep their old token id in the returned
    ``tokens``; callers must reset positions where the returned mask is True to the mask
    token before the next forward pass (``RCRGenerator`` does).
    """

    def __init__(
        self,
        remasker: RunningConfidenceRemasker | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.remasker = remasker or RunningConfidenceRemasker()

    def step(
        self,
        logits: torch.Tensor,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        step: int,
        temperature: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        temp = temperature if temperature is not None else self.get_temperature(step)
        probs = F.softmax(logits / temp, dim=-1)
        committed_ids = tokens.masked_fill(mask, 0)  # masked ids may be outside the vocab
        committed_conf = torch.gather(probs, -1, committed_ids.unsqueeze(-1)).squeeze(-1)
        new_mask = mask | self.remasker.update(committed_conf, mask)
        return super().step(logits, tokens, new_mask, step, temperature=temp, generator=generator)

    def reset(self):
        """Reset remasker state for new generation."""
        self.remasker.reset()


class RCRGenerator:
    """Generates sequences with a (running-confidence) MaskGIT scheduler."""

    def __init__(
        self,
        scheduler: RunningConfidenceScheduler | MaskGITScheduler,
        mask_token: int,
    ):
        self.scheduler = scheduler
        self.mask_token = mask_token

    @torch.no_grad()
    def generate(
        self,
        model: torch.nn.Module,
        batch_size: int,
        seq_len: int,
        condition: torch.Tensor | None = None,
        condition_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Generate ``[batch_size, seq_len]`` tokens.

        Args:
            model: Callable ``model(tokens) -> [batch, seq_len, vocab]`` logits.
            condition: Optional ``[batch, seq_len]`` tokens to keep fixed where
                ``condition_mask`` is True.

        Returns:
            ``(tokens, metrics)`` with ``steps_taken`` and ``remask_events``.
        """
        device = next(model.parameters()).device

        if hasattr(self.scheduler, "reset"):
            self.scheduler.reset()

        tokens = torch.full((batch_size, seq_len), self.mask_token, dtype=torch.long, device=device)
        mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        fixed = None
        if condition is not None and condition_mask is not None:
            fixed = condition_mask.to(device)
            tokens = torch.where(fixed, condition.to(device), tokens)
            mask = mask & ~fixed

        remask_events = torch.tensor(0, device=device)
        for step in range(self.scheduler.num_steps):
            logits = model(tokens)
            mask_before = mask
            tokens, mask = self.scheduler.step(logits, tokens, mask, step)
            if fixed is not None:  # conditioning tokens are never re-masked
                tokens = torch.where(fixed, condition.to(device), tokens)
                mask = mask & ~fixed
            remask_events += ((~mask_before) & mask).sum()
            tokens = tokens.masked_fill(mask, self.mask_token)

        metrics = {
            "steps_taken": self.scheduler.num_steps,
            "remask_events": int(remask_events.item()),
        }
        return tokens, metrics


__all__ = [
    "RunningConfidenceRemasker",
    "RunningConfidenceScheduler",
    "RCRGenerator",
]
