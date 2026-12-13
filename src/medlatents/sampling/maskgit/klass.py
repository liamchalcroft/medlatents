"""KL-based early stopping for MaskGIT decoding."""

import torch
import torch.nn.functional as F

from .compile import step_final_kernel
from .sampling import MaskGITScheduler


def compute_kl_divergence(
    p: torch.Tensor,
    q: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    Compute KL divergence D_KL(p || q).

    Args:
        p: [batch, ..., vocab_size] first distribution
        q: [batch, ..., vocab_size] second distribution
        dim: dimension to compute over
        eps: small constant for numerical stability

    Returns:
        kl: [batch, ...] KL divergence values
    """
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    return (p * torch.log(p / q)).sum(dim=dim)


def compute_js_divergence(
    p: torch.Tensor,
    q: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    Compute Jensen-Shannon divergence between p and q.

    JS is symmetric and always finite, unlike KL.

    Args:
        p: [batch, ..., vocab_size] first distribution
        q: [batch, ..., vocab_size] second distribution
        dim: dimension to compute over
        eps: small constant for numerical stability

    Returns:
        js: [batch, ...] JS divergence values
    """
    m = 0.5 * (p + q)
    kl_pm = compute_kl_divergence(p, m, dim=dim, eps=eps)
    kl_qm = compute_kl_divergence(q, m, dim=dim, eps=eps)
    return 0.5 * (kl_pm + kl_qm)


class KLASSGenerator:
    """MaskGIT decoding that stops early once predictions stop changing.

    After every step the mean ``KL(p_prev || p_curr)`` over still-masked positions is
    tracked; once its average over the last ``window_size`` steps falls below
    ``kl_threshold`` (and at least ``min_steps`` steps have run), all remaining masked
    positions are sampled in one final step and decoding stops.

    This is a sequence-level stopping rule inspired by KLASS (arXiv:2511.05664), which
    instead decides per token.

    Args:
        scheduler: Provides the masking/temperature schedule.
        kl_threshold: Stop when the windowed mean KL drops below this.
        min_steps: Never stop before this many steps.
        max_steps: Hard step limit (defaults to and may not exceed ``scheduler.num_steps``).
        window_size: Number of recent KL values to average.
    """

    def __init__(
        self,
        scheduler: MaskGITScheduler,
        kl_threshold: float = 0.01,
        min_steps: int = 3,
        max_steps: int | None = None,
        window_size: int = 2,
    ):
        if not isinstance(kl_threshold, (int, float)) or kl_threshold < 0:
            raise ValueError(f"kl_threshold must be >= 0, got {kl_threshold}")
        if not isinstance(min_steps, int) or min_steps < 0:
            raise ValueError(f"min_steps must be non-negative int, got {min_steps}")
        if max_steps is not None and (
            not isinstance(max_steps, int) or not 0 < max_steps <= scheduler.num_steps
        ):
            raise ValueError(
                f"max_steps must be an int in [1, scheduler.num_steps={scheduler.num_steps}], "
                f"got {max_steps}"
            )
        if not isinstance(window_size, int) or window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")

        self.scheduler = scheduler
        self.kl_threshold = kl_threshold
        self.min_steps = min_steps
        self.max_steps = max_steps or scheduler.num_steps
        self.window_size = window_size
        self._kl_history: list[torch.Tensor] = []

    def should_stop(self, step: int, kl_divergence: torch.Tensor) -> bool:
        """Record ``kl_divergence`` for ``step`` and return whether decoding should stop."""
        self._kl_history.append(kl_divergence)
        if step >= self.min_steps and len(self._kl_history) >= self.window_size:
            if torch.stack(self._kl_history[-self.window_size :]).mean() < self.kl_threshold:
                return True
        return step >= self.max_steps - 1

    @torch.no_grad()
    def generate(
        self,
        model: torch.nn.Module,
        initial_tokens: torch.Tensor,
        mask_token: int,
    ) -> tuple[torch.Tensor, dict]:
        """Decode ``initial_tokens`` (positions equal to ``mask_token`` are generated).

        Args:
            model: Callable ``model(tokens) -> [batch, seq_len, vocab]`` logits.
            initial_tokens: ``[batch, seq_len]`` tokens, typically all ``mask_token``.
            mask_token: Mask token id.

        Returns:
            ``(tokens, metrics)``; metrics has ``steps_taken``, ``early_stopped``,
            ``final_kl`` and ``kl_history`` (one value per step after the first).
        """
        tokens = initial_tokens.clone()
        mask = tokens == mask_token
        self._kl_history = []
        prev_probs = None
        steps_taken = 0
        early_stopped = False

        was_training = model.training
        model.eval()
        try:
            for step in range(self.max_steps):
                logits = model(tokens)
                probs = F.softmax(logits.float(), dim=-1)
                steps_taken = step + 1

                stop = step == self.max_steps - 1
                if prev_probs is not None:
                    kl = compute_kl_divergence(prev_probs, probs)
                    denom = mask.sum().clamp(min=1)
                    stop = self.should_stop(step, (kl * mask).sum() / denom)
                    early_stopped = stop and step < self.max_steps - 1
                prev_probs = probs

                temperature = self.scheduler.get_temperature(step)
                if stop or step == self.scheduler.num_steps - 1:
                    tokens, mask = step_final_kernel(logits, tokens, mask, temperature)
                    break
                tokens, mask = self.scheduler.step(logits, tokens, mask, step)
        finally:
            if was_training:
                model.train()

        kl_history = [kl.item() for kl in self._kl_history]
        metrics = {
            "steps_taken": steps_taken,
            "early_stopped": early_stopped,
            "final_kl": kl_history[-1] if kl_history else float("inf"),
            "kl_history": kl_history,
        }
        return tokens, metrics


__all__ = [
    "compute_kl_divergence",
    "compute_js_divergence",
    "KLASSGenerator",
]
