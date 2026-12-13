"""Pure MaskGIT step kernels, compatible with ``torch.compile(fullgraph=True)``.

These are the single implementation of a MaskGIT decoding step; ``MaskGITScheduler``,
``MaskGIT.generate`` and the KLASS/RCR samplers all call them.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

_EPS = 1e-6


def sample_with_gumbel(
    logits: torch.Tensor,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample ``argmax(logits / T + Gumbel)``, i.e. one draw from ``softmax(logits / T)``.

    Args:
        logits: ``[..., vocab]`` unnormalised logits (``-inf`` entries are never drawn).
        temperature: Softmax temperature.
        generator: Optional RNG for reproducible sampling.

    Returns:
        ``[...]`` sampled indices.
    """
    if generator is None:
        u = torch.rand_like(logits)
    else:
        u = torch.rand(logits.shape, device=logits.device, dtype=logits.dtype, generator=generator)
    gumbel = -torch.log(-torch.log(u.clamp(_EPS, 1 - _EPS)))
    return torch.argmax(logits / temperature + gumbel, dim=-1)


def get_confidences(logits: torch.Tensor, sampled: torch.Tensor) -> torch.Tensor:
    """Return ``softmax(logits)[sampled]`` per position."""
    probs = F.softmax(logits, dim=-1)
    return torch.gather(probs, dim=-1, index=sampled.unsqueeze(-1)).squeeze(-1)


def step_normal_kernel(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    mask_ratio: float,
    temperature: float,
    K_MAX: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One non-final MaskGIT step: sample every masked position, commit the most confident.

    Of the ``n`` currently masked positions (per row), ``floor(mask_ratio * n)`` stay masked
    and the rest are committed, at least one and at most ``K_MAX``. Already committed
    positions are never changed. ``K_MAX`` keeps ``topk`` fixed-shape for compilation; pass
    ``seq_len`` for no cap.

    Args:
        logits: ``[batch, seq_len, vocab]`` model output.
        tokens: ``[batch, seq_len]`` current tokens.
        mask: ``[batch, seq_len]`` True where still masked.
        mask_ratio: Fraction of the *currently masked* positions that remain masked.
        temperature: Sampling temperature (also used for the confidences).
        K_MAX: Maximum number of positions committed in this step.
        generator: Optional RNG for reproducible sampling.

    Returns:
        ``(tokens, mask)`` after the step.
    """
    batch_size, seq_len = tokens.shape
    scaled = logits / temperature
    sampled = sample_with_gumbel(scaled, 1.0, generator)
    confidences = get_confidences(scaled, sampled).masked_fill(~mask, -float("inf"))

    num_masked = mask.sum(dim=1)
    num_keep = torch.floor(mask_ratio * num_masked.float() + 1e-4).long()
    effective_k = torch.clamp(num_masked - num_keep, min=1)
    effective_k = torch.minimum(effective_k, num_masked).clamp(max=K_MAX)

    _, topk_indices = torch.topk(confidences, k=K_MAX, dim=-1, largest=True)
    valid_k = torch.arange(K_MAX, device=tokens.device).unsqueeze(0) < effective_k.unsqueeze(1)
    update_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=tokens.device)
    update_mask.scatter_(1, topk_indices, valid_k)

    return torch.where(update_mask, sampled, tokens), mask & ~update_mask


def step_final_kernel(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Final MaskGIT step: sample and commit every remaining masked position."""
    sampled = sample_with_gumbel(logits, temperature, generator)
    return torch.where(mask, sampled, tokens), torch.zeros_like(mask)


class CompileCache:
    """Lazily compiles and caches the step kernels with ``fullgraph=True``.

    With ``strict=True`` (default) a compilation failure raises instead of silently falling
    back to the eager kernel.
    """

    def __init__(self, use_compile: bool = True, strict: bool = True):
        self.use_compile = use_compile
        self.strict = strict
        self._compiled: dict[str, Callable] = {}

    def _get(self, kernel: Callable) -> Callable:
        if not self.use_compile:
            return kernel
        name = kernel.__name__
        if name not in self._compiled:
            try:
                self._compiled[name] = torch.compile(kernel, fullgraph=True, mode="reduce-overhead")
            except Exception as e:
                if self.strict:
                    raise RuntimeError(
                        f"{name} failed to compile with fullgraph=True: {e}. "
                        "Set strict=False to fall back to the eager kernel."
                    ) from e
                return kernel
        return self._compiled[name]

    def get_step_normal(self) -> Callable:
        return self._get(step_normal_kernel)

    def get_step_final(self) -> Callable:
        return self._get(step_final_kernel)


__all__ = [
    "sample_with_gumbel",
    "get_confidences",
    "step_normal_kernel",
    "step_final_kernel",
    "CompileCache",
]
