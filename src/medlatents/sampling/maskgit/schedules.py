"""MaskGIT masking schedules: curves, Halton orderings and confidence-based masking."""

import math

import torch
import torch.nn.functional as F


def halton_sequence(index: int, base: int) -> float:
    """Return the ``index``-th (0-indexed) element of the base-``base`` Halton sequence."""
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i = i // base
        f = f / base
    return result


def mask_schedule_value(schedule: str, progress: float, power: float = 2.0) -> float:
    """Masking curve ``gamma(progress)``: 1 at ``progress=0``, 0 at ``progress=1``.

    ``"cosine_legacy"`` is MaskGIT's ``cos(pi r / 2)``; ``"cosine"`` is
    ``(1 + cos(pi r)) / 2``; ``"linear"``, ``"sqrt"`` and ``"power"`` are ``1 - r``,
    ``1 - sqrt(r)`` and ``1 - r**power``.
    """
    if schedule == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == "cosine_legacy":
        return max(0.0, math.cos(progress * math.pi / 2))
    if schedule == "linear":
        return 1.0 - progress
    if schedule == "sqrt":
        return 1.0 - math.sqrt(progress)
    if schedule == "power":
        return 1.0 - progress**power
    raise ValueError(f"Unknown mask schedule: {schedule}")


def halton_schedule_1d(step: int, total_steps: int, base: int = 2) -> float:
    """Fraction of tokens still masked after ``step``: ``cos(pi r / 2) * (1 - 0.3 h)``.

    ``r = (step + 1) / total_steps`` and ``h`` is the ``step``-th Halton value, so the
    MaskGIT cosine count is jittered by a low-discrepancy sequence. This only changes *how
    many* tokens are unmasked; the spatial ordering of the Halton scheduler
    (arXiv:2503.17076) is :func:`halton_schedule_2d`.
    """
    if not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be a non-negative int, got {step}")
    if not isinstance(total_steps, int) or total_steps <= 0:
        raise ValueError(f"total_steps must be a positive int, got {total_steps}")
    if not isinstance(base, int) or base < 2:
        raise ValueError(f"base must be an int >= 2, got {base}")
    if step >= total_steps - 1:
        return 0.0

    progress = (step + 1) / total_steps
    return math.cos(progress * math.pi / 2) * (1.0 - halton_sequence(step, base) * 0.3)


def halton_schedule_2d(
    step: int,
    total_steps: int,
    width: int,
    height: int,
    base_x: int = 2,
    base_y: int = 3,
) -> list[tuple[int, int]]:
    """Grid cells unmasked by the end of ``step`` under the 2D Halton ordering.

    Cells are ordered by the first time the 2D Halton sequence (bases ``base_x``,
    ``base_y``) lands in them, which spreads consecutive cells over the grid
    (arXiv:2503.17076). The count follows :func:`halton_schedule_1d`.

    Returns:
        ``(x, y)`` coordinates, cumulative over steps (a prefix of one fixed order).
    """
    num_tokens = width * height
    tokens_to_unmask = int(num_tokens * (1.0 - halton_schedule_1d(step, total_steps)))

    order: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    i = 0
    max_draws = 1000 * num_tokens
    while len(order) < tokens_to_unmask and i < max_draws:
        cell = (int(halton_sequence(i, base_x) * width), int(halton_sequence(i, base_y) * height))
        if cell not in seen:
            seen.add(cell)
            order.append(cell)
        i += 1
    if len(order) < tokens_to_unmask:  # pragma: no cover - only for pathological bases
        order += [(x, y) for y in range(height) for x in range(width) if (x, y) not in seen]
    return order[:tokens_to_unmask]


def confidence_based_schedule(
    logits: torch.Tensor,
    current_tokens: torch.Tensor,
    mask_token: int,
    target_mask_ratio: float,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Mask the least confident tokens so that ``target_mask_ratio`` of each row is masked.

    Positions already equal to ``mask_token`` always stay masked; the remaining budget goes
    to the committed tokens with the lowest ``softmax(logits / temperature)`` probability.

    Returns:
        ``[batch, seq_len]`` boolean mask, True = masked.
    """
    if logits.dim() != 3:
        raise ValueError(
            f"logits must have shape [batch, seq_len, vocab], got {tuple(logits.shape)}"
        )
    if current_tokens.dim() != 2:
        raise ValueError(
            f"current_tokens must have shape [batch, seq_len], got {tuple(current_tokens.shape)}"
        )
    if not (0.0 <= target_mask_ratio <= 1.0):
        raise ValueError(f"target_mask_ratio must be in [0, 1], got {target_mask_ratio}")
    if (
        not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")

    seq_len = logits.shape[1]
    probs = F.softmax(logits / temperature, dim=-1)
    confidence = torch.gather(probs, dim=-1, index=current_tokens.unsqueeze(-1)).squeeze(-1)
    is_masked = current_tokens == mask_token
    confidence = confidence.masked_fill(is_masked, -float("inf"))

    mask = is_masked.clone()
    num_to_mask = int(seq_len * target_mask_ratio)
    if num_to_mask > 0:
        lowest = torch.topk(confidence, num_to_mask, dim=-1, largest=False).indices
        mask.scatter_(1, lowest, True)
    return mask


def adaptive_masking(
    logits: torch.Tensor,
    current_tokens: torch.Tensor,
    mask_token: int,
    step: int,
    total_steps: int,
    base_schedule: str = "cosine",
    confidence_weight: float = 0.5,
    temperature: float = 1.0,
    schedule_power: float = 2.0,
    halton_base: int = 2,
) -> torch.Tensor:
    """:func:`confidence_based_schedule` with the target ratio taken from a schedule.

    The target is the fraction still masked after ``step`` under ``base_schedule``
    (same convention as :meth:`MaskGITScheduler.get_mask_ratio`). ``confidence_weight`` is
    validated but currently has no effect.
    """
    if not (0.0 <= confidence_weight <= 1.0):
        raise ValueError(f"confidence_weight must be in [0, 1], got {confidence_weight}")
    if schedule_power <= 0:
        raise ValueError(f"schedule_power must be > 0, got {schedule_power}")
    if halton_base < 2:
        raise ValueError(f"halton_base must be >= 2, got {halton_base}")

    if step >= total_steps - 1:
        base_ratio = 0.0
    elif base_schedule == "halton":
        base_ratio = halton_schedule_1d(step, total_steps, base=halton_base)
    else:
        base_ratio = mask_schedule_value(base_schedule, (step + 1) / total_steps, schedule_power)

    return confidence_based_schedule(logits, current_tokens, mask_token, base_ratio, temperature)


__all__ = [
    "halton_sequence",
    "halton_schedule_1d",
    "halton_schedule_2d",
    "confidence_based_schedule",
    "adaptive_masking",
    "mask_schedule_value",
]
