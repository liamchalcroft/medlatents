"""Learning-rate schedule used by the training loops."""

import math


def get_cosine_schedule_with_warmup(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Linear warmup from 0 to ``max_lr``, then cosine decay to ``min_lr``.

    The learning rate is ``max_lr * step / warmup_steps`` for
    ``step < warmup_steps``, follows a half cosine from ``max_lr`` to ``min_lr``
    over ``[warmup_steps, total_steps]``, and stays at ``min_lr`` afterwards.
    If ``warmup_steps >= total_steps`` the schedule is constant at ``max_lr``.
    """
    if warmup_steps >= total_steps:
        return max_lr

    if step < warmup_steps:
        return max_lr * (step / max(warmup_steps, 1))

    progress = min((step - warmup_steps) / (total_steps - warmup_steps), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


__all__ = [
    "get_cosine_schedule_with_warmup",
]
