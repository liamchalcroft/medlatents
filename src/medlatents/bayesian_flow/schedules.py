"""Accuracy schedules for Bayesian Flow Networks (Graves et al., 2023).

Each schedule returns ``(alpha, beta)``: the accuracy rate ``alpha(t) = d beta / dt`` and
the cumulative accuracy ``beta(t)``, for ``t`` in [0, 1].
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from jaxtyping import Float


def exponential_schedule(
    t: Float[torch.Tensor, "batch"],
    beta_final: float = 1.0,
) -> tuple[Float[torch.Tensor, "batch"], Float[torch.Tensor, "batch"]]:
    """Discrete-data schedule of Graves et al.: ``beta(t) = beta_final t^2``.

    (Quadratic despite the name, which is kept for compatibility.)

    Returns:
        ``(alpha, beta)`` with ``alpha(t) = d beta / dt = 2 beta_final t``.
    """
    t_clamped = t.clamp(0.0, 1.0)
    alpha = 2 * t_clamped * beta_final
    beta = (t_clamped**2) * beta_final
    return alpha, beta


def linear_entropy_schedule(
    t: Float[torch.Tensor, "batch"],
    sigma_final: float = 0.0141,
) -> tuple[Float[torch.Tensor, "batch"], Float[torch.Tensor, "batch"]]:
    """Continuous-data schedule of Graves et al.: ``beta(t) = sigma_1^(-2t) - 1``.

    The input distribution's entropy then falls linearly in t.

    Returns:
        ``(alpha, beta)`` with ``alpha(t) = d beta / dt = -2 ln(sigma_1) sigma_1^(-2t)``.
    """
    t_clamped = t.clamp(0.0, 1.0)
    growth = sigma_final ** (-2 * t_clamped)
    alpha = -2 * math.log(sigma_final) * growth
    beta = growth - 1
    return alpha, beta


def cosine_schedule(
    t: Float[torch.Tensor, "batch"],
    beta_max: float = 1.0,
    s: float = 0.008,
) -> tuple[Float[torch.Tensor, "batch"], Float[torch.Tensor, "batch"]]:
    """``beta(t) = beta_max (1 - f(t) / f(0))`` with ``f(t) = cos^2((t + s) / (1 + s) pi / 2)``.

    Returns:
        ``(alpha, beta)`` with ``alpha = d beta / dt``.
    """
    t_clamped = t.clamp(0.0, 1.0)
    f_t = torch.cos((t_clamped + s) / (1 + s) * math.pi / 2) ** 2
    f_0 = math.cos(s / (1 + s) * math.pi / 2) ** 2
    beta = beta_max * (1 - f_t / f_0)
    alpha = (
        beta_max * math.pi / (2 * (1 + s)) * torch.sin((t_clamped + s) / (1 + s) * math.pi) / f_0
    )
    return alpha, beta


def get_bfn_schedule(
    name: str,
) -> Callable:
    """Return the schedule ``'exponential'``, ``'linear_entropy'`` or ``'cosine'``."""
    schedules = {
        "exponential": exponential_schedule,
        "linear_entropy": linear_entropy_schedule,
        "cosine": cosine_schedule,
    }

    if name not in schedules:
        raise ValueError(f"Unknown BFN schedule: {name}. Available: {list(schedules.keys())}")

    return schedules[name]


__all__ = [
    "exponential_schedule",
    "linear_entropy_schedule",
    "cosine_schedule",
    "get_bfn_schedule",
]
