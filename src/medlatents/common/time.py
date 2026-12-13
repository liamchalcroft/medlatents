"""Timestep samplers for flow-matching training.

These are re-exported by :mod:`medlatents.flow_matching.schedulers` (as
``sample_timesteps_u_shaped``, ``sample_timesteps_logit_normal`` and
``get_timestep_sampler``); use them from there.
"""

import math

import torch
from torch import Tensor


def sample_timesteps_uniform_shifted(
    batch_size: int, eps: float = 1e-3, device: torch.device | None = None
) -> Tensor:
    """Sample uniform timesteps in ``[eps, 1 - eps]``."""
    t = torch.rand(batch_size, device=device)
    return t * (1 - 2 * eps) + eps


def sample_timesteps_u_shaped_flow(
    batch_size: int,
    device: torch.device | None = None,
    concentration: float = 0.5,
) -> Tensor:
    """Sample timesteps from ``Beta(concentration, concentration)``, clamped to ``[1e-5, 1-1e-5]``.

    ``concentration < 1`` gives a U-shaped density (more mass near 0 and 1);
    ``0.5`` is the arcsine distribution, sampled exactly as ``sin^2(pi u / 2)``.
    """
    if concentration == 0.5:
        u = torch.rand(batch_size, device=device)
        t = torch.sin(u * math.pi / 2).pow(2)
    else:
        beta_dist = torch.distributions.Beta(concentration, concentration)
        t = beta_dist.sample((batch_size,)).to(device)

    return t.clamp(1e-5, 1 - 1e-5)


def sample_timesteps_logit_normal_flow(
    batch_size: int,
    device: torch.device | None = None,
    loc: float = 0.0,
    scale: float = 1.0,
) -> Tensor:
    """Sample ``sigmoid(N(loc, scale^2))`` timesteps (mass concentrated mid-trajectory)."""
    normal_samples = torch.randn(batch_size, device=device) * scale + loc
    return torch.sigmoid(normal_samples)


def get_timestep_sampler_flow(strategy: str, **kwargs):
    """Return ``sampler(batch_size, device=None)`` for ``'uniform'``, ``'u_shaped'`` or ``'logit_normal'``.

    ``kwargs`` are forwarded to the underlying sampler (e.g. ``eps``,
    ``concentration``, ``loc``/``scale``).
    """
    samplers = {
        "uniform": sample_timesteps_uniform_shifted,
        "u_shaped": sample_timesteps_u_shaped_flow,
        "logit_normal": sample_timesteps_logit_normal_flow,
    }
    if strategy not in samplers:
        raise ValueError(f"Unknown strategy: {strategy}. Available: {list(samplers.keys())}")

    sampler = samplers[strategy]

    def configured_sampler(batch_size: int, device: torch.device | None = None) -> Tensor:
        return sampler(batch_size, device=device, **kwargs)

    return configured_sampler


__all__ = [
    "sample_timesteps_uniform_shifted",
    "sample_timesteps_u_shaped_flow",
    "sample_timesteps_logit_normal_flow",
    "get_timestep_sampler_flow",
]
