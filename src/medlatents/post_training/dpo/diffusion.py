"""DPO for D3PM discrete diffusion models, scoring samples by the negative ELBO.

Reference:
- "Diffusion Model Alignment Using Direct Preference Optimization" (Wallace et al., 2023)
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
from accelerate import Accelerator
from torch import Tensor

from ...diffusion.d3pm import D3PM
from .._common import LOG_EPS, d3pm_reverse_probs
from ..configs import PostTrainingConfig
from .base import BaseDPOTrainer


class D3PMDPOTrainer(BaseDPOTrainer):
    """DPO for D3PM backbones, with log p(x_0) replaced by the negative ELBO.

    ``-ELBO = -sum_{t=0}^{T-1} KL(q(x_{t-1} | x_t, x_0) || p_theta(x_{t-1} | x_t))``
    up to a constant, where the t=0 term is the reconstruction term
    ``-log p_theta(x_0 | x_1)``. ``elbo_mode="monte_carlo"`` estimates the sum
    from ``num_timestep_samples`` uniformly drawn timesteps (scaled by T);
    ``"full"`` evaluates all T terms.

    The backbone is called as ``model(x=x_t, t=t)`` and must return x_0 logits
    over ``d3pm.effective_num_classes``.

    Example:
        >>> d3pm = D3PM(num_classes=1024, num_timesteps=1000)
        >>> trainer = D3PMDPOTrainer(model, copy.deepcopy(model), config, d3pm=d3pm)
        >>> trainer.train(preference_dataset)
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        d3pm: D3PM,
        accelerator: Accelerator | None = None,
        num_timestep_samples: int = 10,
        elbo_mode: Literal["monte_carlo", "full"] = "monte_carlo",
    ) -> None:
        super().__init__(model, ref_model, config, accelerator)
        self.d3pm = d3pm
        self.num_timestep_samples = num_timestep_samples
        self.elbo_mode = elbo_mode
        self._move_d3pm_to_device()

    def _move_d3pm_to_device(self) -> None:
        device = self.accelerator.device
        self.d3pm.device = device
        for name in (
            "betas",
            "alphas",
            "alphas_cumprod",
            "alphas_cumprod_prev",
            "Q_t",
            "Q_bar_t",
            "Q_bar_t_minus_1",
        ):
            # The absorbing (matrix-free) D3PM has no Q matrices; the others
            # have no alphas_cumprod_prev.
            value = getattr(self.d3pm, name, None)
            if value is not None:
                setattr(self.d3pm, name, value.to(device))

    def compute_logprobs(self, model: nn.Module, samples: Tensor, **kwargs: Any) -> Tensor:
        """Negative ELBO of ``samples`` [batch, seq] -> [batch]."""
        batch_size = samples.shape[0]
        num_timesteps = self.d3pm.num_timesteps
        total_kl = torch.zeros(batch_size, device=samples.device)

        if self.elbo_mode == "full":
            for t_val in range(num_timesteps):
                t = torch.full((batch_size,), t_val, device=samples.device, dtype=torch.long)
                total_kl = total_kl + self._compute_elbo_at_timestep(model, samples, t, **kwargs)
            return -total_kl

        for _ in range(self.num_timestep_samples):
            t = torch.randint(0, num_timesteps, (batch_size,), device=samples.device)
            total_kl = total_kl + self._compute_elbo_at_timestep(model, samples, t, **kwargs)
        return -total_kl * (num_timesteps / self.num_timestep_samples)

    def _compute_elbo_at_timestep(
        self, model: nn.Module, x_0: Tensor, t: Tensor, **kwargs: Any
    ) -> Tensor:
        """KL(q(x_{t-1} | x_t, x_0) || p_theta(x_{t-1} | x_t)) summed over the sequence, x_t ~ q."""
        x_t = self.d3pm.q_sample(x_0, t)
        q_posterior = self.d3pm.q_posterior(x_0, x_t, t)
        p_reverse = d3pm_reverse_probs(self.d3pm, model(x=x_t, t=t, **kwargs), x_t, t)
        kl = (
            torch.special.xlogy(q_posterior, q_posterior)
            - q_posterior * p_reverse.clamp_min(LOG_EPS).log()
        )
        return kl.sum(dim=(-1, -2))


class DiffusionDPOTrainer(D3PMDPOTrainer):
    """:class:`D3PMDPOTrainer` taking the diffusion process as ``diffusion=``."""

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        diffusion: D3PM,
        accelerator: Accelerator | None = None,
        num_timestep_samples: int = 10,
        elbo_mode: Literal["monte_carlo", "full"] = "monte_carlo",
    ) -> None:
        super().__init__(
            model,
            ref_model,
            config,
            d3pm=diffusion,
            accelerator=accelerator,
            num_timestep_samples=num_timestep_samples,
            elbo_mode=elbo_mode,
        )


__all__ = [
    "D3PMDPOTrainer",
    "DiffusionDPOTrainer",
]
