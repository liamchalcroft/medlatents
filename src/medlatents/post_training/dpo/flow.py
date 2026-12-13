"""DPO for discrete flow matching models (mixture paths from a mask/source
distribution at t=0 to data at t=1), scoring samples by a cross-entropy surrogate
for log-likelihood."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from torch import Tensor

from ...flow_matching.core import MixtureDiscreteProbPath, PolynomialConvexScheduler
from ..configs import PostTrainingConfig
from .base import BaseDPOTrainer


class DiscreteFlowDPOTrainer(BaseDPOTrainer):
    """DPO for discrete flow matching, with log p(x_1) replaced by a surrogate.

    The surrogate is ``-E_t[CE(model(x_t, t), x_1)]``, the cross-entropy of the
    model's x_1 prediction summed over all positions, with
    ``x_t ~ path.sample(t, x_0, x_1)`` and ``x_0`` from ``source_distribution``
    (default: all mask tokens). ``likelihood_strategy``:

    - ``"trajectory"``: average over ``num_timestep_samples`` uniform t in
      [time_eps, 1 - time_eps].
    - ``"endpoint"``: a single t = time_eps, i.e. predicting x_1 from (almost)
      pure source; cheap but only sees the factorised marginals.
    - ``"importance"``: kept for backward compatibility; same as ``"trajectory"``
      (no importance weighting is implemented).

    The model is called as ``model(x=x_t, t=t)`` and must return logits over
    ``vocab_size`` classes.
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        path: MixtureDiscreteProbPath,
        source_distribution: Any | None = None,
        accelerator: Accelerator | None = None,
        vocab_size: int | None = None,
        num_timestep_samples: int = 10,
        likelihood_strategy: Literal["trajectory", "endpoint", "importance"] = "trajectory",
        time_eps: float = 1e-3,
    ) -> None:
        super().__init__(model, ref_model, config, accelerator)
        self.path = path
        self.source_distribution = source_distribution
        self.num_timestep_samples = num_timestep_samples
        self.likelihood_strategy = likelihood_strategy
        self.time_eps = time_eps

        if vocab_size is None:
            if not hasattr(model, "vocab_size"):
                raise ValueError("vocab_size must be provided")
            vocab_size = model.vocab_size
        self.vocab_size = vocab_size

        if hasattr(model, "mask_token"):
            self.mask_token = model.mask_token
        elif getattr(model, "special_tokens", None) is not None:
            self.mask_token = model.special_tokens.mask
        else:
            self.mask_token = vocab_size

    def _sample_source(self, target: Tensor) -> Tensor:
        if self.source_distribution is not None:
            return self.source_distribution.sample_like(target)
        return torch.full_like(target, self.mask_token)

    def compute_logprobs(self, model: nn.Module, samples: Tensor, **kwargs: Any) -> Tensor:
        if self.likelihood_strategy in ("trajectory", "importance"):
            return self._compute_trajectory_likelihood(model, samples, **kwargs)
        if self.likelihood_strategy == "endpoint":
            return self._compute_endpoint_likelihood(model, samples, **kwargs)
        raise ValueError(f"Unknown likelihood strategy: {self.likelihood_strategy}")

    def _neg_cross_entropy(self, model: nn.Module, x_1: Tensor, t: Tensor, **kwargs: Any) -> Tensor:
        """-CE(model(x_t, t), x_1) summed over the sequence, with x_t drawn from the path."""
        x_t = self.path.sample(t, self._sample_source(x_1), x_1).x_t
        logits = model(x=x_t, t=t, **kwargs)
        nll = F.cross_entropy(
            logits.reshape(-1, self.vocab_size), x_1.reshape(-1), reduction="none"
        )
        return -nll.view(x_1.shape[0], -1).sum(dim=-1)

    def _compute_trajectory_likelihood(
        self, model: nn.Module, x_1: Tensor, **kwargs: Any
    ) -> Tensor:
        total = torch.zeros(x_1.shape[0], device=x_1.device)
        for _ in range(self.num_timestep_samples):
            t = torch.rand(x_1.shape[0], device=x_1.device)
            t = t * (1.0 - 2 * self.time_eps) + self.time_eps
            total = total + self._neg_cross_entropy(model, x_1, t, **kwargs)
        return total / self.num_timestep_samples

    def _compute_endpoint_likelihood(self, model: nn.Module, x_1: Tensor, **kwargs: Any) -> Tensor:
        t = torch.full((x_1.shape[0],), self.time_eps, device=x_1.device)
        return self._neg_cross_entropy(model, x_1, t, **kwargs)


class FlowDPOTrainer(DiscreteFlowDPOTrainer):
    """:class:`DiscreteFlowDPOTrainer` whose ``path`` defaults to the linear
    mixture path ``MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))``."""

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        path: MixtureDiscreteProbPath | None = None,
        source_distribution: Any | None = None,
        accelerator: Accelerator | None = None,
        vocab_size: int | None = None,
        num_timestep_samples: int = 10,
        likelihood_strategy: Literal["trajectory", "endpoint", "importance"] = "trajectory",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            ref_model=ref_model,
            config=config,
            path=path or MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0)),
            source_distribution=source_distribution,
            accelerator=accelerator,
            vocab_size=vocab_size,
            num_timestep_samples=num_timestep_samples,
            likelihood_strategy=likelihood_strategy,
            **kwargs,
        )


__all__ = [
    "DiscreteFlowDPOTrainer",
    "FlowDPOTrainer",
]
