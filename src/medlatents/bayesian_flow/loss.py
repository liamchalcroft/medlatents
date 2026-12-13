"""Loss wrappers for Bayesian Flow Networks."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualLossWrapper(nn.Module):
    """Stochastic mix of the discrete-time and continuous-time BFN losses.

    Each call evaluates one of the two losses, chosen with probability ``residual_ratio``
    for the discrete-time loss, and divides by that probability. The expectation is the
    sum ``discrete_time_loss + continuous_time_loss`` at the cost of one loss per call.

    Args:
        model: BayesianFlowTransformer
        residual_ratio: Probability of evaluating the discrete-time loss.
    """

    def __init__(
        self,
        model: nn.Module,
        residual_ratio: float = 0.95,
    ):
        super().__init__()
        self.model = model
        self.residual_ratio = residual_ratio

    def forward(
        self,
        x_0: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if torch.rand(1, device=x_0.device).item() < self.residual_ratio:
            return self.model.discrete_time_loss(x_0, **kwargs) / self.residual_ratio
        return self.model.continuous_time_loss(x_0, **kwargs) / (1 - self.residual_ratio)


__all__ = [
    "ResidualLossWrapper",
]
