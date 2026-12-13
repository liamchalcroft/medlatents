"""Straight-through estimators for discrete latent variables.

Provides improved gradient estimators for sampling discrete tokens:
- Decoupled ST-Gumbel-Softmax: Different temperatures for forward/backward passes
- ReinMax: Second-order accurate straight-through estimator

References:
- "Improving Discrete Optimisation Via Decoupled Straight-Through Gumbel-Softmax" (arXiv:2410.13331)
- Liu et al., "Bridging Discrete and Backpropagation: Straight-Through and Beyond" (NeurIPS 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoupledSTGumbelSoftmax(nn.Module):
    """
    Decoupled Straight-Through Gumbel-Softmax estimator.

    Uses different temperatures for forward (sampling) and backward (gradient) passes.
    This provides better gradient estimates while maintaining sharp samples.

    Reference: "Improving Discrete Optimisation Via Decoupled Straight-Through
                Gumbel-Softmax" (arXiv:2410.13331)

    Args:
        forward_temp: Temperature for forward pass (sampling)
        backward_temp: Temperature for backward pass (gradients)
        hard: If True, use straight-through estimator
        dim: Dimension to softmax over
    """

    def __init__(
        self,
        forward_temp: float = 1.0,
        backward_temp: float = 0.5,
        hard: bool = True,
        dim: int = -1,
    ):
        super().__init__()
        self.forward_temp = forward_temp
        self.backward_temp = backward_temp
        self.hard = hard
        self.dim = dim

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply decoupled ST-Gumbel-Softmax.

        Args:
            logits: [batch, seq_len, vocab_size] unnormalized logits

        Returns:
            samples: [batch, seq_len, vocab_size] one-hot if hard=True, else soft samples
        """
        u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
        gumbel_noise = -torch.log(-torch.log(u))

        if self.training:
            # During training: use backward_temp for gradients
            soft_samples = F.softmax((logits + gumbel_noise) / self.backward_temp, dim=self.dim)

            if self.hard:
                # Straight-through: forward path uses hard samples, backward uses soft
                with torch.no_grad():
                    # Hard samples using forward_temp
                    hard_samples = F.softmax(
                        (logits + gumbel_noise) / self.forward_temp, dim=self.dim
                    )
                    index = hard_samples.max(dim=self.dim, keepdim=True)[1]
                    hard_one_hot = torch.zeros_like(hard_samples)
                    hard_one_hot.scatter_(self.dim, index, 1.0)

                # Straight-through: hard_one_hot in forward, soft_samples in backward
                return hard_one_hot - soft_samples.detach() + soft_samples
            else:
                return soft_samples
        else:
            # During inference: just use forward_temp
            return F.softmax((logits + gumbel_noise) / self.forward_temp, dim=self.dim)


class ReinMax(nn.Module):
    """ReinMax straight-through estimator (Liu et al., NeurIPS 2023, Algorithm 2).

    The forward value is a one-hot sample D ~ Categorical(softmax(logits)). In
    training the gradient is that of ``2 * pi_1 - softmax(logits) / 2`` with
    ``pi_1 = (D + softmax(logits / temperature)) / 2``, which is second-order
    accurate. In eval mode the hard sample is returned without a surrogate.
    """

    def __init__(self, temperature: float = 1.0, dim: int = -1):
        super().__init__()
        self.temperature = temperature
        self.dim = dim

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
        index = (logits - torch.log(-torch.log(u))).argmax(dim=self.dim, keepdim=True)
        hard_one_hot = torch.zeros_like(logits).scatter_(self.dim, index, 1.0)
        if not self.training:
            return hard_one_hot

        pi_0 = F.softmax(logits, dim=self.dim)
        pi_1 = 0.5 * (hard_one_hot + F.softmax(logits / self.temperature, dim=self.dim))
        pi_1 = F.softmax((pi_1.log() - logits).detach() + logits, dim=self.dim)
        pi_2 = 2.0 * pi_1 - 0.5 * pi_0
        return hard_one_hot + (pi_2 - pi_2.detach())


__all__ = [
    "DecoupledSTGumbelSoftmax",
    "ReinMax",
]
