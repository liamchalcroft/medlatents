"""Reinforcement-learning post-training for discrete generative models.

- DDPO: PPO-clipped policy gradient over denoising steps (Black et al., 2023)
- GRPO: group-normalised rewards instead of a value network (Shao et al., 2024)
- GARDO: in-house reward-thresholded REINFORCE with an adaptive KL coefficient
"""

from .base import (
    BaseRLTrainer,
    RLBatch,
    Trajectory,
    TrajectoryBuffer,
    compute_advantages_gae,
    compute_advantages_monte_carlo,
    normalize_advantages,
)
from .ddpo import DDPODiscreteFlowTrainer, DDPOTrainer
from .gardo import GARDOTrainer
from .grpo import GRPOTrainer

__all__ = [
    # Base infrastructure
    "BaseRLTrainer",
    "Trajectory",
    "RLBatch",
    "TrajectoryBuffer",
    "compute_advantages_gae",
    "compute_advantages_monte_carlo",
    "normalize_advantages",
    # DDPO
    "DDPOTrainer",
    "DDPODiscreteFlowTrainer",
    # GRPO
    "GRPOTrainer",
    # GARDO
    "GARDOTrainer",
]
