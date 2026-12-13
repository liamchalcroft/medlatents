"""Bayesian Flow Networks for discrete latent tokens (Graves et al., 2023).

``BayesianFlowTransformer`` holds the model, losses and n-step sampler; accuracy schedules
live in ``schedules``. The solver classes and ``ScoreGuidedSampler`` call the network on
distribution parameters with a ``temperature`` keyword, which ``BayesianFlowTransformer``
(a token-input DiT) does not accept, so they do not run with it.
"""

from .entropy import (
    compute_entropy,
    encode_with_entropy,
)
from .guided_samplers import ScoreGuidedSampler
from .loss import (
    ResidualLossWrapper,
)
from .schedules import (
    cosine_schedule,
    exponential_schedule,
    get_bfn_schedule,
    linear_entropy_schedule,
)
from .solvers import (
    BaseBFNSolver,
    DPMSolver2,
    DPMSolver3,
    EulerSolver,
    ExponentialIntegrator,
    HeunSolver,
    StochasticHeun,
    get_bfn_solver,
)
from .transformer import (
    BayesianFlowTransformer,
    BFN_models,
)

__all__ = [
    # Core model
    "BayesianFlowTransformer",
    "BFN_models",
    # Entropy encoding
    "compute_entropy",
    "encode_with_entropy",
    # Conditional sampling
    "ScoreGuidedSampler",
    # Accuracy schedules
    "exponential_schedule",
    "linear_entropy_schedule",
    "cosine_schedule",
    "get_bfn_schedule",
    # Training utilities
    "ResidualLossWrapper",
    # ODE/SDE solvers
    "BaseBFNSolver",
    "EulerSolver",
    "HeunSolver",
    "DPMSolver2",
    "DPMSolver3",
    "ExponentialIntegrator",
    "StochasticHeun",
    "get_bfn_solver",
]
