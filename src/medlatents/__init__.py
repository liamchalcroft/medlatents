"""Discrete and continuous latent generative models for medical imagery."""

import os

# Required by torch.use_deterministic_algorithms(True) for cuBLAS; must be set before the
# first CUDA context is created. An existing user setting wins.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

from . import (
    autoregressive,
    bayesian_flow,
    causal,
    configs,
    data,
    diffusion,
    flow_matching,
    generation,
    inference,
    maskgit,
    networks,
    phenotypes,
    rasterization,
    sampling,
    training,
)

# Pydantic experiment configs are optional (requires pydantic).
from .config_models import PYDANTIC_AVAILABLE

if PYDANTIC_AVAILABLE:
    from .config_models import (  # noqa: F401
        BASE_CONFIG,
        NANO_CONFIG,
        SMALL_CONFIG,
        ExperimentConfig,
        ModelConfig,
        TrainingConfig,
    )

# Top-level imports
from .autoregressive import Autoreg_models, AutoregressiveTransformer
from .generation import ContinuousLatentGenerator, DiscreteLatentGenerator
from .maskgit import MaskGIT, MaskGIT_models
from .networks import (
    ContinuousDiT,
    ContinuousDiT_models,
    DiscreteDiT,
    DiscreteDiT_models,
)
from .training import ContinuousLatentTrainer, DiscreteLatentTrainer

__version__ = "0.1.2"


__all__ = [
    "configs",
    "data",
    "training",
    "generation",
    "inference",
    "networks",
    "autoregressive",
    "maskgit",
    "diffusion",
    "bayesian_flow",
    "causal",
    "phenotypes",
    "flow_matching",
    "sampling",
    "rasterization",
    "AutoregressiveTransformer",
    "MaskGIT",
    "DiscreteDiT",
    "ContinuousDiT",
    "Autoreg_models",
    "MaskGIT_models",
    "DiscreteDiT_models",
    "ContinuousDiT_models",
    "DiscreteLatentTrainer",
    "ContinuousLatentTrainer",
    "DiscreteLatentGenerator",
    "ContinuousLatentGenerator",
]
