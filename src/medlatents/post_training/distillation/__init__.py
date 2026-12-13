"""Distillation for fewer sampling steps.

- ConsistencyTrainer: consistency training / distillation (Song et al., 2023; Song & Dhariwal, 2023)
- ReflowTrainer: despite the name, plain flow-matching fine-tuning on (mask, data)
  pairs; see ``reflow.py``.
"""

from .consistency import (
    ConsistencyTrainer,
    get_discretization_schedule,
    get_ema_decay_schedule,
    pseudo_huber_loss,
)
from .reflow import (
    ReflowPairGenerator,
    ReflowTrainer,
)

__all__ = [
    # Consistency
    "ConsistencyTrainer",
    "pseudo_huber_loss",
    "get_discretization_schedule",
    "get_ema_decay_schedule",
    # Reflow
    "ReflowTrainer",
    "ReflowPairGenerator",
]
