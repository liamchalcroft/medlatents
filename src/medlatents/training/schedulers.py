"""Mask-ratio schedules for masked-token (MaskGIT) models."""

import math
from typing import Literal, TypeVar

import torch

_T = TypeVar("_T", float, torch.Tensor)


def get_mask_ratio(progress: _T, schedule: Literal["cosine", "linear", "square"] = "cosine") -> _T:
    """Map ``progress`` in [0, 1] to a mask ratio that decreases from 1 to 0.

    Used two ways: at inference, ``progress`` is the fraction of decoding steps done
    and the result is the fraction of tokens still masked; in training, evaluating it
    at ``progress ~ U(0, 1)`` gives the MaskGIT mask-ratio distribution. Accepts a
    float or a tensor.

    Examples:
        >>> get_mask_ratio(0.0, "cosine")
        1.0
        >>> get_mask_ratio(0.5, "linear")
        0.5
    """
    if schedule == "cosine":
        cos = torch.cos if isinstance(progress, torch.Tensor) else math.cos
        return 0.5 * (1 + cos(progress * math.pi))
    if schedule == "linear":
        return 1 - progress
    if schedule == "square":
        return (1 - progress) ** 2
    raise ValueError(f"Unknown schedule: {schedule}")


__all__ = ["get_mask_ratio"]
