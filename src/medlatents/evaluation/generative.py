"""Generative model quality metrics."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int

from .features import get_feature_extractor
from .fid import fid_from_features


def calculate_fid(
    real_features: Float[torch.Tensor, "n_real features"],
    generated_features: Float[torch.Tensor, "n_gen features"],
    eps: float = 1e-6,
) -> float:
    """Frechet distance between Gaussians fitted to two feature sets (lower is better).

    Thin torch-tensor front end to :func:`~medlatents.evaluation.fid_from_features`
    (float64, ``eps`` added to both covariance diagonals).
    """
    return fid_from_features(
        real_features.detach().cpu().double().numpy(),
        generated_features.detach().cpu().double().numpy(),
        ridge=eps,
    )


def calculate_precision_recall(
    real_features: Float[torch.Tensor, "n_real features"],
    generated_features: Float[torch.Tensor, "n_gen features"],
    k: int = 3,
) -> tuple[float, float]:
    """
    Calculate Precision and Recall for generative models.

    Precision: What fraction of generated samples are realistic?
    Recall: What fraction of real samples are covered by the generator?

    Based on "Improved Precision and Recall Metric for Assessing Generative Models"
    (Kynkäänniemi et al., 2019)

    Args:
        real_features: Features from real images [N_real, D]
        generated_features: Features from generated images [N_gen, D]
        k: Number of nearest neighbors

    Returns:
        (precision, recall) tuple, both in [0, 1]
    """
    # Move to CPU for distance calculations
    real_features = real_features.cpu()
    generated_features = generated_features.cpu()

    # Calculate pairwise distances
    # Real to real
    real_to_real_dists = _pairwise_distances(real_features, real_features)
    # Generated to real
    gen_to_real_dists = _pairwise_distances(generated_features, real_features)
    # Real to generated
    real_to_gen_dists = _pairwise_distances(real_features, generated_features)

    # Get k-th nearest neighbor distances
    # For real manifold
    real_kth_dist = torch.kthvalue(real_to_real_dists, k + 1, dim=1)[0]

    # Precision: fraction of generated in real manifold
    gen_in_real_manifold = (gen_to_real_dists <= real_kth_dist.unsqueeze(0)).any(dim=1)
    precision = float(gen_in_real_manifold.float().mean().item())

    # For generated manifold
    gen_kth_dist = torch.kthvalue(
        _pairwise_distances(generated_features, generated_features), k + 1, dim=1
    )[0]

    # Recall: fraction of real covered by generated manifold
    real_in_gen_manifold = (real_to_gen_dists <= gen_kth_dist.unsqueeze(0)).any(dim=1)
    recall = float(real_in_gen_manifold.float().mean().item())

    return precision, recall


def _pairwise_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Calculate pairwise Euclidean distances between rows of x and y."""
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2*x@y.T
    x_norm = (x**2).sum(dim=1, keepdim=True)
    y_norm = (y**2).sum(dim=1, keepdim=True)
    dists = x_norm + y_norm.T - 2 * x @ y.T
    dists = torch.clamp(dists, min=0.0)  # Numerical stability
    return torch.sqrt(dists)


def calculate_nll(
    model: torch.nn.Module,
    tokens: Int[torch.Tensor, "batch seq"],
    reduction: Literal["mean", "sum", "none"] = "mean",
    bos_token: int | None = None,
) -> float | torch.Tensor:
    """Teacher-forced next-token negative log-likelihood (nats) of a causal model.

    ``model(x)`` must return ``[batch, len(x), vocab]`` logits in which position
    ``i`` predicts token ``i + 1``. Without ``bos_token`` the first token is used
    only as context and the remaining ``seq - 1`` tokens are scored; with
    ``bos_token`` it is prepended so all ``seq`` tokens are scored. Not meaningful
    for bidirectional models (MaskGIT), which would just copy their input.

    Returns a float for ``"mean"``/``"sum"`` and per-token NLLs of shape
    ``[batch, n_scored]`` for ``"none"``.
    """
    if bos_token is not None:
        bos = torch.full_like(tokens[:, :1], bos_token)
        inputs, targets = torch.cat([bos, tokens[:, :-1]], dim=1), tokens
    else:
        inputs, targets = tokens[:, :-1], tokens[:, 1:]

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = model(inputs)
    finally:
        model.train(was_training)

    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        targets.reshape(-1),
        reduction=reduction,
    )
    if reduction == "none":
        return nll.reshape(targets.shape)
    return float(nll.item())


class _FeatureAccumulator:
    """Runs images through a feature extractor and stores real/generated features."""

    def __init__(
        self,
        extractor_type: Literal["inception", "radimagenet"],
        device: str,
        **extractor_kwargs,
    ):
        self.device = device
        self.extractor = get_feature_extractor(extractor_type, device=device, **extractor_kwargs)
        self.real_features: list[torch.Tensor] = []
        self.generated_features: list[torch.Tensor] = []

    def update_real(self, images: Float[torch.Tensor, "batch channel height width"]) -> None:
        """Extract and store features of a batch of real images."""
        self.real_features.append(self.extractor(images.to(self.device)).cpu())

    def update_generated(self, images: Float[torch.Tensor, "batch channel height width"]) -> None:
        """Extract and store features of a batch of generated images."""
        self.generated_features.append(self.extractor(images.to(self.device)).cpu())

    def _features(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.real_features or not self.generated_features:
            raise ValueError("Must accumulate real and generated features before computing")
        return torch.cat(self.real_features), torch.cat(self.generated_features)

    def reset(self) -> None:
        """Clear accumulated features."""
        self.real_features = []
        self.generated_features = []


class FIDCalculator(_FeatureAccumulator):
    """Streaming FID: feed batches with ``update_real``/``update_generated``, then ``compute``.

    Example:
        >>> calculator = FIDCalculator(extractor_type="inception")
        >>> for batch in real_loader:
        ...     calculator.update_real(batch)
        >>> for batch in gen_loader:
        ...     calculator.update_generated(batch)
        >>> fid = calculator.compute()
    """

    def __init__(
        self,
        extractor_type: Literal["inception", "radimagenet"] = "radimagenet",
        device: str = "cuda",
        **extractor_kwargs,
    ):
        super().__init__(extractor_type, device, **extractor_kwargs)

    def compute(self) -> float:
        """FID between all accumulated real and generated features."""
        return calculate_fid(*self._features())


class PrecisionRecallCalculator(_FeatureAccumulator):
    """Streaming improved precision/recall (Kynkaanniemi et al. 2019) with k-NN manifolds."""

    def __init__(
        self,
        k: int = 3,
        extractor_type: Literal["inception", "radimagenet"] = "radimagenet",
        device: str = "cuda",
        **extractor_kwargs,
    ):
        super().__init__(extractor_type, device, **extractor_kwargs)
        self.k = k

    def compute(self) -> tuple[float, float]:
        """``(precision, recall)`` of all accumulated features."""
        return calculate_precision_recall(*self._features(), k=self.k)
