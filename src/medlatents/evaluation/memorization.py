"""Memorization probes for generative models.

Detects whether a generator's outputs are systematically closer to specific
training images than the training set is to itself --- the classical
nearest-neighbor signature of memorization (Carlini et al. 2023; Stein et
al. 2024).

Two scalar metrics are exposed:

  * **memorization_ratio** ``R = median(d_g→t) / median(d_t→t)``
    where ``d_g→t`` is the cosine distance from each generated sample to its
    nearest training-set neighbor and ``d_t→t`` is the same quantity
    computed within the training set (excluding self-matches).
    ``R ≈ 1``: generations as far from training as training is from itself.
    ``R < 1``: generations *closer* to training than the training set is to
    itself --- a memorization signal.
    ``R > 1``: generations more diverse than training (mode underfitting).

  * **auth_pct** : fraction of generated samples that are closer to their
    nearest training neighbour than that training image is to *its* nearest
    other training image (the authenticity test of Alaa et al. 2022, as used
    by Stein et al. 2024). Higher means more copy-like samples; note this is
    the complement of Stein et al.'s "fraction authentic".

Features default to the 192-d InceptionV3 features used for FID-192 in this
codebase (global average of the second max-pool block), so the probe lives in
the same feature space as the reported FID values.

Typical usage::

    from medlatents.evaluation.memorization import (
        InceptionPool3FeatureExtractor, memorization_metrics, memorization_pairs,
    )

    extractor = InceptionPool3FeatureExtractor(device="cuda")
    train_feats = extractor.extract(train_images_uint8)   # (N_train, 192)
    gen_feats   = extractor.extract(generated_images_uint8)  # (N_gen, 192)

    metrics = memorization_metrics(gen_feats, train_feats)
    # {'memorization_ratio': 0.94, 'auth_pct': 0.07,
    #  'median_d_gen_to_train': 0.18, 'median_d_train_to_train': 0.19, ...}

    # For the qualitative side-by-side gallery:
    pairs = memorization_pairs(gen_feats, train_feats, top_k=8)
    # [(gen_idx, train_idx, distance), ...] sorted by distance
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


class InceptionPool3FeatureExtractor:
    """192-d InceptionV3 features, identical to ``torchmetrics`` FID with ``feature=192``.

    Despite the class name these are not the 2048-d pool3 features: ``192`` is
    the global average of the second max-pool block (the FID-192 space).
    """

    def __init__(self, device: str | torch.device = "cpu", batch_size: int = 64):
        from torchmetrics.image.fid import FrechetInceptionDistance

        self.device = torch.device(device)
        self.batch_size = batch_size
        # We instantiate FID solely to lift its inception backbone; we never
        # actually use update()/compute().
        self._fid = FrechetInceptionDistance(feature=192, normalize=True).to(self.device)
        self._fid.eval()

    @torch.inference_mode()
    def extract(self, images: torch.Tensor) -> torch.Tensor:
        """Return ``(N, 192)`` features of ``(N, 1|3, H, W)`` uint8 or [0, 1] float images.

        Floats are converted with ``(x * 255).to(uint8)`` (truncation), the same
        conversion ``torchmetrics`` applies with ``normalize=True``. Grayscale is
        tiled to RGB.
        """
        if images.ndim != 4:
            raise ValueError(f"images must be (N, C, H, W); got shape {images.shape}")
        if images.dtype != torch.uint8:
            images = (images.float().clamp(0, 1) * 255).to(torch.uint8)
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        feats: list[torch.Tensor] = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size].to(self.device)
            f = self._fid.inception(batch)
            feats.append(f.detach().cpu())
        return torch.cat(feats, dim=0)


# ---------------------------------------------------------------------------
# Distance utilities
# ---------------------------------------------------------------------------


def _l2_normalise(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=1)


def cosine_distance_matrix(
    query: torch.Tensor,
    reference: torch.Tensor,
    device: str | torch.device = "cpu",
    block: int = 1024,
) -> torch.Tensor:
    """Full ``(N_q, N_r)`` cosine-distance matrix, computed in row blocks, on CPU.

    Memory is ``O(N_q * N_r)``; use :func:`_nearest_neighbors` when only the
    nearest neighbours are needed.
    """
    q = _l2_normalise(query).to(device)
    r = _l2_normalise(reference).to(device)
    out = torch.empty((q.shape[0], r.shape[0]), dtype=torch.float32, device="cpu")
    for start in range(0, q.shape[0], block):
        end = min(start + block, q.shape[0])
        out[start:end] = (1.0 - q[start:end] @ r.T).cpu()
    return out


def _nearest_neighbors(
    query: torch.Tensor,
    reference: torch.Tensor,
    device: str | torch.device = "cpu",
    block: int = 1024,
    exclude_self: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine distance to, and index of, each query row's nearest reference row.

    Never materialises the full distance matrix (``O(block * N_r)`` memory).
    ``exclude_self`` requires ``query is reference`` semantics: row ``i`` may not
    match reference ``i``.
    """
    q = _l2_normalise(query).to(device)
    r = _l2_normalise(reference).to(device)
    dists = torch.empty(q.shape[0], dtype=torch.float32)
    idx = torch.empty(q.shape[0], dtype=torch.long)
    for start in range(0, q.shape[0], block):
        end = min(start + block, q.shape[0])
        d = 1.0 - q[start:end] @ r.T
        if exclude_self:
            rows = torch.arange(end - start, device=d.device)
            d[rows, rows + start] = float("inf")
        bd, bi = d.min(dim=1)
        dists[start:end] = bd.cpu()
        idx[start:end] = bi.cpu()
    return dists, idx


# ---------------------------------------------------------------------------
# Memorization scalars
# ---------------------------------------------------------------------------


def memorization_metrics(
    gen_features: torch.Tensor,
    train_features: torch.Tensor,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Compute the memorization-ratio and AuthPct scalars.

    Returns a dict with keys:

    - ``memorization_ratio``: median(d_g->t) / median(d_t->t)
    - ``auth_pct``: fraction of generated samples with
      d(gen, NN_train(gen)) < d(NN_train(gen), its nearest other training image)
    - ``median_d_gen_to_train``: median nearest-neighbor distance from generated to training
    - ``median_d_train_to_train``: median nearest-neighbor distance within training (excluding self)
    - ``mean_d_gen_to_train``: mean version of the above
    - ``mean_d_train_to_train``: ditto
    - ``n_gen``, ``n_train``: sample counts
    """
    nn_dist_gt, nn_idx_gt = _nearest_neighbors(gen_features, train_features, device=device)
    nn_dist_tt, _ = _nearest_neighbors(
        train_features, train_features, device=device, exclude_self=True
    )

    # Copy-like: closer to its NN training image than that image is to its own
    # nearest other training image.
    auth_pct = float((nn_dist_gt < nn_dist_tt[nn_idx_gt]).float().mean().item())

    median_gt = float(nn_dist_gt.median().item())
    median_tt = float(nn_dist_tt.median().item())

    return {
        "memorization_ratio": median_gt / median_tt if median_tt > 0 else float("nan"),
        "auth_pct": auth_pct,
        "median_d_gen_to_train": median_gt,
        "median_d_train_to_train": median_tt,
        "mean_d_gen_to_train": float(nn_dist_gt.mean().item()),
        "mean_d_train_to_train": float(nn_dist_tt.mean().item()),
        "n_gen": int(gen_features.shape[0]),
        "n_train": int(train_features.shape[0]),
    }


def memorization_pairs(
    gen_features: torch.Tensor,
    train_features: torch.Tensor,
    top_k: int = 8,
    device: str | torch.device = "cpu",
) -> list[tuple[int, int, float]]:
    """Return the ``top_k`` (gen_idx, train_idx, cosine_distance) pairs with
    the smallest gen→train distances --- the most likely memorisation
    suspects to display in a side-by-side gallery.
    """
    nn_dist, nn_idx = _nearest_neighbors(gen_features, train_features, device=device)
    order = torch.argsort(nn_dist)[:top_k]
    return [
        (int(gen_idx.item()), int(nn_idx[gen_idx].item()), float(nn_dist[gen_idx].item()))
        for gen_idx in order
    ]


def nearest_neighbor_gallery_pairs(
    generated_images: torch.Tensor,
    train_images: torch.Tensor,
    pairs: Sequence[tuple[int, int, float] | dict[str, float | int]],
    max_pairs: int | None = None,
) -> list[dict[str, torch.Tensor | float | int]]:
    """Select image tensors for generated/training nearest-neighbor galleries."""

    if generated_images.ndim != 4 or train_images.ndim != 4:
        raise ValueError("images must be (N, C, H, W)")
    selected = list(pairs if max_pairs is None else pairs[:max_pairs])
    rows: list[dict[str, torch.Tensor | float | int]] = []
    for pair in selected:
        if isinstance(pair, dict):
            gen_idx = int(pair["gen_idx"])
            train_idx = int(pair["train_idx"])
            distance = float(pair["distance"])
        else:
            gen_idx, train_idx, distance = pair
        rows.append(
            {
                "gen_idx": gen_idx,
                "train_idx": train_idx,
                "distance": float(distance),
                "generated": generated_images[gen_idx].detach().cpu(),
                "train": train_images[train_idx].detach().cpu(),
            }
        )
    return rows


__all__ = [
    "InceptionPool3FeatureExtractor",
    "cosine_distance_matrix",
    "memorization_metrics",
    "memorization_pairs",
    "nearest_neighbor_gallery_pairs",
]
