"""Acquisition geometry and head pose: how a scan's voxel grid sits on the head.

A native-space scan is fixed by its grid (matrix, spacing, slice axis) and by the pose of the head
in that grid. The grid is in the affine. The pose needs anatomy: here it is a robust similarity
fit of SynthSeg structure centroids to a left-right symmetric template, so it takes one label map
per head. World coordinates are shared by the series of one session, so a pose fitted on one
series serves the others through their own affines (up to motion between them).

Conventions: world and grid axes are RAS. The *canonical grid axes* are the voxel axes, permuted
and flipped to be nearest to R, A and S. Pose angles are those of the head relative to these axes,
in degrees: ``pitch`` about R (positive: chin up), ``roll`` about A (positive: the top of the head
tilts to the right) and ``yaw`` about S (positive: the nose turns to the left). Offsets are the
brain centre minus the centre of the field of view, along the canonical grid axes, in mm.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = [
    "GridGeometry",
    "HeadPose",
    "affine_from_pose",
    "canonical_orientation",
    "fit_head_pose",
    "fit_similarity",
    "grid_geometry",
    "head_template",
    "mirror_label",
    "pose_in_grid",
    "structure_centroids",
]

PLANES = ("sagittal", "coronal", "axial")  # by the canonical axis the slices stack along
_LEFT_TO_RIGHT = {2: 41, 3: 42, 4: 43, 5: 44, 7: 46, 8: 47, 10: 49, 11: 50, 12: 51, 13: 52}
_LEFT_TO_RIGHT.update({17: 53, 18: 54, 26: 58, 28: 60})
_MIRROR = {**_LEFT_TO_RIGHT, **{r: left for left, r in _LEFT_TO_RIGHT.items()}}


def mirror_label(label: int) -> int:
    """The contralateral FreeSurfer label (midline labels map to themselves)."""
    if 1000 < label < 2000:
        return label + 1000
    if 2000 < label < 3000:
        return label - 1000
    return _MIRROR.get(label, label)


@dataclass(frozen=True)
class GridGeometry:
    """Geometry of a voxel grid.

    Attributes:
        axes: ``[3, 3]`` rotation whose columns are the canonical grid axes in world RAS.
        voxel_axis: Voxel axis behind each canonical axis.
        spacing: Voxel size along each canonical axis, mm.
        fov: Field of view along each canonical axis, mm.
        centre: World position of the centre of the field of view.
        slice_dir: Canonical axis (0, 1, 2) the slices stack along, or ``None`` if the grid does
            not tell (no axis is coarser than the others by ``tolerance``).
        obliquity_deg: Rotation between the grid and the scanner axes.
    """

    axes: np.ndarray
    voxel_axis: tuple[int, int, int]
    spacing: tuple[float, float, float]
    fov: tuple[float, float, float]
    centre: np.ndarray
    slice_dir: int | None
    obliquity_deg: float

    @property
    def plane(self) -> str | None:
        """``"sagittal"``, ``"coronal"``, ``"axial"``, or ``None`` if the slice axis is unknown."""
        return None if self.slice_dir is None else PLANES[self.slice_dir]


def grid_geometry(
    affine, shape, slice_dir: int | None = None, tolerance: float = 0.1
) -> GridGeometry:
    """Geometry of the grid ``(affine, shape)``.

    Args:
        affine: ``[4, 4]`` voxel-to-world RAS matrix.
        shape: The three spatial dimensions.
        slice_dir: The slice direction as a canonical axis, when known (e.g. from the acquisition
            plane). By default it is the coarsest axis, if that is coarser than the next one by
            more than ``tolerance`` (a fraction).
    """
    A = np.asarray(affine, dtype=np.float64)
    size = np.sqrt((A[:3, :3] ** 2).sum(0))
    if not np.isfinite(A).all() or (size <= 0).any():
        raise ValueError("affine has a zero or non-finite column")
    U = A[:3, :3] / size
    order = max(
        itertools.permutations(range(3)), key=lambda p: sum(abs(U[i, p[i]]) for i in range(3))
    )
    M = np.stack([U[:, order[i]] * (1.0 if U[i, order[i]] >= 0 else -1.0) for i in range(3)], 1)
    u, _, vt = np.linalg.svd(M)  # nearest rotation: affines carry rounding and, rarely, shear
    axes = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    spacing = size[list(order)]
    n = np.asarray(shape[:3], dtype=np.float64)
    if slice_dir is None:
        big = np.argsort(spacing)
        if spacing[big[2]] > (1 + tolerance) * spacing[big[1]]:
            slice_dir = int(big[2])
    return GridGeometry(
        axes=axes,
        voxel_axis=order,
        spacing=tuple(float(s) for s in spacing),
        fov=tuple(float(n[a] * s) for a, s in zip(order, spacing, strict=True)),
        centre=A[:3, :3] @ ((n - 1) / 2) + A[:3, 3],
        slice_dir=slice_dir,
        obliquity_deg=float(np.degrees(Rotation.from_matrix(axes).magnitude())),
    )


def canonical_orientation(affine, grid: GridGeometry) -> tuple[int, int, int]:
    """How to turn the stored array into canonical axis order.

    For each canonical axis (R, A, S): the stored axis behind it plus one, negative if it is stored
    in reverse. ``np.sign`` gives the flips and ``abs(...) - 1`` the transpose.
    """
    A = np.asarray(affine, dtype=np.float64)
    return tuple(
        (a + 1) * (1 if A[:3, a] @ grid.axes[:, k] >= 0 else -1)
        for k, a in enumerate(grid.voxel_axis)
    )


def structure_centroids(
    labels, affine, min_voxels: int = 50, drop_truncated: bool = True
) -> dict[int, np.ndarray]:
    """World centroid of every label in a label map.

    Structures touching the edge of the volume are dropped by default: where the field of view
    cuts a structure, its centroid is biased.
    """
    lab = np.asarray(labels)
    if hasattr(labels, "detach"):
        lab = labels.detach().cpu().numpy()
    lab = lab.astype(np.int32, copy=False)
    A = np.asarray(affine, dtype=np.float64)
    where = np.nonzero(lab)
    values = lab[where]
    if not len(values):
        return {}
    n = int(values.max()) + 1
    count = np.bincount(values, minlength=n)
    keep = count >= min_voxels
    keep[0] = False
    if drop_truncated:
        for axis in range(3):
            for end in (0, -1):
                keep[np.unique(np.take(lab, end, axis=axis))] = False
    ids = np.flatnonzero(keep)
    ijk = np.stack(
        [np.bincount(values, weights=w, minlength=n)[ids] / count[ids] for w in where], 1
    )
    xyz = ijk @ A[:3, :3].T + A[:3, 3]
    return {int(k): p for k, p in zip(ids, xyz, strict=True)}


def fit_similarity(
    source: np.ndarray, target: np.ndarray, iterations: int = 20, scale: bool = True
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Robust ``target ~ s * R @ source + t`` for paired points (Umeyama, Tukey-weighted).

    Returns:
        ``(R, s, t, residual)``, with one residual distance per pair, in target units.
    """
    X, Y = np.asarray(source, np.float64), np.asarray(target, np.float64)
    w = np.ones(len(X))
    for _ in range(iterations):
        p = w / w.sum()
        mx, my = p @ X, p @ Y
        u, d, vt = np.linalg.svd((Y - my).T @ ((X - mx) * p[:, None]))
        sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        R = u @ np.diag(sign) @ vt
        s = float((d * sign).sum() / (p @ ((X - mx) ** 2).sum(1))) if scale else 1.0
        t = my - s * R @ mx
        res = np.linalg.norm(Y - (s * X @ R.T + t), axis=1)
        cut = 4.685 * max(1.4826 * float(np.median(res)), 1e-6)
        new = np.clip(1 - (res / cut) ** 2, 0, None) ** 2
        if new.sum() == 0 or np.abs(new - w).max() < 1e-6:
            break
        w = new
    return R, s, t, res


@lru_cache(maxsize=1)
def head_template() -> dict[int, np.ndarray]:
    """Mean SynthSeg structure centroids of healthy adults, mm, left-right symmetric.

    The origin is the mean of the structures, and the axes are those of MNI305 (fitted to
    fsaverage), so pose zero is a head aligned with that space.
    """
    raw = json.loads((Path(__file__).parent / "head_template.json").read_text())
    return {int(k): np.array(v, dtype=np.float64) for k, v in raw["centroids"].items()}


@dataclass(frozen=True)
class HeadPose:
    """Head-to-world similarity: ``world = scale * rotation @ template + centre``.

    ``scale`` is head size relative to the template (anatomy, not acquisition). ``residual_mm`` is
    the median distance of the ``n`` structures to the fit.
    """

    rotation: np.ndarray
    scale: float
    centre: np.ndarray
    residual_mm: float
    n: int


def fit_head_pose(
    centroids: Mapping[int, np.ndarray],
    template: Mapping[int, np.ndarray] | None = None,
    min_structures: int = 12,
) -> HeadPose | None:
    """Fit the template to structure centroids; ``None`` with fewer than ``min_structures``."""
    template = head_template() if template is None else template
    ids = sorted(set(centroids) & set(template))
    if len(ids) < min_structures:
        return None
    R, s, t, res = fit_similarity(
        np.stack([template[i] for i in ids]), np.stack([centroids[i] for i in ids])
    )
    return HeadPose(R, s, t, float(np.median(res)), len(ids))


def pose_in_grid(pose: HeadPose, grid: GridGeometry) -> dict[str, float]:
    """The head's pose relative to a grid (see the module docstring for the conventions)."""
    yaw, roll, pitch = Rotation.from_matrix(grid.axes.T @ pose.rotation).as_euler(
        "ZYX", degrees=True
    )
    offset = grid.axes.T @ (pose.centre - grid.centre)
    return {
        "pitch_deg": float(pitch),
        "roll_deg": float(roll),
        "yaw_deg": float(yaw),
        "offset_r_mm": float(offset[0]),
        "offset_a_mm": float(offset[1]),
        "offset_s_mm": float(offset[2]),
    }


def affine_from_pose(pose: Mapping[str, float], spacing, shape) -> np.ndarray:
    """The inverse of :func:`pose_in_grid`: voxel-to-head affine of a grid with this pose.

    Args:
        pose: The keys returned by :func:`pose_in_grid`.
        spacing, shape: Of the grid, in canonical axis order (R, A, S).

    Returns:
        ``[4, 4]`` matrix from voxel indices to head coordinates in mm: the template's axes and
        origin at the subject's own scale.
    """
    R = Rotation.from_euler(
        "ZYX", [pose["yaw_deg"], pose["roll_deg"], pose["pitch_deg"]], degrees=True
    ).as_matrix()  # head -> grid axes
    offset = np.array([pose["offset_r_mm"], pose["offset_a_mm"], pose["offset_s_mm"]])
    size, n = np.asarray(spacing, np.float64), np.asarray(shape, np.float64)
    A = np.eye(4)
    A[:3, :3] = R.T * size
    A[:3, 3] = R.T @ (-(n - 1) / 2 * size - offset)
    return A
