"""Training crops of brain MRI at native resolution, placed in head coordinates.

Nothing is resampled to a common grid. A crop keeps the scan's own voxels, and says where each of
them is: ``affine`` maps crop voxels to millimetres in the frame of the head (see
:mod:`medlatents.phenotypes.pose`), so a model can use absolute anatomical positions whatever the
slice plane, voxel size or tilt. The scan's metadata comes along in the encoding of
:class:`~medlatents.causal.TabularCodec`, the same tensors a :class:`~medlatents.causal.FlowSCM`
is trained on and samples.

* :class:`VolumeIndex`: one row per volume, memory-mapped, so that starting up opens no image.
* :class:`CropSampler`: endless batches of :class:`CropPlan`. Every batch has one crop shape,
  picked per volume from a list with about equal voxel counts: cubes for isotropic scans, wide and
  shallow blocks for thick slices.
* :class:`SliceSimulator`: re-acquires some thin-slice scans with thick slices, and relabels them.
* :class:`NativeCropDataset`: reads a planned crop. :func:`collate_crops` stacks them.

Example::

    index = VolumeIndex(folder)
    sampler = CropSampler(index, batch_size=8, split="train", simulator=SliceSimulator())
    loader = DataLoader(NativeCropDataset(index), batch_sampler=sampler,
                        collate_fn=collate_crops, num_workers=8, worker_init_fn=init_worker)

Axes: a crop is ``[slice, row, column]``. The slice axis comes first, as time does in a video
model. The other two follow in the order S, A, R, and every axis runs towards R, A or S.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..phenotypes.pose import PLANES

__all__ = [
    "CROP_SHAPES",
    "CropPlan",
    "CropSampler",
    "NativeCropDataset",
    "SliceSimulator",
    "VolumeIndex",
    "balanced_weights",
    "collate_crops",
    "crop_axes",
    "extent_mask",
    "init_worker",
    "patch_centres",
]

#: ``(slices, rows, columns)``, 0.80 to 0.92 million voxels each. Multiples of 8 and 16.
CROP_SHAPES = (
    (96, 96, 96),
    (56, 128, 128),
    (40, 144, 144),
    (32, 160, 160),
    (24, 192, 192),
    (16, 240, 240),
)
_AXES = {0: (0, 2, 1), 1: (1, 2, 0), 2: (2, 1, 0)}
#: Semi-axes of an ellipsoid around the brain and most of the scalp, mm.
_HEAD_MM = np.array([75.0, 95.0, 80.0])


def crop_axes(slice_axis: int) -> tuple[int, int, int]:
    """Canonical (R, A, S) axis behind each crop axis, for slices along ``slice_axis``."""
    return _AXES[slice_axis]


class VolumeIndex:
    """What is known about every volume, as memory-mapped columns in a folder.

    Build one with :meth:`write`. Attributes, for ``N`` volumes:
        path: ``[N]`` byte strings relative to ``root[r]``, with ``r`` from ``root_id``.
        shape: ``[N, 3]`` voxels along the canonical axes (R, A, S).
        orient: ``[N, 3]`` for each canonical axis, the stored axis behind it plus one, negative
            if it is stored in reverse.
        affine: ``[N, 3, 4]`` canonical voxel to head coordinates, mm.
        slice_axis: ``[N]`` canonical axis the slices stack along, or -1 if there is none.
        posed: ``[N]`` whether ``affine`` has a measured head pose.
        split: ``[N]`` index into ``splits``.
        cond: Encoded metadata, one array per variable.
    """

    COLUMNS = ("path", "root_id", "shape", "orient", "affine", "slice_axis", "posed", "split")

    def __init__(
        self, folder: str | Path, root: Mapping[str, str | Path] | None = None, mmap: bool = True
    ) -> None:
        """``root`` replaces root folders by name, e.g. after copying one to a faster disk."""
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "index.json").read_text())
        mode = "r" if mmap else None
        for name in self.COLUMNS:
            setattr(self, name, np.load(self.folder / f"{name}.npy", mmap_mode=mode))
        self.cond = {
            name: np.load(self.folder / f"cond.{name}.npy", mmap_mode=mode)
            for name in self.meta["cond"]
        }
        roots = {**self.meta["roots"], **{k: str(v) for k, v in (root or {}).items()}}
        if unknown := set(roots) - set(self.meta["roots"]):
            raise ValueError(f"unknown roots {sorted(unknown)}; have {sorted(self.meta['roots'])}")
        self.root = [Path(roots[k]) for k in self.meta["roots"]]
        self.splits: list[str] = self.meta["splits"]
        self.codec: dict = self.meta["codec"]

    def __len__(self) -> int:
        return len(self.shape)

    def file(self, i: int) -> Path:
        return self.root[self.root_id[i]] / self.path[i].decode()

    def spacing(self, i=slice(None)) -> np.ndarray:
        """Voxel size along the canonical axes, mm: ``[3]``, or ``[N, 3]`` for many rows."""
        return np.linalg.norm(self.affine[i][..., :3], axis=-2)

    def rows(self, split: str | None = None) -> np.ndarray:
        """Row numbers of a split (default: all)."""
        if split is None:
            return np.arange(len(self))
        return np.flatnonzero(self.split == self.splits.index(split))

    def classes(self, name: str) -> list[str]:
        return self.codec["classes"][name]

    def encode(self, name: str, value: float | str | None) -> float | int:
        """One raw value of a scalar variable, as the codec encodes it."""
        if name in self.codec["classes"]:
            classes = self.codec["classes"][name]
            return classes.index(value) if value in classes else -1
        if value is None or (name in self.codec["log"] and value <= 0):
            return math.nan
        mean, std = self.codec["stats"][name]
        return ((math.log(value) if name in self.codec["log"] else value) - mean) / std

    @classmethod
    def write(
        cls,
        folder: str | Path,
        columns: Mapping[str, np.ndarray],
        cond: Mapping[str, np.ndarray],
        codec: Mapping,
        roots: Mapping[str, str | Path],
        splits: Sequence[str],
        **meta,
    ) -> VolumeIndex:
        """Store an index. ``codec`` is :meth:`TabularCodec.state`; ``meta`` is kept as is."""
        folder = Path(folder)
        n = len(columns["shape"])
        if set(columns) != set(cls.COLUMNS):
            raise ValueError(f"columns must be {cls.COLUMNS}, got {sorted(columns)}")
        for name, x in {**columns, **cond}.items():
            if len(x) != n:
                raise ValueError(f"{name} has {len(x)} rows, not {n}")
        folder.mkdir(parents=True, exist_ok=True)
        for name, x in columns.items():
            np.save(folder / f"{name}.npy", x)
        for name, x in cond.items():
            np.save(folder / f"cond.{name}.npy", x)
        info = {
            **meta,
            "cond": list(cond),
            "codec": dict(codec),
            "roots": {k: str(v) for k, v in roots.items()},
            "splits": list(splits),
        }
        (folder / "index.json").write_text(json.dumps(info, indent=1))
        return cls(folder)


@dataclass(frozen=True)
class CropPlan:
    """One crop to read: a volume, a shape and the slice axis to use.

    ``slice_mm`` and ``thickness_mm`` ask for simulated thick slices along ``axis``.
    """

    index: int
    shape: tuple[int, int, int]
    axis: int
    seed: int
    slice_mm: float | None = None
    thickness_mm: float | None = None


@dataclass(frozen=True)
class SliceSimulator:
    """Thick-slice versions of thin-slice scans, made while loading.

    A fraction ``prob`` of the volumes whose voxels are at most ``max_input_mm`` on every side get
    a random slice axis, a slice spacing (log-uniform in ``slice_mm``) and a thickness (uniform in
    ``fill``, as a fraction of the spacing: below 1 leaves gaps). The slices are averaged from the
    original ones, and the scan is relabelled with its new geometry and ``simulated = 1``.
    Contrast does not change: a 3D scan with thick slices is not a 2D scan.
    """

    prob: float = 0.25
    slice_mm: tuple[float, float] = (2.0, 7.0)
    fill: tuple[float, float] = (0.7, 1.0)
    max_input_mm: float = 1.5

    def __call__(
        self, spacing: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Axis, spacing and thickness for ``[N, 3]`` voxel sizes; axis -1 where not simulated."""
        n = len(spacing)
        axis = rng.integers(0, 3, n)
        low = np.maximum(self.slice_mm[0], 1.5 * spacing[np.arange(n), axis])
        step = np.exp(rng.uniform(np.log(low), np.log(np.maximum(self.slice_mm[1], low))))
        use = (rng.random(n) < self.prob) & (spacing.max(1) <= self.max_input_mm)
        return np.where(use, axis, -1), step, step * rng.uniform(*self.fill, n)


def balanced_weights(*labels: Sequence, power: float = 0.25) -> np.ndarray:
    """Sampling weights that even out the groups given by the combination of ``labels``.

    A group of ``n`` rows is drawn in proportion to ``n ** (1 - power)``: 0 keeps the data's own
    mix, 1 draws every group equally often. Strong balancing repeats the few volumes of a rare group
    many times, which invites memorisation: check ``weights.max() / weights.mean()``.
    """
    code = np.zeros(len(labels[0]), dtype=np.int64)
    for x in labels:
        _, inverse = np.unique(np.asarray(x), return_inverse=True)
        code = np.unique(code * (inverse.max() + 1) + inverse, return_inverse=True)[1]
    weight = np.bincount(code)[code] ** -float(power)
    return weight / weight.sum()


def _pick_shape(
    spacing: np.ndarray,
    size: np.ndarray,
    shapes: np.ndarray,
    rng: np.random.Generator,
    noise: float,
) -> np.ndarray:
    """The crop shape for each volume: little padding, and similar extents in mm on every side."""
    used = np.minimum(size[:, None], shapes[None])
    fill = (used / shapes[None]).prod(-1)
    uneven = np.log(used * spacing[:, None]).std(-1)
    score = np.log(fill) - uneven
    return (score + noise * rng.gumbel(size=score.shape)).argmax(1)


class CropSampler(Sampler[list[CropPlan]]):
    """Endless batches of crops, each batch with one crop shape. Use it as ``batch_sampler``.

    Volumes are drawn with replacement by ``weights``. Each waits until its shape has a full batch,
    so batching by shape does not change which volumes are seen.

    Args:
        index: The volumes.
        batch_size: Crops per batch.
        split: Draw from this split only.
        weights: ``[N]`` relative weights over the whole index (default: equal).
        shapes: Crop shapes to choose from.
        crops_per_volume: Crops taken from a volume each time it is drawn. They share a batch, and
            the file is read from the disk once.
        simulator: Makes some thin-slice scans thick.
        shape_noise: How often a volume gets its second-best shape (0: never).
        seed: Batches are a function of ``seed``, ``rank`` and the batch number alone.
        rank: Of this process, so that several draw different batches.
        start: Batches to skip, to resume a run.
        batches: Stop after this many (default: never).
    """

    def __init__(
        self,
        index: VolumeIndex,
        batch_size: int,
        split: str | None = "train",
        weights: np.ndarray | None = None,
        shapes: Sequence[tuple[int, int, int]] = CROP_SHAPES,
        crops_per_volume: int = 1,
        simulator: SliceSimulator | None = None,
        shape_noise: float = 0.1,
        seed: int = 0,
        rank: int = 0,
        start: int = 0,
        batches: int | None = None,
    ) -> None:
        if batch_size % crops_per_volume:
            raise ValueError("batch_size must be a multiple of crops_per_volume")
        self.index, self.batch_size = index, batch_size
        self.rows = index.rows(split)
        w = np.ones(len(index)) if weights is None else np.asarray(weights, dtype=np.float64)
        if len(w) != len(index):
            raise ValueError(f"weights has {len(w)} rows, the index {len(index)}")
        self.rows = self.rows[w[self.rows] > 0]
        if not len(self.rows):
            raise ValueError("no volumes to draw from")
        self.cum = np.cumsum(w[self.rows])
        self.shapes = [tuple(int(k) for k in s) for s in shapes]
        self.crops_per_volume, self.simulator = crops_per_volume, simulator
        self.shape_noise, self.seed, self.rank = shape_noise, seed, rank
        self.start, self.batches = start, batches

    def __len__(self) -> int:
        if self.batches is None:
            raise TypeError("an endless sampler has no length; set batches")
        return self.batches

    def _draw(self, rng: np.random.Generator, n: int) -> Iterator[tuple[int, CropPlan]]:
        """``n`` volumes with their shapes: ``(shape number, plan)``."""
        at = np.searchsorted(self.cum, rng.random(n) * self.cum[-1], side="right")
        rows = self.rows[np.minimum(at, len(self.rows) - 1)]
        order = np.argsort(rows)  # the index is memory-mapped: read it in order
        back = np.argsort(order)
        size = self.index.shape[rows[order]][back].astype(np.float64)
        spacing = self.index.spacing(rows[order])[back]
        axis = self.index.slice_axis[rows[order]][back].astype(np.int64)
        axis = np.where(axis < 0, rng.integers(0, 3, n), axis)
        thick = np.full(n, -1)
        if self.simulator is not None:
            thick, step, width = self.simulator(spacing, rng)
            on = np.flatnonzero(thick >= 0)
            axis[on] = thick[on]
            size[on, axis[on]] = np.floor(size[on, axis[on]] * spacing[on, axis[on]] / step[on])
            spacing[on, axis[on]] = step[on]
        order = np.array([_AXES[a] for a in range(3)])[axis]
        shape = _pick_shape(
            np.take_along_axis(spacing, order, 1),
            np.maximum(np.take_along_axis(size, order, 1), 1),
            np.array(self.shapes, dtype=np.float64),
            rng,
            self.shape_noise,
        )
        seeds = rng.integers(0, 2**62, (n, self.crops_per_volume))
        for i in range(n):
            sim = (float(step[i]), float(width[i])) if thick[i] >= 0 else (None, None)
            for s in seeds[i]:
                yield (
                    int(shape[i]),
                    CropPlan(int(rows[i]), self.shapes[shape[i]], int(axis[i]), int(s), *sim),
                )

    def __iter__(self) -> Iterator[list[CropPlan]]:
        rng = np.random.default_rng([self.seed, self.rank])
        waiting: list[list[CropPlan]] = [[] for _ in self.shapes]
        made = 0
        stop = math.inf if self.batches is None else self.start + self.batches
        while made < stop:
            for k, plan in self._draw(rng, 1024):
                waiting[k].append(plan)
                if len(waiting[k]) == self.batch_size:
                    made += 1
                    if made > self.start:
                        yield waiting[k]
                    waiting[k] = []
                    if made >= stop:
                        return


class NativeCropDataset(Dataset):
    """Reads planned crops; index it with a :class:`CropPlan`.

    Intensities are scaled so that 0 and 1 are the 0.1st and 99.9th percentiles of the whole
    volume, which ``.jvol`` files store, and are then clipped to ``clip``.

    Returns a dictionary with ``image`` ``[1, D, H, W]``, ``extent`` (voxels of each axis that hold
    data; the rest is zero padding at the end), ``affine`` ``[3, 4]`` from crop voxels to head mm,
    ``spacing``, ``cond``, ``simulated``, ``posed`` and ``index``.

    Args:
        index: The volumes.
        head_prob: How often a crop is centred on a random point of the head rather than placed
            uniformly in the field of view.
        clip: Range to clip to, or ``None``.
    """

    def __init__(
        self,
        index: VolumeIndex,
        head_prob: float = 0.9,
        clip: tuple[float, float] | None = (0.0, 1.0),
    ) -> None:
        self.index, self.head_prob, self.clip = index, head_prob, clip

    def __len__(self) -> int:
        return len(self.index)

    # -- reading ----------------------------------------------------------

    def _read(self, i: int, start: np.ndarray, size: np.ndarray) -> np.ndarray:
        """A box of the volume, given and returned along the canonical axes."""
        import medrs

        path = str(self.index.file(i))
        orient, n = np.asarray(self.index.orient[i]), np.asarray(self.index.shape[i])
        stored = np.abs(orient).astype(int) - 1  # stored axis behind each canonical axis
        offset, shape = [0] * 3, [0] * 3
        for k in range(3):
            a = stored[k]
            offset[a] = int(start[k] if orient[k] > 0 else n[k] - start[k] - size[k])
            shape[a] = int(size[k])
        x = medrs.load_cropped(path, offset, shape).to_numpy().astype(np.float32)
        x = x.transpose(stored)
        x = x[tuple(slice(None, None, 1 if o > 0 else -1) for o in orient)]
        levels = medrs.jvol_info(path)["intensity_range"] if path.endswith(".jvol") else None
        if levels is None:  # not a format that stores them: read everything
            levels = np.percentile(medrs.load(path).to_numpy().astype(np.float32), (0.1, 99.9))
        lo, hi = levels
        x = (x - lo) / max(hi - lo, 1e-8)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x if self.clip is None else x.clip(*self.clip)

    def _start(
        self, affine: np.ndarray, n: np.ndarray, size: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """First voxel of a crop of ``size`` in a grid of ``n``."""
        free = n - size
        if rng.random() < self.head_prob:
            u = rng.normal(size=3)
            u *= rng.random() ** (1 / 3) / np.linalg.norm(u)
            centre = np.linalg.solve(affine[:, :3], u * _HEAD_MM - affine[:, 3])
            return np.clip(np.round(centre - (size - 1) / 2), 0, free).astype(int)
        return rng.integers(0, free + 1)

    # -- items ------------------------------------------------------------

    def __getitem__(self, plan: CropPlan) -> dict:
        rng = np.random.default_rng(plan.seed)
        i, axis = plan.index, plan.axis
        n = np.asarray(self.index.shape[i]).astype(int)
        affine = np.asarray(self.index.affine[i]).astype(np.float64)
        order = _AXES[axis]
        want = np.empty(3, dtype=int)
        want[list(order)] = plan.shape  # along the canonical axes
        cond = {
            k: torch.from_numpy(
                np.array(v[i], dtype=np.int64 if v.dtype.kind == "i" else np.float32)
            )
            for k, v in self.index.cond.items()
        }
        if plan.slice_mm is None:
            size = np.minimum(want, n)
            start = self._start(affine, n, size, rng)
            x = self._read(i, start, size)
            affine[:, 3] += affine[:, :3] @ start
        else:
            x, affine = self._thick(plan, n, affine, want, rng)
            size = np.array(x.shape)
            self._relabel(cond, plan, n, np.asarray(self.index.spacing(i)))
        x = np.ascontiguousarray(x.transpose(order))
        affine = affine[:, [*order, 3]]
        extent = x.shape
        pad = [(0, k - m) for k, m in zip(plan.shape, extent, strict=True)]
        return {
            "image": torch.from_numpy(np.pad(x, pad))[None],
            "extent": torch.tensor(extent),
            "affine": torch.from_numpy(affine).float(),
            "spacing": torch.from_numpy(np.linalg.norm(affine[:, :3], axis=0)).float(),
            "cond": cond,
            "simulated": torch.tensor(plan.slice_mm is not None),
            "posed": torch.tensor(bool(self.index.posed[i])),
            "index": torch.tensor(i),
        }

    def _thick(
        self,
        plan: CropPlan,
        n: np.ndarray,
        affine: np.ndarray,
        want: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Thick slices along ``plan.axis``: the volume and its affine, along the canonical axes."""
        from medtokenizers.acquisition import AcquisitionParams, simulate_acquisition

        a, step, width = plan.axis, plan.slice_mm, plan.thickness_mm
        dx = float(np.linalg.norm(affine[:, a]))
        ratio = step / dx
        slices = n.copy()
        slices[a] = max(1, math.floor(n[a] / ratio))
        size = np.minimum(want, slices)
        # the simulated slices as a grid of their own, centred on the original field of view
        first = (n[a] - 1) / 2 - (slices[a] - 1) / 2 * ratio
        grid = affine.copy()
        grid[:, 3] += grid[:, a] * first
        grid[:, a] *= ratio
        start = self._start(grid, slices, size, rng)
        # original voxels under the wanted slices, with half a slice profile to spare on both sides
        middle = first + (start[a] + (size[a] - 1) / 2) * ratio
        reach = (size[a] - 1) / 2 * ratio + width / dx / 2 + 1
        lo, hi = max(0, math.floor(middle - reach)), min(n[a], math.ceil(middle + reach) + 1)
        box_start, box = start.copy(), size.copy()
        box_start[a], box[a] = lo, hi - lo
        x = torch.from_numpy(np.ascontiguousarray(self._read(plan.index, box_start, box)))
        params = AcquisitionParams(
            slice_axis=a,
            slice_thickness_mm=width,
            slice_spacing_mm=step,
            coverage_mm=float(size[a] * step),
            coverage_offset_mm=(middle - (lo + (box[a] - 1) / 2)) * dx,
        )
        voxel = np.diag([*np.linalg.norm(affine[:, :3], axis=0), 1.0])
        out = simulate_acquisition(x[None], params, voxel).image[0].numpy()
        grid[:, 3] += grid[:, :3] @ start
        return out, grid

    def _relabel(self, cond: dict, plan: CropPlan, n: np.ndarray, spacing: np.ndarray) -> None:
        """The simulated scan's own geometry, in the variables that describe it."""
        a = plan.axis
        j, k = (b for b in range(3) if b != a)
        fov = n * spacing
        new = {
            "plane": PLANES[a],
            "slice_mm": plan.slice_mm,
            "slice_fill": plan.thickness_mm / plan.slice_mm,
            "inplane_mm": math.sqrt(spacing[j] * spacing[k]),
            "fov_slice_mm": max(1, math.floor(fov[a] / plan.slice_mm)) * plan.slice_mm,
            "fov_inplane_mm": math.sqrt(fov[j] * fov[k]),
        }
        for name, value in new.items():
            if name in cond:
                cond[name] = torch.tensor(self.index.encode(name, value), dtype=cond[name].dtype)


def collate_crops(items: Sequence[dict]) -> dict:
    """Stack crops of one shape; ``cond`` stays a dictionary of ``[B, ...]`` tensors."""
    out = {k: torch.stack([x[k] for x in items]) for k in items[0] if k != "cond"}
    out["cond"] = {k: torch.stack([x["cond"][k] for x in items]) for k in items[0]["cond"]}
    return out


def init_worker(_: int) -> None:
    """One decoding thread per loader worker."""
    import medrs

    medrs.set_num_threads(1)
    torch.set_num_threads(1)


def extent_mask(extent: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """``[B, 1, D, H, W]`` mask of the voxels that hold data, from ``[B, 3]`` extents."""
    d, h, w = (
        torch.arange(n, device=extent.device)[None] < extent[:, k, None]
        for k, n in enumerate(shape)
    )
    return (d[:, :, None, None] & h[:, None, :, None] & w[:, None, None, :])[:, None]


def patch_centres(affine: torch.Tensor, shape: Sequence[int], patch: Sequence[int]) -> torch.Tensor:
    """Head coordinates in mm of every patch centre, for rotary or other positional embeddings.

    Args:
        affine: ``[B, 3, 4]`` from crop voxels to head mm.
        shape: Of the crop, in voxels.
        patch: Voxels per patch along each axis, e.g. the autoencoder's downsampling.

    Returns:
        ``[B, tokens, 3]``, with the last crop axis running fastest.
    """
    if any(n % p for n, p in zip(shape, patch, strict=True)):
        raise ValueError(f"crop shape {tuple(shape)} is not a multiple of the patch {tuple(patch)}")
    grid = torch.meshgrid(
        *(
            torch.arange(n // p, device=affine.device, dtype=affine.dtype) * p + (p - 1) / 2
            for n, p in zip(shape, patch, strict=True)
        ),
        indexing="ij",
    )
    ijk = torch.stack(grid, -1).reshape(-1, 3)
    return ijk @ affine[:, :, :3].transpose(1, 2) + affine[:, None, :, 3]
