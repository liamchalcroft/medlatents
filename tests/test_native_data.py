"""Native-resolution crops: voxel values must agree with the coordinates the crop claims."""

import itertools
import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import DataLoader

from medlatents.causal import CausalGraph, TabularCodec, Variable
from medlatents.data.native import (
    CROP_SHAPES,
    CropPlan,
    CropSampler,
    NativeCropDataset,
    SliceSimulator,
    VolumeIndex,
    balanced_weights,
    collate_crops,
    crop_axes,
    extent_mask,
    init_worker,
    patch_centres,
)
from medlatents.phenotypes.pose import (
    affine_from_pose,
    canonical_orientation,
    grid_geometry,
)

medrs = pytest.importorskip("medrs")
if not hasattr(medrs, "jvol_info"):
    pytest.skip("needs medrs >= 0.3", allow_module_level=True)
pytest.importorskip("medtokenizers.acquisition")

DIRECTION = np.array([0.3, 0.5, 0.7])  # brightness rises along this direction of the head
POSE = {
    "pitch_deg": 12.0,
    "roll_deg": -4.0,
    "yaw_deg": 3.0,
    "offset_r_mm": 2.0,
    "offset_a_mm": -9.0,
    "offset_s_mm": 5.0,
}
# canonical shape and spacing, stored axis behind each canonical axis, flips
VOLUMES = [
    ((60, 72, 64), (1.0, 1.0, 1.0), (0, 1, 2), (1, 1, 1)),
    ((58, 70, 66), (1.0, 1.05, 0.95), (2, 0, 1), (-1, 1, -1)),
    ((120, 130, 14), (0.6, 0.6, 5.0), (1, 0, 2), (1, -1, 1)),
    ((12, 118, 110), (6.0, 0.7, 0.7), (2, 1, 0), (-1, -1, 1)),
    ((110, 16, 100), (0.8, 5.5, 0.8), (0, 2, 1), (1, 1, -1)),
]


def ramp(points: np.ndarray) -> np.ndarray:
    return points @ DIRECTION


@pytest.fixture(scope="module")
def index(tmp_path_factory) -> VolumeIndex:
    folder = tmp_path_factory.mktemp("volumes")
    turn = Rotation.from_euler("xyz", [7, -5, 11], degrees=True).as_matrix()  # head in the world
    cols = {k: [] for k in VolumeIndex.COLUMNS}
    raw = {k: [] for k in ("plane", "slice_mm", "slice_fill", "fov_slice_mm", "fov_inplane_mm")}
    for i, (n, mm, stored, sign) in enumerate(VOLUMES):
        head = affine_from_pose(POSE, mm, n)
        ijk = np.stack(np.meshgrid(*map(np.arange, n), indexing="ij"), -1)
        x = ramp(ijk @ head[:3, :3].T + head[:3, 3]).astype(np.float32)
        x -= x.min()
        # store it with the axes permuted and flipped, and a world affine to match
        x = x[tuple(slice(None, None, s) for s in sign)].transpose(np.argsort(stored))
        to_canonical = np.zeros((4, 4))
        to_canonical[3, 3] = 1
        for k in range(3):
            to_canonical[k, stored[k]] = sign[k]
            to_canonical[k, 3] = 0 if sign[k] > 0 else n[k] - 1
        world = np.eye(4)
        world[:3, :3], world[:3, 3] = turn, (4, -20, 13)
        affine = world @ _grid_affine(mm, n) @ to_canonical
        medrs.NiftiImage(np.ascontiguousarray(x), affine).save(str(folder / f"{i}.nii"))
        grid = grid_geometry(affine, x.shape)
        assert grid.voxel_axis == stored
        orient = canonical_orientation(affine, grid)
        assert orient == tuple(s * (a + 1) for s, a in zip(sign, stored, strict=True))
        cols["path"].append(f"{i}.nii".encode())
        cols["root_id"].append(0)
        cols["shape"].append(n)
        cols["orient"].append(orient)
        cols["affine"].append(head[:3])
        cols["slice_axis"].append(-1 if grid.slice_dir is None else grid.slice_dir)
        cols["posed"].append(True)
        cols["split"].append(0 if i else 1)
        a = grid.slice_dir or 0
        raw["plane"].append(grid.plane or "none")
        raw["slice_mm"].append(mm[a])
        raw["slice_fill"].append(0.9 if grid.plane else 1.0)
        raw["fov_slice_mm"].append(mm[a] * n[a])
        raw["fov_inplane_mm"].append(100.0 + i)
    graph = CausalGraph(
        [Variable("plane", "categorical", num_classes=4)]
        + [Variable(k, parents=("plane",)) for k in raw if k != "plane"]
    )
    codec = TabularCodec(graph, log=("slice_mm",)).fit(raw)
    kinds = {"shape": np.int32, "orient": np.int8, "affine": np.float64, "slice_axis": np.int8}
    return VolumeIndex.write(
        folder / "index",
        {k: np.array(v, dtype=kinds.get(k)) for k, v in cols.items()},
        {k: v.numpy() for k, v in codec.encode(raw).items()},
        codec.state(),
        {"here": folder},
        ["train", "val"],
    )


def _grid_affine(mm, n) -> np.ndarray:
    A = np.diag([*mm, 1.0])
    A[:3, 3] = -(np.array(n) - 1) / 2 * np.array(mm)
    return A


def positions(item: dict) -> np.ndarray:
    d, h, w = item["extent"].tolist()
    ijk = np.stack(np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij"), -1)
    A = item["affine"].numpy().astype(np.float64)
    return ijk @ A[:, :3].T + A[:, 3]


def check_values(index: VolumeIndex, item: dict, slack: float) -> None:
    """Brightness is linear in the ramp, with one slope and offset per volume."""
    i = int(item["index"])
    x = medrs.load(str(index.file(i))).to_numpy()
    lo, hi = np.percentile(x, (0.1, 99.9))
    n, A = np.array(index.shape[i]), np.asarray(index.affine[i])
    corners = np.array(list(itertools.product(*[(0, k - 1) for k in n]))) @ A[:, :3].T + A[:, 3]
    d, h, w = item["extent"].tolist()
    got = item["image"][0, :d, :h, :w].numpy() * (hi - lo) + lo
    want = ramp(positions(item)) - ramp(corners).min()
    assert np.abs(got - want).max() < slack
    rest = item["image"].clone()
    rest[0, :d, :h, :w] = 0
    assert not rest.any()


@pytest.mark.parametrize("i", range(len(VOLUMES)))
def test_crop_values_match_their_coordinates(index, i):
    data = NativeCropDataset(index, clip=None)
    axes = [int(index.slice_axis[i])] if index.slice_axis[i] >= 0 else [0, 1, 2]
    for axis, seed in itertools.product(axes, range(4)):
        item = data[CropPlan(i, (16, 48, 32), axis, seed)]
        assert item["image"].shape == (1, 16, 48, 32)
        check_values(index, item, 1e-2)
        order = crop_axes(axis)
        assert item["extent"].tolist() == [
            min(k, index.shape[i][a]) for k, a in zip((16, 48, 32), order, strict=True)
        ]
        np.testing.assert_allclose(item["spacing"], index.spacing(i)[list(order)], rtol=1e-5)
        # every crop axis runs towards R, A or S
        step = np.sign(item["affine"][:, :3].numpy())
        assert all(step[a, k] == 1 for k, a in enumerate(order))


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("i", [0, 1])
def test_simulated_slices_keep_their_place(index, i, axis):
    data = NativeCropDataset(index, clip=None)
    for seed, (step, width) in enumerate([(4.0, 4.0), (5.3, 3.7), (2.5, 2.0)]):
        item = data[CropPlan(i, (8, 32, 32), axis, seed, step, width)]
        assert float(item["spacing"][0]) == pytest.approx(step, rel=1e-5)
        assert bool(item["simulated"])
        # an average over a slice of a linear ramp is its value at the centre of the slice
        check_values(index, item, 0.05)
        cond = item["cond"]
        assert index.classes("plane")[int(cond["plane"])] == ("sagittal", "coronal", "axial")[axis]
        assert float(cond["slice_mm"]) == pytest.approx(index.encode("slice_mm", step), rel=1e-5)
        fill = index.encode("slice_fill", width / step)
        assert float(cond["slice_fill"]) == pytest.approx(fill, rel=1e-4)
        # the index itself is untouched
        assert index.classes("plane")[int(index.cond["plane"][i])] == "none"


def test_encode_matches_the_codec(index):
    for i, (n, mm, *_) in enumerate(VOLUMES[2:], 2):
        a = int(index.slice_axis[i])
        assert index.encode("slice_mm", mm[a]) == pytest.approx(float(index.cond["slice_mm"][i]))
        got = index.encode("fov_slice_mm", mm[a] * n[a])
        assert got == pytest.approx(float(index.cond["fov_slice_mm"][i]), rel=1e-5)
    assert index.encode("plane", "oblique") == -1
    assert math.isnan(index.encode("slice_mm", None))


def test_sampler_batches(index):
    kw = {
        "batch_size": 4,
        "split": "train",
        "crops_per_volume": 2,
        "simulator": SliceSimulator(0.5),
        "seed": 3,
    }
    batches = list(CropSampler(index, batches=40, **kw))
    assert len(batches) == 40
    for b in batches:
        assert len(b) == 4 and len({p.shape for p in b}) == 1 and b[0].shape in CROP_SHAPES
        assert b[0].index == b[1].index and b[0].seed != b[1].seed
        assert all(p.index != 0 for p in b)  # volume 0 is in the other split
        for p in b:
            if p.slice_mm is None:
                assert index.slice_axis[p.index] in (-1, p.axis)
            else:
                assert index.slice_axis[p.index] == -1  # only thin-slice scans are simulated
                assert 0.7 <= p.thickness_mm / p.slice_mm <= 1.0
    assert any(p.slice_mm for b in batches for p in b)
    assert list(CropSampler(index, start=15, batches=25, **kw)) == batches[15:]  # resuming
    assert list(CropSampler(index, batches=40, rank=1, **kw)) != batches


def test_shapes_follow_the_voxels(index):
    """Cubes for isotropic scans, wide and shallow crops for thick slices."""
    shapes = [(48, 48, 48), (12, 96, 96)]
    sampler = CropSampler(index, 2, None, shapes=shapes, shape_noise=0.0, batches=60)
    for p in itertools.chain.from_iterable(sampler):
        assert p.shape == (shapes[1] if index.slice_axis[p.index] >= 0 else shapes[0])


def test_weights(index):
    w = np.array([0.0, 3.0, 1.0, 0.0, 0.0])
    sampler = CropSampler(index, 1, None, weights=w, shapes=[(8, 8, 8)], batches=4000)
    drawn = np.bincount([b[0].index for b in sampler], minlength=5) / 4000
    np.testing.assert_allclose(drawn, w / 4, atol=0.03)
    labels = ["a"] * 90 + ["b"] * 10
    share = [balanced_weights(labels, power=p)[90:].sum() for p in (0.0, 0.5, 1.0)]
    np.testing.assert_allclose(share, [0.1, 0.25, 0.5])
    # a combination of labels, not each label on its own
    np.testing.assert_allclose(
        balanced_weights([0, 0, 1, 1], list("xyxx"), power=1)[2:].sum(), 1 / 3
    )


def test_loader_and_patch_centres(index):
    sampler = CropSampler(index, 2, shapes=[(8, 32, 32)], batches=6)
    loader = DataLoader(
        NativeCropDataset(index),
        batch_sampler=sampler,
        collate_fn=collate_crops,
        num_workers=2,
        worker_init_fn=init_worker,
    )
    batches = list(loader)
    assert len(batches) == 6
    for b in batches:
        assert b["image"].shape == (2, 1, 8, 32, 32)
        assert float(b["image"].min()) >= 0 and float(b["image"].max()) <= 1
        assert b["cond"]["plane"].shape == (2,)
        xyz = patch_centres(b["affine"], (8, 32, 32), (2, 8, 8))
        assert xyz.shape == (2, 4 * 4 * 4, 3)
        A = b["affine"]
        want = A[:, :, :3] @ torch.tensor([0.5, 3.5, 11.5]) + A[:, :, 3]  # patch (0, 0, 1)
        torch.testing.assert_close(xyz[:, 1], want, atol=1e-3, rtol=1e-4)
        mask = extent_mask(b["extent"], (8, 32, 32))
        assert mask.flatten(1).sum(1).tolist() == b["extent"].prod(1).tolist()
        assert not b["image"][~mask].any()
    with pytest.raises(ValueError, match="multiple"):
        patch_centres(b["affine"], (8, 32, 32), (3, 8, 8))


def test_other_root(index, tmp_path):
    moved = VolumeIndex(index.folder, root={"here": tmp_path})
    assert moved.file(0) == tmp_path / "0.nii"
    with pytest.raises(ValueError, match="unknown roots"):
        VolumeIndex(index.folder, root={"there": tmp_path})
