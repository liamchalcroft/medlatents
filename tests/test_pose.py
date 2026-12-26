"""Tests for medlatents.phenotypes.pose on synthetic grids and point sets."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from medlatents.phenotypes.pose import (
    HeadPose,
    affine_from_pose,
    fit_head_pose,
    fit_similarity,
    grid_geometry,
    head_template,
    mirror_label,
    pose_in_grid,
    structure_centroids,
)

rng = np.random.default_rng(0)
TOY = {i + 1: p for i, p in enumerate(rng.normal(0, 35, (40, 3)))}


def _affine(axes, spacing, shape, centre=(0.0, 0.0, 0.0), perm=(0, 1, 2), flip=(1, 1, 1)):
    """Affine whose canonical axis i is voxel axis perm[i], stored reversed where flip[i] is -1."""
    A = np.eye(4)
    n = np.zeros(3)
    for i in range(3):
        A[:3, perm[i]] = axes[:, i] * spacing[i] * flip[i]
        n[perm[i]] = shape[i]
    A[:3, 3] = np.asarray(centre) - A[:3, :3] @ ((n - 1) / 2)
    return A, tuple(int(v) for v in n)


@pytest.mark.parametrize(
    "perm,flip", [((0, 1, 2), (1, 1, 1)), ((2, 0, 1), (-1, 1, -1)), ((1, 2, 0), (1, -1, 1))]
)
def test_grid_geometry_ignores_voxel_order_and_flips(perm, flip):
    axes = Rotation.from_euler("xyz", [8, -5, 11], degrees=True).as_matrix()
    A, shape = _affine(axes, (0.5, 0.6, 5.0), (300, 320, 25), (3, -4, 5), perm, flip)
    g = grid_geometry(A, shape)
    np.testing.assert_allclose(g.axes, axes, atol=1e-9)
    np.testing.assert_allclose(g.spacing, (0.5, 0.6, 5.0))
    np.testing.assert_allclose(g.fov, (150, 192, 125))
    np.testing.assert_allclose(g.centre, (3, -4, 5), atol=1e-9)
    assert (g.plane, g.slice_dir, g.voxel_axis) == ("axial", 2, perm)


def test_slice_direction_is_unknown_on_isotropic_grids_unless_given():
    A, shape = _affine(np.eye(3), (1.0, 1.0, 1.05), (200, 200, 170))
    assert grid_geometry(A, shape).plane is None
    assert grid_geometry(A, shape, slice_dir=0).plane == "sagittal"
    with pytest.raises(ValueError, match="affine"):
        grid_geometry(np.zeros((4, 4)), shape)


def test_centroids_are_in_world_mm_and_cut_structures_are_dropped():
    lab = np.zeros((30, 30, 30), int)
    lab[10:15, 10:15, 10:15] = 17
    lab[0:6, 20:26, 20:26] = 53  # touches the edge
    lab[20:22, 5:7, 5:7] = 10  # 8 voxels
    A = np.diag([2.0, 1.0, 1.0, 1.0])
    A[:3, 3] = 5, 6, 7
    c = structure_centroids(lab, A)
    assert list(c) == [17]
    np.testing.assert_allclose(c[17], (29, 18, 19))
    assert set(structure_centroids(lab, A, min_voxels=1, drop_truncated=False)) == {10, 17, 53}
    assert structure_centroids(np.zeros((4, 4, 4)), A) == {}


def test_similarity_fit_is_exact_and_survives_outliers():
    X = np.stack(list(TOY.values()))
    R = Rotation.from_euler("xyz", [20, -10, 30], degrees=True).as_matrix()
    Y = 1.1 * X @ R.T + [5, -7, 9]
    Y[:6] += rng.normal(0, 30, (6, 3))  # displaced structures, as by a mass
    R1, s, t, res = fit_similarity(X, Y)
    np.testing.assert_allclose(R1, R, atol=1e-6)
    np.testing.assert_allclose((s, *t), (1.1, 5, -7, 9), atol=1e-5)
    assert np.median(res) < 1e-5 and res[:6].min() > 1


def test_pose_round_trip_through_the_grid_affine():
    want = {"pitch_deg": 12.0, "roll_deg": -4.0, "yaw_deg": 7.0,
            "offset_r_mm": 3.0, "offset_a_mm": -11.0, "offset_s_mm": 20.0}  # fmt: skip
    A = affine_from_pose(want, (0.5, 0.5, 5.0), (400, 400, 28))
    head = fit_head_pose(TOY, template=TOY)  # the head frame itself
    got = pose_in_grid(head, grid_geometry(A, (400, 400, 28)))
    assert got == pytest.approx(want, abs=1e-6)


def test_pose_does_not_depend_on_where_the_scanner_put_the_head():
    grid, shape = _affine(np.eye(3), (1, 1, 4), (240, 240, 40))
    move = np.eye(4)
    move[:3, :3] = Rotation.from_euler("xyz", [5, 9, -14], degrees=True).as_matrix()
    move[:3, 3] = 10, 20, -30
    head = HeadPose(
        Rotation.from_euler("x", 15, degrees=True).as_matrix(), 1.0, np.array([1.0, 2, 3]), 0.0, 40
    )
    moved = HeadPose(
        move[:3, :3] @ head.rotation, 1.0, move[:3, :3] @ head.centre + move[:3, 3], 0.0, 40
    )
    a = pose_in_grid(head, grid_geometry(grid, shape))
    b = pose_in_grid(moved, grid_geometry(move @ grid, shape, slice_dir=2))
    assert a == pytest.approx(b, abs=1e-6)
    assert a["pitch_deg"] == pytest.approx(15)


def test_too_few_structures_give_no_pose():
    assert fit_head_pose({k: TOY[k] for k in list(TOY)[:5]}, template=TOY) is None


def test_template_is_symmetric_and_brain_sized():
    t = head_template()
    assert len(t) > 60
    assert np.ptp(np.stack(list(t.values())), axis=0).min() > 80
    for k, p in t.items():
        np.testing.assert_allclose(t[mirror_label(k)], p * [-1, 1, 1], atol=1e-6)
        assert mirror_label(mirror_label(k)) == k
