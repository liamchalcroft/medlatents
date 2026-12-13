"""Tests for medlatents.phenotypes on synthetic data only (no images or weights)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from medlatents.phenotypes import (
    LESION_MARKER_KEYS,
    SHAPE_MARKER_KEYS,
    SYNTHSEG_2_META,
    TUMOUR_LABEL_CONVENTIONS,
    LabelTables,
    QCNet,
    SynthSeg,
    TumourLabelConvention,
    UNet,
    asymmetry_index,
    build_synthseg_networks,
    get_tumour_convention,
    lesion_composition,
    load_label_map,
    preprocess_image,
    read_volumes_csv,
    regional_log_volumes,
    save_label_map,
    shape_markers,
    split_tumour_labels,
    tumour_convention_for_dataset,
    volume_markers,
)
from medlatents.phenotypes.synthseg import align_volume_to_ref, keras_to_torch_state_dict

# ------------------------------------------------------------------------------------------------
# labels
# ------------------------------------------------------------------------------------------------


def test_label_tables_robust():
    t = LabelTables(SYNTHSEG_2_META, robust=True)
    assert len(t.labels_seg) == 33 and t.labels_seg[0] == 0
    assert len(t.labels_parc) == 69
    assert t.n_groups == 5 and t.n_labels_qc == 9
    names = t.volume_names(parc=True)
    assert names[0] == "total intracranial" and len(names) == 1 + 32 + 68
    assert "left hippocampus" in names and "ctx-rh-insula" in names
    assert len(t.volume_names(parc=False)) == 1 + 32
    assert len(t.qc_names()) == 8
    assert t.idx_to_cortex.sum() == 2  # labels 3 and 42


def test_label_tables_flip_indices_are_an_lr_involution():
    t = LabelTables(SYNTHSEG_2_META, robust=False, fast=False)
    f = t.flip_indices
    assert sorted(f.tolist()) == list(range(33))
    np.testing.assert_array_equal(f[f], np.arange(33))
    lab = t.labels_seg
    assert lab[f[list(lab).index(17)]] == 53  # left -> right hippocampus
    assert lab[f[list(lab).index(14)]] == 14  # 3rd ventricle is neutral


def _tumour_mask():
    lab = np.zeros((12, 12, 12), np.int16)
    lab[2:9, 2:9, 2:9] = 2  # oedema 343 - 125
    lab[3:8, 3:8, 3:8] = 3  # enhancing 125 - 27
    lab[4:7, 4:7, 4:7] = 1  # necrotic 27
    lab[10, 10, 10] = 4  # cavity 1
    return lab


def test_split_tumour_labels_brats():
    lab = _tumour_mask()
    c = split_tumour_labels(lab, "brats")
    assert set(c) == {"core", "oedema"}
    assert c["core"].sum() == 125 and c["oedema"].sum() == 343 - 125
    c = split_tumour_labels(lab.astype(np.float32), "brats_cavity")
    assert c["cavity"].sum() == 1


def test_split_tumour_labels_fill_conventions():
    lab = np.zeros((9, 9, 9), np.int32)
    lab[1:8, 1:8, 1:8] = 1  # FLAIR abnormality
    lab[2:7, 2:7, 2:7] = 2  # enhancing rim ...
    lab[3:6, 3:6, 3:6] = 0  # ... around a hole (necrotic centre, unlabelled)
    c = split_tumour_labels(lab, "flair_enhancing")
    assert c["core"].sum() == 125  # hole filled
    assert c["oedema"].sum() == 343 - 125
    c = split_tumour_labels(lab[None, ..., None][0], "enhancing_only")
    assert set(c) == {"core"} and c["core"].sum() == 343


def test_tumour_registry():
    assert tumour_convention_for_dataset("BraTS-GLI2024") == "brats_cavity"
    assert get_tumour_convention("gtv").core == (1,)
    conv = TumourLabelConvention(core=(5,))
    assert get_tumour_convention(conv) is conv
    with pytest.raises(KeyError):
        get_tumour_convention("nope")
    with pytest.raises(KeyError):
        tumour_convention_for_dataset("nope")
    for conv in TUMOUR_LABEL_CONVENTIONS.values():
        assert conv.core is None or len(conv.core) > 0


def test_lesion_composition_brats():
    lab = _tumour_mask()
    aff = np.diag([2.0, 2.0, 2.0, 1.0])  # 8 mm^3 voxels
    out = lesion_composition(lab, aff, "brats_cavity")
    assert out["lesion_ml"] == pytest.approx(125 * 8e-3)
    assert out["oedema_ml"] == pytest.approx(218 * 8e-3)
    assert out["cavity_ml"] == pytest.approx(8e-3)
    assert out["enh_frac"] == pytest.approx(98 / 125)
    assert out["necro_frac"] == pytest.approx(27 / 125)
    assert out["oedema_ratio"] == pytest.approx(218 / 125)
    # oedema only: lesion falls back to every labelled voxel, no core fractions
    out = lesion_composition(np.where(lab == 2, 2, 0), aff, "brats")
    assert out["lesion_ml"] == pytest.approx(218 * 8e-3)
    assert "enh_frac" not in out and "oedema_ratio" not in out


# ------------------------------------------------------------------------------------------------
# volume markers
# ------------------------------------------------------------------------------------------------


def _volumes():
    names = LabelTables().volume_names(parc=True)
    v = dict.fromkeys(names, 1000.0)  # 1 ml everywhere
    v.update(
        {
            "total intracranial": 100_000.0,
            "left hippocampus": 4000.0,
            "right hippocampus": 3000.0,
            "right inferior lateral ventricle": 3000.0,
        }
    )
    return v


def test_volume_markers_hand_computed():
    m = volume_markers(_volumes())
    assert m["icv_ml"] == 100.0
    # ventricles: 1 + 1 + 1 + 3 + 1 + 1 = 8 ml; csf 1 ml
    assert m["vent_frac"] == pytest.approx(0.08)
    assert m["bpf"] == pytest.approx((100 - 8 - 1) / 100)
    assert m["hoc_l"] == pytest.approx(4 / 5) and m["hoc_r"] == pytest.approx(3 / 6)
    assert m["mta_l"] == pytest.approx(1 / 4) and m["mta_r"] == pytest.approx(1.0)
    assert m["hipp_asym"] == pytest.approx(1 / 7)
    assert m["frontal_frac"] == pytest.approx(22 / 100) and m["frontal_asym"] == 0
    assert m["v4_ratio"] == pytest.approx(1 / 3)
    assert m["latvent_asym"] == pytest.approx((2 - 4) / 6)
    assert m["mtl_frac"] == pytest.approx((4 + 3 + 1 + 1 + 4) / 100)
    # wm: cerebral (L, R) + cerebellar (L, R) = 4 ml
    assert m["wm_frac"] == pytest.approx(0.04)
    # gm: cortex 2 + 8 deep structures x 2 sides (hippocampi 7 instead of 2) + cerebellar cortex 2
    assert m["gm_frac"] == pytest.approx((2 + 16 + 5 + 2) / 100)
    assert "post_asym" not in m and "post_frac" in m


def test_volume_markers_missing_and_zero():
    v = _volumes()
    del v["left hippocampus"]
    m = volume_markers(v)
    assert math.isnan(m["hoc_l"]) and math.isnan(m["hipp_asym"]) and not math.isnan(m["hoc_r"])
    with np.errstate(all="raise"):  # no warnings leak out
        m = volume_markers({"total intracranial": 0.0})
    assert math.isnan(m["bpf"])
    assert math.isnan(asymmetry_index(0.0, 0.0))


def test_regional_log_volumes():
    v = {"total intracranial": 1000.0, "a": 100.0, "b": 0.0}
    x, cols = regional_log_volumes(v)
    assert cols == ["a", "b"]
    np.testing.assert_allclose(x, np.log([0.1, 0.001]))


# ------------------------------------------------------------------------------------------------
# shape markers on a synthetic phantom
# ------------------------------------------------------------------------------------------------

SEMI = (50, 60, 45)  # ellipsoidal inner skull (~565 ml), semi-axes in mm


def _phantom(shift=0):
    """1 mm RAS label map: symmetric skull cavity, structures shifted by ``shift`` mm toward +x."""
    nx, ny, nz = (2 * s + 3 for s in SEMI)
    aff = np.eye(4)
    aff[:3, 3] = [-(nx - 1) / 2, -(ny - 1) / 2, -(nz - 1) / 2]
    x, y, z = np.meshgrid(
        *(np.arange(n) + aff[i, 3] for i, n in enumerate((nx, ny, nz))), indexing="ij"
    )
    r2 = (x / SEMI[0]) ** 2 + (y / SEMI[1]) ** 2 + (z / SEMI[2]) ** 2
    lab = np.zeros((nx, ny, nz), np.int16)
    lab[r2 <= 1] = np.where(x[r2 <= 1] < 0, 2, 41)
    lab[(r2 <= 1) & (r2 > 0.81)] = 24  # extra-cerebral CSF rim

    def box(label, xr, yr, zr, s=shift):
        lab[
            (x >= xr[0] + s)
            & (x <= xr[1] + s)
            & (y >= yr[0])
            & (y <= yr[1])
            & (z >= zr[0])
            & (z <= zr[1])
        ] = label

    box(1035, (-28, -25), (-5, 5), (-5, 5), s=0)  # insulae stay put
    box(2035, (25, 28), (-5, 5), (-5, 5), s=0)
    box(14, (-1, 1), (-10, 5), (-8, 4))  # third ventricle
    box(4, (-14, -3), (-16, 16), (6, 18))  # lateral ventricles
    box(43, (3, 14), (-16, 16), (6, 18))
    box(10, (-12, -2), (-12, 0), (-8, 4))  # thalami
    box(49, (2, 12), (-12, 0), (-8, 4))
    box(11, (-10, -4), (6, 16), (0, 5))  # caudate heads
    box(50, (4, 10), (6, 16), (0, 5))
    return lab, aff


def _lesion(shape, aff):
    """BraTS-style lesion in the left hemisphere, on the same grid."""
    les = np.zeros(shape, np.uint8)
    c = np.round(np.linalg.inv(aff) @ [-20, 20, 0, 1]).astype(int)[:3]
    sl = lambda r: tuple(slice(ci - r, ci + r + 1) for ci in c)  # noqa: E731
    les[sl(4)] = 2
    les[sl(2)] = 3
    les[sl(1)] = 1
    return les


@pytest.fixture(scope="module")
def symmetric():
    lab, aff = _phantom(0)
    return shape_markers(lab, aff)


@pytest.fixture(scope="module")
def shifted():
    lab, aff = _phantom(4)
    les = _lesion(lab.shape, aff)
    return shape_markers(lab, aff, lesion=les, lesion_convention="brats_cavity")


def test_shape_symmetric_phantom(symmetric):
    m = symmetric
    assert m["status"] == "ok"
    assert set(SHAPE_MARKER_KEYS) <= set(m)
    assert abs(m["msp_nx"]) > 0.999 and m["msp_tilt_deg"] < 1.0 and abs(m["msp_d"]) < 0.5
    for k in ("mls_septum_mm", "mls_v3_mm", "mls_thal_mm", "mls_mm"):
        assert abs(m[k]) < 0.5, k
    assert m["lv_asym"] == 0
    assert abs(m["csf_asym"]) < 0.05
    assert m["callosal_angle"] == pytest.approx(180.0)  # flat ventricular roofs
    assert 28 / 102 < m["evans"] < 28 / 90  # frontal-horn span 28 mm over a ~100 mm cavity
    assert 8 / 102 < m["bicaudate"] < 8 / 80
    assert 0 < m["high_csf"] <= 1 and 0 <= m["sylv_csf"] <= 1 and np.isfinite(m["desh"])
    assert m["icv_ml"] == pytest.approx(4 / 3 * np.pi * np.prod(SEMI) / 1000, rel=0.02)


def test_shape_shifted_phantom(shifted):
    m = shifted
    for k in ("mls_septum_mm", "mls_v3_mm", "mls_thal_mm", "mls_mm"):
        assert m[k] == pytest.approx(4.0, abs=0.5), k
    assert abs(m["msp_d"]) < 0.5  # the plane follows the skull, not the shifted brain
    assert set(LESION_MARKER_KEYS) <= set(m)
    assert m["lesion_side"] == "L"
    assert m["mls_away_mm"] == pytest.approx(m["mls_mm"])  # pushed away from a left lesion
    assert m["lesion_ml"] == pytest.approx(125e-3)
    assert m["oedema_ml"] == pytest.approx((729 - 125) * 1e-3)
    assert m["enh_frac"] == pytest.approx(98 / 125) and m["necro_frac"] == pytest.approx(27 / 125)
    assert m["les_infrat"] == 0 and m["les_deepgm"] == 0
    assert 0 <= m["les_periv"] <= 1 and 0 <= m["les_juxtac"] <= 1


def test_shape_mirrored_phantom_flips_sign():
    lab, aff = _phantom(-3)
    m = shape_markers(lab, aff, lesion=_lesion(lab.shape, aff) > 0)
    assert m["mls_mm"] == pytest.approx(-3.0, abs=0.5)
    assert m["lesion_side"] == "L"
    assert m["mls_away_mm"] == pytest.approx(m["mls_mm"])  # toward the lesion: negative
    assert m["lesion_ml"] == pytest.approx(729e-3)
    assert math.isnan(m["enh_frac"])  # no convention, no composition


def test_shape_invariant_to_axis_order_and_grid(shifted):
    """Same anatomy stored as a permuted/flipped torch array and the lesion on a cropped grid."""
    lab, aff = _phantom(4)
    les = _lesion(lab.shape, aff)
    # voxel (i, j, k) -> stored at (k, ny-1-j, i): permute axes and flip the new axis 1
    lab2 = np.flip(np.transpose(lab, (2, 1, 0)), axis=1).copy()
    perm = np.zeros((4, 4))
    perm[0, 2] = perm[2, 0] = perm[3, 3] = 1
    perm[1, 1], perm[1, 3] = -1, lab.shape[1] - 1
    aff2 = aff @ perm
    crop = (slice(20, 45), slice(70, 95), slice(35, 60))
    les_aff = aff.copy()
    les_aff[:3, 3] += [s.start for s in crop]
    m = shape_markers(
        torch.from_numpy(lab2),
        torch.from_numpy(aff2),
        lesion=torch.from_numpy(les[crop]),
        lesion_affine=les_aff,
        lesion_convention="brats_cavity",
    )
    for k in (
        "mls_mm",
        "mls_v3_mm",
        "mls_thal_mm",
        "mls_septum_mm",
        "evans",
        "bicaudate",
        "callosal_angle",
    ):
        assert m[k] == pytest.approx(shifted[k], abs=0.05), k
    for k in ("lesion_ml", "oedema_ml", "enh_frac", "les_periv", "les_juxtac", "icv_ml", "lv_asym"):
        assert m[k] == pytest.approx(shifted[k]), k
    assert m["lesion_side"] == shifted["lesion_side"]


def test_shape_no_icv():
    m = shape_markers(np.ones((5, 5, 5), np.int32), np.eye(4))
    assert m["status"] == "no_icv" and math.isnan(m["mls_mm"])


# ------------------------------------------------------------------------------------------------
# SynthSeg networks and pipeline (random weights, CPU)
# ------------------------------------------------------------------------------------------------


def test_build_networks_state_dicts():
    nets = build_synthseg_networks()
    n_keys = {k: len(v.state_dict()) for k, v in nets.items()}
    assert n_keys == {"unet": 83, "l2l": 83, "unet2": 83, "unet_std": 83, "unet_parc": 83, "qc": 48}
    sd = {k: v.state_dict() for k, v in nets.items()}
    assert sd["unet"]["layers.likelihood.weight"].shape == (5, 24, 1, 1, 1)
    assert sd["unet2"]["layers.conv_downarm_0_0.weight"].shape == (24, 6, 3, 3, 3)
    assert sd["l2l"]["layers.conv_downarm_0_0.weight"].shape == (16, 5, 5, 5, 5)
    assert sd["unet_parc"]["layers.likelihood.weight"].shape == (69, 24, 1, 1, 1)
    assert sd["qc"]["layers.final_conv_1.weight"].shape == (9, 9, 5, 5, 5)


@torch.no_grad()
def test_unet_and_qcnet_forward():
    torch.manual_seed(0)
    net = UNet(1, 4, 3, 3, 5, skip_n_concatenations=1).eval()
    y = net(torch.rand(1, 1, 16, 16, 16))
    assert y.shape == (1, 5, 16, 16, 16) and y.dtype == torch.float32
    torch.testing.assert_close(y.sum(1), torch.ones(1, 16, 16, 16))
    q = QCNet(9, nb_features=4).eval()(torch.rand(1, 9, 16, 16, 16))
    assert q.shape == (1, 9) and q.dtype == torch.float32


def test_keras_conversion_roundtrip():
    torch.manual_seed(0)
    ref = UNet(2, 4, 2, 3, 3)
    keras = {}
    for key, mod in ref.layers.items():
        if isinstance(mod, torch.nn.Conv3d):
            keras[f"p_{key}"] = {
                "kernel": mod.weight.detach().permute(2, 3, 4, 1, 0).numpy().copy(),
                "bias": mod.bias.detach().numpy().copy(),
            }
        else:
            mod.running_mean.uniform_()
            keras[f"p_{key}"] = {
                "gamma": mod.weight.detach().numpy().copy(),
                "beta": mod.bias.detach().numpy().copy(),
                "moving_mean": mod.running_mean.numpy().copy(),
                "moving_variance": mod.running_var.numpy().copy(),
            }
    net = UNet(2, 4, 2, 3, 3)
    keras_to_torch_state_dict(net, keras.__getitem__, "p")
    for k, v in ref.state_dict().items():
        torch.testing.assert_close(net.state_dict()[k], v)


def test_align_volume_roundtrip():
    rng = np.random.default_rng(0)
    vol = rng.random((4, 5, 6))
    aff = np.array([[0, 0, -1.0, 10], [1.0, 0, 0, -3], [0, -1.0, 0, 2], [0, 0, 0, 1]])
    ras = align_volume_to_ref(vol, aff, aff_ref=np.eye(4))
    assert ras.shape == (6, 4, 5)  # R from axis 2, A from axis 0, S from axis 1
    np.testing.assert_array_equal(align_volume_to_ref(ras, np.eye(4), aff_ref=aff), vol)


def test_preprocess_image():
    rng = np.random.default_rng(0)
    img = rng.random((20, 30, 12)) * 100
    aff = np.diag([-1.0, 1.0, 2.0, 1.0])  # LAS with 2 mm slices -> resampled to 1 mm
    pre = preprocess_image(img, aff, min_pad=32)
    assert pre.shape == [20, 30, 24]
    assert pre.image.shape == (32, 32, 32) and pre.image.dtype == np.float32
    assert pre.image.min() >= 0 and pre.image.max() <= 1
    np.testing.assert_allclose(np.abs(np.diag(pre.affine))[:3], 1.0)
    assert list(pre.voxel_sizes) == [1.0, 1.0, 1.0]
    assert preprocess_image(torch.from_numpy(img), aff, min_pad=32).image.shape == (32, 32, 32)


@pytest.mark.parametrize("mode,parc,qc", [("robust", True, True), ("standard", True, False)])
def test_synthseg_random_weights_cpu(mode, parc, qc):
    torch.manual_seed(0)
    nets = build_synthseg_networks()
    ckpt = {"state_dicts": {k: v.state_dict() for k, v in nets.items()}, "meta": SYNTHSEG_2_META}
    model = SynthSeg(ckpt, mode=mode, parc=parc, qc=qc, qc_shape=32, min_pad=32)
    img = np.random.default_rng(0).random((24, 20, 22)).astype(np.float32)
    res = model.segment(img, np.eye(4))
    assert res.labels.shape == img.shape and res.labels.dtype == np.int32
    allowed = set(model.tables.labels_seg.tolist()) | set(model.tables.labels_parc.tolist())
    assert set(np.unique(res.labels).tolist()) <= allowed
    assert list(res.volumes) == model.volume_names and len(res.volumes) == 101
    seg_total = sum(list(res.volumes.values())[1:33])
    assert res.volumes["total intracranial"] == pytest.approx(seg_total, abs=0.05)
    if qc:
        assert list(res.qc) == model.qc_names and all(0 <= v <= 1 for v in res.qc.values())
    else:
        assert res.qc is None


# ------------------------------------------------------------------------------------------------
# I/O
# ------------------------------------------------------------------------------------------------


def test_io_roundtrip(tmp_path):
    lab, aff = _phantom(0)
    save_label_map(lab, aff, tmp_path / "x_synthseg.nii.gz")
    lab2, aff2 = load_label_map(tmp_path / "x_synthseg.nii.gz")
    np.testing.assert_array_equal(lab2, lab)
    np.testing.assert_allclose(aff2, aff)
    (tmp_path / "volumes.csv").write_text("subject,total intracranial,csf\ns1,1000.5,20\n")
    assert read_volumes_csv(tmp_path / "volumes.csv") == {
        "s1": {"total intracranial": 1000.5, "csf": 20.0}
    }
