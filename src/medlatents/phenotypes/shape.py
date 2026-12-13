"""Midline shift, mass effect and other geometric markers from a SynthSeg label map.

All coordinates are world millimetres (RAS) through the label map's affine, so any voxel size or
axis order works. The mid-sagittal plane (MSP) is fitted as the mirror plane of the intracranial
cavity (every label > 0): the inner-skull shape stays near-symmetric under mass effect, unlike the
brain inside it, so it gives a skull-based "ideal midline" without needing skull in the image
(cf. Liu et al., IEEE TMI 2001 for symmetry-based MSP extraction).

Markers (:func:`shape_markers`):
    ``msp_nx/ny/nz/d``: plane ``n . p = d`` (``n`` near +x); ``msp_tilt_deg``; ``msp_sym_mm`` (mean
    distance between the cavity surface and its mirror image: fit quality).
    ``mls_septum_mm``: septum pellucidum, midpoint of the medial walls of the lateral ventricles in
    1 mm axial slabs from the top of the third ventricle to 20 mm above it (foramen-of-Monro level),
    median over slabs. ``mls_v3_mm``: third-ventricle centroid. ``mls_thal_mm``: midpoint of the
    medial thalamic surfaces. ``mls_mm``: the largest-magnitude available of the three. All are
    signed distances from the MSP; positive = toward the patient's right.
    ``lv_asym``: ``(L - R) / (L + R)`` of lateral + inferior lateral ventricle volume.
    ``evans``: Evans index (Evans, Arch Neurol Psychiatry 1942), max frontal-horn span / max
    inner-skull width, in the head frame.
    ``csf_asym``, ``csf_frac``: extra-cerebral CSF left/right asymmetry and fraction of ICV.
    ``high_csf``, ``sylv_csf``, ``desh``: DESH pattern of normal-pressure hydrocephalus (Hashimoto
    et al., Cerebrospinal Fluid Res 2010): CSF fraction of the top 20% of the cavity, within 10 mm
    of the insula, and their ratio.
    ``callosal_angle`` (Ishii et al., Eur Radiol 2008), ``bicaudate`` (bicaudate ratio).
    ``icv_ml``.

With a lesion mask (:func:`shape_markers` ``lesion=``): ``lesion_ml``, ``lesion_side``
(``"L"``/``"R"``/``"bilateral"``), ``mls_away_mm`` (``mls_mm`` signed so that positive = away
from the lesion), McDonald-style location fractions (``les_periv``, ``les_juxtac``,
``les_infrat``, ``les_deepgm``), and with a tumour-label convention the composition
(``oedema_ml``, ``cavity_ml``, ``enh_frac``, ``necro_frac``, ``oedema_ratio``).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, optimize

from .labels import (
    CSF,
    DEEP_GM_LABELS,
    INFRATENTORIAL_LABELS,
    LEFT_CAUDATE,
    LEFT_INF_LAT_VENTRICLE,
    LEFT_INSULA,
    LEFT_LATERAL_VENTRICLE,
    LEFT_THALAMUS,
    RIGHT_CAUDATE,
    RIGHT_INF_LAT_VENTRICLE,
    RIGHT_INSULA,
    RIGHT_LATERAL_VENTRICLE,
    RIGHT_THALAMUS,
    THIRD_VENTRICLE,
    VENTRICLE_LABELS,
    TumourLabelConvention,
    get_tumour_convention,
)

SHAPE_MARKER_KEYS = (
    "msp_nx",
    "msp_ny",
    "msp_nz",
    "msp_d",
    "msp_tilt_deg",
    "msp_sym_mm",
    "mls_septum_mm",
    "mls_v3_mm",
    "mls_thal_mm",
    "mls_mm",
    "lv_asym",
    "evans",
    "csf_asym",
    "csf_frac",
    "icv_ml",
    "high_csf",
    "sylv_csf",
    "desh",
    "callosal_angle",
    "bicaudate",
)
"""Keys of :func:`shape_markers` (besides ``status``); unavailable markers are NaN."""

LESION_MARKER_KEYS = (
    "lesion_side",
    "lesion_ml",
    "oedema_ml",
    "cavity_ml",
    "enh_frac",
    "necro_frac",
    "oedema_ratio",
    "les_periv",
    "les_juxtac",
    "les_infrat",
    "les_deepgm",
    "mls_away_mm",
)
"""Extra keys when a lesion is given (``lesion_side`` is a string or None; the rest NaN if unavailable)."""


def _np(x, dtype=None):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _world(idx, affine):
    return idx @ affine[:3, :3].T + affine[:3, 3]


def _voxel_sizes(affine):
    return np.sqrt((affine[:3, :3] ** 2).sum(0))


def fit_midsagittal_plane(mask, affine) -> tuple[np.ndarray, float, float]:
    """Mirror plane ``n . p = d`` (world mm, RAS) of a binary mask.

    Minimises the mean distance from the reflected surface points (6000 sampled, fixed seed) to
    the surface, by Nelder-Mead from a 3 x 3 grid of starting tilts.

    Returns:
        ``(n, d, sym_mm)``: unit normal near +x, offset in mm, and the residual mean distance.
    """
    mask = _np(mask).astype(bool)
    affine = _np(affine, np.float64)
    surf = mask & ~ndimage.binary_erosion(mask)
    dt_vox = ndimage.distance_transform_edt(~surf, sampling=_voxel_sizes(affine))
    pts = np.argwhere(surf).astype(np.float64)
    rng = np.random.default_rng(0)
    if len(pts) > 6000:
        pts = pts[rng.choice(len(pts), 6000, replace=False)]
    P = _world(pts, affine)
    inv = np.linalg.inv(affine)

    def plane(x):
        th, ph, d = x  # normal = (cos th cos ph, sin th cos ph, sin ph), near +x
        n = np.array([math.cos(th) * math.cos(ph), math.sin(th) * math.cos(ph), math.sin(ph)])
        return n, d

    def cost(x):
        n, d = plane(x)
        R = P - 2 * ((P @ n) - d)[:, None] * n[None, :]
        v = R @ inv[:3, :3].T + inv[:3, 3]
        return ndimage.map_coordinates(dt_vox, v.T, order=1, mode="nearest").mean()

    c = P.mean(0)
    best = None
    for th0 in (-0.15, 0.0, 0.15):
        for ph0 in (-0.1, 0.0, 0.1):
            x0 = np.array([th0, ph0, c @ plane((th0, ph0, 0))[0]])
            simplex = x0 + np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [0, 0, 3.0]])
            r = optimize.minimize(
                cost,
                x0,
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 400, "initial_simplex": simplex},
            )
            if best is None or r.fun < best.fun:
                best = r
    n, d = plane(best.x)
    return n, d, float(best.fun)


def lesion_composition(
    lesion, lesion_affine, convention: str | TumourLabelConvention
) -> dict[str, float]:
    """Volumes (ml) and fractions of a multi-label tumour mask under a label convention.

    Returns ``lesion_ml`` (tumour core, or every labelled voxel if the core is empty),
    ``oedema_ml``, ``cavity_ml`` and, if the core is non-empty, ``oedema_ratio`` (oedema / core) and,
    where the convention defines them, ``enh_frac`` and ``necro_frac`` (fractions of the core).
    """
    out, _ = _composition(
        _np(lesion), _np(lesion_affine, np.float64), get_tumour_convention(convention)
    )
    return out


def _composition(ld, lesion_affine, conv):
    lvox = abs(np.linalg.det(lesion_affine[:3, :3])) / 1000.0
    les = ld > 0
    core_m = ld > 0 if conv.core is None else np.isin(ld, conv.core)
    if conv.fill_core:
        core_m = ndimage.binary_fill_holes(core_m)
    core = core_m.sum()
    ed = (np.isin(ld, conv.oedema) & ~core_m).sum()
    rc = np.isin(ld, conv.cavity).sum()
    les = core_m if core else les
    out = {"oedema_ml": ed * lvox, "cavity_ml": rc * lvox}
    if core:
        if conv.enhancing and conv.necrotic:
            et, ncr = np.isin(ld, conv.enhancing).sum(), np.isin(ld, conv.necrotic).sum()
            out.update(enh_frac=et / core, necro_frac=ncr / core)
        out["oedema_ratio"] = ed / core
    out["lesion_ml"] = les.sum() * lvox
    return out, les


def shape_markers(
    labels,
    affine,
    lesion=None,
    lesion_affine=None,
    lesion_convention: str | TumourLabelConvention | None = None,
) -> dict:
    """Geometric markers of a SynthSeg 2.0 label map (with ``--parc``); see the module docstring.

    Args:
        labels: integer label map ``(X, Y, Z)`` (numpy or torch), FreeSurfer label ids.
        affine: its 4 x 4 voxel-to-world (RAS mm) affine.
        lesion: optional lesion mask on its own grid (binary or multi-label).
        lesion_affine: the lesion's affine; defaults to ``affine``.
        lesion_convention: tumour-label convention (registry key or object) for a multi-label mask;
            ``None`` treats every non-zero voxel as lesion and reports no composition.

    Returns:
        Dict with ``status`` (``"ok"`` or ``"no_icv"`` when the cavity is under 300 ml), the
        :data:`SHAPE_MARKER_KEYS` and, with a lesion, the :data:`LESION_MARKER_KEYS`.
    """
    lab = _np(labels).astype(np.int32)
    A = _np(affine, np.float64)
    out = dict.fromkeys(SHAPE_MARKER_KEYS, np.nan)
    if lesion is not None:
        out.update(dict.fromkeys(LESION_MARKER_KEYS, np.nan), lesion_side=None)
    vox_ml = abs(np.linalg.det(A[:3, :3])) / 1000.0
    icv = lab > 0
    if icv.sum() * vox_ml < 300:
        out["status"] = "no_icv"
        return out
    n, d, sym = fit_midsagittal_plane(icv, A)
    out.update(
        {
            "msp_nx": n[0],
            "msp_ny": n[1],
            "msp_nz": n[2],
            "msp_d": d,
            "msp_tilt_deg": math.degrees(math.acos(min(1.0, abs(n[0])))),
            "msp_sym_mm": sym,
            "icv_ml": icv.sum() * vox_ml,
        }
    )
    # head frame: x = plane normal (toward right), z = world superior orthogonalised, y = z cross x
    z = np.array([0.0, 0.0, 1.0]) - n[2] * n
    z /= np.linalg.norm(z)
    y = np.cross(z, n)

    def pts(mask):
        p = _world(np.argwhere(mask).astype(np.float64), A)
        return np.stack([p @ n - d, p @ y, p @ z], 1)  # (signed lateral, anterior, superior)

    v3 = pts(lab == THIRD_VENTRICLE)
    lvl, lvr = pts(lab == LEFT_LATERAL_VENTRICLE), pts(lab == RIGHT_LATERAL_VENTRICLE)
    out["mls_v3_mm"] = float(v3[:, 0].mean()) if len(v3) > 20 else np.nan
    # septum: per 1 mm superior slab, midpoint between the medial-most points of the left and right
    # lateral ventricles, using only their anterior parts (in front of the third-ventricle centroid)
    sep = []
    if len(v3) > 20 and len(lvl) > 50 and len(lvr) > 50:
        ztop, ya = np.percentile(v3[:, 2], 98), v3[:, 1].mean()
        for zz in np.arange(ztop, ztop + 20, 1.0):
            a = lvl[(np.abs(lvl[:, 2] - zz) < 0.5) & (lvl[:, 1] > ya - 5)]
            b = lvr[(np.abs(lvr[:, 2] - zz) < 0.5) & (lvr[:, 1] > ya - 5)]
            if len(a) > 5 and len(b) > 5:
                # left ventricle has negative lateral coordinate: its medial wall is its max, right's its min
                sep.append(0.5 * (np.percentile(a[:, 0], 99) + np.percentile(b[:, 0], 1)))
    out["mls_septum_mm"] = float(np.median(sep)) if len(sep) >= 3 else np.nan
    tl, tr = pts(lab == LEFT_THALAMUS), pts(lab == RIGHT_THALAMUS)
    out["mls_thal_mm"] = (
        float(0.5 * (np.percentile(tl[:, 0], 99) + np.percentile(tr[:, 0], 1)))
        if len(tl) > 50 and len(tr) > 50
        else np.nan
    )
    cand = [out[k] for k in ("mls_septum_mm", "mls_v3_mm", "mls_thal_mm") if np.isfinite(out[k])]
    out["mls_mm"] = max(cand, key=abs) if cand else np.nan
    vl = ((lab == LEFT_LATERAL_VENTRICLE) | (lab == LEFT_INF_LAT_VENTRICLE)).sum()
    vr = ((lab == RIGHT_LATERAL_VENTRICLE) | (lab == RIGHT_INF_LAT_VENTRICLE)).sum()
    out["lv_asym"] = (vl - vr) / (vl + vr) if vl + vr else np.nan
    ic = pts(icv)
    # Evans index: in each 1 mm superior slab, frontal-horn span (lateral extent of both lateral
    # ventricles in front of the third ventricle) over the inner-skull width; max of each separately
    if len(v3) > 20 and len(lvl) > 50 and len(lvr) > 50:
        ya = v3[:, 1].mean()
        lv = np.concatenate([lvl, lvr])
        lv = lv[lv[:, 1] > ya]
        span = 0.0
        for zz in np.unique(np.round(lv[:, 2])):
            s = lv[np.abs(lv[:, 2] - zz) < 0.5, 0]
            if len(s) > 10 and s.min() < 0 < s.max():
                span = max(span, s.max() - s.min())
        width = 0.0
        for zz in np.arange(np.percentile(ic[:, 2], 30), np.percentile(ic[:, 2], 90), 2.0):
            s = ic[np.abs(ic[:, 2] - zz) < 0.5, 0]
            if len(s) > 100:
                width = max(width, np.percentile(s, 99.9) - np.percentile(s, 0.1))
        out["evans"] = span / width if width > 0 and span > 0 else np.nan
    csf = pts(lab == CSF)
    if len(csf):
        cl, cr = (csf[:, 0] < 0).sum(), (csf[:, 0] > 0).sum()
        out["csf_asym"] = (cl - cr) / (cl + cr)
        out["csf_frac"] = len(csf) * vox_ml / out["icv_ml"]
        # DESH: high_csf = CSF fraction of the top 20% of the cavity; sylv_csf = CSF fraction within
        # 10 mm of the insular cortex; desh = sylv_csf / high_csf
        ztop = np.percentile(ic[:, 2], 80)
        hc = (ic[:, 2] > ztop).sum()
        out["high_csf"] = (csf[:, 2] > ztop).sum() / hc if hc else np.nan
        ins = np.isin(lab, (LEFT_INSULA, RIGHT_INSULA))
        if ins.sum() > 100:
            near = ndimage.distance_transform_edt(~ins, sampling=_voxel_sizes(A)) < 10
            out["sylv_csf"] = (near & (lab == CSF)).sum() / max(1, (near & icv).sum())
            out["desh"] = out["sylv_csf"] / out["high_csf"] if out["high_csf"] > 0 else np.nan
    # callosal angle: in a 3 mm coronal slab at the posterior end of the third ventricle (posterior
    # commissure level), the angle at the midline between the superomedial borders of the two lateral
    # ventricles, each fitted over the ventricle's medial half (180 - both rise angles)
    if len(v3) > 20 and len(lvl) > 50 and len(lvr) > 50:
        ypc = np.percentile(v3[:, 1], 2)
        slopes = []
        for p, sgn in ((lvl, -1), (lvr, 1)):
            q = p[np.abs(p[:, 1] - ypc) < 1.5]
            if len(q) < 20:
                break
            lat = sgn * q[:, 0]  # distance from the plane, positive laterally
            lo, hi = lat.min(), lat.min() + 0.5 * (lat.max() - lat.min())
            xs, zs = [], []
            for xb in np.arange(lo, hi, 1.0):
                sel = (lat >= xb) & (lat < xb + 1)
                if sel.sum():
                    xs.append(xb + 0.5)
                    zs.append(q[sel, 2].max())
            if len(xs) < 4:
                break
            slopes.append(
                np.polyfit(xs, zs, 1)[0]
            )  # the roofs rise laterally from the midline (a V)
        if len(slopes) == 2:
            out["callosal_angle"] = 180 - sum(math.degrees(math.atan(max(s, 0))) for s in slopes)
    # bicaudate ratio: minimal distance between the caudate heads (in front of the third ventricle)
    # over the inner-skull width at the same level
    cdl, cdr = pts(lab == LEFT_CAUDATE), pts(lab == RIGHT_CAUDATE)
    if len(cdl) > 50 and len(cdr) > 50 and len(v3) > 20:
        ya = v3[:, 1].mean()
        best = None
        for zz in np.arange(
            max(cdl[:, 2].min(), cdr[:, 2].min()), min(cdl[:, 2].max(), cdr[:, 2].max()), 1.0
        ):
            a = cdl[(np.abs(cdl[:, 2] - zz) < 0.5) & (cdl[:, 1] > ya)]
            b = cdr[(np.abs(cdr[:, 2] - zz) < 0.5) & (cdr[:, 1] > ya)]
            s = ic[np.abs(ic[:, 2] - zz) < 0.5, 0]
            if len(a) > 10 and len(b) > 10 and len(s) > 100:
                gap = np.percentile(b[:, 0], 1) - np.percentile(a[:, 0], 99)
                r = gap / (np.percentile(s, 99.9) - np.percentile(s, 0.1))
                best = r if best is None else min(best, r)
        out["bicaudate"] = best if best is not None else np.nan
    if lesion is not None:
        out.update(
            _lesion_markers(
                lab,
                A,
                n,
                d,
                out["mls_mm"],
                _np(lesion),
                A if lesion_affine is None else _np(lesion_affine, np.float64),
                lesion_convention,
            )
        )
    out["status"] = "ok"
    return out


def _lesion_markers(lab, A, n, d, mls_mm, ld, lesion_affine, convention):
    out = {}
    if convention is not None:
        comp, les = _composition(ld, lesion_affine, get_tumour_convention(convention))
        out.update(comp)
    else:
        les = ld > 0
        out["lesion_ml"] = les.sum() * abs(np.linalg.det(lesion_affine[:3, :3])) / 1000.0
    if not les.any():
        return out
    # location relative to the subject's anatomy: nearest-neighbour resample of the lesion onto the
    # label grid, then fractions of lesion voxels <= 3 mm from a ventricle (periventricular) or from
    # cortex (juxtacortical), in cerebellum/brainstem (infratentorial) or in deep grey matter
    M = np.linalg.inv(lesion_affine) @ A
    grid = np.indices(lab.shape, dtype=np.float32).reshape(3, -1)
    idx = (M[:3, :3] @ grid + M[:3, 3:4]).round().astype(np.int64)
    ok = np.all((idx >= 0) & (idx < np.array(ld.shape)[:, None]), 0)
    on = np.zeros(lab.size, bool)
    on[ok] = les[idx[0, ok], idx[1, ok], idx[2, ok]]
    on = on.reshape(lab.shape)
    n_on = on.sum()
    if n_on:
        sp = _voxel_sizes(A)
        ventm = np.isin(lab, VENTRICLE_LABELS)
        ctxm = np.isin(lab, (3, 42)) | (lab >= 1000)
        out["les_periv"] = (
            on & (ndimage.distance_transform_edt(~ventm, sampling=sp) <= 3)
        ).sum() / n_on
        out["les_juxtac"] = (
            on & (ndimage.distance_transform_edt(~ctxm, sampling=sp) <= 3)
        ).sum() / n_on
        out["les_infrat"] = (on & np.isin(lab, INFRATENTORIAL_LABELS)).sum() / n_on
        out["les_deepgm"] = (on & np.isin(lab, DEEP_GM_LABELS)).sum() / n_on
    lp = _world(np.argwhere(les).astype(np.float64), lesion_affine) @ n - d
    fl = (lp > 0).mean()
    out["lesion_side"] = "R" if fl > 0.8 else "L" if fl < 0.2 else "bilateral"
    if out["lesion_side"] != "bilateral" and np.isfinite(mls_mm):
        out["mls_away_mm"] = mls_mm * (-1 if out["lesion_side"] == "R" else 1)
    return out
