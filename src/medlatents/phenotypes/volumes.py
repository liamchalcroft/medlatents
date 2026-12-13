"""Interpretable brain markers from SynthSeg 2.0 regional volumes.

Inputs are a mapping from SynthSeg volume names (e.g. ``"left hippocampus"``,
``"ctx-lh-precuneus"``, ``"total intracranial"``) to volumes in mm^3, as returned by
:meth:`medlatents.phenotypes.SynthSeg.segment` with parcellation on. Output volumes are in ml;
``*_frac`` is a fraction of intracranial volume (ICV); ``*_asym`` is the asymmetry index
``(L - R) / (L + R)``. Missing regions give NaN.

Markers:
    Global: ``icv_ml``, ``bpf`` (brain parenchymal fraction), ``gm_frac``, ``wm_frac``,
    ``csf_frac`` (extra-cerebral), ``vent_frac``.
    Medial temporal: ``hoc_l/r`` (hippocampal occupancy, hippocampus / (hippocampus + inferior
    lateral ventricle); Heister et al., Neurology 2011), ``mta_l/r`` (inferior lateral ventricle /
    hippocampus, an MTA-scale proxy), ``mtl_frac``, ``hipp_asym``.
    Posterior (early-onset AD, Koedam et al. 2011): ``post_frac``.
    Lobar (Desikan-Killiany parcels): ``{frontal,temporal,anttemp,parietal,occipital,insula,
    cingulate}_frac`` and ``_asym``.
    Deep grey matter: ``caudate_frac``, ``putamen_frac``, ``thalamus_frac``, ``pallidum_frac``,
    ``deepgm_asym``.
    Infratentorial: ``cereb_frac``, ``cereb_asym`` (crossed cerebellar diaschisis),
    ``brainstem_frac``, ``vdc_asym`` (ventral diencephalon; Wallerian-degeneration proxy).
    Ventricular: ``latvent_frac``, ``v3_frac``, ``v4_frac``, ``v4_ratio`` (4th / (lateral + 3rd)),
    ``latvent_asym``.
    Hemispheric: ``hemi_asym`` (cortex + white matter).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

LOBES: dict[str, list[str]] = {
    "frontal": [
        "superiorfrontal",
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
        "lateralorbitofrontal",
        "medialorbitofrontal",
        "precentral",
        "paracentral",
        "frontalpole",
    ],
    "temporal": [
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
        "bankssts",
        "fusiform",
        "transversetemporal",
        "entorhinal",
        "temporalpole",
        "parahippocampal",
    ],
    "anttemp": ["temporalpole", "entorhinal", "inferiortemporal", "fusiform"],
    "parietal": [
        "superiorparietal",
        "inferiorparietal",
        "supramarginal",
        "postcentral",
        "precuneus",
    ],
    "occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
    "insula": ["insula"],
    "cingulate": [
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
        "posteriorcingulate",
        "isthmuscingulate",
    ],
    "post": [
        "precuneus",
        "posteriorcingulate",
        "isthmuscingulate",
        "superiorparietal",
        "inferiorparietal",
    ],
}
"""Desikan-Killiany parcels per lobe (without the ``ctx-lh-``/``ctx-rh-`` prefix)."""

VENTRICLES = [
    "left lateral ventricle",
    "right lateral ventricle",
    "left inferior lateral ventricle",
    "right inferior lateral ventricle",
    "3rd ventricle",
    "4th ventricle",
]

_DEEP_GM = [
    "thalamus",
    "caudate",
    "putamen",
    "pallidum",
    "hippocampus",
    "amygdala",
    "accumbens area",
    "ventral DC",
]


def asymmetry_index(left, right):
    """``(left - right) / (left + right)``, or NaN when the sum is not positive."""
    return (left - right) / (left + right) if left + right > 0 else np.nan


def volume_markers(volumes: Mapping[str, float]) -> dict[str, float]:
    """Interpretable markers from a dict of SynthSeg volumes in mm^3 (see the module docstring)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return _volume_markers(volumes)


def _volume_markers(v):
    ai = asymmetry_index

    def g(k):  # mm3 -> ml; numpy float64 so that 0/0 gives NaN rather than an error
        return np.float64(v.get(k, np.nan)) / 1000.0

    def side(name):
        return g(f"left {name}"), g(f"right {name}")

    def ctx(h, regs):
        return sum(g(f"ctx-{h}-{r}") for r in regs)

    icv = g("total intracranial")
    vent = sum(g(k) for k in VENTRICLES)
    csf = g("csf")
    wm = sum(side("cerebral white matter")) + sum(side("cerebellum white matter"))
    cortex = sum(side("cerebral cortex"))
    out = {
        "icv_ml": icv,
        "bpf": (icv - vent - csf) / icv,
        "wm_frac": wm / icv,
        "csf_frac": csf / icv,
        "vent_frac": vent / icv,
    }
    out["gm_frac"] = (
        cortex + sum(sum(side(s)) for s in _DEEP_GM) + sum(side("cerebellum cortex"))
    ) / icv
    hl, hr = side("hippocampus")
    il, ir = side("inferior lateral ventricle")
    out.update(
        hoc_l=hl / (hl + il),
        hoc_r=hr / (hr + ir),
        mta_l=il / hl,
        mta_r=ir / hr,
        hipp_asym=ai(hl, hr),
    )
    al, ar = side("amygdala")
    out["mtl_frac"] = (
        hl
        + hr
        + al
        + ar
        + ctx("lh", ["entorhinal", "parahippocampal"])
        + ctx("rh", ["entorhinal", "parahippocampal"])
    ) / icv
    for lobe, regs in LOBES.items():
        lh, rh = ctx("lh", regs), ctx("rh", regs)
        out[f"{lobe}_frac"] = (lh + rh) / icv
        if lobe != "post":
            out[f"{lobe}_asym"] = ai(lh, rh)
    for s in ("caudate", "putamen", "thalamus", "pallidum"):
        out[f"{s}_frac"] = sum(side(s)) / icv
    dl = sum(side(s)[0] for s in ("thalamus", "caudate", "putamen", "pallidum"))
    dr = sum(side(s)[1] for s in ("thalamus", "caudate", "putamen", "pallidum"))
    out["deepgm_asym"] = ai(dl, dr)
    cl = g("left cerebellum cortex") + g("left cerebellum white matter")
    cr = g("right cerebellum cortex") + g("right cerebellum white matter")
    out.update(
        cereb_frac=(cl + cr) / icv,
        cereb_asym=ai(cl, cr),
        brainstem_frac=g("brain-stem") / icv,
        vdc_asym=ai(*side("ventral DC")),
    )
    lvl, lvr = side("lateral ventricle")
    out.update(
        latvent_frac=(lvl + lvr) / icv,
        v3_frac=g("3rd ventricle") / icv,
        v4_frac=g("4th ventricle") / icv,
        v4_ratio=g("4th ventricle") / (lvl + lvr + g("3rd ventricle")),
        latvent_asym=ai(lvl + il, lvr + ir),
    )
    out["hemi_asym"] = ai(
        g("left cerebral cortex") + g("left cerebral white matter"),
        g("right cerebral cortex") + g("right cerebral white matter"),
    )
    return out


def regional_log_volumes(
    volumes: Mapping[str, float], columns: Sequence[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Vector of ``log(max(volume, 1 mm^3) / ICV)`` per region, for a learned regional pattern.

    Args:
        volumes: SynthSeg volumes in mm^3, including ``"total intracranial"``.
        columns: region names, in order; defaults to every key except ``"total intracranial"``.

    Returns:
        ``(vector, columns)``.
    """
    cols = (
        list(columns) if columns is not None else [c for c in volumes if c != "total intracranial"]
    )
    icv = volumes["total intracranial"]
    return np.log(np.maximum([volumes[c] for c in cols], 1.0) / icv), cols
