"""Label tables: SynthSeg 2.0 (Billot et al., PNAS 2023) and multi-label tumour-mask conventions.

The SynthSeg lists are FreeSurfer colour-LUT label ids and names, in the order of the
``synthseg_*_2.0.npy`` files shipped with FreeSurfer 8.1 (identical to the public SynthSeg
repository). They are what :func:`~medlatents.phenotypes.synthseg.convert_synthseg_weights` stores
in a converted checkpoint; no network weights are included here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ------------------------------------------------------------------------------------------------
# SynthSeg 2.0 label lists (FreeSurfer 8.1 ``models/synthseg_*_2.0.npy``)
# ------------------------------------------------------------------------------------------------

_SEG_LEFT = [
    "cerebral white matter",
    "cerebral cortex",
    "lateral ventricle",
    "inferior lateral ventricle",
    "cerebellum white matter",
    "cerebellum cortex",
    "thalamus",
    "caudate",
    "putamen",
    "pallidum",
    "hippocampus",
    "amygdala",
    "cerebral white matter",
    "accumbens area",
    "ventral DC",
]
_PARC_REGIONS = [
    "bankssts",
    "caudalanteriorcingulate",
    "caudalmiddlefrontal",
    "cuneus",
    "entorhinal",
    "fusiform",
    "inferiorparietal",
    "inferiortemporal",
    "isthmuscingulate",
    "lateraloccipital",
    "lateralorbitofrontal",
    "lingual",
    "medialorbitofrontal",
    "middletemporal",
    "parahippocampal",
    "paracentral",
    "parsopercularis",
    "parsorbitalis",
    "parstriangularis",
    "pericalcarine",
    "postcentral",
    "posteriorcingulate",
    "precentral",
    "precuneus",
    "rostralanteriorcingulate",
    "rostralmiddlefrontal",
    "superiorfrontal",
    "superiorparietal",
    "superiortemporal",
    "supramarginal",
    "frontalpole",
    "temporalpole",
    "transversetemporal",
    "insula",
]
_PARC_IDS = [
    1,
    2,
    3,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
]
_QC_SIDED = [
    "general white matter",
    "general grey matter",
    "general csf",
    "general csf",
    "cerebellum",
    "cerebellum",
    "thalamus",
    "general white matter",
    "putamen+pallidum",
    "putamen+pallidum",
    "hippocampus+amygdala",
    "hippocampus+amygdala",
    "general white matter",
    "general white matter",
    "general white matter",
    "background",
    "general csf",
    "general csf",
]

SYNTHSEG_2_META: dict = {
    "labels_segmentation": [0, 14, 15, 16, 24]
    + [0] * 14
    + [2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 2, 26, 28, 0, 4, 5]
    + [41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 41, 58, 60, 0, 43, 44],
    "labels_denoiser": [0, 1, 2, 3, 4],
    "labels_parcellation": [0] + [1000 + i for i in _PARC_IDS] + [2000 + i for i in _PARC_IDS],
    "labels_qc": [0, 3, 3, 5]
    + [0] * 15
    + [1, 2, 3, 3, 4, 4, 6, 1, 7, 7, 8, 8, 1, 1, 1, 0, 3, 3]
    + [1, 2, 3, 3, 4, 4, 6, 1, 7, 7, 8, 8, 1, 1, 1, 0, 3, 3],
    "names_segmentation": ["background", "3rd ventricle", "4th ventricle", "brain-stem", "csf"]
    + ["background"] * 14
    + [f"left {n}" for n in _SEG_LEFT]
    + ["background", "left lateral ventricle", "left inferior lateral ventricle"]
    + [f"right {n}" for n in _SEG_LEFT]
    + ["background", "right lateral ventricle", "right inferior lateral ventricle"],
    "names_parcellation": ["Background"]
    + [f"ctx-lh-{r}" for r in _PARC_REGIONS]
    + [f"ctx-rh-{r}" for r in _PARC_REGIONS],
    "names_qc": ["background", "general csf", "general csf", "brainstem"]
    + ["background"] * 15
    + _QC_SIDED
    + _QC_SIDED,
    "topology_classes": [0, 1, 2, 3]
    + [0] * 15
    + [4, 4, 4, 4, 5, 5, 6, 7, 8, 9, 10, 11, 4, 12, 13, 0, 4, 4]
    + [14, 14, 14, 14, 15, 15, 16, 17, 18, 19, 20, 21, 14, 22, 23, 0, 14, 14],
    "n_neutral_labels": 19,
}
"""Label metadata of SynthSeg 2.0 (the ``meta`` entry of a converted checkpoint, minus ``source``)."""

# FreeSurfer label ids used by the shape markers.
LEFT_LABELS = frozenset({2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 17, 18, 26, 28} | set(range(1000, 1036)))
RIGHT_LABELS = frozenset(
    {41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60} | set(range(2000, 2036))
)
LEFT_LATERAL_VENTRICLE, RIGHT_LATERAL_VENTRICLE = 4, 43
LEFT_INF_LAT_VENTRICLE, RIGHT_INF_LAT_VENTRICLE = 5, 44
THIRD_VENTRICLE, FOURTH_VENTRICLE, BRAINSTEM, CSF = 14, 15, 16, 24
LEFT_THALAMUS, RIGHT_THALAMUS = 10, 49
LEFT_CAUDATE, RIGHT_CAUDATE = 11, 50
LEFT_CORTEX, RIGHT_CORTEX = 3, 42
LEFT_INSULA, RIGHT_INSULA = 1035, 2035
VENTRICLE_LABELS = (4, 5, 14, 15, 43, 44)
INFRATENTORIAL_LABELS = (7, 8, 16, 46, 47)
DEEP_GM_LABELS = (10, 11, 12, 13, 49, 50, 51, 52)


def get_flip_indices(labels_segmentation, n_neutral_labels):
    """Port of ``mri_synthseg.get_flip_indices``: sorted labels, left/right channel swap, unique index."""
    n_sided_labels = int((len(labels_segmentation) - n_neutral_labels) / 2)
    neutral_labels = labels_segmentation[:n_neutral_labels]
    left = labels_segmentation[n_neutral_labels : n_neutral_labels + n_sided_labels]
    lr_corresp = np.stack(
        [
            labels_segmentation[n_neutral_labels : n_neutral_labels + n_sided_labels],
            labels_segmentation[n_neutral_labels + n_sided_labels :],
        ]
    )
    lr_corresp_unique, lr_corresp_indices = np.unique(lr_corresp[0, :], return_index=True)
    lr_corresp_unique = np.stack([lr_corresp_unique, lr_corresp[1, lr_corresp_indices]])
    lr_corresp_unique = (
        lr_corresp_unique[:, 1:] if not np.all(lr_corresp_unique[:, 0]) else lr_corresp_unique
    )
    labels_segmentation, unique_idx = np.unique(labels_segmentation, return_index=True)
    lr_indices = np.zeros_like(lr_corresp_unique)
    for i in range(lr_corresp_unique.shape[0]):
        for j, lab in enumerate(lr_corresp_unique[i]):
            lr_indices[i, j] = np.where(labels_segmentation == lab)[0][0]
    flip_indices = np.zeros_like(labels_segmentation)
    for i in range(len(flip_indices)):
        if labels_segmentation[i] in neutral_labels:
            flip_indices[i] = i
        elif labels_segmentation[i] in left:
            flip_indices[i] = lr_indices[
                1, np.where(lr_corresp_unique[0, :] == labels_segmentation[i])[0][0]
            ]
        else:
            flip_indices[i] = lr_indices[
                0, np.where(lr_corresp_unique[1, :] == labels_segmentation[i])[0][0]
            ]
    return labels_segmentation, flip_indices, unique_idx


def get_mapping_lut(source, dest=None):
    """Lookup table ``lut[source[i]] = dest[i]`` (``dest`` defaults to ``0..len(source)-1``)."""
    source = np.asarray(source, dtype="int32").reshape(-1)
    dest = (
        np.arange(len(source), dtype="int32")
        if dest is None
        else np.asarray(dest, dtype="int32").reshape(-1)
    )
    lut = np.zeros(np.max(source) + 1, dtype="int32")
    for s, d in zip(source, dest):
        lut[s] = d
    return lut


class LabelTables:
    """Label lists, names and CSV column names, derived as in ``mri_synthseg.predict()``.

    Args:
        meta: label metadata (see :data:`SYNTHSEG_2_META`).
        robust: SynthSeg 2.0 robust mode (no left/right flipping).
        fast: ``--fast`` (no flipping); implied by ``robust``.
    """

    def __init__(self, meta: dict = SYNTHSEG_2_META, robust: bool = True, fast: bool = False):
        raw_seg = np.asarray(meta["labels_segmentation"], dtype="int32")
        if (not fast) and (not robust):
            labels_seg, flip_indices, unique_idx = get_flip_indices(
                raw_seg, int(meta["n_neutral_labels"])
            )
        else:
            labels_seg, unique_idx = np.unique(raw_seg, return_index=True)
            flip_indices = None
        self.labels_seg = labels_seg.astype("int64")
        self.flip_indices = flip_indices
        self.names_seg = np.asarray(meta["names_segmentation"])[unique_idx]
        self.topology_classes = np.asarray(meta["topology_classes"], dtype="int32")[unique_idx]
        self.n_groups = len(np.unique(np.asarray(meta["labels_denoiser"])))
        labels_parc, unique_i_parc = np.unique(
            np.asarray(meta["labels_parcellation"], dtype="int32"), return_index=True
        )
        self.labels_parc = labels_parc.astype("int64")
        names_parc = np.asarray(meta["names_parcellation"])[unique_i_parc][1:]
        self.labels_volumes = np.concatenate([labels_seg, labels_parc[1:]])
        self.names_volumes = np.concatenate([self.names_seg, names_parc])
        self.labels_volumes = np.concatenate(
            [self.labels_volumes, np.array([np.max(self.labels_volumes + 1)])]
        )
        self.names_volumes = np.concatenate([self.names_volumes, np.array(["total intracranial"])])
        self.labels_qc = np.asarray(meta["labels_qc"], dtype="int32")[unique_idx]
        self.names_qc = np.asarray(meta["names_qc"])[unique_idx]
        self.n_labels_qc = len(np.unique(self.labels_qc))
        # argmax index (over the segmentation channels) -> cortex mask value, and -> QC class
        self.idx_to_cortex = np.array(
            [1 if ll in (3, 42) else 0 for ll in labels_seg], dtype="int64"
        )
        self.idx_to_qc = get_mapping_lut(labels_seg, self.labels_qc)[labels_seg].astype("int64")

    @staticmethod
    def csv_header(labels, names, last_first=False):
        """Column names of ``mri_synthseg.write_csv`` (skip_first=True), without ``subject``."""
        labels, unique_idx = np.unique(labels, return_index=True)
        header = np.asarray(names)[unique_idx].tolist()[1:]
        if last_first:
            header = [header[-1]] + header[:-1]
        return header

    def volume_names(self, parc: bool = True) -> list[str]:
        """Names of the volumes returned by SynthSeg, in order (``total intracranial`` first)."""
        if parc:
            return self.csv_header(self.labels_volumes, self.names_volumes, last_first=True)
        labs = np.concatenate([self.labels_seg, [np.max(self.labels_seg + 1)]])
        names = np.concatenate([self.names_seg, ["total intracranial"]])
        return self.csv_header(labs, names, last_first=True)

    def qc_names(self) -> list[str]:
        """Names of the QC scores, in order."""
        return self.csv_header(self.labels_qc, self.names_qc)


# ------------------------------------------------------------------------------------------------
# Multi-label tumour masks
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TumourLabelConvention:
    """How a multi-label tumour mask encodes core, oedema and resection cavity.

    Attributes:
        core: labels forming the tumour core; ``None`` means every non-zero label.
        oedema: labels of peritumoral oedema / non-enhancing FLAIR abnormality (minus the core).
        cavity: resection-cavity labels.
        enhancing, necrotic: labels used for the enhancing / necrotic fractions of the core
            (both must be non-empty for those fractions to be reported).
        fill_core: fill enclosed holes of the core (necrotic centres of enhancing-only labels).
        datasets: public datasets known to use this convention (documentation only).
    """

    core: tuple[int, ...] | None
    oedema: tuple[int, ...] = ()
    cavity: tuple[int, ...] = ()
    enhancing: tuple[int, ...] = ()
    necrotic: tuple[int, ...] = ()
    fill_core: bool = False
    datasets: tuple[str, ...] = ()


TUMOUR_LABEL_CONVENTIONS: dict[str, TumourLabelConvention] = {
    # 1 necrotic / non-enhancing core, 2 oedema (SNFH), 3 enhancing; label 4 (if any) is ignored
    "brats": TumourLabelConvention(
        core=(1, 3),
        oedema=(2,),
        enhancing=(3,),
        necrotic=(1,),
        datasets=("BraTS-GLI2023", "BraTS-MEN2023", "BraTS-PED2023", "WAW-Glioma", "UCSF-ALPTDG"),
    ),
    # as "brats", plus 4 resection cavity (BraTS 2024 post-treatment glioma)
    "brats_cavity": TumourLabelConvention(
        core=(1, 3),
        oedema=(2,),
        cavity=(4,),
        enhancing=(3,),
        necrotic=(1,),
        datasets=("BraTS-GLI2024",),
    ),
    # 1 gross tumour volume
    "gtv": TumourLabelConvention(core=(1,), datasets=("BraTS-MEN-RT2024",)),
    # 1 necrosis, 2 enhancing, 3 oedema
    "necrosis_enhancing_oedema": TumourLabelConvention(
        core=(1, 2), oedema=(3,), enhancing=(2,), necrotic=(1,), datasets=("PROTEAS",)
    ),
    # 1 non-enhancing FLAIR abnormality, 2 enhancing; core = enhancing with holes filled
    "flair_enhancing": TumourLabelConvention(
        core=(2,), oedema=(1,), fill_core=True, datasets=("MOTUM", "LUMIERE")
    ),
    # enhancing lesions only (any non-zero label); core = holes filled
    "enhancing_only": TumourLabelConvention(core=None, fill_core=True, datasets=("UCSF-BMSR",)),
}
"""Registry of tumour-label conventions, checked against sequence intensities (enhancing brightest
on T1c, oedema brightest on FLAIR, cavity CSF-like). Where only an enhancing label exists, the
"oedema" of ``flair_enhancing`` is the whole non-enhancing FLAIR abnormality."""


def get_tumour_convention(convention: str | TumourLabelConvention) -> TumourLabelConvention:
    """Return a convention by registry key, or pass a :class:`TumourLabelConvention` through."""
    if isinstance(convention, TumourLabelConvention):
        return convention
    try:
        return TUMOUR_LABEL_CONVENTIONS[convention]
    except KeyError:
        raise KeyError(
            f"unknown tumour label convention {convention!r}; "
            f"known: {sorted(TUMOUR_LABEL_CONVENTIONS)}"
        ) from None


def tumour_convention_for_dataset(dataset: str) -> str:
    """Registry key of the convention whose ``datasets`` lists ``dataset``."""
    for key, conv in TUMOUR_LABEL_CONVENTIONS.items():
        if dataset in conv.datasets:
            return key
    raise KeyError(f"no tumour label convention registered for {dataset!r}")


def split_tumour_labels(labels, convention: str | TumourLabelConvention) -> dict[str, np.ndarray]:
    """Split a multi-label tumour mask into boolean ``core``, ``oedema`` and ``cavity`` masks.

    Labels are rounded to integers (NaN -> 0); trailing axes beyond three are reduced by taking
    index 0. Empty components are omitted from the result.
    """
    from scipy import ndimage

    conv = get_tumour_convention(convention)
    lab = np.asarray(labels.detach().cpu().numpy() if hasattr(labels, "detach") else labels)
    while lab.ndim > 3:
        lab = lab[..., 0]
    lab = np.rint(np.nan_to_num(lab)).astype(np.int32)
    core = lab > 0 if conv.core is None else np.isin(lab, conv.core)
    if conv.fill_core:
        core = ndimage.binary_fill_holes(core)
    out = {"core": core, "oedema": np.isin(lab, conv.oedema) & ~core}
    if conv.cavity:
        out["cavity"] = np.isin(lab, conv.cavity)
    return {k: v for k, v in out.items() if v.any()}
