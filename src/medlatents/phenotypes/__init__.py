"""Brain phenotypes measured from images, for causal metadata models and counterfactual checks.

- :mod:`~medlatents.phenotypes.synthseg`: PyTorch SynthSeg 2.0 (Billot et al., PNAS 2023),
  weights converted from your own FreeSurfer install (never shipped or downloaded).
- :mod:`~medlatents.phenotypes.volumes`: markers from regional volumes (BPF, hippocampal
  occupancy, lobar fractions, asymmetries, ...).
- :mod:`~medlatents.phenotypes.shape`: mid-sagittal plane, midline shift, Evans index, DESH,
  callosal angle, bicaudate ratio and lesion-relative markers from a label map + affine.
- :mod:`~medlatents.phenotypes.pose`: slice direction, spacing and field of view from an
  affine, and the head's position and tilt inside the field of view from a label map.
- :mod:`~medlatents.phenotypes.labels`: SynthSeg label tables and tumour-label conventions.
"""

from .io import load_image, load_label_map, read_volumes_csv, save_label_map
from .labels import (
    SYNTHSEG_2_META,
    TUMOUR_LABEL_CONVENTIONS,
    LabelTables,
    TumourLabelConvention,
    get_tumour_convention,
    split_tumour_labels,
    tumour_convention_for_dataset,
)
from .pose import (
    PLANES,
    GridGeometry,
    HeadPose,
    affine_from_pose,
    canonical_orientation,
    fit_head_pose,
    grid_geometry,
    head_template,
    pose_in_grid,
    structure_centroids,
)
from .shape import (
    LESION_MARKER_KEYS,
    SHAPE_MARKER_KEYS,
    fit_midsagittal_plane,
    lesion_composition,
    shape_markers,
)
from .synthseg import (
    QCNet,
    SynthSeg,
    SynthSegResult,
    UNet,
    build_synthseg_networks,
    convert_synthseg_weights,
    preprocess_image,
)
from .volumes import LOBES, asymmetry_index, regional_log_volumes, volume_markers

__all__ = [
    # SynthSeg
    "SynthSeg",
    "SynthSegResult",
    "UNet",
    "QCNet",
    "build_synthseg_networks",
    "convert_synthseg_weights",
    "preprocess_image",
    # labels
    "SYNTHSEG_2_META",
    "LabelTables",
    "TUMOUR_LABEL_CONVENTIONS",
    "TumourLabelConvention",
    "get_tumour_convention",
    "tumour_convention_for_dataset",
    "split_tumour_labels",
    # scan geometry and head pose
    "PLANES",
    "GridGeometry",
    "HeadPose",
    "affine_from_pose",
    "canonical_orientation",
    "fit_head_pose",
    "grid_geometry",
    "head_template",
    "pose_in_grid",
    "structure_centroids",
    # volume markers
    "LOBES",
    "asymmetry_index",
    "volume_markers",
    "regional_log_volumes",
    # shape markers
    "SHAPE_MARKER_KEYS",
    "LESION_MARKER_KEYS",
    "fit_midsagittal_plane",
    "shape_markers",
    "lesion_composition",
    # I/O
    "load_image",
    "load_label_map",
    "save_label_map",
    "read_volumes_csv",
]
