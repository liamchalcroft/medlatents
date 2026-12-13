"""File helpers for the phenotype functions (the functions themselves take arrays + affines)."""

from __future__ import annotations

import csv
import os

import numpy as np

from .synthseg import get_dims


def load_image(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an image as ``(float64 array, affine, voxel sizes)``, as ``mri_synthseg`` does.

    NIfTI/MGZ via nibabel (scaling applied, squeezed); voxel sizes from the header (``pixdim`` or
    ``delta``), not the affine. ``.jvol`` files are read with medrs.
    """
    path = os.fspath(path)
    if path.endswith(".jvol"):
        import medrs

        img = medrs.load(path)
        im = np.squeeze(np.asarray(img.to_numpy("float64"), dtype=np.float64))
        n_dims, _ = get_dims(list(im.shape))
        pixdim = np.asarray(img.header["pixdim"], dtype=np.float64)
        return im, np.asarray(img.affine, dtype=np.float64), pixdim[1 : n_dims + 1]
    import nibabel as nib

    x = nib.load(path)
    im = np.squeeze(x.get_fdata())
    n_dims, _ = get_dims(list(im.shape))
    if ".nii" in path:
        res = np.array(x.header["pixdim"][1 : n_dims + 1])
    elif ".mgz" in path:
        res = np.array(x.header["delta"])
    else:
        res = np.array([1.0] * n_dims)
    return im, x.affine, res


def load_label_map(path: str | os.PathLike) -> tuple[np.ndarray, np.ndarray]:
    """Load a label map (or lesion mask) as ``(raw-dtype array, affine)`` without scaling."""
    import nibabel as nib

    img = nib.load(os.fspath(path))
    return np.asarray(img.dataobj), img.affine


def save_label_map(labels: np.ndarray, affine: np.ndarray, path: str | os.PathLike) -> None:
    """Write an int32 label map as NIfTI (as mri_synthseg does)."""
    import nibabel as nib

    img = nib.Nifti1Image(np.asarray(labels).astype(np.int32), np.asarray(affine))
    img.set_data_dtype(np.int32)
    nib.save(img, os.fspath(path))


def read_volumes_csv(path: str | os.PathLike) -> dict[str, dict[str, float]]:
    """Read a SynthSeg volumes CSV (first column = subject id) into ``{id: {region: mm^3}}``."""
    out = {}
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        h = next(r)
        for row in r:
            out[row[0]] = dict(zip(h[1:], map(float, row[1:])))
    return out
