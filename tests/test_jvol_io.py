"""`.jvol` files load like the NIfTI they were written from."""

from __future__ import annotations

import numpy as np
import pytest
import torch

medrs = pytest.importorskip("medrs")
nib = pytest.importorskip("nibabel")

from medlatents.data.tokenized_datasets import _load_array  # noqa: E402
from medlatents.phenotypes import load_image  # noqa: E402


@pytest.fixture
def pair(tmp_path):
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 1000, size=(12, 10, 8)).astype(np.int16)
    affine = np.diag([1.2, 1.0, 3.0, 1.0])
    affine[:3, 3] = [-7.0, 4.0, 11.0]
    nii = tmp_path / "x.nii.gz"
    nib.save(nib.Nifti1Image(vol, affine), str(nii))
    jvol = tmp_path / "x.jvol"
    medrs.load(str(nii)).save(str(jvol))  # lossless
    return vol, affine, nii, jvol


def test_dataset_loader_reads_jvol(pair):
    vol, affine, nii, jvol = pair
    a, meta_a = _load_array(str(nii))
    b, meta_b = _load_array(str(jvol))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(b[0], torch.from_numpy(vol.astype(np.float32)))
    np.testing.assert_allclose(np.asarray(meta_b["affine"]), affine)


def test_phenotype_loader_reads_jvol(pair):
    vol, affine, nii, jvol = pair
    im_n, aff_n, res_n = load_image(nii)
    im_j, aff_j, res_j = load_image(jvol)
    np.testing.assert_array_equal(im_j, vol.astype(np.float64))
    np.testing.assert_array_equal(im_j, im_n)
    np.testing.assert_allclose(aff_j, aff_n)
    np.testing.assert_allclose(res_j, res_n)
