"""PyTorch port of SynthSeg 2.0 inference (Billot et al., PNAS 2023), as in FreeSurfer 8.1.

Reproduces ``mri_synthseg --robust --parc --vol --qc`` (and, with ``mode="standard"``, the
non-robust path with test-time flipping and per-topological-class connected components) without
TensorFlow. Function and layer names follow ``$FREESURFER_HOME/python/scripts/mri_synthseg`` so the
two can be read side by side.

Weights are not shipped or downloaded. :func:`convert_synthseg_weights` reads the Keras ``.h5``
files of your own FreeSurfer installation and writes a ``.pt`` checkpoint; the FreeSurfer licence
applies to those weights and to the converted file.

Pipeline (robust mode):
  1. resample to 1 mm if any voxel size is outside [0.95, 1.05] (Gaussian pre-blur, sigma
     0.25/factor on downsampled axes, then trilinear), reorient to RAS by axis swaps/flips, rescale
     intensities to [0, 1] with the 0.5/99.5 percentiles, zero-pad (centred) to a multiple of 32
     and at least 128 per axis.
  2. U-Net (24 features, 3^3 kernels, 5 groups) -> argmax -> one-hot -> denoiser U-Net (16
     features, 5^3 kernels, no skips at the two finest levels) -> argmax -> one-hot, with the image
     -> U-Net 2 (33 labels).
  3. parcellation U-Net on [image, one-hot cortex mask] -> softmax (the Gaussian blur of
     mri_synthseg is dropped when QC is on, as in FreeSurfer).
  4. QC: label map cropped/padded to 224^3 around the brain, mapped to 9 classes, residual conv
     encoder -> 2 convs -> spatial mean.
  5. postprocessing: largest connected component of sum(non-background posteriors) > 0.25, zero
     non-background posteriors <= 0.2, renormalise, argmax; cortex voxels get the parcel label.
     Volumes are posterior sums times the voxel volume (mm^3), parcels rescaled per hemisphere to
     the cortex volume; by default the float32 numpy reduction of mri_synthseg is reproduced.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import LabelTables

# ================================================================================================
#                                Preprocessing (numpy / scipy)
# ================================================================================================


def find_closest_number_divisible_by_m(n, m, answer_type="lower"):
    if n % m == 0:
        return n
    q = int(n / m)
    lower, higher = q * m, (q + 1) * m
    if answer_type == "lower":
        return lower
    if answer_type == "higher":
        return higher
    return lower if (n - lower) < (higher - n) else higher


def get_dims(shape, max_channels=10):
    """``(n_dims, n_channels)`` of an array shape, as in SynthSeg (trailing axis <= 10 = channels)."""
    if shape[-1] <= max_channels:
        return len(shape) - 1, shape[-1]
    return len(shape), 1


def get_ras_axes(aff, n_dims=3):
    aff_inverted = np.linalg.inv(aff)
    img_ras_axes = np.argmax(np.absolute(aff_inverted[0:n_dims, 0:n_dims]), axis=0)
    for i in range(n_dims):
        if i not in img_ras_axes:
            unique, counts = np.unique(img_ras_axes, return_counts=True)
            incorrect_value = unique[np.argmax(counts)]
            img_ras_axes[np.where(img_ras_axes == incorrect_value)[0][-1]] = i
    return img_ras_axes


def align_volume_to_ref(volume, aff, aff_ref=None, n_dims=3):
    """Reorder/flip ``volume`` axes from the orientation of ``aff`` to that of ``aff_ref`` (default RAS)."""
    new_volume = volume
    aff_flo = aff.copy()
    if aff_ref is None:
        aff_ref = np.eye(4)
    ras_axes_ref = get_ras_axes(aff_ref, n_dims=n_dims)
    ras_axes_flo = get_ras_axes(aff_flo, n_dims=n_dims)
    aff_flo[:, ras_axes_ref] = aff_flo[:, ras_axes_flo]
    for i in range(n_dims):
        if ras_axes_flo[i] != ras_axes_ref[i]:
            new_volume = np.swapaxes(new_volume, ras_axes_flo[i], ras_axes_ref[i])
            j = int(np.where(ras_axes_flo == ras_axes_ref[i])[0][0])
            ras_axes_flo[j], ras_axes_flo[i] = ras_axes_flo[i], ras_axes_flo[j]
    dot_products = np.sum(aff_flo[:3, :3] * aff_ref[:3, :3], axis=0)
    for i in range(n_dims):
        if dot_products[i] < 0:
            new_volume = np.flip(new_volume, axis=i)
            aff_flo[:, i] = -aff_flo[:, i]
            aff_flo[:3, 3] = aff_flo[:3, 3] - aff_flo[:3, i] * (new_volume.shape[i] - 1)
    return new_volume


def _linear_interp_axis(vol, coords, axis):
    """1-D linear interpolation along ``axis`` at clipped float coordinates.

    Three passes reproduce scipy's ``RegularGridInterpolator(method='linear')`` used by
    mri_synthseg (up to float64 rounding) at a fraction of the cost.
    """
    n = vol.shape[axis]
    if n == 1:
        return np.take(vol, np.zeros(len(coords), dtype=np.int64), axis=axis)
    i0 = np.floor(coords).astype(np.int64)
    i0 = np.clip(i0, 0, n - 2)
    w = coords - i0
    shape = [1] * vol.ndim
    shape[axis] = -1
    w = w.reshape(shape)
    v0 = np.take(vol, i0, axis=axis)
    v1 = np.take(vol, i0 + 1, axis=axis)
    return v0 * (1.0 - w) + v1 * w


def resample_volume(volume, aff, new_vox_size):
    """Port of ``mri_synthseg.resample_volume`` (linear, with anti-aliasing blur)."""
    from scipy.ndimage import gaussian_filter

    pixdim = np.sqrt(np.sum(aff * aff, axis=0))[:-1]
    new_vox_size = np.array(new_vox_size)
    factor = pixdim / new_vox_size
    sigmas = 0.25 / factor
    sigmas[factor > 1] = 0  # don't blur if upsampling
    volume_filt = gaussian_filter(volume, sigmas)

    start = -(factor - 1) / (2 * factor)
    step = 1.0 / factor
    stop = start + step * np.ceil(volume_filt.shape * factor)
    out = volume_filt
    for ax in range(3):
        xi = np.arange(start=start[ax], stop=stop[ax], step=step[ax])
        xi[xi < 0] = 0
        xi[xi > (volume_filt.shape[ax] - 1)] = volume_filt.shape[ax] - 1
        out = _linear_interp_axis(out, xi, ax)

    aff2 = aff.copy()
    for c in range(3):
        aff2[:-1, c] = aff2[:-1, c] / factor[c]
    aff2[:-1, -1] = aff2[:-1, -1] - np.matmul(aff2[:-1, :-1], 0.5 * (factor - 1))
    return out, aff2


def rescale_volume(volume, new_min=0, new_max=1, min_percentile=0.5, max_percentile=99.5):
    intensities = volume.flatten()
    robust_min = (
        np.min(intensities) if min_percentile == 0 else np.percentile(intensities, min_percentile)
    )
    robust_max = (
        np.max(intensities) if max_percentile == 100 else np.percentile(intensities, max_percentile)
    )
    new_volume = np.clip(volume, robust_min, robust_max)
    if robust_min != robust_max:
        return new_min + (new_volume - robust_min) / (robust_max - robust_min) * (new_max - new_min)
    return np.zeros_like(new_volume)


def pad_volume(volume, padding_shape):
    vol_shape = volume.shape
    n_dims = 3
    padding_shape = [int(p) for p in padding_shape]
    if np.any(np.array(padding_shape, dtype="int32") > np.array(vol_shape[:n_dims], dtype="int32")):
        min_margins = np.maximum(
            np.int32(np.floor((np.array(padding_shape) - np.array(vol_shape)[:n_dims]) / 2)), 0
        )
        max_margins = np.maximum(
            np.int32(np.ceil((np.array(padding_shape) - np.array(vol_shape)[:n_dims]) / 2)), 0
        )
        pad_idx = np.concatenate([min_margins, min_margins + np.array(vol_shape[:n_dims])])
        pad_margins = tuple([(min_margins[i], max_margins[i]) for i in range(n_dims)])
        volume = np.pad(volume, pad_margins, mode="constant", constant_values=0)
    else:
        pad_idx = np.concatenate([np.array([0] * n_dims), np.array(vol_shape[:n_dims])])
    return volume, pad_idx


@dataclass
class Preprocessed:
    """Network input and what postprocessing needs to map back to the input grid."""

    image: np.ndarray  # padded, normalised, RAS-ordered (X, Y, Z) float32
    affine: np.ndarray  # affine of the (possibly resampled) grid, in the input's axis order
    voxel_sizes: np.ndarray  # resolution used for volumes (1 mm after resampling)
    shape: list  # RAS-ordered shape before padding
    pad_idx: np.ndarray


def _to_numpy(x, dtype=None):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def preprocess_image(image, affine, voxel_sizes=None, n_levels=5, min_pad=128) -> Preprocessed:
    """Port of ``mri_synthseg.preprocess`` (no crop/autocrop/CT).

    Args:
        image: ``(X, Y, Z)`` or ``(X, Y, Z, C)`` intensities (numpy or torch); channels are averaged.
        affine: 4 x 4 voxel-to-world affine.
        voxel_sizes: resolution deciding whether to resample. mri_synthseg uses the header pixdim
            (see :func:`~medlatents.phenotypes.io.load_image`); defaults to the affine column norms.
    """
    im = np.squeeze(_to_numpy(image, np.float64))
    aff = _to_numpy(affine, np.float64).copy()
    n_dims, n_channels = get_dims(list(im.shape))
    im_res = (
        np.sqrt((aff[:3, :3] ** 2).sum(0))
        if voxel_sizes is None
        else np.asarray(_to_numpy(voxel_sizes), dtype=np.float64)
    )
    if n_dims < 3:
        raise ValueError(f"input should have 3 dimensions, had {n_dims}")
    elif n_dims == 4 and n_channels == 1:
        n_dims = 3
        im = im[..., 0]
    elif n_dims > 3:
        raise ValueError(f"input should have 3 dimensions, had {n_dims}")
    elif n_channels > 1:
        im = np.mean(im, axis=-1)

    if np.any((im_res > 1.05) | (im_res < 0.95)):
        im_res = np.array([1.0] * 3)
        im, aff = resample_volume(im, aff, im_res)

    im = align_volume_to_ref(im, aff, aff_ref=np.eye(4), n_dims=n_dims)
    shape = list(im.shape[:n_dims])
    im = rescale_volume(im, new_min=0, new_max=1, min_percentile=0.5, max_percentile=99.5)

    input_shape = im.shape[:n_dims]
    pad_shape = [find_closest_number_divisible_by_m(s, 2**n_levels, "higher") for s in input_shape]
    mp = [find_closest_number_divisible_by_m(s, 2**n_levels, "higher") for s in [min_pad] * n_dims]
    pad_shape = np.maximum(pad_shape, mp)
    im, pad_idx = pad_volume(im, pad_shape)
    return Preprocessed(
        np.ascontiguousarray(im, dtype=np.float32),
        aff,
        np.asarray(im_res, dtype=np.float64),
        shape,
        pad_idx,
    )


# ================================================================================================
#                                Networks
# ================================================================================================


def _bn(c):
    # keras BatchNormalization default epsilon is 1e-3
    return nn.BatchNorm3d(c, eps=1e-3, momentum=0.01)


class UNet(nn.Module):
    """neurite/SynthSeg U-Net with softmax output.

    Per level: [conv + ELU] x ``nb_conv_per_level``, BatchNorm, max-pool. Skips are taken from the
    last conv of each encoder level before its BatchNorm; the decoder concatenates [skip, upsampled].
    ``skip_n_concatenations`` drops the skips of the finest levels (the SynthSeg denoiser).
    """

    def __init__(
        self,
        in_ch,
        nb_features,
        nb_levels,
        conv_size,
        nb_labels,
        feat_mult=2,
        nb_conv_per_level=2,
        skip_n_concatenations=0,
    ):
        super().__init__()
        self.nb_levels = nb_levels
        self.ncpl = nb_conv_per_level
        self.skip_n = skip_n_concatenations
        pad = conv_size // 2
        layers = {}
        enc_feats = []
        last = in_ch
        for level in range(nb_levels):
            nf = int(np.round(nb_features * feat_mult**level))
            for c in range(nb_conv_per_level):
                layers[f"conv_downarm_{level}_{c}"] = nn.Conv3d(last, nf, conv_size, padding=pad)
                last = nf
            enc_feats.append(nf)
            layers[f"bn_down_{level}"] = _bn(nf)
        for level in range(nb_levels - 1):
            nf = int(np.round(nb_features * feat_mult ** (nb_levels - 2 - level)))
            cin = last
            if level < (nb_levels - skip_n_concatenations - 1):
                cin += enc_feats[nb_levels - 2 - level]
            for c in range(nb_conv_per_level):
                layers[f"conv_uparm_{nb_levels + level}_{c}"] = nn.Conv3d(
                    cin, nf, conv_size, padding=pad
                )
                cin = nf
            last = nf
            layers[f"bn_up_{level}"] = _bn(nf)
        layers["likelihood"] = nn.Conv3d(last, nb_labels, 1)
        self.layers = nn.ModuleDict(layers)

    def forward(self, x):
        L, L_ = self.nb_levels, self.layers
        needed = {L - 2 - lv for lv in range(L - 1) if lv < (L - self.skip_n - 1)}
        skips = {}
        for level in range(L):
            for c in range(self.ncpl):
                x = F.elu(L_[f"conv_downarm_{level}_{c}"](x))
            if level in needed:
                skips[level] = x
            x = L_[f"bn_down_{level}"](x)
            if level < L - 1:
                x = F.max_pool3d(x, 2)
        for level in range(L - 1):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            if level < (L - self.skip_n - 1):
                x = torch.cat([skips.pop(L - 2 - level), x], dim=1)
            for c in range(self.ncpl):
                x = F.elu(L_[f"conv_uparm_{L + level}_{c}"](x))
            x = L_[f"bn_up_{level}"](x)
        x = L_["likelihood"](x)
        return torch.softmax(x.float(), dim=1)


class QCNet(nn.Module):
    """SynthSeg QC regressor: residual conv encoder (ReLU), max-pool, two convs, spatial mean."""

    def __init__(self, n_labels_qc=9, nb_features=24, nb_levels=4, conv_size=5, feat_mult=2):
        super().__init__()
        self.nb_levels = nb_levels
        pad = conv_size // 2
        layers = {}
        last = n_labels_qc
        self.expand = []
        for level in range(nb_levels):
            nf = int(np.round(nb_features * feat_mult**level))
            layers[f"conv_downarm_{level}_0"] = nn.Conv3d(last, nf, conv_size, padding=pad)
            layers[f"conv_downarm_{level}_1"] = nn.Conv3d(nf, nf, conv_size, padding=pad)
            exp = last > 1 and nf > 1 and last != nf
            self.expand.append(exp)
            if exp:
                layers[f"expand_down_merge_{level}"] = nn.Conv3d(last, nf, conv_size, padding=pad)
            layers[f"bn_down_{level}"] = _bn(nf)
            last = nf
        layers["final_conv_0"] = nn.Conv3d(last, n_labels_qc, conv_size, padding=pad)
        layers["final_conv_1"] = nn.Conv3d(n_labels_qc, n_labels_qc, conv_size, padding=pad)
        self.layers = nn.ModuleDict(layers)

    def forward(self, x):
        L_ = self.layers
        for level in range(self.nb_levels):
            first = x
            x = F.relu(L_[f"conv_downarm_{level}_0"](x))
            x = L_[f"conv_downarm_{level}_1"](x)
            add = F.relu(L_[f"expand_down_merge_{level}"](first)) if self.expand[level] else first
            x = F.relu(add + x)
            x = L_[f"bn_down_{level}"](x)
            if level < self.nb_levels - 1:
                x = F.max_pool3d(x, 2)
        x = F.max_pool3d(x, 2, ceil_mode=True)  # keras MaxPool3D(padding='same')
        x = F.relu(L_["final_conv_0"](x))
        x = F.relu(L_["final_conv_1"](x))
        return x.float().mean(dim=(2, 3, 4))


def build_synthseg_networks(n_groups=5, n_seg=33, n_parc=69, n_qc=9) -> nn.ModuleDict:
    """All SynthSeg 2.0 networks (randomly initialised), keyed as in a converted checkpoint."""
    return nn.ModuleDict(
        {
            "unet": UNet(1, 24, 5, 3, n_groups),
            "l2l": UNet(n_groups, 16, 5, 5, n_groups, skip_n_concatenations=2),
            "unet2": UNet(1 + n_groups, 24, 5, 3, n_seg),
            "unet_std": UNet(1, 24, 5, 3, n_seg),
            "unet_parc": UNet(3, 24, 5, 3, n_parc),
            "qc": QCNet(n_qc),
        }
    )


# ================================================================================================
#                                Keras .h5 -> torch conversion
# ================================================================================================

# torch sub-network name -> (h5 file, keras layer prefix)
H5_SOURCES = {
    "unet": ("synthseg_robust_2.0.h5", "unet"),
    "l2l": ("synthseg_robust_2.0.h5", "l2l"),
    "unet2": ("synthseg_robust_2.0.h5", "unet2"),
    "unet_std": ("synthseg_2.0.h5", "unet"),
    "unet_parc": ("synthseg_parc_2.0.h5", "unet_parc"),
    "qc": ("synthseg_qc_2.0.h5", "qc"),
}


def _h5_layer_weights(h5, layer):
    g = h5["model_weights"][layer] if "model_weights" in h5 else h5[layer]
    out = {}

    def visit(name, obj):
        if hasattr(obj, "shape"):
            out[name.split("/")[-1].split(":")[0]] = np.array(obj)

    g.visititems(visit)
    return out


def keras_to_torch_state_dict(net: nn.Module, layer_weights, prefix: str) -> dict:
    """State dict for ``net`` (a :class:`UNet` or :class:`QCNet`) from Keras layer weights.

    Args:
        layer_weights: callable ``name -> {"kernel", "bias"}`` (conv) or ``{"gamma", "beta",
            "moving_mean", "moving_variance"}`` (BatchNorm), Keras layouts.
        prefix: Keras layer-name prefix (layers are named ``f"{prefix}_{key}"``).
    """
    sd = {}
    for key, mod in net.layers.items():
        w = layer_weights(f"{prefix}_{key}")
        if isinstance(mod, nn.Conv3d):
            k = torch.from_numpy(w["kernel"]).permute(4, 3, 0, 1, 2).contiguous()
            if k.shape != mod.weight.shape:
                raise ValueError(
                    f"{prefix}_{key}: kernel {tuple(k.shape)} != {tuple(mod.weight.shape)}"
                )
            sd[f"layers.{key}.weight"] = k
            sd[f"layers.{key}.bias"] = torch.from_numpy(w["bias"])
        else:
            sd[f"layers.{key}.weight"] = torch.from_numpy(w["gamma"])
            sd[f"layers.{key}.bias"] = torch.from_numpy(w["beta"])
            sd[f"layers.{key}.running_mean"] = torch.from_numpy(w["moving_mean"])
            sd[f"layers.{key}.running_var"] = torch.from_numpy(w["moving_variance"])
            sd[f"layers.{key}.num_batches_tracked"] = torch.tensor(0)
    net.load_state_dict(sd, strict=True)
    return sd


def convert_synthseg_weights(
    freesurfer_models_dir: str | os.PathLike, out_path: str | os.PathLike
) -> Path:
    """Convert the SynthSeg 2.0 Keras weights of a local FreeSurfer install to one ``.pt`` file.

    medlatents does not ship or download SynthSeg weights: they come from your own FreeSurfer
    installation (``$FREESURFER_HOME/models``, tested with 8.1.0) and remain under the FreeSurfer
    licence, which also covers the converted file. Needs ``h5py``; TensorFlow is never imported.

    Args:
        freesurfer_models_dir: directory holding ``synthseg_{robust_,parc_,qc_,}2.0.h5`` and the
            ``synthseg_*`` label ``.npy`` files.
        out_path: output ``.pt`` path (``{"state_dicts": {...}, "meta": {...}}``).
    """
    try:
        import h5py
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("convert_synthseg_weights needs h5py: pip install h5py") from e

    models = Path(freesurfer_models_dir)
    nets = build_synthseg_networks()
    state = {}
    for net_name, (fname, prefix) in H5_SOURCES.items():
        with h5py.File(models / fname, "r") as h5:
            state[net_name] = keras_to_torch_state_dict(
                nets[net_name], lambda layer: _h5_layer_weights(h5, layer), prefix
            )

    def ld(name):
        return np.load(models / name)

    meta = {
        "labels_segmentation": ld("synthseg_segmentation_labels_2.0.npy").astype(int).tolist(),
        "labels_denoiser": ld("synthseg_denoiser_labels_2.0.npy").astype(int).tolist(),
        "labels_parcellation": ld("synthseg_parcellation_labels.npy").astype(int).tolist(),
        "labels_qc": ld("synthseg_qc_labels_2.0.npy").astype(int).tolist(),
        "names_segmentation": [str(s) for s in ld("synthseg_segmentation_names_2.0.npy")],
        "names_parcellation": [str(s) for s in ld("synthseg_parcellation_names.npy")],
        "names_qc": [str(s) for s in ld("synthseg_qc_names_2.0.npy")],
        "topology_classes": ld("synthseg_topological_classes_2.0.npy").astype(int).tolist(),
        "n_neutral_labels": 19,
        "source": "FreeSurfer models: " + ", ".join(sorted({v[0] for v in H5_SOURCES.values()})),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dicts": state, "meta": meta}, out_path)
    return out_path


# ================================================================================================
#                                Inference
# ================================================================================================


def _one_hot(idx, n, dtype):
    """idx: (1, X, Y, Z) int64 -> (1, n, X, Y, Z) one-hot."""
    out = torch.zeros((idx.shape[0], n) + tuple(idx.shape[1:]), dtype=dtype, device=idx.device)
    return out.scatter_(1, idx.unsqueeze(1), 1)


def gaussian_kernel_05(device):
    """``mri_synthseg.gaussian_kernel(sigma=0.5, separable=False)``: 3 x 3 x 3."""
    sigma = 0.5
    ws = int(np.int32(np.ceil(2.5 * sigma) / 2) * 2 + 1)
    loc = np.arange(ws, dtype=np.float64) - (ws - 1) / 2
    d = np.stack(np.meshgrid(loc, loc, loc, indexing="ij"), -1)
    k = np.exp(np.sum(-(d**2) / (2 * sigma**2) - np.log(np.sqrt(2 * np.pi) * sigma), -1))
    k /= k.sum()
    return torch.from_numpy(k.astype(np.float32)).to(device)


def gaussian_blur_(x, kernel, chunk=8):
    """In-place per-channel 'SAME' (zero-padded) 3-D blur of x: (1, C, X, Y, Z)."""
    C = x.shape[1]
    w = kernel.to(x.dtype)[None, None]
    for c0 in range(0, C, chunk):
        c1 = min(C, c0 + chunk)
        xs = x[:, c0:c1]
        ys = F.conv3d(
            xs, w.expand(c1 - c0, 1, *w.shape[2:]), padding=w.shape[-1] // 2, groups=c1 - c0
        )
        x[:, c0:c1] = ys
    return x


def make_shape(x, shape, target=224):
    """Port of ``mri_synthseg.MakeShape`` on an argmax index map ``x`` (X, Y, Z) int64.

    As in FreeSurfer, the brain bounding box excludes index 0 and index 24 (an argmax *index*,
    not the CSF label), then is grown/cropped to ``target`` per axis around its centre.
    """
    shape = np.asarray(shape, dtype=np.int64)
    tgt = np.array([target] * 3, dtype=np.int64)
    mask = (x != 0) & (x != 24)
    if not bool(mask.any()):
        min_idx = np.zeros(3, dtype=np.int64)
        max_idx = np.minimum(shape, tgt)
    else:
        mins, maxs = [], []
        for ax in range(3):
            other = tuple(a for a in range(3) if a != ax)
            nz = torch.nonzero(mask.any(dim=other)).flatten()
            mins.append(int(nz.min()))
            maxs.append(int(nz.max()))
        min_idx = np.maximum(np.array(mins), 0)
        max_idx = np.minimum(np.array(maxs) + 1, shape)
    inter = max_idx - min_idx
    min_idx = min_idx - np.ceil((tgt - inter) / 2).astype(np.int64)
    max_idx = max_idx + np.floor((tgt - inter) / 2).astype(np.int64)
    tmin = np.maximum(min_idx, 0)
    tmax = np.minimum(max_idx, shape)
    size = np.minimum(tmax - tmin, shape)
    x = x[tmin[0] : tmin[0] + size[0], tmin[1] : tmin[1] + size[1], tmin[2] : tmin[2] + size[2]]
    min_pad = np.abs(np.minimum(min_idx, 0))
    max_pad = np.maximum(max_idx - shape, 0)
    if np.any(min_pad > 0) or np.any(max_pad > 0):
        x = F.pad(
            x,
            (
                int(min_pad[2]),
                int(max_pad[2]),
                int(min_pad[1]),
                int(max_pad[1]),
                int(min_pad[0]),
                int(max_pad[0]),
            ),
            value=0,
        )
    return x


def get_largest_connected_component(mask_np):
    from scipy.ndimage import label as scipy_label

    components, n_components = scipy_label(mask_np)
    if n_components > 0:
        return components == np.argmax(np.bincount(components.flat)[1:]) + 1
    return mask_np.copy()


@dataclass
class SynthSegResult:
    """Output of :meth:`SynthSeg.segment`.

    Attributes:
        labels: int32 label map on the 1 mm (or original, if already ~1 mm) grid, in the input's
            axis order, as written by mri_synthseg.
        affine: affine of ``labels``.
        volumes: region name -> volume in mm^3 (``"total intracranial"`` first).
        qc: QC class name -> score in [0, 1], or None.
    """

    labels: np.ndarray
    affine: np.ndarray
    volumes: dict[str, float]
    qc: dict[str, float] | None = None


class SynthSeg:
    """SynthSeg 2.0 inference (robust by default) from a converted checkpoint.

    Args:
        weights: path to a checkpoint written by :func:`convert_synthseg_weights`, or the loaded
            ``{"state_dicts", "meta"}`` dict.
        device: torch device.
        mode: ``"robust"`` (``mri_synthseg --robust``) or ``"standard"`` (test-time flipping).
        fast: standard mode only, ``mri_synthseg --fast``.
        parc, qc: run the cortical parcellation / QC networks.
        bf16: bfloat16 autocast for the networks.
        exact_volumes: sum posteriors in float64 instead of reproducing mri_synthseg's float32
            numpy reduction (which loses up to ~13% on parcel volumes).
        channels_last: use ``channels_last_3d`` memory format.
        qc_shape: QC crop size (224 in SynthSeg; only change it for testing).
        min_pad: minimum padded size per axis (128 in SynthSeg; only change it for testing).
    """

    def __init__(
        self,
        weights: str | os.PathLike | Mapping,
        device="cpu",
        mode="robust",
        fast=False,
        parc=True,
        qc=True,
        bf16=False,
        exact_volumes=False,
        channels_last=True,
        qc_shape=224,
        min_pad=128,
    ):
        if mode not in ("robust", "standard"):
            raise ValueError(f"mode must be 'robust' or 'standard', got {mode!r}")
        self.device = torch.device(device)
        self.mf = torch.channels_last_3d if channels_last else torch.contiguous_format
        self.exact_volumes = exact_volumes
        self.robust = mode == "robust"
        self.fast = True if self.robust else fast
        self.do_parc, self.do_qc, self.bf16 = parc, qc, bf16
        self.qc_shape = qc_shape
        self.min_pad = min_pad
        ckpt = (
            weights
            if isinstance(weights, Mapping)
            else torch.load(weights, map_location="cpu", weights_only=True)
        )
        self.tables = LabelTables(ckpt["meta"], robust=self.robust, fast=self.fast)
        t = self.tables
        nets = build_synthseg_networks(
            t.n_groups, len(t.labels_seg), len(t.labels_parc), t.n_labels_qc
        )
        names = ["unet", "l2l", "unet2"] if self.robust else ["unet_std"]
        names += (["unet_parc"] if parc else []) + (["qc"] if qc else [])
        self.nets = nn.ModuleDict({n: nets[n] for n in names})
        for n in names:
            self.nets[n].load_state_dict(ckpt["state_dicts"][n], strict=True)
        self.nets.eval().to(self.device, memory_format=self.mf)
        d = self.device
        self.labels_seg_t = torch.as_tensor(t.labels_seg, device=d)
        self.labels_parc_t = torch.as_tensor(t.labels_parc, device=d)
        self.idx_to_cortex_t = torch.as_tensor(t.idx_to_cortex, device=d)
        self.idx_to_qc_t = torch.as_tensor(t.idx_to_qc, device=d)
        self.flip_t = (
            None
            if t.flip_indices is None
            else torch.as_tensor(t.flip_indices.astype(np.int64), device=d)
        )
        self.blur_k = gaussian_kernel_05(d)
        self.cortex_cols = (np.where(t.labels_seg == 3)[0], np.where(t.labels_seg == 42)[0])

    @property
    def volume_names(self) -> list[str]:
        """Names of :attr:`SynthSegResult.volumes`, in order."""
        return self.tables.volume_names(parc=self.do_parc)

    @property
    def qc_names(self) -> list[str]:
        return self.tables.qc_names()

    def _net(self, name, x):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            return self.nets[name](x.contiguous(memory_format=self.mf)).float()

    @torch.inference_mode()
    def predict(self, image: np.ndarray):
        """Networks on a preprocessed image (padded, normalised, RAS (X, Y, Z) float32).

        Returns ``(seg posteriors (C, X, Y, Z), parc posteriors (P, X, Y, Z) or None, qc vector or
        None)`` on :attr:`device`, in padded RAS space.
        """
        img = torch.from_numpy(image).to(self.device)[None, None]
        if self.robust:
            g = self._net("unet", img).argmax(1)
            g = self._net("l2l", _one_hot(g, self.tables.n_groups, img.dtype)).argmax(1)
            x = torch.cat([img, _one_hot(g, self.tables.n_groups, img.dtype)], 1)
            del g
            post = self._net("unet2", x)
            del x
        else:
            raw = self._net("unet_std", img)
            if (
                self.flip_t is not None
            ):  # 'average_lr': mean of blurred prediction and blurred flipped one
                post = gaussian_blur_(raw, self.blur_k)
                pf = gaussian_blur_(self._net("unet_std", torch.flip(img, dims=[2])), self.blur_k)
                pf = torch.flip(pf, dims=[2])[:, self.flip_t]
                post = 0.5 * (post + pf)
                del pf
            else:  # --fast: the blurred output feeds the parcellation mask, but the exported layer is
                # 'unet_prediction' (unblurred) whenever --parc or --qc rebuild the outputs
                blurred = gaussian_blur_(raw.clone(), self.blur_k)
                post = raw if (self.do_parc or self.do_qc) else blurred
                parc_src = blurred
                qc_src = raw if self.do_parc else blurred
        seg_idx = post.argmax(1)  # (1, X, Y, Z)
        parc_idx = qc_idx = seg_idx
        if (not self.robust) and self.flip_t is None:
            parc_idx = parc_src.argmax(1)
            qc_idx = qc_src.argmax(1)
            del parc_src, qc_src, blurred
        parc = None
        if self.do_parc:
            m = self.idx_to_cortex_t[parc_idx]
            x = torch.cat([img, _one_hot(m, 2, img.dtype)], 1)
            del m
            parc = self._net("unet_parc", x)
            del x
            # mri_synthseg blurs the parcellation posteriors, but with --qc it re-exports the
            # unblurred 'unet_parc_prediction' layer: reproduce both cases
            if not self.do_qc:
                parc = gaussian_blur_(parc, self.blur_k)
            parc = parc[0]
        qc = None
        if self.do_qc:
            q = make_shape(qc_idx[0], image.shape, self.qc_shape)
            q = self.idx_to_qc_t[q][None]
            qc = self._net("qc", _one_hot(q, self.tables.n_labels_qc, img.dtype))[0]
        return post[0], parc, qc

    def _sum_posteriors(self, t, aff):
        """Per-channel sum of posteriors over all voxels, excluding channel 0.

        By default reproduces mri_synthseg's ``np.sum(x[..., 1:], axis=(0, 1, 2))`` on a
        channels-last float32 array (naive float32 accumulation, same layout, on the CPU);
        ``exact_volumes`` sums in float64 instead.
        """
        if self.exact_volumes:
            return t[1:].double().sum(dim=(1, 2, 3)).cpu().numpy()
        a = t.permute(1, 2, 3, 0).contiguous().cpu().numpy()
        if (
            aff is not None
        ):  # FS sums the seg posteriors after aligning them back to the input orientation
            a = align_volume_to_ref(a, np.eye(4), aff_ref=aff, n_dims=3)
        return np.sum(a[..., 1:], axis=(0, 1, 2))

    @torch.inference_mode()
    def postprocess(self, post, parc, pad_idx, shape, aff, im_res):
        """Port of ``mri_synthseg.postprocess`` (no crop).

        Returns ``(labels int32 in the input's axis order, volumes float64 rounded to 3 decimals)``.
        """
        p = pad_idx
        crop = (slice(None), slice(p[0], p[3]), slice(p[1], p[4]), slice(p[2], p[5]))
        if self.fast:
            post = post[crop]
        mask = (post[1:].sum(0) > 0.25).cpu().numpy()
        mask = torch.from_numpy(get_largest_connected_component(mask)).to(post.device)
        post[1:] *= mask
        if not self.fast:
            m = post > 0.25
            topo = self.tables.topology_classes
            for tc in np.unique(topo)[1:]:
                idx = np.where(topo == tc)[0]
                tmp = m[torch.as_tensor(idx, device=post.device)].any(0).cpu().numpy()
                tmp = torch.from_numpy(get_largest_connected_component(tmp)).to(post.device)
                for i in idx:
                    post[i] *= tmp
            del m
            post = post[crop]
        else:
            post[1:] *= post[1:] > 0.2
        post /= post.sum(0, keepdim=True)
        seg = self.labels_seg_t[post.argmax(0)]

        volumes = self._sum_posteriors(post, aff)
        left = np.sum(volumes[self.cortex_cols[0] - 1])
        right = np.sum(volumes[self.cortex_cols[1] - 1])
        volumes = np.concatenate([np.array([np.sum(volumes)]), volumes])
        if parc is not None:
            pp = parc[crop]
            cmask = (seg == 3) | (seg == 42)
            pp[0] = (~cmask).to(pp.dtype)
            pp /= pp.sum(0, keepdim=True)
            parc_lab = self.labels_parc_t[pp.argmax(0)]
            seg = torch.where(cmask, parc_lab, seg)
            vp = self._sum_posteriors(pp, None)
            h = int(len(vp) / 2)
            vl, vr = vp[:h], vp[h:]
            vl = vl / np.sum(vl) * left
            vr = vr / np.sum(vr) * right
            volumes = np.concatenate([volumes, vl, vr])
        volumes = np.around(volumes * np.prod(im_res), 3)
        seg = seg.to(torch.int32).cpu().numpy()
        if list(seg.shape) != list(shape):
            raise RuntimeError(f"cropped label map has shape {seg.shape}, expected {shape}")
        seg = align_volume_to_ref(seg, aff=np.eye(4), aff_ref=aff, n_dims=3)
        return np.ascontiguousarray(seg), volumes

    def segment(self, image, affine, voxel_sizes=None) -> SynthSegResult:
        """Segment one image: preprocessing, networks and postprocessing.

        Args:
            image: ``(X, Y, Z)`` intensities (numpy or torch), any orientation and resolution.
            affine: its 4 x 4 voxel-to-world affine.
            voxel_sizes: see :func:`preprocess_image` (pass the header pixdim to match mri_synthseg).
        """
        pre = preprocess_image(image, affine, voxel_sizes, min_pad=self.min_pad)
        post, parc, qc = self.predict(pre.image)
        labels, volumes = self.postprocess(
            post, parc, pre.pad_idx, pre.shape, pre.affine, pre.voxel_sizes
        )
        qc_out = None
        if qc is not None:
            q = np.around(np.clip(qc.cpu().numpy()[1:], 0, 1), 4)
            qc_out = dict(zip(self.qc_names, q.tolist()))
        return SynthSegResult(
            labels, pre.affine, dict(zip(self.volume_names, volumes.tolist())), qc_out
        )
