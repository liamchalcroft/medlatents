"""Tests for evaluation metrics."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy import linalg

from medlatents.evaluation import (
    bootstrap_fid_noise_floor,
    bootstrap_fid_real_vs_gen,
    calculate_fid,
    calculate_nll,
    calculate_precision_recall,
    calculate_psnr,
    calculate_ssim,
    cosine_distance_matrix,
    decompose_balanced_three_factor,
    fid_from_features,
    mean_ranks_by_factor,
    memorization_metrics,
    memorization_pairs,
)
from medlatents.evaluation.factorial import FactorialCell
from medlatents.evaluation.memorization import _nearest_neighbors
from medlatents.evaluation.reconstruction import _create_window


def _reference_fid(a: np.ndarray, b: np.ndarray) -> float:
    """pytorch-fid's formula with scipy.linalg.sqrtm."""
    mu_a, mu_b = a.mean(0), b.mean(0)
    s_a, s_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s_a @ s_b).real
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(s_a + s_b - 2 * covmean))


def _brute_force_ssim(a: np.ndarray, b: np.ndarray, win: int = 11, sigma: float = 1.5) -> float:
    """SSIM over every fully-contained Gaussian window, straight from Wang et al. 2004."""
    x = np.arange(win) - win // 2
    g = np.exp(-(x**2) / (2 * sigma**2))
    g /= g.sum()
    w = np.outer(g, g)
    c1, c2 = 0.01**2, 0.03**2
    vals = []
    for i in range(a.shape[0] - win + 1):
        for j in range(a.shape[1] - win + 1):
            pa, pb = a[i : i + win, j : j + win], b[i : i + win, j : j + win]
            ma, mb = (w * pa).sum(), (w * pb).sum()
            va = (w * pa * pa).sum() - ma**2
            vb = (w * pb * pb).sum() - mb**2
            cab = (w * pa * pb).sum() - ma * mb
            vals.append(
                (2 * ma * mb + c1) * (2 * cab + c2) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
            )
    return float(np.mean(vals))


class TestPSNR:
    def test_identical_images_infinite(self):
        img = torch.rand(2, 1, 32, 32)
        assert calculate_psnr(img, img) == float("inf")

    def test_known_value(self):
        ref = torch.zeros(1, 1, 8, 8)
        pred = torch.full_like(ref, 0.1)  # MSE = 0.01
        assert calculate_psnr(ref, pred, data_range=1.0) == pytest.approx(20.0, abs=1e-4)

    def test_increases_with_similarity(self):
        real = torch.rand(2, 1, 32, 32)
        small = real + 0.01 * torch.randn_like(real)
        large = real + 0.1 * torch.randn_like(real)
        assert calculate_psnr(real, small) > calculate_psnr(real, large)

    def test_prediction_outlier_cannot_raise_psnr(self):
        """Regression: data_range used to include the prediction's range, so a
        single out-of-range predicted pixel widened it and raised PSNR."""
        torch.manual_seed(0)
        ref = torch.rand(2, 1, 32, 32)
        pred = (ref + 0.1 * torch.randn_like(ref)).clamp(0, 1)
        worse = pred.clone()
        worse[0, 0, 0, 0] = 5.0
        assert calculate_psnr(ref, worse) < calculate_psnr(ref, pred)


class TestSSIM:
    def test_identical_images(self):
        img = torch.rand(2, 1, 32, 32)
        assert calculate_ssim(img, img) == pytest.approx(1.0, abs=1e-5)

    def test_matches_definition_on_valid_windows(self):
        """Regression: zero padding used to bias the border windows."""
        torch.manual_seed(0)
        a = torch.rand(1, 1, 20, 20, dtype=torch.float64)
        b = (a + 0.2 * torch.randn_like(a)).clamp(0, 1)
        expected = _brute_force_ssim(a[0, 0].numpy(), b[0, 0].numpy())
        assert calculate_ssim(a, b, data_range=1.0) == pytest.approx(expected, abs=1e-5)

    def test_anticorrelated_images_negative(self):
        """Regression: SSIM was clamped to [0, 1], hiding anti-correlation."""
        a = torch.rand(2, 1, 32, 32)
        assert calculate_ssim(a, 1 - a, data_range=1.0) < -0.5

    def test_increases_with_similarity(self):
        real = torch.rand(2, 1, 32, 32)
        small = (real + 0.01 * torch.randn_like(real)).clamp(0, 1)
        large = (real + 0.2 * torch.randn_like(real)).clamp(0, 1)
        assert calculate_ssim(real, small) > calculate_ssim(real, large)

    def test_multichannel_averages_channels(self):
        torch.manual_seed(0)
        real = torch.rand(1, 2, 24, 24)
        recon = (real + 0.05 * torch.randn_like(real)).clamp(0, 1)
        per_channel = [
            calculate_ssim(real[:, c : c + 1], recon[:, c : c + 1], data_range=1.0)
            for c in range(2)
        ]
        assert calculate_ssim(real, recon, data_range=1.0) == pytest.approx(
            np.mean(per_channel), abs=1e-6
        )

    def test_window_normalised_per_channel(self):
        window = _create_window(window_size=11, channel=3)
        assert window.shape == (3, 1, 11, 11)
        torch.testing.assert_close(window.sum(dim=(1, 2, 3)), torch.ones(3))


class TestFID:
    def test_matches_scipy_sqrtm_reference(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(500, 8))
        b = rng.normal(loc=0.3, scale=1.5, size=(400, 8))
        assert fid_from_features(a, b, ridge=0.0) == pytest.approx(_reference_fid(a, b), rel=1e-6)

    def test_torch_front_end_agrees(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=(300, 6)).astype(np.float32)
        b = rng.normal(loc=1.0, size=(300, 6)).astype(np.float32)
        assert calculate_fid(torch.from_numpy(a), torch.from_numpy(b)) == pytest.approx(
            fid_from_features(a.astype(np.float64), b.astype(np.float64)), rel=1e-6
        )

    def test_identical_sets_zero(self):
        a = np.random.default_rng(2).normal(size=(200, 5))
        assert fid_from_features(a, a) == pytest.approx(0.0, abs=1e-8)

    def test_rejects_dim_mismatch(self):
        with pytest.raises(ValueError):
            fid_from_features(np.zeros((10, 3)), np.zeros((10, 4)))


class TestBootstrapFID:
    def test_real_vs_gen_is_seeded_and_reports_point(self):
        rng = np.random.default_rng(0)
        real = rng.normal(size=(300, 4))
        gen = rng.normal(loc=0.5, size=(300, 4))
        a = bootstrap_fid_real_vs_gen(real, gen, B=20, seed=3)
        b = bootstrap_fid_real_vs_gen(real, gen, B=20, seed=3)
        assert a["mean"] == b["mean"]
        assert a["point"] == pytest.approx(fid_from_features(real, gen))
        assert a["p2.5"] <= a["mean"] <= a["p97.5"]

    def test_noise_floor_skips_sizes_without_two_disjoint_halves(self):
        feats = np.random.default_rng(0).normal(size=(100, 3))
        out = bootstrap_fid_noise_floor(feats, n_per_half=[20, 60], B=5)
        assert set(out) == {"20"}
        assert out["20"]["n_per_half"] == 20 and out["20"]["B"] == 5


class TestPrecisionRecall:
    def test_same_distribution_full_coverage(self):
        x = torch.randn(64, 4)
        precision, recall = calculate_precision_recall(x, x.clone(), k=3)
        assert precision == 1.0 and recall == 1.0

    def test_disjoint_distributions(self):
        real = torch.randn(64, 4)
        gen = torch.randn(64, 4) + 100.0
        assert calculate_precision_recall(real, gen, k=3) == (0.0, 0.0)

    def test_mode_collapse_hurts_recall_not_precision(self):
        torch.manual_seed(0)
        real = torch.randn(200, 2)
        gen = real[:20].repeat(10, 1) + 1e-3 * torch.randn(200, 2)
        precision, recall = calculate_precision_recall(real, gen, k=3)
        assert precision > 0.9
        assert recall < 0.5


class TestNLL:
    class _NextTokenOracle(nn.Module):
        """Predicts token ``x + 1 (mod V)`` with near-certainty."""

        def __init__(self, vocab: int):
            super().__init__()
            self.vocab = vocab

        def forward(self, x):
            return 50.0 * nn.functional.one_hot((x + 1) % self.vocab, self.vocab).float()

    def test_scores_next_token_not_current_token(self):
        """Regression: logits at position i used to be scored against token i."""
        vocab = 8
        tokens = (torch.arange(6) % vocab).repeat(3, 1)
        nll = calculate_nll(self._NextTokenOracle(vocab), tokens)
        assert nll == pytest.approx(0.0, abs=1e-6)

    def test_reduction_none_shapes(self):
        tokens = torch.randint(0, 8, (2, 5))
        model = self._NextTokenOracle(8)
        assert calculate_nll(model, tokens, reduction="none").shape == (2, 4)
        assert calculate_nll(model, tokens, reduction="none", bos_token=7).shape == (2, 5)

    def test_restores_training_mode(self):
        model = self._NextTokenOracle(4).train()
        calculate_nll(model, torch.zeros(1, 3, dtype=torch.long))
        assert model.training


class TestMemorization:
    def test_nearest_neighbors_matches_full_matrix(self):
        torch.manual_seed(0)
        q, r = torch.randn(37, 6), torch.randn(53, 6)
        d_full = cosine_distance_matrix(q, r)
        dist, idx = _nearest_neighbors(q, r, block=8)
        torch.testing.assert_close(dist, d_full.min(dim=1).values)
        assert torch.equal(idx, d_full.argmin(dim=1))

    def test_nearest_neighbors_excludes_self_across_blocks(self):
        torch.manual_seed(0)
        x = torch.randn(29, 5)
        d_full = cosine_distance_matrix(x, x)
        d_full.fill_diagonal_(float("inf"))
        dist, idx = _nearest_neighbors(x, x, block=7, exclude_self=True)
        torch.testing.assert_close(dist, d_full.min(dim=1).values)
        assert not torch.any(idx == torch.arange(29))

    def test_copies_of_training_set_are_flagged(self):
        torch.manual_seed(0)
        train = torch.randn(100, 16)
        metrics = memorization_metrics(train[:30].clone(), train)
        assert metrics["auth_pct"] == 1.0
        assert metrics["memorization_ratio"] == pytest.approx(0.0, abs=1e-5)

    def test_fresh_samples_are_not_flagged(self):
        torch.manual_seed(0)
        train = torch.randn(400, 16)
        gen = torch.randn(200, 16)
        metrics = memorization_metrics(gen, train)
        # Exchangeable samples land near 0.5 (higher in high dimension from hubness).
        assert metrics["auth_pct"] < 0.8
        assert metrics["memorization_ratio"] == pytest.approx(1.0, abs=0.15)

    def test_pairs_sorted_by_distance(self):
        torch.manual_seed(0)
        train = torch.randn(50, 8)
        gen = torch.cat([train[7:8], torch.randn(9, 8)])
        pairs = memorization_pairs(gen, train, top_k=3)
        assert pairs[0][:2] == (0, 7)
        assert [p[2] for p in pairs] == sorted(p[2] for p in pairs)


class TestFactorial:
    def _grid(self, fn):
        return [
            FactorialCell(q, v, g, fn(qi, vi, gi))
            for qi, q in enumerate("AB")
            for vi, v in enumerate("xyz")
            for gi, g in enumerate("uv")
        ]

    def test_additive_grid_has_no_interactions(self):
        cells = self._grid(lambda q, v, g: 1.0 + q + 2 * v + 0.5 * g)
        out = decompose_balanced_three_factor(cells, log_transform=False)
        assert sum(c["fraction"] for c in out.values()) == pytest.approx(1.0)
        for name in ("quantizer:vocabulary", "quantizer:generator", "vocabulary:generator"):
            assert out[name]["sum_squares"] == pytest.approx(0.0, abs=1e-10)
        assert out["three_way_residual"]["sum_squares"] == pytest.approx(0.0, abs=1e-10)
        # SS_vocabulary = n_q * n_g * sum((mean_v - grand)^2) = 2 * 2 * (4 + 0 + 4)
        assert out["vocabulary"]["sum_squares"] == pytest.approx(32.0)

    def test_incomplete_grid_rejected(self):
        cells = self._grid(lambda q, v, g: 1.0)[:-1]
        with pytest.raises(ValueError):
            decompose_balanced_three_factor(cells)

    def test_mean_ranks_average_ties(self):
        cells = [
            FactorialCell("A", "x", "u", 1.0),
            FactorialCell("A", "x", "v", 1.0),
            FactorialCell("B", "x", "u", 3.0),
        ]
        ranks = mean_ranks_by_factor(cells)
        assert ranks["quantizer"] == {"A": 1.5, "B": 3.0}
