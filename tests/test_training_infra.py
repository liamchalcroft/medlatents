"""Regression tests for training infrastructure helpers (accumulation, prefetching,
schedules, auxiliary losses)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from medlatents.training import (
    AdaptiveLossWeighting,
    AsyncPrefetcher,
    GradientAccumulator,
    GradientNoiseInjection,
    MultiScaleCurriculum,
    ScheduledSampling,
    TokenDifficultyCurriculum,
)


class TestGradientAccumulator:
    def test_accumulated_step_matches_full_batch_step(self):
        """Regression: gradients were summed, so k micro-batches gave k x the update."""
        torch.manual_seed(0)
        x, y = torch.randn(8, 3), torch.randn(8, 1)
        full = nn.Linear(3, 1)
        accum = nn.Linear(3, 1)
        accum.load_state_dict(full.state_dict())

        opt_full = torch.optim.SGD(full.parameters(), lr=0.1)
        nn.functional.mse_loss(full(x), y).backward()
        opt_full.step()

        opt_acc = torch.optim.SGD(accum.parameters(), lr=0.1)
        accumulator = GradientAccumulator(accum, opt_acc, steps=2)
        for xb, yb in zip(x.chunk(2), y.chunk(2)):
            with accumulator.accumulate():
                accumulator.backward(nn.functional.mse_loss(accum(xb), yb))

        for p_full, p_acc in zip(full.parameters(), accum.parameters()):
            torch.testing.assert_close(p_acc, p_full)

    def test_steps_only_on_sync(self):
        model = nn.Linear(2, 1)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        accumulator = GradientAccumulator(model, opt, steps=3)
        before = model.weight.detach().clone()
        flags = []
        for _ in range(2):
            with accumulator.accumulate() as sync:
                flags.append(sync)
                accumulator.backward(model(torch.randn(4, 2)).sum())
        assert flags == [False, False]
        torch.testing.assert_close(model.weight.detach(), before)
        with accumulator.accumulate() as sync:
            accumulator.backward(model(torch.randn(4, 2)).sum())
        assert sync
        assert not torch.equal(model.weight.detach(), before)


class _RangeDataset(Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, i):
        return torch.tensor([i])


class _FailingDataset(_RangeDataset):
    def __getitem__(self, i):
        if i == 2:
            raise RuntimeError("bad sample")
        return torch.tensor([i])


class TestAsyncPrefetcher:
    def test_reiterating_after_early_stop_starts_fresh(self):
        """Regression: leftover batches from an abandoned iteration were replayed."""
        prefetcher = AsyncPrefetcher(DataLoader(_RangeDataset(), batch_size=1), device="cpu")
        for _ in prefetcher:
            break
        assert [int(b) for b in prefetcher] == list(range(6))

    def test_loader_errors_propagate(self):
        prefetcher = AsyncPrefetcher(DataLoader(_FailingDataset(), batch_size=1), device="cpu")
        with pytest.raises(RuntimeError, match="bad sample"):
            list(prefetcher)


class TestScheduledSampling:
    @pytest.mark.parametrize("mode", ["linear", "inverse_sigmoid"])
    def test_schedule_hits_endpoints(self, mode):
        """Regression: inverse_sigmoid started near end_prob instead of start_prob."""
        sampler = ScheduledSampling(
            mode=mode, start_sampling_prob=0.1, end_sampling_prob=0.9, num_steps=100
        )
        values = []
        for step in range(0, 101, 10):
            sampler.current_step = step
            values.append(sampler.get_sampling_prob())
        assert values[0] == pytest.approx(0.1)
        assert values[-1] == pytest.approx(0.9)
        assert values == sorted(values)


def test_gradient_noise_has_paper_variance():
    """Regression: eta/(1+t)^gamma was used as the std instead of the variance."""
    torch.manual_seed(0)
    param = nn.Parameter(torch.zeros(200_000))
    param.grad = torch.zeros_like(param)
    model = nn.Module()
    model.p = param
    noise = GradientNoiseInjection(eta=0.3, gamma=0.55)
    noise.add_noise(model)
    expected_var = 0.3 / (1 + 1) ** 0.55
    assert param.grad.var().item() == pytest.approx(expected_var, rel=0.02)


def test_grad_norm_weighting_uses_global_l2_norm():
    """Regression: the tracked norm was the sum of per-parameter norms."""
    model = nn.Module()
    model.a = nn.Parameter(torch.tensor([1.0]))
    model.b = nn.Parameter(torch.tensor([1.0]))
    # d/da = 3, d/db = 4 -> global L2 norm 5 (sum of norms would be 7).
    loss = 3 * model.a.sum() + 4 * model.b.sum()
    weighting = AdaptiveLossWeighting(num_losses=1, mode="grad_norm")
    weighting.momentum = 0.0
    weighting.update_grad_norms([loss], model)
    assert weighting.grad_norms[0] == pytest.approx(5.0)


def test_adaptive_loss_weighting_rejects_unknown_mode():
    with pytest.raises(ValueError):
        AdaptiveLossWeighting(num_losses=2, mode="nope")


def test_token_difficulty_filter_targets():
    freqs = torch.tensor([10.0, 1.0, 5.0, 0.0])
    curriculum = TokenDifficultyCurriculum(freqs, start_coverage=0.5, total_steps=10)
    targets = torch.tensor([[0, 1, 2, 3], [2, 2, 1, 0]])
    filtered = curriculum.filter_targets(targets)
    assert filtered.tolist() == [[0, -100, 2, -100], [2, 2, -100, 0]]


def test_multiscale_curriculum_uses_sorted_scales():
    curriculum = MultiScaleCurriculum(scales=[1.0, 0.25, 0.5], total_steps=30)
    assert curriculum.config.start_value == 0.25
    assert curriculum.config.end_value == 1.0
    curriculum.set_step(25)
    assert curriculum.get_scale() == 1.0
    assert math.isclose(curriculum.get_value(), 1.0)
