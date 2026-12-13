"""Tests for medlatents.common (LR schedule and flow-matching timestep samplers)."""

import math

import pytest
import torch

from medlatents.common.schedules import get_cosine_schedule_with_warmup
from medlatents.common.time import (
    get_timestep_sampler_flow,
    sample_timesteps_logit_normal_flow,
    sample_timesteps_u_shaped_flow,
    sample_timesteps_uniform_shifted,
)


class TestCosineScheduleWithWarmup:
    def test_warmup_is_linear_from_zero(self):
        assert get_cosine_schedule_with_warmup(0, 100, 1000, 1e-4, 0) == 0.0
        assert get_cosine_schedule_with_warmup(50, 100, 1000, 1e-4, 0) == pytest.approx(5e-5)
        assert get_cosine_schedule_with_warmup(100, 100, 1000, 1e-4, 0) == pytest.approx(1e-4)

    def test_cosine_midpoint_and_end(self):
        max_lr, min_lr = 1e-4, 1e-6
        mid = get_cosine_schedule_with_warmup(550, 100, 1000, max_lr, min_lr)
        assert mid == pytest.approx(min_lr + 0.5 * (max_lr - min_lr))
        end = get_cosine_schedule_with_warmup(1000, 100, 1000, max_lr, min_lr)
        assert end == pytest.approx(min_lr)

    def test_stays_at_min_lr_past_total_steps(self):
        """Regression: past total_steps the cosine used to climb back up to max_lr."""
        max_lr, min_lr = 1.0, 0.1
        for step in (1000, 1200, 1500, 1900, 5000):
            assert get_cosine_schedule_with_warmup(step, 100, 1000, max_lr, min_lr) == (
                pytest.approx(min_lr)
            )

    def test_monotone_after_warmup(self):
        lrs = [get_cosine_schedule_with_warmup(s, 10, 100, 1.0, 0.0) for s in range(10, 150)]
        assert all(a >= b for a, b in zip(lrs, lrs[1:], strict=False))

    def test_warmup_ge_total_is_constant(self):
        assert get_cosine_schedule_with_warmup(50, 100, 100, 1e-4, 1e-6) == 1e-4


class TestFlowTimestepSamplers:
    def test_uniform_shifted_avoids_boundaries(self):
        t = sample_timesteps_uniform_shifted(1000, eps=1e-3)
        assert t.shape == (1000,)
        assert torch.all(t >= 1e-3) and torch.all(t <= 1 - 1e-3)

    @pytest.mark.parametrize("concentration", [0.5, 0.75])
    def test_u_shaped_puts_more_mass_at_edges(self, concentration):
        torch.manual_seed(0)
        t = sample_timesteps_u_shaped_flow(20000, concentration=concentration)
        assert torch.all(t > 0) and torch.all(t < 1)
        edges = ((t < 0.1) | (t > 0.9)).float().mean().item()
        middle = ((t > 0.45) & (t < 0.55)).float().mean().item()
        # Uniform would give edges=0.2, middle=0.1; a U-shape must beat both.
        assert edges > 0.2 and middle < 0.1

    def test_arcsine_matches_beta_half_mean_and_variance(self):
        torch.manual_seed(0)
        t = sample_timesteps_u_shaped_flow(50000, concentration=0.5)
        # Beta(0.5, 0.5): mean 1/2, variance 1/8.
        assert t.mean().item() == pytest.approx(0.5, abs=0.01)
        assert t.var().item() == pytest.approx(1 / 8, abs=0.01)

    def test_logit_normal_median_is_sigmoid_loc(self):
        torch.manual_seed(0)
        t = sample_timesteps_logit_normal_flow(20000, loc=1.0, scale=0.5)
        assert t.median().item() == pytest.approx(1 / (1 + math.exp(-1.0)), abs=0.01)

    def test_factory_forwards_kwargs(self):
        sampler = get_timestep_sampler_flow("uniform", eps=0.25)
        t = sampler(100)
        assert t.shape == (100,)
        assert torch.all(t >= 0.25) and torch.all(t <= 0.75)

    def test_factory_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            get_timestep_sampler_flow("unknown")
