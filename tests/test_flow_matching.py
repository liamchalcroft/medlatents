"""Tests for discrete flow matching."""

import pytest
import torch

from conftest import assert_valid_samples
from medlatents.flow_matching import (
    compute_entropy,
    get_loss_function,
    get_path,
    get_source_distribution,
)
from medlatents.flow_matching.core import (
    MixtureDiscreteProbPath,
    MixturePathGeneralizedKL,
)
from medlatents.flow_matching.discrete import (
    MaskedSourceDistribution,
    UniformSourceDistribution,
)


class TestSourceDistributions:
    """Test suite for source distributions."""

    def test_masked_source_distribution_sample(self):
        """Test masked source distribution sampling."""
        mask_token = 100
        dist = MaskedSourceDistribution(mask_token=mask_token)

        batch_size, seq_len = 4, 16
        samples = dist.sample((batch_size, seq_len), device=torch.device("cpu"))

        assert samples.shape == (batch_size, seq_len)
        assert (samples == mask_token).all()
        assert samples.dtype == torch.long

    def test_masked_source_distribution_sample_like(self):
        """Test masked source distribution sample_like."""
        mask_token = 50
        dist = MaskedSourceDistribution(mask_token=mask_token)

        template = torch.randint(0, 10, (3, 8))
        samples = dist.sample_like(template)

        assert samples.shape == template.shape
        assert (samples == mask_token).all()
        assert samples.dtype == torch.long

    def test_masked_source_is_masked(self):
        """Test that masked source reports masked=True."""
        dist = MaskedSourceDistribution(mask_token=0)
        assert dist.masked is True

    def test_uniform_source_distribution_sample(self):
        """Test uniform source distribution sampling."""
        vocab_size = 128
        dist = UniformSourceDistribution(vocab_size=vocab_size)

        batch_size, seq_len = 4, 16
        samples = dist.sample((batch_size, seq_len), device=torch.device("cpu"))

        assert samples.shape == (batch_size, seq_len)
        assert_valid_samples(samples, vocab_size)

    def test_uniform_source_distribution_sample_like(self):
        """Test uniform source distribution sample_like."""
        vocab_size = 64
        dist = UniformSourceDistribution(vocab_size=vocab_size)

        template = torch.randint(0, vocab_size, (3, 8))
        samples = dist.sample_like(template)

        assert samples.shape == template.shape
        assert_valid_samples(samples, vocab_size)

    def test_uniform_source_is_not_masked(self):
        """Test that uniform source reports masked=False."""
        dist = UniformSourceDistribution(vocab_size=100)
        assert dist.masked is False

    def test_uniform_source_distribution_uniformity(self):
        """Test that uniform distribution is approximately uniform."""
        vocab_size = 10
        dist = UniformSourceDistribution(vocab_size=vocab_size)

        # Sample many times
        samples = dist.sample((1000, 100), device=torch.device("cpu"))

        # Count frequencies
        counts = torch.bincount(samples.flatten(), minlength=vocab_size)
        frequencies = counts.float() / counts.sum()

        # Each token should appear with ~10% frequency (with some tolerance)
        expected_freq = 1.0 / vocab_size
        assert torch.allclose(frequencies, torch.full_like(frequencies, expected_freq), atol=0.02)


class TestGetSourceDistribution:
    """Test source distribution factory function."""

    def test_get_mask_source_distribution(self):
        """Test getting masked source distribution."""
        vocab_size = 100
        dist = get_source_distribution("mask", vocab_size)

        assert isinstance(dist, MaskedSourceDistribution)
        assert dist.mask_token == vocab_size
        assert dist.masked is True

    def test_get_mask_source_distribution_custom_token(self):
        """Mask distribution respects explicit mask token id."""
        vocab_size = 100
        mask_id = 42
        dist = get_source_distribution("mask", vocab_size, mask_token=mask_id)

        assert isinstance(dist, MaskedSourceDistribution)
        assert dist.mask_token == mask_id

    def test_get_uniform_source_distribution(self):
        """Test getting uniform source distribution."""
        vocab_size = 128
        dist = get_source_distribution("uniform", vocab_size)

        assert isinstance(dist, UniformSourceDistribution)
        assert dist.vocab_size == vocab_size
        assert dist.masked is False

    def test_get_source_distribution_invalid(self):
        """Test that invalid source distribution raises error."""
        with pytest.raises(ValueError, match="not supported"):
            get_source_distribution("invalid", 100)


class TestGetPath:
    """Test path factory function."""

    def test_get_polynomial_path(self):
        """Test getting polynomial path."""
        path = get_path("polynomial", exponent=2.0)

        # Check it's the right type
        assert isinstance(path, MixtureDiscreteProbPath)

    def test_get_path_invalid(self):
        """Test that invalid scheduler type raises error."""
        with pytest.raises(ValueError, match="not supported"):
            get_path("invalid", exponent=1.0)


class TestGetLossFunction:
    """Test loss function factory."""

    def test_get_cross_entropy_loss(self):
        """Test getting cross entropy loss."""
        loss_fn = get_loss_function("cross_entropy")

        assert isinstance(loss_fn, torch.nn.CrossEntropyLoss)

    def test_get_generalized_kl_loss(self):
        """Test getting generalized KL loss."""
        path = get_path("polynomial", exponent=2.0)
        loss_fn = get_loss_function("generalized_kl", path=path)

        assert isinstance(loss_fn, MixturePathGeneralizedKL)

    def test_get_generalized_kl_without_path_fails(self):
        """Test that generalized KL requires path."""
        with pytest.raises(ValueError, match="path argument"):
            get_loss_function("generalized_kl", path=None)

    def test_get_loss_function_invalid(self):
        """Test that invalid loss function raises error."""
        with pytest.raises(ValueError, match="not supported"):
            get_loss_function("invalid")


class TestComputeEntropy:
    """Test entropy computation."""

    def test_compute_entropy_uniform(self):
        """Test entropy for uniform distribution."""
        # Create samples from uniform distribution
        vocab_size = 8
        samples = torch.randint(0, vocab_size, (100, 100))

        entropy = compute_entropy(samples)

        # Entropy of uniform distribution is log2(vocab_size)
        expected_entropy = torch.log2(torch.tensor(vocab_size, dtype=torch.float32))

        # Allow some tolerance for sampling variance
        assert torch.isclose(entropy, expected_entropy, atol=0.5)

    def test_compute_entropy_deterministic(self):
        """Test entropy for deterministic (single value) distribution."""
        # All samples are the same
        samples = torch.zeros((50, 50), dtype=torch.long)

        entropy = compute_entropy(samples)

        # Entropy of deterministic distribution is 0
        assert torch.isclose(entropy, torch.tensor(0.0), atol=1e-6)

    def test_compute_entropy_shape(self):
        """Test that entropy returns scalar."""
        samples = torch.randint(0, 10, (20, 30))

        entropy = compute_entropy(samples)

        assert entropy.ndim == 0  # Scalar
        assert entropy >= 0  # Entropy is non-negative

    def test_compute_entropy_device(self):
        """Test entropy computation preserves device."""
        device = torch.device("cpu")
        samples = torch.randint(0, 10, (10, 10), device=device)

        entropy = compute_entropy(samples)

        assert entropy.device == device


class TestPathIntegration:
    """Integration tests for path with source distributions."""

    def test_path_sample_with_masked_source(self):
        """Test path sampling with masked source."""
        vocab_size = 64
        batch_size, seq_len = 4, 16

        # Setup
        dist = get_source_distribution("mask", vocab_size)
        path = get_path("polynomial", exponent=2.0)

        # Sample from source
        x_0 = dist.sample((batch_size, seq_len), device=torch.device("cpu"))

        # Create target
        x_1 = torch.randint(0, vocab_size, (batch_size, seq_len))

        # Sample along path at t=0.5
        t = torch.tensor([0.5] * batch_size)
        path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)

        assert path_sample.x_t.shape == (batch_size, seq_len)
        assert_valid_samples(path_sample.x_t, vocab_size + 1)  # +1 for mask token

    def test_path_sample_with_uniform_source(self):
        """Test path sampling with uniform source."""
        vocab_size = 64
        batch_size, seq_len = 4, 16

        # Setup
        dist = get_source_distribution("uniform", vocab_size)
        path = get_path("polynomial", exponent=2.0)

        # Sample from source
        x_0 = dist.sample((batch_size, seq_len), device=torch.device("cpu"))

        # Create target
        x_1 = torch.randint(0, vocab_size, (batch_size, seq_len))

        # Sample along path at t=0.5
        t = torch.tensor([0.5] * batch_size)
        path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)

        assert path_sample.x_t.shape == (batch_size, seq_len)
        assert_valid_samples(path_sample.x_t, vocab_size)

    def test_path_sample_at_endpoints(self):
        """Test path sampling at t=0 and t=1."""
        vocab_size = 32
        batch_size, seq_len = 2, 8

        dist = get_source_distribution("uniform", vocab_size)
        path = get_path("polynomial", exponent=2.0)

        x_0 = dist.sample((batch_size, seq_len), device=torch.device("cpu"))
        x_1 = torch.randint(0, vocab_size, (batch_size, seq_len))

        # At t=0, should be close to x_0
        sample_0 = path.sample(t=torch.tensor([0.0] * batch_size), x_0=x_0, x_1=x_1)
        # Allow for some stochasticity but most samples should match
        assert (sample_0.x_t == x_0).float().mean() > 0.8

        # At t=1, should be close to x_1
        sample_1 = path.sample(t=torch.tensor([1.0] * batch_size), x_0=x_0, x_1=x_1)
        assert (sample_1.x_t == x_1).float().mean() > 0.8


class TestLossFunctionIntegration:
    """Integration tests for loss functions."""

    def test_cross_entropy_loss_computation(self):
        """Test cross entropy loss with dummy logits."""
        batch_size, seq_len, vocab_size = 4, 8, 32

        loss_fn = get_loss_function("cross_entropy")

        # Create dummy logits and targets
        logits = torch.randn(batch_size, vocab_size, seq_len)
        targets = torch.randint(0, vocab_size, (batch_size, seq_len))

        loss = loss_fn(logits, targets)

        assert isinstance(loss.item(), float)
        assert loss > 0
        assert torch.isfinite(loss)

    def test_generalized_kl_loss_computation(self):
        """Test generalized KL loss with path."""
        batch_size, seq_len, vocab_size = 4, 8, 32

        path = get_path("polynomial", exponent=2.0)
        loss_fn = get_loss_function("generalized_kl", path=path)

        # Create dummy data
        logits = torch.randn(batch_size, seq_len, vocab_size)
        x_1 = torch.randint(0, vocab_size, (batch_size, seq_len))
        x_t = torch.randint(0, vocab_size, (batch_size, seq_len))
        t = torch.rand(1)

        loss = loss_fn(logits=logits, x_1=x_1, x_t=x_t, t=t)

        assert isinstance(loss.item(), float)
        assert torch.isfinite(loss)


class _ConstantPosterior(torch.nn.Module):
    """Predicts token 1 everywhere and records the masked fraction it sees."""

    def __init__(self, vocab_size: int, mask_token: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_token = mask_token
        self.seen: list[tuple[float, float]] = []

    def forward(self, x, t):
        self.seen.append((float(t[0]), (x == self.mask_token).float().mean().item()))
        logits = torch.full((*x.shape, self.vocab_size), -1e4)
        logits[..., 1] = 0.0
        return logits


class TestMixtureDiscreteEulerSolver:
    def test_follows_mixture_path(self):
        """Masked fraction at time t must track 1 - kappa(t), not collapse after one step."""
        from medlatents.flow_matching.core import MixtureDiscreteEulerSolver

        torch.manual_seed(0)
        vocab, mask = 4, 4
        model = _ConstantPosterior(vocab + 1, mask)
        path = get_path("polynomial", exponent=1.0)
        solver = MixtureDiscreteEulerSolver(model, path, vocabulary_size=vocab + 1)
        x0 = torch.full((64, 256), mask)
        out = solver.sample(x0, step_size=0.05)

        assert (out == 1).all()
        assert len(model.seen) == 20
        for t, masked in model.seen:
            assert abs(masked - (1.0 - t)) < 0.05, (t, masked)

    def test_time_grid_endpoints_with_step_size(self):
        """time_grid=[t0, t1] plus step_size discretises the interval (flow_matching semantics)."""
        from medlatents.flow_matching.core import MixtureDiscreteEulerSolver

        model = _ConstantPosterior(5, 4)
        solver = MixtureDiscreteEulerSolver(model, get_path("polynomial", 1.0), 5)
        solver.sample(torch.full((2, 8), 4), step_size=0.01, time_grid=torch.tensor([0.0, 0.5]))
        assert len(model.seen) == 50
        assert model.seen[-1][0] == pytest.approx(0.49, abs=1e-5)

    def test_generate_samples_uses_all_steps_and_logits(self):
        """generate_samples must take `sampling_steps` steps and not double-softmax."""
        from medlatents.flow_matching.generate import generate_samples

        class Model(torch.nn.Module):
            calls = 0

            def forward(self, x_t, time):
                Model.calls += 1
                logits = torch.zeros(*x_t.shape, 5)
                logits[..., 2] = 50.0
                return logits

        class Tok:
            def batch_decode(self, x):
                return [""] * len(x)

        torch.manual_seed(0)
        out = generate_samples(
            Model(),
            0,
            4,
            Tok(),
            0,
            torch.device("cpu"),
            get_path("polynomial", 1.0),
            get_source_distribution("mask", 4),
            3,
            16,
            sampling_steps=10,
        )
        assert Model.calls == 10
        assert (out == 2).all()


class TestMixturePathGeneralizedKL:
    def test_matches_closed_form(self):
        """Generalized KL of Gat et al. (2024) eq. for mixture paths."""
        torch.manual_seed(0)
        path = get_path("polynomial", exponent=2.0)
        loss_fn = MixturePathGeneralizedKL(path, reduction="none")
        logits = torch.randn(3, 5, 7)
        x_1 = torch.randint(0, 7, (3, 5))
        x_t = torch.where(torch.rand(3, 5) < 0.5, x_1, torch.randint(0, 7, (3, 5)))
        t = torch.tensor([0.1, 0.5, 0.8])

        log_p = logits.log_softmax(-1)
        coef = (2 * t / (1 - t**2))[:, None]
        delta = (x_t == x_1).float()
        p_xt = log_p.gather(-1, x_t[..., None]).squeeze(-1).exp()
        log_p_x1 = log_p.gather(-1, x_1[..., None]).squeeze(-1)
        expected = -coef * (p_xt - delta + (1 - delta) * log_p_x1)

        torch.testing.assert_close(loss_fn(logits, x_1, x_t, t), expected)

    def test_zero_at_perfect_prediction_and_depends_on_t(self):
        path = get_path("polynomial", exponent=1.0)
        loss_fn = MixturePathGeneralizedKL(path, reduction="mean")
        x_1 = torch.tensor([[0, 1, 2]])
        x_t = torch.tensor([[3, 1, 3]])
        perfect = torch.nn.functional.one_hot(x_1, 4).float() * 1e4
        assert loss_fn(perfect, x_1, x_t, torch.tensor([0.5])).abs() < 1e-3

        logits = torch.zeros(1, 3, 4)
        lo = loss_fn(logits, x_1, x_t, torch.tensor([0.1]))
        hi = loss_fn(logits, x_1, x_t, torch.tensor([0.9]))
        assert hi > 5 * lo > 0


def test_mixture_path_masks_tokens_independently():
    """Each token is drawn from Bernoulli(kappa_t) independently, not one draw per sequence."""
    torch.manual_seed(0)
    path = get_path("polynomial", exponent=1.0)
    x_0 = torch.zeros(8, 512, dtype=torch.long)
    x_1 = torch.ones(8, 512, dtype=torch.long)
    x_t = path.sample(t=torch.full((8,), 0.5), x_0=x_0, x_1=x_1).x_t
    per_seq = x_t.float().mean(dim=1)
    assert ((per_seq > 0.4) & (per_seq < 0.6)).all()


def test_step_invariant_model_masks_tokens_independently():
    from medlatents.flow_matching import StepInvariantModel

    seen = []

    class Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(()))

        def forward(self, x, t):
            seen.append(x.clone())
            return torch.zeros(*x.shape, 2) + self.w

    torch.manual_seed(0)
    model = StepInvariantModel(Base(), vocab_size=2)
    x_1 = torch.ones(256, 64, dtype=torch.long)
    model.compute_loss(x_1, get_source_distribution("uniform", 1))
    per_seq = seen[0].float().mean(dim=1)
    partial = ((per_seq > 0.05) & (per_seq < 0.95)).float().mean()
    assert partial > 0.8
