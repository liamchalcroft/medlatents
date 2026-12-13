"""Tests for Bayesian Flow Networks."""

import pytest
import torch
import torch.nn.functional as F

from conftest import assert_valid_samples
from medlatents.bayesian_flow import (
    BayesianFlowTransformer,
    BFN_models,
)


class TestBayesianFlowTransformer:
    """Test suite for Bayesian Flow Networks."""

    @pytest.fixture
    def bfn_config(self):
        """Configuration for BFN testing."""
        return {
            "seq_length": 16,
            "vocab_size": 64,
            "hidden_size": 128,
            "depth": 2,
            "num_heads": 4,
            "num_steps": 10,
            "beta": 1.0,
            "allow_dynamic_seq_length": False,
            "gradient_checkpointing": False,
        }

    @pytest.fixture
    def bfn(self, bfn_config):
        """Create BFN instance."""
        return BayesianFlowTransformer(**bfn_config)

    def test_initialization(self, bfn, bfn_config):
        """Test BFN initializes correctly."""
        # Note: num_classes includes special tokens, so it's vocab_size + 4
        assert bfn.num_steps == bfn_config["num_steps"]
        assert bfn.beta == bfn_config["beta"]
        assert bfn.base_vocab_size == bfn_config["vocab_size"]

    def test_get_accuracy_continuous(self, bfn):
        """Test continuous time accuracy parameter."""
        batch_size = 4
        t = torch.rand(batch_size)  # Random times in [0, 1]

        alpha = bfn.get_accuracy(t, continuous_time=True)

        assert alpha.shape == (batch_size,)
        assert (alpha >= 0).all()
        # alpha(t) = d/dt (beta t)^2 = 2 beta^2 t
        expected = 2 * (bfn.beta**2) * t
        assert torch.allclose(alpha, expected)

    def test_get_accuracy_discrete(self, bfn):
        """Test discrete time accuracy parameter."""
        batch_size = 4
        i = torch.randint(0, bfn.num_steps, (batch_size,)).float()

        alpha = bfn.get_accuracy(i, continuous_time=False)

        assert alpha.shape == (batch_size,)
        assert (alpha >= 0).all()
        # α_i = (β/n)² · (2i-1) where i is 0-indexed but formula uses 1-indexed
        expected = (bfn.beta / bfn.num_steps) ** 2 * (2 * (i + 1) - 1)
        assert torch.allclose(alpha, expected)

    def test_get_prior_params(self, bfn, bfn_config):
        """Test prior parameters are uniform (zeros)."""
        batch_size = 4
        seq_len = 16

        prior = bfn.get_prior_params(batch_size, seq_len)

        expected_shape = (batch_size, seq_len, bfn.num_classes)
        assert prior.shape == expected_shape
        assert (prior == 0).all()

    def test_sample_sender_distribution(self, bfn, bfn_config):
        """Test sender distribution sampling."""
        batch_size = 4
        seq_len = 16

        x = torch.randint(0, bfn.base_vocab_size, (batch_size, seq_len))
        alpha = torch.rand(batch_size) * 0.5  # Random accuracy

        y = bfn.sample_sender_distribution(x, alpha)

        assert y.shape == (batch_size, seq_len, bfn.num_classes)
        assert torch.isfinite(y).all()

    def test_sender_distribution_mean(self, bfn, bfn_config):
        """Test sender distribution has correct mean structure."""
        batch_size = 100
        seq_len = 1

        # Fix x to a specific class
        x = torch.zeros((batch_size, seq_len), dtype=torch.long)
        alpha = torch.ones(batch_size) * 0.1

        # Sample many times and check empirical mean
        samples = []
        for _ in range(1000):
            y = bfn.sample_sender_distribution(x, alpha)
            samples.append(y)

        mean_y = torch.stack(samples).mean(dim=0)  # [B, L, K]

        # Expected mean: α · (K · e_x - 1)
        # For class 0, e_x = [1, 0, 0, ...], so mean = α · (K * [1,0,0,...] - 1) = α · [K-1, -1, -1, ...]
        expected_mean = alpha.view(-1, 1, 1) * (bfn.num_classes * torch.eye(bfn.num_classes)[0] - 1)

        # Check empirical mean is close to expected (with some tolerance for Monte Carlo sampling)
        assert torch.allclose(mean_y[0, 0, :], expected_mean[0, 0, :], atol=0.3)

    def test_update_params_bayesian(self, bfn, bfn_config):
        """Test Bayesian parameter update."""
        batch_size = 2
        seq_len = 8

        # Start with uniform params (zeros)
        params = torch.zeros(batch_size, seq_len, bfn.num_classes)

        # Create observation favoring class 0
        y = torch.zeros(batch_size, seq_len, bfn.num_classes)
        y[:, :, 0] = 2.0  # Strong evidence for class 0

        new_params = bfn.update_params_bayesian(params, y)

        assert new_params.shape == params.shape
        assert torch.isfinite(new_params).all()

        # Check that probabilities favor class 0
        probs = torch.softmax(new_params, dim=-1)
        assert (probs[:, :, 0] > probs[:, :, 1:].max(dim=-1)[0]).all()

    def test_sample_receiver_distribution(self, bfn, bfn_config):
        """Test receiver distribution sampling."""
        batch_size = 2
        seq_len = bfn_config["seq_length"]

        x_current = torch.randint(0, bfn.base_vocab_size, (batch_size, seq_len))
        t = torch.rand(batch_size)
        alpha = bfn.get_accuracy(t, continuous_time=True)

        y_receiver = bfn.sample_receiver_distribution(x_current, t, alpha, temperature=1.0)

        assert y_receiver.shape == (batch_size, seq_len, bfn.num_classes)
        assert torch.isfinite(y_receiver).all()

    def test_discrete_time_loss(self, bfn, bfn_config):
        """Test discrete-time training loss."""
        batch_size = 4
        seq_len = bfn_config["seq_length"]

        x_0 = torch.randint(0, bfn.base_vocab_size, (batch_size, seq_len))

        loss = bfn.discrete_time_loss(x_0, temperature=1.0)

        assert isinstance(loss.item(), float)
        assert loss > 0


def test_bfn_transformer_forward():
    """Ensure the packaged BFN transformer produces logits."""
    seq_length = 16
    vocab_size = 64
    batch = 2

    model = BFN_models["BFN-S"](
        seq_length=seq_length,
        vocab_size=vocab_size,
        num_classes=0,
        allow_dynamic_seq_length=False,
        gradient_checkpointing=False,
    )

    x = torch.randint(0, vocab_size, (batch, seq_length))
    t = torch.rand(batch)

    logits = model(x, t)

    # Note: vocab now includes special tokens (+4 for BOS, EOS, PAD, MASK)
    expected_vocab = vocab_size + 4
    assert logits.shape == (batch, seq_length, expected_vocab)
    assert torch.isfinite(logits).all()


class TestBayesianFlowMethods:
    """Additional BFN test methods."""

    @pytest.fixture
    def bfn_config(self):
        """Configuration for BFN testing."""
        return {
            "seq_length": 16,
            "vocab_size": 64,
            "hidden_size": 128,
            "depth": 2,
            "num_heads": 4,
            "num_steps": 10,
            "beta": 1.0,
            "allow_dynamic_seq_length": False,
            "gradient_checkpointing": False,
        }

    @pytest.fixture
    def bfn(self, bfn_config):
        """Create BFN instance."""
        return BayesianFlowTransformer(**bfn_config)

    def test_continuous_time_loss(self, bfn, bfn_config):
        """Test continuous-time training loss."""
        batch_size = 4
        seq_len = bfn_config["seq_length"]

        x_0 = torch.randint(0, bfn.base_vocab_size, (batch_size, seq_len))

        loss = bfn.continuous_time_loss(x_0, temperature=1.0)

        assert isinstance(loss.item(), float)
        assert loss > 0
        assert torch.isfinite(loss)

    def test_sample_generation(self, bfn, bfn_config):
        """Test sample generation."""
        batch_size = 2
        seq_len = bfn_config["seq_length"]
        num_steps = 5

        samples = bfn.sample(shape=(batch_size, seq_len), num_steps=num_steps, temperature=1.0)

        assert samples.shape == (batch_size, seq_len)
        assert_valid_samples(samples, bfn.num_classes)

    def test_sample_masks_forbidden_tokens_in_posterior(self, bfn, bfn_config, monkeypatch):
        """Test sampling survives a posterior that concentrates on a forbidden token."""
        pad = bfn.special_tokens.pad

        def receiver(x_current, t, alpha, **kwargs):
            y = torch.zeros(*x_current.shape, bfn.num_classes)
            y[..., pad] = 1e4
            return y

        monkeypatch.setattr(bfn, "sample_receiver_distribution", receiver)
        samples = bfn.sample(shape=(2, bfn_config["seq_length"]), num_steps=3)

        assert not torch.isin(samples, torch.tensor(sorted(bfn._forbidden_tokens))).any()

    def test_sample_with_temperature(self, bfn, bfn_config):
        """Test sampling with different temperatures."""
        batch_size = 2
        seq_len = bfn_config["seq_length"]

        # Low temperature should give more confident samples
        samples_low_temp = bfn.sample(shape=(batch_size, seq_len), num_steps=3, temperature=0.5)

        # High temperature should give more diverse samples
        samples_high_temp = bfn.sample(shape=(batch_size, seq_len), num_steps=3, temperature=2.0)

        assert samples_low_temp.shape == (batch_size, seq_len)
        assert samples_high_temp.shape == (batch_size, seq_len)
        assert_valid_samples(samples_low_temp, bfn.num_classes)
        assert_valid_samples(samples_high_temp, bfn.num_classes)

    def test_loss_gradient_flow(self, bfn, bfn_config):
        """Test that loss allows gradient flow."""
        batch_size = 2
        seq_len = bfn_config["seq_length"]

        x_0 = torch.randint(0, bfn.base_vocab_size, (batch_size, seq_len))

        # Test discrete-time loss
        loss = bfn.discrete_time_loss(x_0, temperature=1.0)
        loss.backward()

        # Check gradients exist
        for param in bfn.parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert torch.isfinite(param.grad).all()

    def test_bayesian_update_normalization(self, bfn, bfn_config):
        """Test that Bayesian update produces normalized distributions."""
        batch_size = 2
        seq_len = 8

        params = torch.randn(batch_size, seq_len, bfn.num_classes)
        y = torch.randn(batch_size, seq_len, bfn.num_classes)

        new_params = bfn.update_params_bayesian(params, y)
        probs = torch.softmax(new_params, dim=-1)

        # Check probabilities sum to 1
        prob_sums = probs.sum(dim=-1)
        assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5)

    def test_training_on_constant_target_concentrates_samples(self):
        torch.manual_seed(0)
        bfn = _small_bfn(beta=2.0)
        x_target = torch.full((8, 16), 3, dtype=torch.long)
        optimizer = torch.optim.Adam(bfn.parameters(), lr=1e-2)
        for _ in range(30):
            loss = bfn.continuous_time_loss(x_target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        bfn.eval()
        samples = bfn.sample(shape=(4, 16), num_steps=10)
        assert (samples == 3).float().mean() > 0.9

    def test_different_beta_values(self):
        """Test BFN with different beta values."""
        for beta in [0.5, 1.0, 2.0]:
            bfn_model = BayesianFlowTransformer(
                seq_length=16,
                vocab_size=32,
                hidden_size=64,
                depth=2,
                num_heads=2,
                num_steps=5,
                beta=beta,
            )
            assert bfn_model.beta == beta

            # Test accuracy scaling
            t = torch.tensor([0.5])
            alpha = bfn_model.get_accuracy(t, continuous_time=True)
            expected = 2 * beta**2 * 0.5
            assert torch.allclose(alpha, torch.tensor([expected]))


class TestBFNDeterminism:
    """Test deterministic sampling for BFN."""

    @pytest.fixture
    def bfn(self):
        """Create BFN instance for determinism tests."""
        return BayesianFlowTransformer(
            seq_length=16,
            vocab_size=32,
            hidden_size=64,
            depth=2,
            num_heads=2,
            num_steps=5,
            beta=1.0,
            allow_dynamic_seq_length=False,
            gradient_checkpointing=False,
        )

    def test_sample_determinism_with_manual_seed(self, bfn):
        """Test that BFN sampling is deterministic with manual seed."""
        bfn.eval()
        shape = (2, 16)

        # First run with seed
        torch.manual_seed(42)
        samples1 = bfn.sample(shape=shape, num_steps=3, temperature=1.0)

        # Second run with same seed
        torch.manual_seed(42)
        samples2 = bfn.sample(shape=shape, num_steps=3, temperature=1.0)

        assert torch.equal(samples1, samples2), "BFN samples should be identical with same seed"

    def test_sample_different_with_different_seeds(self, bfn):
        """Test that different seeds produce different samples."""
        bfn.eval()
        shape = (2, 16)

        torch.manual_seed(42)
        samples1 = bfn.sample(shape=shape, num_steps=3, temperature=1.0)

        torch.manual_seed(123)
        samples2 = bfn.sample(shape=shape, num_steps=3, temperature=1.0)

        # Different seeds should (almost certainly) produce different samples
        assert not torch.equal(samples1, samples2), (
            "Different seeds should produce different samples"
        )

    def test_loss_determinism(self, bfn):
        """Test that loss computation is deterministic with fixed seed."""
        x_0 = torch.randint(0, bfn.base_vocab_size, (4, 16))

        torch.manual_seed(42)
        loss1 = bfn.discrete_time_loss(x_0, temperature=1.0)

        torch.manual_seed(42)
        loss2 = bfn.discrete_time_loss(x_0, temperature=1.0)

        assert torch.equal(loss1, loss2), "Loss should be deterministic with same seed"


# ---------------------------------------------------------------------------
# Regression tests against Graves et al. (2023), "Bayesian Flow Networks",
# discrete-data case: beta(t) = beta_1 t^2, alpha(t) = 2 beta_1 t,
# alpha_i = beta_1 (2i - 1) / n^2. Here beta_1 = model.beta ** 2.
# ---------------------------------------------------------------------------


def _small_bfn(**overrides):
    cfg = {
        "seq_length": 16,
        "vocab_size": 16,
        "hidden_size": 32,
        "depth": 1,
        "num_heads": 2,
        "num_steps": 10,
        "beta": 1.0,
        "allow_dynamic_seq_length": False,
        "gradient_checkpointing": False,
    }
    cfg.update(overrides)
    return BayesianFlowTransformer(**cfg)


def _install_forward(model, fn):
    """Replace the network forward on one instance; record (x, t) of each call."""
    calls = []

    def forward(x, t, y=None, **kwargs):
        calls.append((x.detach().clone(), t.detach().clone()))
        return fn(x, t)

    model.forward = forward
    return calls


class TestBFNPaperConsistency:
    def test_continuous_accuracy_is_derivative_of_beta(self):
        bfn = _small_bfn(beta=1.5)
        t = torch.tensor([0.0, 0.25, 0.5, 1.0])
        alpha = bfn.get_accuracy(t, continuous_time=True)
        assert torch.allclose(alpha, 2 * 1.5**2 * t)

    def test_discrete_accuracies_sum_to_beta_one_for_any_step_count(self):
        bfn = _small_bfn(beta=1.5, num_steps=1000)
        for n in (5, 50, 1000):
            i = torch.arange(n).float()
            alpha = bfn.get_accuracy(i, continuous_time=False, num_steps=n)
            assert torch.allclose(alpha.sum(), torch.tensor(1.5**2), rtol=1e-5)

    def test_sampling_with_fewer_steps_accumulates_full_accuracy(self):
        """Sampling with n != model.num_steps must still reach beta(1)."""
        bfn = _small_bfn(beta=2.0, num_steps=1000)
        _install_forward(bfn, lambda x, t: torch.zeros(*x.shape, bfn.num_classes))
        seen = []
        original = bfn.sample_receiver_distribution

        def recording(x, t, alpha, **kw):
            seen.append(alpha[0].item())
            return original(x, t, alpha, **kw)

        bfn.sample_receiver_distribution = recording
        bfn.sample((2, 16), num_steps=10)
        assert len(seen) == 10
        assert abs(sum(seen) - 4.0) < 1e-4

    def test_receiver_samples_the_output_mixture(self):
        """y ~ sum_k p(k) N(alpha(K e_k - 1), alpha K), not N(alpha(K p - 1), alpha K)."""
        bfn = _small_bfn()
        K = bfn.num_classes
        logits = torch.full((K,), -1e4)
        logits[:2] = 0.0  # output distribution: 50/50 on classes 0 and 1
        _install_forward(bfn, lambda x, t: logits.expand(*x.shape, K).clone())
        alpha = torch.full((64,), 50.0)
        x = torch.zeros(64, 16, dtype=torch.long)
        y = bfn.sample_receiver_distribution(x, torch.zeros(64), alpha)
        winner = y.max(dim=-1).values
        # Mixture component means sit at alpha (K - 1); the Gaussian approximation
        # puts the mean at alpha (K / 2 - 1), ~alpha K / 2 lower.
        assert (winner - 50.0 * (K - 1)).abs().mean() < 4 * (50.0 * K) ** 0.5
        frac_class0 = (y.argmax(-1) == 0).float().mean()
        assert 0.4 < frac_class0 < 0.6

    @pytest.mark.parametrize("loss_type", ["discrete", "continuous"])
    def test_perfect_predictor_has_near_zero_loss(self, loss_type):
        bfn = _small_bfn(num_steps=100)
        K = bfn.num_classes
        x_0 = torch.randint(0, bfn.base_vocab_size, (8, 16))
        _install_forward(bfn, lambda x, t: 1e4 * F.one_hot(x_0, K).float())
        loss = bfn.compute_loss(x_0, loss_type=loss_type)
        assert loss.item() < 1e-3

    def test_discrete_loss_input_follows_flow_distribution(self):
        """Network input at step i must carry beta(t_{i-1}) of information, not alpha_i."""
        torch.manual_seed(0)
        bfn = _small_bfn(beta=3.0, num_steps=1000)
        K = bfn.num_classes
        x_0 = torch.randint(0, bfn.base_vocab_size, (256, 16))
        calls = _install_forward(bfn, lambda x, t: torch.zeros(*x.shape, K))
        bfn.discrete_time_loss(x_0)
        x_in, t = calls[0]
        late = t > 0.5  # beta(t) K >= 9 * 0.25 * 20 = 45: input is essentially x_0
        assert late.any()
        agree = (x_in[late] == x_0[late]).float().mean()
        assert agree > 0.95

    def test_continuous_loss_does_not_feed_clean_data(self):
        torch.manual_seed(0)
        bfn = _small_bfn()
        K = bfn.num_classes
        x_0 = torch.randint(0, bfn.base_vocab_size, (64, 16))
        calls = _install_forward(bfn, lambda x, t: torch.zeros(*x.shape, K))
        bfn.continuous_time_loss(x_0)
        x_in, t = calls[0]
        early = t < 0.2  # beta(t) K < 0.8: input is close to uniform
        assert early.any()
        assert (x_in[early] == x_0[early]).float().mean() < 0.5


class TestBFNSchedules:
    @pytest.mark.parametrize("name", ["exponential", "linear_entropy", "cosine"])
    def test_alpha_is_derivative_of_beta(self, name):
        from medlatents.bayesian_flow import get_bfn_schedule

        schedule = get_bfn_schedule(name)
        t = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)
        h = 1e-5
        alpha, _ = schedule(t)
        _, beta_hi = schedule(t + h)
        _, beta_lo = schedule(t - h)
        assert torch.allclose(alpha, (beta_hi - beta_lo) / (2 * h), rtol=1e-4)

    def test_beta_endpoints(self):
        from medlatents.bayesian_flow import exponential_schedule, linear_entropy_schedule

        t = torch.tensor([0.0, 1.0], dtype=torch.float64)
        assert torch.allclose(
            exponential_schedule(t, beta_final=3.0)[1],
            torch.tensor([0.0, 3.0], dtype=torch.float64),
        )
        sigma = 0.02
        assert torch.allclose(
            linear_entropy_schedule(t, sigma_final=sigma)[1],
            torch.tensor([0.0, sigma**-2 - 1], dtype=torch.float64),
        )


def test_early_stopping_respects_min_steps():
    from medlatents.sampling.bayesian_flow import sample_with_early_stopping

    bfn = _small_bfn(num_steps=50)
    _install_forward(bfn, lambda x, t: torch.zeros(*x.shape, bfn.num_classes))
    _, steps_taken = sample_with_early_stopping(
        bfn, batch_size=2, seq_len=16, confidence_threshold=1e-6, min_steps=4
    )
    assert steps_taken == 4
