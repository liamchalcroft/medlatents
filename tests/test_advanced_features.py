"""Tests for advanced generative model features (2024-2025).

Tests for:
- Halton scheduler for MaskGIT
- Guidance schedules for CFG
- Decoupled ST-Gumbel-Softmax
- RF++ (Rectified Flow++) with higher-order ODE solvers
- BFN improvements (entropy encoding, score-based guidance, particle filtering)
"""

import pytest
import torch
import torch.nn as nn

# ============================================================================
# Mock Models for Testing
# ============================================================================


class MockFlowModel(nn.Module):
    """Mock continuous flow model."""

    def __init__(self, latent_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, latent_dim * 2),
            nn.SiLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    def forward(self, x, t, y=None, **kwargs):
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        x_cat = torch.cat([x, t], dim=-1)
        return self.net(x_cat)


# ============================================================================
# Tests for Halton Scheduler (MaskGIT)
# ============================================================================


class TestHaltonScheduler:
    """Tests for Halton-based spatial dispersion scheduling."""

    def test_halton_sequence_deterministic(self):
        """Halton sequence should be deterministic."""
        from medlatents.sampling.maskgit import halton_sequence

        h1 = halton_sequence(0, base=2)
        h2 = halton_sequence(0, base=2)
        assert h1 == h2

    def test_halton_sequence_range(self):
        """Halton sequence values should be in [0, 1)."""
        from medlatents.sampling.maskgit import halton_sequence

        for i in range(100):
            h = halton_sequence(i, base=2)
            assert 0 <= h < 1

    def test_halton_schedule_1d_shape(self):
        """Halton schedule should produce valid mask ratios."""
        from medlatents.sampling.maskgit import halton_schedule_1d

        total_steps = 10
        for step in range(total_steps):
            ratio = halton_schedule_1d(step, total_steps)
            assert 0 <= ratio <= 1


# ============================================================================
# Tests for Guidance Schedules
# ============================================================================


class TestGuidanceSchedules:
    """Tests for classifier-free guidance schedules."""

    def test_get_guidance_schedule(self):
        """Should return correct schedule function."""
        from medlatents.sampling.schedules import get_guidance_schedule

        for name in ["cfg_zero", "cfg_zero_star", "dynamic"]:
            schedule = get_guidance_schedule(name)
            assert callable(schedule)


# ============================================================================
# Tests for Decoupled ST-Gumbel-Softmax
# ============================================================================


class TestDecoupledSTGumbelSoftmax:
    """Tests for decoupled straight-through Gumbel-Softmax."""

    def test_initialization(self):
        """Should initialize with correct parameters."""
        from medlatents.sampling.discretization import DecoupledSTGumbelSoftmax

        st_gumbel = DecoupledSTGumbelSoftmax(
            forward_temp=1.0,
            backward_temp=0.5,
            hard=True,
        )

        assert st_gumbel.forward_temp == 1.0
        assert st_gumbel.backward_temp == 0.5
        assert st_gumbel.hard is True

    def test_forward_shape(self):
        """Forward pass should produce correct output shape."""
        from medlatents.sampling.discretization import DecoupledSTGumbelSoftmax

        st_gumbel = DecoupledSTGumbelSoftmax()
        logits = torch.randn(4, 16, 32)

        output = st_gumbel(logits)
        assert output.shape == logits.shape


# ============================================================================
# Tests for RF++ and ODE Solvers
# ============================================================================


class TestODESolvers:
    """Tests for higher-order ODE solvers."""

    def test_euler_step_shape(self):
        """Euler step should preserve shape."""
        from medlatents.flow_matching.continuous import euler_step

        model = MockFlowModel(latent_dim=8)
        x = torch.randn(2, 8)
        t = 0.5

        x_next = euler_step(model, x, t, dt=0.1)
        assert x_next.shape == x.shape

    def test_heun_step_shape(self):
        """Heun step should preserve shape."""
        from medlatents.flow_matching.continuous import heun_step

        model = MockFlowModel(latent_dim=8)
        x = torch.randn(2, 8)
        t = 0.5

        x_next = heun_step(model, x, t, dt=0.1)
        assert x_next.shape == x.shape

    def test_rk4_step_shape(self):
        """RK4 step should preserve shape."""
        from medlatents.flow_matching.continuous import rk4_step

        model = MockFlowModel(latent_dim=8)
        x = torch.randn(2, 8)
        t = 0.5

        x_next = rk4_step(model, x, t, dt=0.1)
        assert x_next.shape == x.shape


class TestRectifiedFlowPP:
    """Tests for Rectified Flow++ (RF++)."""

    def test_rfpp_initialization(self):
        """RF++ should initialize correctly."""
        from medlatents.flow_matching.continuous import RectifiedFlowPP

        rfpp = RectifiedFlowPP(
            num_reflow_iterations=2,
            latent_shape=(8,),
            base_std=1.0,
        )

        assert rfpp.num_reflow_iterations == 2
        assert rfpp.latent_shape == (8,)

    def test_rfpp_compute_loss(self):
        """RF++ should compute reflow loss."""
        from medlatents.flow_matching.continuous import RectifiedFlowPP

        rfpp = RectifiedFlowPP(latent_shape=(8,))
        model = MockFlowModel(latent_dim=8)
        x1 = torch.randn(2, 8)

        loss = rfpp.compute_reflow_loss(model, x1)
        assert loss.dim() == 0
        assert torch.isfinite(loss)


# ============================================================================
# Tests for BFN Improvements
# ============================================================================


class TestEntropyEncoding:
    """Tests for entropy encoding utilities."""

    def test_compute_entropy_uniform(self):
        """Uniform distribution should have high entropy."""
        from medlatents.bayesian_flow import compute_entropy

        # Uniform logits (all same value)
        logits = torch.zeros(1, 1, 16)
        entropy = compute_entropy(logits, normalize=True)

        # Normalized entropy should be close to 1.0 for uniform
        assert abs(entropy.item() - 1.0) < 0.1

    def test_compute_entropy_batch(self):
        """Entropy should work with batched inputs."""
        from medlatents.bayesian_flow import compute_entropy

        logits = torch.randn(4, 16, 32)
        entropy = compute_entropy(logits, normalize=True)

        # Should return per-batch entropy
        assert entropy.shape == (4, 16)


class TestBFNNoiseSchedule:
    """Tests for BFN noise schedules."""

    def test_exponential_schedule(self):
        """Exponential schedule should compute valid alphas."""
        from medlatents.bayesian_flow import exponential_schedule

        t = torch.tensor([0.0, 0.5, 1.0])
        alpha, beta = exponential_schedule(t)

        assert alpha.shape == (3,)
        assert beta.shape == (3,)

    def test_linear_entropy_schedule(self):
        """Linear entropy schedule should compute valid alphas."""
        from medlatents.bayesian_flow import linear_entropy_schedule

        t = torch.tensor([0.0, 0.5, 1.0])
        alpha, beta = linear_entropy_schedule(t)

        assert alpha.shape == (3,)
        assert beta.shape == (3,)


# ============================================================================
# Tests for Speculative Decoding
# ============================================================================


class MockAutoregressiveModel(nn.Module):
    """Mock autoregressive model for testing."""

    def __init__(self, vocab_size: int = 32, seq_length: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, 64)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=64, nhead=4, batch_first=True),
            num_layers=2,
        )
        self.head = nn.Linear(64, vocab_size)

    def forward(self, x):
        # x: [batch, seq_len]
        embedded = self.embedding(x)  # [batch, seq_len, 64]
        transformed = self.transformer(embedded)
        logits = self.head(transformed)
        return logits


class TestSpeculativeDecoder:
    """Tests for speculative decoding."""

    def test_sample_token_shape(self):
        """Sample token should return correct shape."""
        from medlatents.autoregressive import SpeculativeDecoder

        main_model = MockAutoregressiveModel()
        draft_model = MockAutoregressiveModel()

        decoder = SpeculativeDecoder(
            main_model=main_model,
            draft_model=draft_model,
            vocab_size=32,
        )

        logits = torch.randn(4, 32)
        tokens = decoder._sample_token(logits)

        assert tokens.shape == (4,)
        assert (tokens >= 0).all()
        assert (tokens < 32).all()

    def test_top_k_filtering(self):
        """Top-k keeps exactly k tokens with nonzero probability."""
        from medlatents.autoregressive.speculative.decoder import filtered_probs

        probs = filtered_probs(torch.randn(2, 32), top_k=10)
        assert ((probs > 0).sum(-1) == 10).all()
        torch.testing.assert_close(probs.sum(-1), torch.ones(2))

    def test_top_p_filtering(self):
        """Top-p keeps the smallest prefix of sorted tokens with mass >= p."""
        from medlatents.autoregressive.speculative.decoder import filtered_probs

        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]])
        full = torch.softmax(logits, -1)
        probs = filtered_probs(logits, top_p=0.9)
        kept = probs > 0
        assert full[kept].sum() >= 0.9
        assert full[kept][:-1].sum() < 0.9
        torch.testing.assert_close(probs.sum(-1), torch.ones(1))

    def test_draft_generate_shape(self):
        """Draft generation should produce correct shape."""
        from medlatents.autoregressive import SpeculativeDecoder

        main_model = MockAutoregressiveModel()
        draft_model = MockAutoregressiveModel()

        decoder = SpeculativeDecoder(
            main_model=main_model,
            draft_model=draft_model,
            vocab_size=32,
        )

        context = torch.randint(0, 32, (2, 8))
        K = 4

        draft_tokens, draft_probs = decoder._draft_generate(context, K)

        assert draft_tokens.shape == (2, K)
        assert draft_probs.shape == (2, K, 32)
        torch.testing.assert_close(draft_probs.sum(-1), torch.ones(2, K))

    def test_generate_shape(self):
        """Generate should produce correct output shape."""
        from medlatents.autoregressive import SpeculativeDecoder

        main_model = MockAutoregressiveModel()
        draft_model = MockAutoregressiveModel()

        decoder = SpeculativeDecoder(
            main_model=main_model,
            draft_model=draft_model,
            vocab_size=32,
            max_speculation=4,
        )

        initial_tokens = torch.randint(0, 32, (2, 8))
        generated, metrics = decoder.generate(initial_tokens, max_new_tokens=8)

        assert generated.shape == (2, 16)  # 8 initial + 8 new
        assert "acceptance_rate" in metrics
        assert 0 <= metrics["acceptance_rate"] <= 1

    def test_generate_stops_at_eos(self):
        """Generation stops once every row contains the EOS token."""
        from medlatents.autoregressive import SpeculativeDecoder

        always_eos = torch.full((3, 3), 1e-6)
        always_eos[:, 2] = 1.0
        decoder = SpeculativeDecoder(
            _BigramModel(always_eos), _BigramModel(_DRAFT), vocab_size=3, max_speculation=4
        )
        generated, _ = decoder.generate(
            torch.zeros(4, 1, dtype=torch.long), max_new_tokens=16, eos_token=2
        )
        assert generated.shape[1] <= 1 + 5  # stops after the first verification step
        assert (generated == 2).any(dim=-1).all()


class TestMultiDraftSpeculativeDecoder:
    """Tests for multi-draft speculative decoding."""

    def test_ensemble_selection(self):
        """Ensemble selection should average predictions."""
        from medlatents.autoregressive import MultiDraftSpeculativeDecoder

        main_model = MockAutoregressiveModel()
        draft_models = [MockAutoregressiveModel(), MockAutoregressiveModel()]

        decoder = MultiDraftSpeculativeDecoder(
            main_model=main_model,
            draft_models=draft_models,
            vocab_size=32,
            selection_strategy="ensemble",
        )

        context = torch.randint(0, 32, (2, 8))
        draft_tokens, draft_probs = decoder._draft_generate(context, 4)

        assert draft_tokens.shape == (2, 4)
        assert draft_probs.shape == (2, 4, 32)

    def test_voting_selection(self):
        """Voting selection should use majority vote."""
        from medlatents.autoregressive import MultiDraftSpeculativeDecoder

        main_model = MockAutoregressiveModel()
        draft_models = [
            MockAutoregressiveModel(),
            MockAutoregressiveModel(),
            MockAutoregressiveModel(),
        ]

        decoder = MultiDraftSpeculativeDecoder(
            main_model=main_model,
            draft_models=draft_models,
            vocab_size=32,
            selection_strategy="voting",
        )

        context = torch.randint(0, 32, (2, 8))
        draft_tokens, draft_probs = decoder._draft_generate(context, 4)

        assert draft_tokens.shape == (2, 4)
        assert draft_probs.shape == (2, 4, 32)

    def test_best_selection(self):
        """Best selection should pick lowest perplexity draft."""
        from medlatents.autoregressive import MultiDraftSpeculativeDecoder

        main_model = MockAutoregressiveModel()
        draft_models = [MockAutoregressiveModel(), MockAutoregressiveModel()]

        decoder = MultiDraftSpeculativeDecoder(
            main_model=main_model,
            draft_models=draft_models,
            vocab_size=32,
            selection_strategy="best",
        )

        context = torch.randint(0, 32, (2, 8))
        draft_tokens, draft_probs = decoder._draft_generate(context, 4)

        assert draft_tokens.shape == (2, 4)
        assert draft_probs.shape == (2, 4, 32)

    def test_generate_shape(self):
        """Generate should work with multiple drafts."""
        from medlatents.autoregressive import MultiDraftSpeculativeDecoder

        main_model = MockAutoregressiveModel()
        draft_models = [MockAutoregressiveModel(), MockAutoregressiveModel()]

        decoder = MultiDraftSpeculativeDecoder(
            main_model=main_model,
            draft_models=draft_models,
            vocab_size=32,
            max_speculation=4,
        )

        initial_tokens = torch.randint(0, 32, (2, 8))
        generated, metrics = decoder.generate(initial_tokens, max_new_tokens=8)

        assert generated.shape == (2, 16)
        assert metrics["acceptance_rate"] >= 0


class _BigramModel(nn.Module):
    """Causal toy model: next-token logits depend only on the current token."""

    def __init__(self, probs: torch.Tensor):
        super().__init__()
        self.logits = nn.Parameter(probs.log())

    def forward(self, x):
        return self.logits[x]


_TARGET = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.3, 0.4, 0.3]])
_DRAFT = torch.tensor([[0.05, 0.15, 0.8], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])


def _total_variation_from_target(generated: torch.Tensor) -> float:
    """TV distance between empirical and exact joint law of the 3 generated tokens."""
    seq = generated[:, 1:4]
    codes = seq[:, 0] * 9 + seq[:, 1] * 3 + seq[:, 2]
    empirical = torch.bincount(codes, minlength=27).float() / len(codes)
    first = _TARGET[0]
    exact = (first[:, None, None] * _TARGET[:, :, None] * _TARGET[None, :, :]).reshape(27)
    return 0.5 * (empirical - exact).abs().sum().item()


class TestSpeculativeSamplingIsExact:
    """Speculative sampling must reproduce the target distribution exactly.

    The draft is deliberately far from the target, so a decoder that accepts
    drafts without the min(1, p/q) test (or without residual resampling)
    produces the draft's distribution instead (TV ~0.85 before the fix).
    """

    N = 20000

    def _generate(self, decoder):
        torch.manual_seed(0)
        out, metrics = decoder.generate(torch.zeros(self.N, 1, dtype=torch.long), max_new_tokens=3)
        assert out.shape == (self.N, 4)
        return out, metrics

    def test_single_draft_matches_target(self):
        from medlatents.autoregressive import SpeculativeDecoder

        decoder = SpeculativeDecoder(
            _BigramModel(_TARGET), _BigramModel(_DRAFT), vocab_size=3, max_speculation=2
        )
        out, metrics = self._generate(decoder)
        assert _total_variation_from_target(out) < 0.03
        assert 0 < metrics["acceptance_rate"] < 1

    def test_identical_draft_is_always_accepted(self):
        from medlatents.autoregressive import SpeculativeDecoder

        decoder = SpeculativeDecoder(
            _BigramModel(_TARGET), _BigramModel(_TARGET), vocab_size=3, max_speculation=2
        )
        _, metrics = self._generate(decoder)
        assert metrics["acceptance_rate"] == 1.0

    @pytest.mark.parametrize("strategy", ["ensemble", "voting", "best"])
    def test_multi_draft_matches_target(self, strategy):
        from medlatents.autoregressive import MultiDraftSpeculativeDecoder

        decoder = MultiDraftSpeculativeDecoder(
            _BigramModel(_TARGET),
            [_BigramModel(_DRAFT), _BigramModel(_TARGET.flip(0))],
            vocab_size=3,
            max_speculation=2,
            selection_strategy=strategy,
        )
        out, _ = self._generate(decoder)
        assert _total_variation_from_target(out) < 0.03

    def test_voting_with_batch_of_one(self):
        from medlatents.autoregressive import MultiDraftSpeculativeDecoder

        decoder = MultiDraftSpeculativeDecoder(
            _BigramModel(_TARGET),
            [_BigramModel(_DRAFT)] * 3,
            vocab_size=3,
            max_speculation=3,
            selection_strategy="voting",
        )
        out, _ = decoder.generate(torch.zeros(1, 1, dtype=torch.long), max_new_tokens=5)
        assert out.shape == (1, 6)

    def test_unknown_strategy_raises(self):
        from medlatents.autoregressive import MultiDraftSpeculativeDecoder

        with pytest.raises(ValueError, match="selection_strategy"):
            MultiDraftSpeculativeDecoder(
                _BigramModel(_TARGET), [_BigramModel(_DRAFT)], vocab_size=3, selection_strategy="x"
            )


class _BigramFeatureModel(nn.Module):
    """Bigram model exposing the ``forward_features`` / ``lm_head`` protocol."""

    def __init__(self, probs: torch.Tensor):
        super().__init__()
        vocab = probs.shape[0]
        self.embed = nn.Embedding(vocab, vocab)
        self.embed.weight.data = torch.eye(vocab)
        self.lm_head = nn.Linear(vocab, vocab, bias=False)
        self.lm_head.weight.data = probs.log().T.contiguous()

    def forward_features(self, x):
        return self.embed(x)

    def forward(self, x):
        return self.lm_head(self.forward_features(x))


class TestMedusa:
    def test_default_offsets_are_consecutive_from_two(self):
        from medlatents.autoregressive import MedusaModel

        model = MedusaModel(_BigramFeatureModel(_TARGET), num_medusa_heads=3)
        assert model.medusa_offsets == [2, 3, 4]

    def test_speculative_generation_matches_target(self):
        from medlatents.autoregressive import MedusaModel

        torch.manual_seed(0)
        model = MedusaModel(_BigramFeatureModel(_TARGET), num_medusa_heads=2)
        out, metrics = model.generate_speculative(
            torch.zeros(20000, 1, dtype=torch.long), max_length=4
        )
        assert out.shape == (20000, 4)
        assert _total_variation_from_target(out) < 0.03
        assert metrics["medusa_accepts"] > 0

    def test_trainer_counts_base_loss_once(self):
        from medlatents.autoregressive import MedusaModel, MedusaTrainer, MultiTokenPredictionLoss

        torch.manual_seed(0)
        model = MedusaModel(_BigramFeatureModel(_TARGET), num_medusa_heads=2)
        mtp = MultiTokenPredictionLoss(vocab_size=3, num_future_tokens=2, loss_weight=0.5)
        ids = torch.randint(0, 3, (4, 10))
        out = MedusaTrainer(model, multi_token_loss=mtp)(ids)

        _, mtp_metrics = mtp(model(ids)["base_logits"], ids)
        expected = out["base_ce"] + out["medusa_loss"] + 0.5 * mtp_metrics["aux_loss"]
        torch.testing.assert_close(out["loss"], expected)

    def test_works_with_autoregressive_transformer(self):
        from medlatents.autoregressive import AutoregressiveTransformer, MedusaModel

        base = AutoregressiveTransformer(
            seq_length=16, vocab_size=16, hidden_size=32, depth=1, num_heads=2
        )
        model = MedusaModel(base, num_medusa_heads=2)
        out = model(torch.randint(0, 16, (2, 5)))
        assert len(out["medusa_logits"]) == 2
        generated = model.generate(torch.randint(0, 16, (2, 3)), max_length=9)
        assert generated.shape == (2, 9)


class TestEAGLE:
    def _decoder(self, base):
        from medlatents.autoregressive.speculative import EAGLEDecoder, create_eagle_from_base

        head, config = create_eagle_from_base(base, max_draft_length=2, num_heads=1)
        return EAGLEDecoder(base, head, config)

    def test_generation_matches_target(self):
        torch.manual_seed(0)
        decoder = self._decoder(_BigramFeatureModel(_TARGET))
        out, metrics = decoder.generate(torch.zeros(20000, 1, dtype=torch.long), max_new_tokens=3)
        assert out.shape == (20000, 4)
        assert _total_variation_from_target(out) < 0.03
        assert metrics["num_drafts"] > 0

    def test_works_with_autoregressive_transformer(self):
        from medlatents.autoregressive import AutoregressiveTransformer

        base = AutoregressiveTransformer(
            seq_length=16, vocab_size=16, hidden_size=32, depth=1, num_heads=2
        )
        out, _ = self._decoder(base).generate(torch.randint(0, 16, (2, 3)), max_new_tokens=7)
        assert out.shape == (2, 10)

    def test_trainer_updates_head_only(self):
        from medlatents.autoregressive.speculative import EAGLETrainer, create_eagle_from_base

        torch.manual_seed(0)
        base = _BigramFeatureModel(_TARGET)
        head, config = create_eagle_from_base(base, num_heads=1)
        base_before = base.lm_head.weight.clone()
        head_before = head.fusion.weight.clone()
        trainer = EAGLETrainer(base, head, torch.optim.Adam(head.parameters(), lr=1e-2), config)

        ids = torch.randint(0, 3, (8, 12))
        losses = [trainer.train_step(ids)["total_loss"] for _ in range(20)]

        assert torch.equal(base.lm_head.weight, base_before)
        assert not torch.equal(head.fusion.weight, head_before)
        assert losses[-1] < losses[0]
