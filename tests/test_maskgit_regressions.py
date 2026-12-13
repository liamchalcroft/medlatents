"""Regression tests for MaskGIT sampling, critic, KLASS, RCR, SPRINT and RoPE/attention bugs."""

import math

import pytest
import torch
import torch.nn as nn

from medlatents.maskgit import MaskGIT
from medlatents.networks.transformer import Attention, apply_rotary_emb, precompute_freqs_cis
from medlatents.sampling.maskgit import (
    KLASSGenerator,
    MaskGITScheduler,
    RCRGenerator,
    RunningConfidenceScheduler,
    confidence_based_schedule,
    halton_schedule_2d,
)


def _small_maskgit(**overrides):
    cfg = {
        "seq_length": 16,
        "vocab_size": 32,
        "hidden_size": 32,
        "depth": 2,
        "num_heads": 2,
        "gradient_checkpointing": False,
    }
    cfg.update(overrides)
    torch.manual_seed(0)
    return MaskGIT(**cfg).eval()


class _FixedLogits(nn.Module):
    """Model returning the same logits at every position, regardless of input."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.register_buffer("logits", logits)
        self.dummy = nn.Parameter(torch.zeros(()))

    def forward(self, x, **kwargs):
        return self.logits.expand(*x.shape, -1).clone()


BIASED_LOGITS = torch.log(torch.tensor([0.9, 0.1]))


class TestMaskGITAttention:
    def test_masked_prediction_uses_visible_context(self):
        """Predictions at [MASK] positions must depend on the visible tokens."""
        model = _small_maskgit()
        x = torch.randint(0, 32, (1, 16))
        mask = torch.zeros(1, 16, dtype=torch.bool)
        mask[:, 4] = True
        x2 = x.clone()
        x2[:, 10] = (x[:, 10] + 1) % 32  # change a visible token only
        with torch.no_grad():
            a = model(x, mask=mask)[:, 4]
            b = model(x2, mask=mask)[:, 4]
        assert not torch.allclose(a, b, atol=1e-6)


class TestGumbelSampling:
    """Token sampling must follow softmax(logits / T), not argmax(probs + Gumbel)."""

    N = 20000

    def _frac_zero(self, tokens):
        return (tokens == 0).float().mean().item()

    def test_scheduler_final_step(self):
        torch.manual_seed(0)
        sched = MaskGITScheduler(num_steps=1, start_temp=1.0, end_temp=1.0)
        logits = BIASED_LOGITS.expand(1, self.N, 2)
        tokens = torch.full((1, self.N), 5)
        mask = torch.ones(1, self.N, dtype=torch.bool)
        out, _ = sched.step(logits, tokens, mask, 0)
        assert abs(self._frac_zero(out) - 0.9) < 0.02

    def test_rcr_scheduler_final_step(self):
        torch.manual_seed(0)
        sched = RunningConfidenceScheduler(num_steps=1, start_temp=1.0, end_temp=1.0)
        logits = BIASED_LOGITS.expand(1, self.N, 2)
        tokens = torch.full((1, self.N), 5)
        mask = torch.ones(1, self.N, dtype=torch.bool)
        out, _ = sched.step(logits, tokens, mask, 0)
        assert abs(self._frac_zero(out) - 0.9) < 0.02

    def test_klass_sampling(self):
        torch.manual_seed(0)
        sched = MaskGITScheduler(num_steps=1, start_temp=1.0, end_temp=1.0)
        klass = KLASSGenerator(sched, min_steps=0)
        model = _FixedLogits(BIASED_LOGITS)
        tokens, _ = klass.generate(model, torch.full((1, self.N), 7), mask_token=7)
        assert abs(self._frac_zero(tokens) - 0.9) < 0.02


class TestMaskGITSchedule:
    @pytest.mark.parametrize("num_steps", [4, 8])
    def test_remaining_masked_follows_schedule(self, num_steps):
        """After step s, round(gamma((s+1)/T) * N) tokens remain masked (MaskGIT)."""
        n = 64
        sched = MaskGITScheduler(num_steps=num_steps, mask_schedule="cosine_legacy")
        tokens = torch.zeros(1, n, dtype=torch.long)
        mask = torch.ones(1, n, dtype=torch.bool)
        logits = torch.randn(1, n, 8)
        for s in range(num_steps):
            tokens, mask = sched.step(logits, tokens, mask, s)
            expected = math.floor(math.cos(math.pi / 2 * (s + 1) / num_steps) * n)
            assert abs(int(mask.sum()) - expected) <= 1, (s, int(mask.sum()), expected)

    def test_first_step_unmasks_more_than_one_token(self):
        sched = MaskGITScheduler(num_steps=8)
        mask = torch.ones(1, 64, dtype=torch.bool)
        _, new_mask = sched.step(torch.randn(1, 64, 8), torch.zeros(1, 64).long(), mask, 0)
        assert int(new_mask.sum()) < 63

    def test_get_mask_ratio_ends_at_zero(self):
        for name in ["cosine", "linear", "sqrt", "power", "cosine_legacy", "halton"]:
            sched = MaskGITScheduler(num_steps=6, mask_schedule=name)
            assert sched.get_mask_ratio(5) == 0.0
            assert sched.get_mask_ratio(0) < 1.0

    def test_generate_matches_schedule(self):
        """MaskGIT.generate commits ~N(1 - gamma(1/T)) tokens on its first step."""
        model = _small_maskgit(seq_length=64)
        seen = []
        orig = model.forward

        def spy(x, mask=None, mask_ratio=None):
            seen.append(int((x == model.mask_token).sum()))
            return orig(x, mask=mask, mask_ratio=mask_ratio)

        model.forward = spy
        x = torch.full((1, 64), model.mask_token)
        model.generate(x, num_steps=4)
        sched = MaskGITScheduler(num_steps=4)
        expected = [64] + [math.floor(sched.get_mask_ratio(s) * 64) for s in range(3)]
        assert all(abs(a - b) <= 1 for a, b in zip(seen, expected)), (seen, expected)


class TestConfidenceBasedSchedule:
    def test_total_masked_matches_target(self):
        torch.manual_seed(0)
        mask_token = 9
        tokens = torch.randint(0, 8, (1, 10))
        tokens[:, :5] = mask_token
        mask = confidence_based_schedule(torch.randn(1, 10, 10), tokens, mask_token, 0.5)
        assert int(mask.sum()) == 5
        assert mask[:, :5].all()


class TestHalton2D:
    def test_no_duplicates_and_full_coverage(self):
        coords = halton_schedule_2d(step=0, total_steps=1, width=8, height=8)
        # total_steps=1 => all positions unmasked at the only step
        assert len(coords) == 64
        assert len(set(coords)) == 64


class TestRCR:
    def test_remasked_positions_are_reset_to_mask_token(self):
        """Positions the generator reports as masked must hold the mask token."""

        class Recorder(nn.Module):
            def __init__(self):
                super().__init__()
                self.p = nn.Parameter(torch.zeros(()))
                self.inputs = []

            def forward(self, x, **kwargs):
                self.inputs.append(x.clone())
                return torch.randn(*x.shape, 5)

        from medlatents.sampling.maskgit import RunningConfidenceRemasker

        torch.manual_seed(0)
        remasker = RunningConfidenceRemasker(
            decay=0.5, remask_threshold=0.9, min_steps_before_remask=0, max_remask_per_step=1.0
        )
        sched = RunningConfidenceScheduler(remasker=remasker, num_steps=6)
        gen = RCRGenerator(sched, mask_token=5)
        model = Recorder()
        tokens, metrics = gen.generate(model, batch_size=2, seq_len=32)
        assert metrics["remask_events"] > 0
        assert (tokens != 5).all()


class TestCritic:
    def test_refinement_preserves_conditioning_and_mask_token_zero(self):
        from medlatents.sampling.maskgit import CriticGuidedGenerator

        class Gen(nn.Module):
            mask_token = 0

            def generate(self, x, num_steps, temperature, **kw):
                return torch.where(x == 0, torch.full_like(x, 3), x)

        class Critic(nn.Module):
            def forward(self, tokens):
                return torch.full((*tokens.shape, 1), -5.0)  # everything looks fake

        x = torch.zeros(1, 8, dtype=torch.long)
        x[:, :4] = 7  # conditioning prefix
        cg = CriticGuidedGenerator(Gen(), Critic(), refinement_steps=2)
        tokens, _ = cg.generate_with_refinement(x)
        assert (tokens[:, :4] == 7).all()
        assert (tokens[:, 4:] == 3).all()


class TestRoPE:
    def test_qk_norm_keeps_attention_relative(self):
        """With QK-norm, scores for constant input must depend only on m - n."""
        torch.manual_seed(0)
        attn = Attention(32, 2, qk_norm=True)
        captured = {}

        def fake_sdpa(q, k, v, **kw):
            captured["s"] = q @ k.transpose(-1, -2)
            return v

        import medlatents.networks.transformer as tr

        orig = tr.F.scaled_dot_product_attention
        tr.F.scaled_dot_product_attention = fake_sdpa
        try:
            x = torch.randn(1, 1, 32).expand(1, 8, 32)
            attn(x, precompute_freqs_cis(16, 8))
        finally:
            tr.F.scaled_dot_product_attention = orig
        s = captured["s"][0, 0]
        # Toeplitz: s[i, j] == s[i + 1, j + 1]
        assert torch.allclose(s[:-1, :-1], s[1:, 1:], atol=1e-4)

    def test_apply_rotary_emb_per_sample_positions(self):
        freqs = precompute_freqs_cis(8, 10)
        x = torch.randn(2, 3, 4, 8)
        idx = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]])
        out = apply_rotary_emb(x, freqs[idx])
        for b in range(2):
            ref = apply_rotary_emb(x[b : b + 1], freqs[idx[b]])
            assert torch.allclose(out[b : b + 1], ref, atol=1e-6)


class TestSPRINT:
    def test_sparse_path_uses_each_samples_positions(self):
        from medlatents.networks import ContinuousDiT, SPRINTConfig, SPRINTDiT

        torch.manual_seed(0)
        dit = ContinuousDiT(
            seq_length=8,
            in_channels=4,
            hidden_size=32,
            depth=2,
            num_heads=2,
            gradient_checkpointing=False,
        )
        # Make the sparse blocks non-trivial (adaLN-zero init makes them identity).
        for p in dit.parameters():
            nn.init.normal_(p, std=0.1)
        sprint = SPRINTDiT(dit, SPRINTConfig(drop_ratio=0.5, dense_layers=1, sparse_layers=1))
        # Not a constant shift of each other (RoPE is shift-invariant).
        idx = torch.tensor([[0, 1, 2, 3], [0, 2, 5, 7]])

        def select(x, keep_ratio, attention_scores=None, _idx=idx):
            i = _idx[: x.size(0)]
            sel = torch.gather(x, 1, i.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            m = torch.zeros(x.shape[:2], dtype=torch.bool).scatter_(1, i, True)
            return sel, i, m

        sprint.token_selector.forward = select
        x = torch.randn(2, 8, 4)
        t = torch.rand(2)
        with torch.no_grad():
            both = sprint(x, t, training=True)
            select.__defaults__ = (None, idx[1:])
            second = sprint(x[1:], t[1:], training=True)
        assert torch.allclose(both[1:], second, atol=1e-5)

    def test_shorter_sequence_than_cache(self):
        from medlatents.networks import ContinuousDiT, SPRINTConfig, SPRINTDiT

        dit = ContinuousDiT(seq_length=16, in_channels=4, hidden_size=32, depth=2, num_heads=2)
        sprint = SPRINTDiT(dit, SPRINTConfig(drop_ratio=0.5, dense_layers=1, sparse_layers=1))
        out = sprint(torch.randn(2, 8, 4), torch.rand(2), training=True)
        assert out.shape == (2, 8, 4)


class TestKLASSEarlyStop:
    def test_stops_when_predictions_are_stable(self):
        sched = MaskGITScheduler(num_steps=10)
        klass = KLASSGenerator(sched, kl_threshold=1e-3, min_steps=2, window_size=1)
        tokens, metrics = klass.generate(
            _FixedLogits(BIASED_LOGITS), torch.full((2, 32), 7), mask_token=7
        )
        assert metrics["early_stopped"]
        assert metrics["steps_taken"] == 3
        assert (tokens != 7).all()

    def test_keeps_given_tokens(self):
        sched = MaskGITScheduler(num_steps=4)
        x = torch.full((1, 8), 7)
        x[:, :3] = 1
        tokens, _ = KLASSGenerator(sched).generate(_FixedLogits(BIASED_LOGITS), x, mask_token=7)
        assert (tokens[:, :3] == 1).all()


class TestKVCache:
    def test_multi_token_cached_step_is_causal(self):
        from medlatents.networks.transformer import TransformerBlock

        torch.manual_seed(0)
        block = TransformerBlock(32, 2, causal=True).eval()
        freqs = precompute_freqs_cis(16, 5)
        x = torch.randn(1, 5, 32)
        with torch.no_grad():
            full = block(x, freqs)
            _, kv = block.forward_with_cache(x[:, :3], freqs[:3])
            tail, _ = block.forward_with_cache(x[:, 3:], freqs[3:], past_kv=kv)
        assert torch.allclose(full[:, 3:], tail, atol=1e-5)
