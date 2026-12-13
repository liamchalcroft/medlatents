"""Tests for discrete flow generation through DiscreteLatentGenerator."""

import pytest
import torch

from medlatents.generation import DiscreteLatentGenerator
from medlatents.networks.diffusion_transformer import DiscreteDiT_models


class _Recorder(torch.nn.Module):
    """Predicts token 3 everywhere and records the fraction of source tokens it sees."""

    def __init__(self, vocab_size: int, mask_token: int):
        super().__init__()
        self.vocab_size = vocab_size + 1
        self.out_channels = vocab_size
        self.mask_token = mask_token
        self.seen: list[tuple[float, float]] = []

    def forward(self, x, t, y=None):
        self.seen.append((float(t[0]), (x == self.mask_token).float().mean().item()))
        logits = torch.zeros(*x.shape, self.vocab_size)
        logits[..., 3] = 20.0
        logits[..., self.mask_token] = 40.0  # must never be sampled
        return logits


def test_generator_flow_follows_mixture_path():
    torch.manual_seed(0)
    vocab = 8
    model = _Recorder(vocab, mask_token=vocab)
    gen = DiscreteLatentGenerator("flow", model, torch.nn.Identity(), torch.device("cpu"))
    x = gen.generate(
        num_samples=32, seq_length=64, num_steps=10, source_dist="mask", scheduler_power=1.0
    )
    assert (x == 3).all()
    assert len(model.seen) == 10
    for t, masked in model.seen:
        assert masked == pytest.approx(1.0 - t, abs=0.06)


def test_generator_flow_with_dit_produces_valid_tokens():
    vocab = 32
    model = DiscreteDiT_models["DiscreteDiT-Nano"](seq_length=16, vocab_size=vocab)
    gen = DiscreteLatentGenerator("flow", model, torch.nn.Identity(), torch.device("cpu"))
    x = gen.generate(num_samples=2, seq_length=16, num_steps=5, seed=0)
    assert x.shape == (2, 16) and x.dtype == torch.long
    assert x.min() >= 0 and x.max() < vocab
