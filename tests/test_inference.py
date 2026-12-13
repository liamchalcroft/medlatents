"""Tests for inference utilities."""

import pytest
import torch

from medlatents.inference import (
    apply_token_mask,
    confidence_mask,
    create_spatial_mask,
    spatial_to_sequence_mask,
)


class TestCreateSpatialMask:
    """Tests for spatial mask creation."""

    def test_random_mask_ratio(self):
        """Random mask should mask approximately the correct ratio."""
        shape = (32, 32)
        mask_ratio = 0.3
        mask = create_spatial_mask(shape, mask_type="random", mask_ratio=mask_ratio)

        # True = keep, False = mask
        kept_ratio = mask.sum().item() / mask.numel()
        masked_ratio = 1 - kept_ratio

        # Allow 10% tolerance
        assert abs(masked_ratio - mask_ratio) < 0.1

    def test_block_mask(self):
        """Block mask should mask a rectangular region."""
        shape = (16, 16)
        mask = create_spatial_mask(shape, mask_type="block", start=(4, 4), end=(12, 12))

        # Inside block should be False (masked)
        assert not mask[6, 6]
        assert not mask[10, 10]

        # Outside block should be True (kept)
        assert mask[0, 0]
        assert mask[15, 15]
        assert mask[0, 15]

    def test_block_mask_requires_params(self):
        """Block mask should require start and end."""
        with pytest.raises(ValueError, match="start.*end"):
            create_spatial_mask((16, 16), mask_type="block")

    def test_slice_mask_2d(self):
        """Slice mask should mask every Nth row/column."""
        shape = (16, 16)
        mask = create_spatial_mask(shape, mask_type="slice", axis=0, stride=2, start_offset=1)

        # Rows 1, 3, 5, ... should be masked (False)
        assert not mask[1, 0]
        assert not mask[3, 5]
        assert not mask[5, 10]

        # Rows 0, 2, 4, ... should be kept (True)
        assert mask[0, 0]
        assert mask[2, 5]
        assert mask[4, 10]

    def test_slice_mask_3d(self):
        """Slice mask should work for 3D volumes."""
        shape = (8, 16, 16)
        mask = create_spatial_mask(shape, mask_type="slice", axis=0, stride=2, start_offset=1)

        # Slices 1, 3, 5, 7 should be masked
        assert not mask[1, 0, 0]
        assert not mask[3, 8, 8]

        # Slices 0, 2, 4, 6 should be kept
        assert mask[0, 0, 0]
        assert mask[2, 8, 8]

    def test_checkerboard_2d(self):
        """Checkerboard should create alternating pattern in 2D."""
        shape = (4, 4)
        mask = create_spatial_mask(shape, mask_type="checkerboard")

        # Check checkerboard pattern
        expected = torch.tensor(
            [
                [True, False, True, False],
                [False, True, False, True],
                [True, False, True, False],
                [False, True, False, True],
            ]
        )
        assert torch.equal(mask, expected)

    def test_checkerboard_3d(self):
        """Checkerboard should create alternating pattern in 3D."""
        shape = (2, 2, 2)
        mask = create_spatial_mask(shape, mask_type="checkerboard")

        # (0,0,0) should be True (even sum)
        assert mask[0, 0, 0]
        # (1,1,1) should be False (odd sum)
        assert not mask[1, 1, 1]
        # (1,0,0) should be False (odd sum)
        assert not mask[1, 0, 0]
        # (1,1,0) should be True (even sum)
        assert mask[1, 1, 0]

    def test_unknown_mask_type_raises(self):
        """Unknown mask type should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown mask_type"):
            create_spatial_mask((16, 16), mask_type="invalid")

    def test_invalid_axis_raises(self):
        """Invalid axis for slice mask should raise."""
        with pytest.raises(ValueError, match="Invalid axis"):
            create_spatial_mask((16, 16), mask_type="slice", axis=5)


class TestSpatialToSequenceMask:
    """Tests for converting spatial masks to sequence masks."""

    @pytest.mark.parametrize("method", ["raster", "hilbert", "zorder"])
    def test_preserves_mask_count(self, method):
        """Conversion should preserve number of masked positions."""
        spatial_mask = torch.rand(8, 8) > 0.5

        sequence_mask = spatial_to_sequence_mask(spatial_mask, rasterization_method=method)

        assert spatial_mask.sum() == sequence_mask.sum()
        assert sequence_mask.shape == (64,)

    def test_works_with_3d(self):
        """Should work with 3D spatial masks."""
        spatial_mask = torch.rand(4, 4, 4) > 0.5

        sequence_mask = spatial_to_sequence_mask(spatial_mask, rasterization_method="raster")

        assert spatial_mask.sum() == sequence_mask.sum()
        assert sequence_mask.shape == (64,)

    def test_unknown_method_raises(self):
        """Unknown rasterization method should raise."""
        spatial_mask = torch.rand(8, 8) > 0.5
        with pytest.raises(ValueError, match="Unknown rasterization_method"):
            spatial_to_sequence_mask(spatial_mask, rasterization_method="invalid")


class TestApplyTokenMask:
    """Tests for applying masks to token sequences."""

    def test_applies_mask_correctly(self):
        """Should replace masked positions with mask_value."""
        tokens = torch.arange(10).unsqueeze(0)  # [1, 10]
        mask = torch.tensor([True, True, False, True, False, True, True, False, True, True])

        masked = apply_token_mask(tokens, mask, mask_value=999)

        # Positions 2, 4, 7 should be masked
        assert masked[0, 2] == 999
        assert masked[0, 4] == 999
        assert masked[0, 7] == 999

        # Other positions should be unchanged
        assert masked[0, 0] == 0
        assert masked[0, 1] == 1
        assert masked[0, 3] == 3

    def test_preserves_input(self):
        """Should not modify original tensor."""
        tokens = torch.arange(10).unsqueeze(0)
        mask = torch.tensor([True, True, False, True, True, True, True, True, True, True])
        original = tokens.clone()

        apply_token_mask(tokens, mask, mask_value=999)

        assert torch.equal(tokens, original)


class TestConfidenceMask:
    """Tests for confidence-based masking."""

    def test_high_confidence_passes(self):
        """High confidence predictions should pass the threshold."""
        # Create logits where first position is very confident
        logits = torch.zeros(1, 4, 10)
        logits[0, 0, 5] = 100.0  # Very confident at position 0
        logits[0, 1, :] = 1.0  # Uniform at position 1

        mask = confidence_mask(logits, threshold=0.5)

        # Position 0 should be True (high confidence)
        assert mask[0, 0]
        # Position 1 should be False (low confidence)
        assert not mask[0, 1]

    def test_threshold_boundary(self):
        """Test behavior at threshold boundary."""
        # Create uniform logits
        logits = torch.zeros(1, 2, 4)  # 4 classes, uniform = 0.25 probability each

        mask_low = confidence_mask(logits, threshold=0.2)  # Should pass
        mask_high = confidence_mask(logits, threshold=0.3)  # Should fail

        assert mask_low[0, 0]  # 0.25 >= 0.2
        assert not mask_high[0, 0]  # 0.25 < 0.3


# ---------------------------------------------------------------------------
# Quantization and pruning
# ---------------------------------------------------------------------------

import torch.nn as nn  # noqa: E402

from medlatents.inference import (  # noqa: E402
    ModelPruner,
    ModelQuantizer,
    PagedKVCache,
    PrunedLinear,
    PruningConfig,
    PruningMethod,
    QuantizationConfig,
    QuantizationMethod,
    QuantizedKVCache,
    QuantizedLinear,
    compute_head_importance,
    compute_scale_zero_point,
    dequantize_tensor,
    inpaint_autoregressive,
    inpaint_diffusion_repaint,
    inpaint_flow_matching,
    inpaint_maskgit,
    inpaint_volume,
    prune_attention_heads,
    quantize_tensor,
)


class TestQuantization:
    @pytest.mark.parametrize("symmetric", [True, False])
    @pytest.mark.parametrize("dtype", ["int8", "int4"])
    @pytest.mark.parametrize("offset", [0.0, 10.0, -10.0])
    def test_round_trip_error_within_half_step(self, symmetric, dtype, offset):
        torch.manual_seed(0)
        x = torch.rand(256) + offset
        scale, zero_point = compute_scale_zero_point(x, dtype=dtype, symmetric=symmetric)
        restored = dequantize_tensor(
            quantize_tensor(x, scale, zero_point, dtype), scale, zero_point
        )
        assert (restored - x).abs().max() <= scale / 2 + 1e-5

    def test_per_channel_scales_follow_channel_dim(self):
        w = torch.randn(3, 8) * torch.tensor([[1.0], [10.0], [100.0]])
        scale, _ = compute_scale_zero_point(w, per_channel=True, channel_dim=0)
        assert scale.shape == (3, 1)
        assert scale[0] < scale[1] < scale[2]

    @pytest.mark.parametrize("per_channel", [True, False])
    def test_quantized_linear_matches_float(self, per_channel):
        torch.manual_seed(0)
        linear = nn.Linear(16, 8)
        q = QuantizedLinear.from_float(linear, per_channel=per_channel)
        x = torch.randn(4, 16)
        torch.testing.assert_close(q(x), linear(x), atol=0.02, rtol=0.02)

    def test_quantized_linear_state_dict_round_trip(self):
        for per_channel in (True, False):
            q = QuantizedLinear.from_float(nn.Linear(4, 1), per_channel=per_channel)
            fresh = QuantizedLinear(4, 1, per_channel=per_channel)
            fresh.load_state_dict(q.state_dict())
            x = torch.randn(2, 4)
            torch.testing.assert_close(fresh(x), q(x))

    def test_smoothquant_preserves_outputs(self):
        """Weights are scaled by s, so inputs must be divided by s."""
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        x = torch.randn(32, 8) * torch.tensor([1, 1, 1, 1, 1, 1, 1, 50.0])
        config = QuantizationConfig(method=QuantizationMethod.SMOOTHQUANT)
        quantized = ModelQuantizer(config).quantize(model, iter([x]))
        rel_err = (quantized(x) - model(x)).norm() / model(x).norm()
        assert rel_err < 0.05


class TestPruning:
    def test_iterative_pruning_reaches_target_sparsity(self):
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        pruned = ModelPruner(PruningConfig(sparsity=0.5, iterative_steps=3)).prune(model)
        layers = [m for m in pruned.modules() if isinstance(m, PrunedLinear)]
        assert len(layers) == 2
        assert all(abs(m.sparsity - 0.5) < 0.05 for m in layers)

    def test_pruning_mask_is_applied(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 8))
        pruned = ModelPruner(PruningConfig(sparsity=0.5)).prune(model)[0]
        x = torch.randn(3, 8)
        expected = x @ (model[0].weight * pruned.mask).T + model[0].bias
        torch.testing.assert_close(pruned(x), expected)

    def test_wanda_uses_each_layers_own_inputs(self):
        """Layer 2's input feature 0 is huge, so WANDA must keep its small weight."""
        first = nn.Linear(2, 3, bias=False)
        first.weight.data = torch.tensor([[1000.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        second = nn.Linear(3, 1, bias=False)
        second.weight.data = torch.tensor([[0.01, 1.0, 1.0]])
        model = nn.Sequential(first, second)

        config = PruningConfig(method=PruningMethod.WANDA, sparsity=0.34)
        pruned = ModelPruner(config).prune(model, iter([torch.randn(64, 2)]))

        assert pruned[1].mask[0, 0] == 1  # magnitude alone would prune this weight
        assert pruned[1].mask.sum() == 2

    def test_head_importance_and_head_pruning(self):
        from medlatents.autoregressive import AutoregressiveTransformer

        model = AutoregressiveTransformer(
            seq_length=8, vocab_size=8, hidden_size=16, depth=2, num_heads=2
        )
        importance = compute_head_importance(model, iter([]), num_layers=2, num_heads=2)
        assert (importance > 0).all()

        pruned = prune_attention_heads(model, {0: [1]}, num_heads=2, head_dim=8)
        importance = compute_head_importance(pruned, iter([]), num_layers=2, num_heads=2)
        assert importance[0, 1] == 0
        assert importance[0, 0] > 0 and (importance[1] > 0).all()


class TestKVCaches:
    def test_paged_cache_layers_share_token_slots(self):
        cache = PagedKVCache(
            num_layers=2,
            num_heads=2,
            head_dim=4,
            block_size=2,
            num_blocks=8,
            dtype=torch.float32,
            device="cpu",
        )
        keys = torch.randn(3, 2, 1, 2, 1, 4)  # token, layer, [1, heads, 1, dim]
        for t in range(3):
            for layer in range(2):
                cache.append(0, layer, keys[t, layer], keys[t, layer] + 1)
        assert cache.sequence_lengths[0] == 3
        for layer in range(2):
            k, v = cache.get(0, layer)
            expected = keys[:, layer, 0, :, 0].transpose(0, 1).unsqueeze(0)  # [1, heads, 3, dim]
            torch.testing.assert_close(k, expected)
            torch.testing.assert_close(v, expected + 1)

    def test_quantized_kv_cache_round_trip(self):
        cache = QuantizedKVCache(num_layers=1)
        k = torch.randn(2, 2, 5, 8)
        cache.update(0, (k, k * 2))
        k_out, v_out = cache.get(0)
        step = k.abs().amax(-1, keepdim=True) / 127
        assert ((k_out - k).abs() <= step / 2 + 1e-6).all()
        assert ((v_out - 2 * k).abs() <= step + 1e-6).all()


# ---------------------------------------------------------------------------
# Inpainting
# ---------------------------------------------------------------------------


class _Successor(nn.Module):
    """Causal toy model: token i is always followed by token (i + 1) % vocab."""

    def __init__(self, vocab: int = 6):
        super().__init__()
        self.vocab = vocab

    def forward(self, x):
        return torch.nn.functional.one_hot((x + 1) % self.vocab, self.vocab).float() * 50


class _ConstantLogits(nn.Module):
    """Predicts `token` everywhere, whatever the call signature."""

    def __init__(self, vocab: int, token: int):
        super().__init__()
        self.vocab_size = vocab
        self.token = token

    def forward(self, *args, **kwargs):
        x = args[0] if args else next(v for k, v in kwargs.items() if k in ("x", "x_t"))
        return (
            torch.nn.functional.one_hot(torch.full_like(x, self.token), self.vocab_size).float()
            * 50
        )


class TestInpainting:
    def test_autoregressive_uses_next_token_alignment(self):
        tokens = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1]])
        mask = torch.tensor([1, 1, 0, 0, 1, 1, 0, 1], dtype=torch.bool)
        corrupted = torch.where(mask, tokens, torch.zeros_like(tokens))
        out = inpaint_autoregressive(_Successor(), corrupted, mask, mask_token=0, top_p=None)
        assert torch.equal(out, tokens)

    def test_autoregressive_rejects_masked_first_token(self):
        mask = torch.tensor([0, 1, 1], dtype=torch.bool)
        with pytest.raises(ValueError, match="first token"):
            inpaint_autoregressive(_Successor(), torch.zeros(1, 3, dtype=torch.long), mask, 0)

    def test_maskgit_commits_tokens_once(self):
        """Tokens unmasked at one step must not be resampled at later steps."""
        torch.manual_seed(0)
        tokens = torch.randint(0, 8, (2, 16))
        mask = torch.rand(2, 16) > 0.5
        seen = []

        class Recorder(nn.Module):
            def forward(self, x):
                seen.append(x.clone())
                return torch.randn(*x.shape, 9)

        out = inpaint_maskgit(Recorder(), tokens, mask, mask_token=8, num_steps=6)

        assert torch.equal(out[mask], tokens[mask])
        assert (out != 8).all()
        for before, after in zip(seen, seen[1:] + [out]):
            committed = before != 8
            assert torch.equal(after[committed], before[committed])
        remaining = [int((x == 8).sum()) for x in seen]
        assert remaining == sorted(remaining, reverse=True) and remaining[-1] < remaining[0]

    def test_flow_matching_keeps_known_and_fills_unknown(self):
        torch.manual_seed(0)
        tokens = torch.randint(0, 8, (2, 16))
        mask = torch.rand(16) > 0.5
        out = inpaint_flow_matching(
            _ConstantLogits(8, 3), tokens, mask, mask_token=8, num_steps=10, vocab_size=8
        )
        assert torch.equal(out[:, mask], tokens[:, mask])
        assert (out[:, ~mask] == 3).all()

    @pytest.mark.parametrize("transition", ["uniform", "absorbing"])
    def test_repaint_keeps_known_and_fills_unknown(self, transition):
        from medlatents.diffusion.d3pm import D3PM

        torch.manual_seed(0)
        diffusion = D3PM(num_classes=6, num_timesteps=12, transition_type=transition)
        model = _ConstantLogits(diffusion.effective_num_classes, 3)
        tokens = torch.randint(0, 6, (2, 10))
        mask = torch.rand(10) > 0.5
        out = inpaint_diffusion_repaint(
            model, diffusion, tokens, mask, jump_length=4, jump_n_sample=2
        )
        assert torch.equal(out[:, mask], tokens[:, mask])
        assert (out[:, ~mask] == 3).all()

    def test_inpaint_volume_diffusion_dispatch(self):
        from medlatents.diffusion.d3pm import D3PM

        class _Tokenizer:
            def encode(self, volume):
                return volume.flatten(1).long()

            def detokenize(self, tokens):
                return tokens.float()

        diffusion = D3PM(num_classes=6, num_timesteps=8, transition_type="uniform")
        volume = torch.randint(0, 6, (1, 4, 4)).float()
        mask = torch.ones(4, 4, dtype=torch.bool)
        mask[1:3, 1:3] = False
        out = inpaint_volume(
            _ConstantLogits(6, 3),
            _Tokenizer(),
            volume,
            mask,
            model_type="diffusion",
            rasterization_method="raster",
            diffusion=diffusion,
            jump_n_sample=1,
        )
        assert out.shape == (1, 16)
        assert (out == 3).sum() >= 4

    def test_super_resolve_slices_keeps_centred_slices(self):
        from medlatents.inference import super_resolve_slices

        class _Tokenizer:
            def encode(self, volume):
                return volume.round().long().clamp(0, 7).flatten(1)

            def detokenize(self, tokens):
                return tokens.view(1, 1, 9, 2, 2).float()

        torch.manual_seed(0)
        volume = torch.randint(0, 8, (1, 1, 3, 2, 2)).float()
        out = super_resolve_slices(
            _ConstantLogits(9, 3),
            _Tokenizer(),
            volume,
            target_slices=9,
            rasterization_method="raster",
            mask_token=8,
            num_steps=2,
        )
        assert out.shape == (1, 1, 9, 2, 2)
        # factor 3: kept slices 1, 4, 7 coincide with the original slices
        torch.testing.assert_close(out[:, :, 1::3], volume)

    def test_inpaint_volume_rejects_voxel_resolution_mask(self):
        class _Downsampling:
            def encode(self, volume):
                return torch.zeros(1, 4, dtype=torch.long)

        with pytest.raises(ValueError, match="token grid"):
            inpaint_volume(
                _ConstantLogits(9, 3),
                _Downsampling(),
                torch.zeros(1, 4, 4),
                torch.ones(4, 4, dtype=torch.bool),
                model_type="maskgit",
                rasterization_method="raster",
                mask_token=8,
            )
