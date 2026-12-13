"""Tests for data loader validation behavior."""

import pytest
import torch

from medlatents.data.tokenized_datasets import (
    get_latent_dataloaders,
    get_tokenized_dataloaders,
    validate_continuous_latents,
    validate_discrete_tokens,
    validate_image_for_tokenization,
)


def test_get_tokenized_dataloaders_requires_tokenizer():
    with pytest.raises(ValueError, match="tokenizer is required"):
        get_tokenized_dataloaders("data/train/*.nii.gz", "data/val/*.nii.gz", tokenizer=None)


def test_get_latent_dataloaders_requires_tokenizer():
    with pytest.raises(ValueError, match="tokenizer is required"):
        get_latent_dataloaders("data/train/*.nii.gz", "data/val/*.nii.gz", tokenizer=None)


class TestValidateDiscreteTokens:
    """Tests for discrete token validation."""

    def test_valid_tokens_pass(self):
        """Valid tokens should pass without error."""
        tokens = torch.randint(0, 100, (4, 32), dtype=torch.long)
        validate_discrete_tokens(tokens, vocab_size=100)
        assert tokens.shape == (4, 32)

    def test_valid_tokens_with_special(self):
        """Tokens including special tokens should pass when allowed."""
        tokens = torch.randint(0, 104, (4, 32), dtype=torch.long)
        validate_discrete_tokens(tokens, vocab_size=100, allow_special=True)
        assert tokens.dtype == torch.long

    def test_wrong_dtype_raises(self):
        """Non-long dtype should raise TypeError."""
        tokens = torch.randint(0, 100, (4, 32), dtype=torch.int32)
        with pytest.raises(TypeError, match="Expected dtype torch.long"):
            validate_discrete_tokens(tokens, vocab_size=100)

    def test_float_dtype_raises(self):
        """Float dtype should raise TypeError."""
        tokens = torch.randn(4, 32)
        with pytest.raises(TypeError, match="Expected dtype torch.long"):
            validate_discrete_tokens(tokens, vocab_size=100)

    def test_wrong_ndim_raises(self):
        """3D tensor should raise ValueError."""
        tokens = torch.randint(0, 100, (4, 32, 8), dtype=torch.long)
        with pytest.raises(ValueError, match="Expected 1D.*or 2D"):
            validate_discrete_tokens(tokens, vocab_size=100)

    def test_negative_values_raise(self):
        """Negative token values should raise ValueError."""
        tokens = torch.randint(-10, 100, (4, 32), dtype=torch.long)
        with pytest.raises(ValueError, match="Contains negative values"):
            validate_discrete_tokens(tokens, vocab_size=100)

    def test_out_of_range_raises(self):
        """Token values >= vocab_size should raise ValueError."""
        tokens = torch.randint(0, 150, (4, 32), dtype=torch.long)
        with pytest.raises(ValueError, match="Contains out-of-range values"):
            validate_discrete_tokens(tokens, vocab_size=100, allow_special=False)

    def test_special_tokens_rejected_when_disallowed(self):
        """Special token values should raise when allow_special=False."""
        tokens = torch.tensor([[100, 101, 102]], dtype=torch.long)  # special tokens
        with pytest.raises(ValueError, match="Contains out-of-range values"):
            validate_discrete_tokens(tokens, vocab_size=100, allow_special=False)

    def test_1d_tokens_valid(self):
        """1D tensor should be valid."""
        tokens = torch.randint(0, 100, (32,), dtype=torch.long)
        validate_discrete_tokens(tokens, vocab_size=100)
        assert tokens.ndim == 1

    def test_empty_tokens_valid(self):
        """Empty tensor should pass (edge case)."""
        tokens = torch.empty(0, dtype=torch.long)
        validate_discrete_tokens(tokens, vocab_size=100)
        assert len(tokens) == 0


class TestValidateContinuousLatents:
    """Tests for continuous latent validation."""

    def test_valid_4d_latents_pass(self):
        """Valid 4D latents should pass."""
        latents = torch.randn(4, 8, 16, 16)
        validate_continuous_latents(latents)

    def test_valid_5d_latents_pass(self):
        """Valid 5D latents should pass."""
        latents = torch.randn(4, 8, 8, 16, 16)
        validate_continuous_latents(latents)

    def test_wrong_dtype_raises(self):
        """Non-floating dtype should raise TypeError."""
        latents = torch.randint(0, 100, (4, 8, 16, 16))
        with pytest.raises(TypeError, match="Expected floating dtype"):
            validate_continuous_latents(latents)

    def test_wrong_ndim_raises(self):
        """3D tensor should raise ValueError."""
        latents = torch.randn(4, 8, 16)
        with pytest.raises(ValueError, match="Expected 4D.*or 5D"):
            validate_continuous_latents(latents)

    def test_nan_raises(self):
        """Tensor with NaN should raise ValueError."""
        latents = torch.randn(4, 8, 16, 16)
        latents[0, 0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="Contains non-finite values"):
            validate_continuous_latents(latents)

    def test_inf_raises(self):
        """Tensor with Inf should raise ValueError."""
        latents = torch.randn(4, 8, 16, 16)
        latents[0, 0, 0, 0] = float("inf")
        with pytest.raises(ValueError, match="Contains non-finite values"):
            validate_continuous_latents(latents)

    def test_wrong_channels_raises(self):
        """Wrong channel count should raise ValueError."""
        latents = torch.randn(4, 8, 16, 16)
        with pytest.raises(ValueError, match="Expected 16 channels"):
            validate_continuous_latents(latents, expected_channels=16)

    def test_fp16_valid(self):
        """float16 should be valid."""
        latents = torch.randn(4, 8, 16, 16, dtype=torch.float16)
        validate_continuous_latents(latents)

    def test_bf16_valid(self):
        """bfloat16 should be valid."""
        latents = torch.randn(4, 8, 16, 16, dtype=torch.bfloat16)
        validate_continuous_latents(latents)


class TestValidateImageForTokenization:
    """Tests for image validation before tokenization."""

    def test_valid_3d_image_pass(self):
        """Valid 3D image should pass."""
        image = torch.randn(1, 64, 64)
        validate_image_for_tokenization(image)

    def test_valid_4d_image_pass(self):
        """Valid 4D image should pass."""
        image = torch.randn(1, 32, 64, 64)
        validate_image_for_tokenization(image)

    def test_wrong_dtype_raises(self):
        """Non-floating dtype should raise TypeError."""
        image = torch.randint(0, 255, (1, 64, 64))
        with pytest.raises(TypeError, match="Expected floating dtype"):
            validate_image_for_tokenization(image)

    def test_wrong_ndim_raises(self):
        """2D tensor should raise ValueError."""
        image = torch.randn(64, 64)
        with pytest.raises(ValueError, match="Expected 3D.*or 4D"):
            validate_image_for_tokenization(image)

    def test_5d_raises(self):
        """5D tensor should raise ValueError (needs batch dim added differently)."""
        image = torch.randn(1, 1, 32, 64, 64)
        with pytest.raises(ValueError, match="Expected 3D.*or 4D"):
            validate_image_for_tokenization(image)

    def test_nan_raises(self):
        """Image with NaN should raise ValueError."""
        image = torch.randn(1, 64, 64)
        image[0, 0, 0] = float("nan")
        with pytest.raises(ValueError, match="Contains non-finite values"):
            validate_image_for_tokenization(image)


class TestEncodeLatentsFallback:
    """Tests for _encode_latents method resolution."""

    def test_tokenize_method_preferred(self):
        """tokenize() method should be called first if available."""
        from medlatents.data.tokenized_datasets import ContinuousLatentDataset

        class MockTokenizer:
            def tokenize(self, x, **kwargs):
                return x * 2  # Simple transform to verify this method was called

            def encode(self, x, **kwargs):
                return (x * 3, None)  # Different transform

        tokenizer = MockTokenizer()
        dataset = ContinuousLatentDataset.__new__(ContinuousLatentDataset)
        dataset.tokenizer = tokenizer
        dataset.tokenizer_kwargs = {}
        dataset.flatten = False
        dataset.channel_first = False

        data = torch.randn(1, 4, 8, 8)
        result = dataset._encode_latents(data)

        # Should use tokenize (multiply by 2), not encode (multiply by 3)
        expected = data * 2
        assert torch.allclose(result, expected), "tokenize() should be preferred over encode()"

    def test_encode_tuple_extraction(self):
        """encode() returning tuple should extract first element."""
        from medlatents.data.tokenized_datasets import ContinuousLatentDataset

        class MockTokenizer:
            def encode(self, x, **kwargs):
                latents = x * 2
                extras = {"some": "metadata"}
                return (latents, extras)

        tokenizer = MockTokenizer()
        dataset = ContinuousLatentDataset.__new__(ContinuousLatentDataset)
        dataset.tokenizer = tokenizer
        dataset.tokenizer_kwargs = {}
        dataset.flatten = False
        dataset.channel_first = False

        data = torch.randn(1, 4, 8, 8)
        result = dataset._encode_latents(data)

        expected = data * 2
        assert torch.allclose(result, expected), "encode() tuple should extract latents"

    def test_encode_non_tuple_passthrough(self):
        """encode() returning non-tuple should pass through."""
        from medlatents.data.tokenized_datasets import ContinuousLatentDataset

        class MockTokenizer:
            def encode(self, x, **kwargs):
                return x * 2  # Returns tensor directly, not tuple

        tokenizer = MockTokenizer()
        dataset = ContinuousLatentDataset.__new__(ContinuousLatentDataset)
        dataset.tokenizer = tokenizer
        dataset.tokenizer_kwargs = {}
        dataset.flatten = False
        dataset.channel_first = False

        data = torch.randn(1, 4, 8, 8)
        result = dataset._encode_latents(data)

        expected = data * 2
        assert torch.allclose(result, expected), "encode() non-tuple should pass through"

    def test_encode_latents_method(self):
        """encode_latents() method should be used if tokenize not available."""
        from medlatents.data.tokenized_datasets import ContinuousLatentDataset

        class MockTokenizer:
            def encode_latents(self, x, **kwargs):
                return x * 4

            def encode(self, x, **kwargs):
                return (x * 3, None)

        tokenizer = MockTokenizer()
        dataset = ContinuousLatentDataset.__new__(ContinuousLatentDataset)
        dataset.tokenizer = tokenizer
        dataset.tokenizer_kwargs = {}
        dataset.flatten = False
        dataset.channel_first = False

        data = torch.randn(1, 4, 8, 8)
        result = dataset._encode_latents(data)

        # Should use encode_latents (multiply by 4), not encode (multiply by 3)
        expected = data * 4
        assert torch.allclose(result, expected), "encode_latents() should be used before encode()"

    def test_no_method_raises_attribute_error(self):
        """Missing all encode methods should raise AttributeError."""
        from medlatents.data.tokenized_datasets import ContinuousLatentDataset

        class MockTokenizer:
            def forward(self, x, **kwargs):  # forward should NOT be used
                return x

        tokenizer = MockTokenizer()
        dataset = ContinuousLatentDataset.__new__(ContinuousLatentDataset)
        dataset.tokenizer = tokenizer
        dataset.tokenizer_kwargs = {}
        dataset.flatten = False
        dataset.channel_first = False

        data = torch.randn(1, 4, 8, 8)
        with pytest.raises(AttributeError, match="does not expose"):
            dataset._encode_latents(data)

    def test_forward_not_used_as_fallback(self):
        """forward() should NOT be used as encoding fallback."""
        from medlatents.data.tokenized_datasets import ContinuousLatentDataset

        class MockTokenizer:
            def forward(self, x, **kwargs):
                return x * 5  # Should not be called

            def __call__(self, x, **kwargs):
                return x * 6  # Should not be called

        tokenizer = MockTokenizer()
        dataset = ContinuousLatentDataset.__new__(ContinuousLatentDataset)
        dataset.tokenizer = tokenizer
        dataset.tokenizer_kwargs = {}
        dataset.flatten = False
        dataset.channel_first = False

        data = torch.randn(1, 4, 8, 8)
        # Should raise because tokenize/encode_latents/encode are all missing
        with pytest.raises(AttributeError, match="does not expose"):
            dataset._encode_latents(data)


class _RandomDataset(torch.utils.data.Dataset):
    """Returns a draw from numpy's global RNG, to observe per-worker seeding."""

    def __len__(self):
        return 8

    def __getitem__(self, idx):
        import numpy as np

        return torch.tensor(np.random.randint(0, 2**31 - 1))


def _epoch_draws(loader):
    return torch.cat(list(loader)).tolist()


class TestDataloaderSeeding:
    def _loaders(self, seed):
        from medlatents.data.tokenized_datasets import _make_loaders

        ds = _RandomDataset()
        return _make_loaders(ds, ds, batch_size=4, num_workers=2, pin_memory=False, seed=seed)

    def test_worker_rng_differs_between_epochs(self):
        """Regression: workers were reseeded with seed + worker_id every epoch,
        so random augmentations repeated identically each epoch."""
        train, _ = self._loaders(seed=0)
        assert sorted(_epoch_draws(train)) != sorted(_epoch_draws(train))

    def test_same_seed_is_reproducible(self):
        a, _ = self._loaders(seed=123)
        b, _ = self._loaders(seed=123)
        assert _epoch_draws(a) == _epoch_draws(b)

    def test_validation_does_not_perturb_training_stream(self):
        """Regression: train and val shared one generator, so running validation
        changed the next training epoch's shuffling/worker seeds."""
        a_train, a_val = self._loaders(seed=7)
        b_train, _ = self._loaders(seed=7)
        _epoch_draws(a_train)
        _epoch_draws(a_val)  # only run A consumes the val loader
        _epoch_draws(b_train)
        assert _epoch_draws(a_train) == _epoch_draws(b_train)


class TestContinuousLatentChannelAxis:
    @staticmethod
    def _dataset(tokenizer):
        from medlatents.data.tokenized_datasets import ContinuousLatentDataset

        ds = ContinuousLatentDataset.__new__(ContinuousLatentDataset)
        ds.tokenizer = tokenizer
        ds.tokenizer_kwargs = {}
        ds.flatten = False
        ds.channel_first = True
        return ds

    def test_channel_first_latents_are_left_alone(self):
        """Regression: (B, C, H, W) latents with C != W were permuted to (B, W, C, H)."""

        class Tok:
            latent_channels = 4

            def encode(self, x):
                return x, None

        z = torch.randn(1, 4, 8, 8)
        assert torch.equal(self._dataset(Tok())._encode_latents(z), z)

    def test_channel_last_latents_are_moved(self):
        class Tok:
            latent_channels = 4

            def encode(self, x):
                return x, None

        z = torch.randn(1, 8, 8, 4)
        out = self._dataset(Tok())._encode_latents(z)
        assert torch.equal(out, z.movedim(-1, 1))

    def test_unknown_channel_count_is_not_guessed(self):
        class Tok:
            def encode(self, x):
                return x, None

        z = torch.randn(1, 4, 8, 8)
        assert torch.equal(self._dataset(Tok())._encode_latents(z), z)


class _ToyTokenizer:
    def tokenize(self, x):
        return (x.clamp(0, 0.999) * 10).long().flatten(1)


def _write_images(tmp_path, n=3):
    import numpy as np

    for i in range(n):
        np.save(tmp_path / f"img_{i}.npy", np.random.rand(4, 4).astype("float32"))
    return str(tmp_path / "*.npy")


class TestPretokenizeDataset:
    """Regression: default_collate merged the per-sample metadata dicts, so the
    consolidated file stored dict keys as metadata and the per-file mode crashed."""

    @pytest.mark.parametrize("consolidate", [True, False])
    def test_metadata_is_per_sample(self, tmp_path, consolidate):
        from medlatents.data.tokenized_datasets import PreTokenizedDataset, pretokenize_dataset

        pattern = _write_images(tmp_path)
        out = tmp_path / "out"
        pretokenize_dataset(
            pattern,
            str(out),
            _ToyTokenizer(),
            consolidate=consolidate,
            num_workers=0,
            batch_size=2,
            normalize=False,
        )
        if consolidate:
            ds = PreTokenizedDataset(
                str(out / "tokens.pt"), consolidated=True, return_metadata=True
            )
        else:
            ds = PreTokenizedDataset(str(out / "tokens_*.pt"), return_metadata=True)
        assert len(ds) == 3
        paths = []
        for i in range(3):
            tokens, meta = ds[i]
            assert tokens.shape == (16,)
            paths.append(meta["file_path"])
        assert sorted(paths) == sorted(str(p) for p in tmp_path.glob("*.npy"))


class TestPairedDatasetMaskToken:
    def test_mask_token_zero_is_accepted(self, tmp_path):
        """Regression: mask_token=0 was rejected because the check used truthiness."""
        from medlatents.data.tokenized_datasets import PairedDataset

        ds = PairedDataset(
            _write_images(tmp_path, n=1),
            tokenizer=_ToyTokenizer(),
            use_cache=False,
            mask_ratio=0.5,
            mask_token=0,
            normalize=False,
        )
        masked, _, meta = ds[0]
        assert meta["masked"] is True
        assert (masked == 0).sum() >= 8  # half of the 16 positions now hold the mask id
