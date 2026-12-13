"""DPO for discrete token models: autoregressive (exact log-likelihood) and
MaskGIT (pseudo-likelihood)."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from torch import Tensor

from ..configs import PostTrainingConfig
from .base import BaseDPOTrainer


class AutoregressiveDPOTrainer(BaseDPOTrainer):
    """DPO for autoregressive models: ``log p(x) = sum_{i>=2} log p(x_i | x_{<i})``.

    The model is called as ``model(x[:, :-1])`` and must return next-token
    logits, as ``AutoregressiveTransformer`` does. The first token is the
    conditioning/start token and is not scored.

    Example:
        >>> from medlatents.autoregressive import AutoregressiveTransformer
        >>> model = AutoregressiveTransformer(vocab_size=1024, ...)
        >>> ref_model = copy.deepcopy(model)
        >>> trainer = AutoregressiveDPOTrainer(model, ref_model, config)
        >>> trainer.train(preference_dataset)
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        accelerator: Accelerator | None = None,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__(model, ref_model, config, accelerator)
        if vocab_size is None:
            if hasattr(model, "vocab_size"):
                vocab_size = model.vocab_size
            elif hasattr(model, "config") and hasattr(model.config, "vocab_size"):
                vocab_size = model.config.vocab_size
            else:
                raise ValueError(
                    "vocab_size must be provided or model must have vocab_size attribute"
                )

        self.vocab_size = vocab_size

    def compute_logprobs(self, model: nn.Module, samples: Tensor, **kwargs: Any) -> Tensor:
        log_probs = F.log_softmax(model(samples[:, :-1], **kwargs), dim=-1)
        return log_probs.gather(-1, samples[:, 1:].unsqueeze(-1)).squeeze(-1).sum(dim=-1)


class MaskGITDPOTrainer(BaseDPOTrainer):
    """DPO for bidirectional (MaskGIT) models using the pseudo-likelihood
    ``sum_i log p(x_i | x_{-i})`` as the sequence score.

    ``likelihood_strategy``:

    - ``"full"``: mask each position in turn (seq_len forward passes).
    - ``"random"``: ``num_mask_samples`` random positions, rescaled to seq_len.
    - ``"parallel"``: one forward pass with ~15% of positions masked at once,
      rescaled to seq_len. Cheapest and noisiest; it is not the pseudo-likelihood
      itself, since each masked token is predicted without the other masked ones.

    The model is called as ``model(x_masked, mask=mask)``. The mask token is
    ``model.mask_token``, else ``model.special_tokens.mask``, else ``vocab_size``.
    """

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        accelerator: Accelerator | None = None,
        vocab_size: int | None = None,
        likelihood_strategy: Literal["full", "random", "parallel"] = "parallel",
        num_mask_samples: int = 16,
    ) -> None:
        super().__init__(model, ref_model, config, accelerator)
        if vocab_size is None:
            if not hasattr(model, "vocab_size"):
                raise ValueError("vocab_size must be provided")
            vocab_size = model.vocab_size
        self.vocab_size = vocab_size
        self.likelihood_strategy = likelihood_strategy
        self.num_mask_samples = num_mask_samples

        if hasattr(model, "mask_token"):
            self.mask_token = model.mask_token
        elif getattr(model, "special_tokens", None) is not None:
            self.mask_token = model.special_tokens.mask
        else:
            self.mask_token = vocab_size

    def compute_logprobs(self, model: nn.Module, samples: Tensor, **kwargs: Any) -> Tensor:
        if self.likelihood_strategy == "full":
            return self._compute_full_pseudolikelihood(model, samples, **kwargs)
        if self.likelihood_strategy == "random":
            return self._compute_random_pseudolikelihood(model, samples, **kwargs)
        return self._compute_parallel_pseudolikelihood(model, samples, **kwargs)

    def _compute_full_pseudolikelihood(
        self, model: nn.Module, samples: Tensor, **kwargs: Any
    ) -> Tensor:
        """Exact pseudo-likelihood: one forward pass per position."""
        return self._pseudolikelihood_at(model, samples, range(samples.shape[1]), **kwargs)

    def _compute_random_pseudolikelihood(
        self, model: nn.Module, samples: Tensor, **kwargs: Any
    ) -> Tensor:
        """Pseudo-likelihood over ``num_mask_samples`` random positions, rescaled to seq_len."""
        seq_len = samples.shape[1]
        k = min(self.num_mask_samples, seq_len)
        positions = torch.randperm(seq_len, device=samples.device)[:k].tolist()
        return self._pseudolikelihood_at(model, samples, positions, **kwargs) * (seq_len / k)

    def _pseudolikelihood_at(
        self, model: nn.Module, samples: Tensor, positions: Any, **kwargs: Any
    ) -> Tensor:
        """Sum over ``positions`` of log p(x_i | x_{-i}), masking one position at a time."""
        batch_size, seq_len = samples.shape
        total = torch.zeros(batch_size, device=samples.device)
        for pos in positions:
            mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=samples.device)
            mask[:, pos] = True
            masked = samples.masked_fill(mask, self.mask_token)
            log_probs = F.log_softmax(model(masked, mask=mask, **kwargs)[:, pos], dim=-1)
            total = total + log_probs.gather(-1, samples[:, pos : pos + 1]).squeeze(-1)
        return total

    def _compute_parallel_pseudolikelihood(
        self, model: nn.Module, samples: Tensor, **kwargs: Any
    ) -> Tensor:
        batch_size, seq_len = samples.shape
        device = samples.device
        mask = torch.rand(batch_size, seq_len, device=device) < 0.15
        # Mask one random position in samples where nothing was masked.
        empty = ~mask.any(dim=1)
        random_pos = torch.randint(0, seq_len, (batch_size,), device=device)
        mask[empty, random_pos[empty]] = True
        logits = model(samples.masked_fill(mask, self.mask_token), mask=mask, **kwargs)
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, samples.unsqueeze(-1)).squeeze(-1)
        num_masked = mask.sum(dim=1)
        return (token_log_probs * mask).sum(dim=1) * (seq_len / num_masked)


class DiscreteDPOTrainer(BaseDPOTrainer):
    """Builds an :class:`AutoregressiveDPOTrainer` or :class:`MaskGITDPOTrainer`
    for ``model`` and delegates every method and attribute to it.

    ``model_type`` is detected from the class name (``maskgit``/``mask`` ->
    MaskGIT; ``autoreg``/``gpt``/``causal`` -> autoregressive), then from a
    ``mask_token`` or ``special_tokens.mask`` attribute (MaskGIT), defaulting to
    autoregressive. Extra ``**kwargs`` go to the MaskGIT trainer.
    """

    _own_attributes = ("_trainer", "model_type")

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module | None,
        config: PostTrainingConfig,
        accelerator: Accelerator | None = None,
        model_type: Literal["autoreg", "maskgit"] | None = None,
        vocab_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        if model_type is None:
            model_type = self._detect_model_type(model)
        if model_type == "autoreg":
            trainer = AutoregressiveDPOTrainer(model, ref_model, config, accelerator, vocab_size)
        elif model_type == "maskgit":
            trainer = MaskGITDPOTrainer(model, ref_model, config, accelerator, vocab_size, **kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        self.model_type = model_type
        self._trainer = trainer

    # State (model, optimizer, global_step, ...) lives on the wrapped trainer only.
    def __getattr__(self, name: str) -> Any:
        if name in DiscreteDPOTrainer._own_attributes:
            raise AttributeError(name)
        return getattr(self._trainer, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in DiscreteDPOTrainer._own_attributes:
            object.__setattr__(self, name, value)
        else:
            setattr(self._trainer, name, value)

    @staticmethod
    def _detect_model_type(model: nn.Module) -> Literal["autoreg", "maskgit"]:
        class_name = model.__class__.__name__.lower()
        if "maskgit" in class_name or "mask" in class_name:
            return "maskgit"
        if "autoreg" in class_name or "gpt" in class_name or "causal" in class_name:
            return "autoreg"
        if hasattr(model, "mask_token") or hasattr(getattr(model, "special_tokens", None), "mask"):
            return "maskgit"
        return "autoreg"

    def compute_logprobs(self, model: nn.Module, samples: Tensor, **kwargs: Any) -> Tensor:
        return self._trainer.compute_logprobs(model, samples, **kwargs)

    def prepare_batch(self, batch: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, dict[str, Any]]:
        return self._trainer.prepare_batch(batch)

    def train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        return self._trainer.train_step(batch)

    def train(self, *args: Any, **kwargs: Any) -> dict[str, list[float]]:
        return self._trainer.train(*args, **kwargs)

    def validate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        return self._trainer.validate(*args, **kwargs)

    def save_checkpoint(self, *args: Any, **kwargs: Any) -> None:
        return self._trainer.save_checkpoint(*args, **kwargs)

    def load_checkpoint(self, *args: Any, **kwargs: Any) -> None:
        return self._trainer.load_checkpoint(*args, **kwargs)


__all__ = [
    "AutoregressiveDPOTrainer",
    "MaskGITDPOTrainer",
    "DiscreteDPOTrainer",
]
