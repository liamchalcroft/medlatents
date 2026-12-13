"""Integrated Bayesian Flow Transformer."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int

from ..configs import create_model_variants
from ..networks.diffusion_transformer import DiscreteDiT
from ..utils import SpecialTokenIds, resolve_special_tokens


class BayesianFlowTransformer(DiscreteDiT):
    """Discrete-data Bayesian Flow Network (Graves et al., 2023) on a DiT backbone.

    Accuracy schedule: ``beta(t) = (beta * t) ** 2``, i.e. the ``beta`` argument is
    ``sqrt(beta(1))`` in the paper's notation. The continuous-time accuracy rate is
    ``alpha(t) = 2 beta**2 t`` and the n-step accuracies ``alpha_i = beta**2 (2i - 1) / n**2``
    sum to ``beta(1)`` for any n.

    Deviation from the paper: the backbone embeds token ids, so instead of the input
    distribution theta the network sees one token drawn from theta. Training draws that
    token from the Bayesian flow distribution at ``beta(t)``, which is what sampling feeds
    it, so the two stay consistent.
    """

    def __init__(
        self,
        seq_length: int,
        vocab_size: int,
        hidden_size: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        class_dropout_prob: float = 0.0,
        num_classes: int = 0,
        rope_theta: float = 10000.0,
        allow_dynamic_seq_length: bool = True,
        chunk_size: int | None = None,
        masked: bool = False,
        gradient_checkpointing: bool = True,
        num_steps: int = 1000,
        beta: float = 1.0,
        sigma_schedule: str | None = None,
        special_tokens: SpecialTokenIds | None = None,
        add_special_tokens: bool = True,
    ) -> None:
        extended_vocab, resolved_special = resolve_special_tokens(
            vocab_size,
            special_tokens=special_tokens,
            add_special_tokens=add_special_tokens,
        )

        super().__init__(
            seq_length=seq_length,
            vocab_size=extended_vocab,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            class_dropout_prob=class_dropout_prob,
            num_classes=num_classes,
            rope_theta=rope_theta,
            allow_dynamic_seq_length=allow_dynamic_seq_length,
            chunk_size=chunk_size,
            masked=masked,
            gradient_checkpointing=gradient_checkpointing,
        )

        self.base_vocab_size = vocab_size
        self.special_tokens = resolved_special
        self.num_steps = num_steps
        self.beta = beta
        # Unused; kept so existing configs and checkpoints that pass it still load.
        self.sigma_schedule = sigma_schedule or "cosine"
        self.vocab_size = self.final_layer[-1].out_features
        # Number of categories K (the token vocabulary, not class-conditioning labels).
        self.num_classes = self.vocab_size

        forbidden: set[int] = set()
        if self.special_tokens is not None:
            forbidden.update({self.special_tokens.pad, self.special_tokens.mask})
        self._forbidden_tokens = forbidden

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # ------------------------------------------------------------------
    # Flow utilities

    def get_accuracy(
        self,
        t: Float[torch.Tensor, "batch"],
        continuous_time: bool = True,
        num_steps: int | None = None,
    ) -> Float[torch.Tensor, "batch"]:
        """Accuracy rate.

        Continuous time: ``alpha(t) = 2 beta**2 t`` for ``t`` in [0, 1].
        Discrete time: ``t`` holds 0-based step indices ``i - 1`` and the result is
        ``alpha_i = beta**2 (2i - 1) / n**2`` with ``n = num_steps`` (default
        ``self.num_steps``). Pass the sampler's step count when it differs from training.
        """
        if continuous_time:
            return 2 * (self.beta**2) * t
        n = num_steps or self.num_steps
        i = t.long() + 1
        return (self.beta / n) ** 2 * (2 * i - 1)

    def _flow_accuracy(self, t: torch.Tensor) -> torch.Tensor:
        """Cumulative accuracy ``beta(t) = (beta t)**2``."""
        return (self.beta * t) ** 2

    def get_prior_params(
        self,
        batch_size: int,
        seq_len: int,
    ) -> Float[torch.Tensor, "batch seq classes"]:
        """Uniform prior, as logits."""
        return torch.zeros(
            batch_size,
            seq_len,
            self.num_classes,
            device=self.device,
        )

    def sample_sender_distribution(
        self,
        x: Int[torch.Tensor, "batch seq"],
        alpha: Float[torch.Tensor, "batch"],
    ) -> Float[torch.Tensor, "batch seq classes"]:
        """Draw ``y ~ N(alpha (K e_x - 1), alpha K I)``."""
        K = self.num_classes
        x_onehot = F.one_hot(x, num_classes=K).float()
        alpha = alpha.view(-1, 1, 1)
        mean = alpha * (K * x_onehot - 1)
        std = torch.sqrt(alpha * K)
        return mean + std * torch.randn_like(mean)

    def update_params_bayesian(
        self,
        params: Float[torch.Tensor, "batch seq classes"],
        y: Float[torch.Tensor, "batch seq classes"],
    ) -> Float[torch.Tensor, "batch seq classes"]:
        """Bayesian update ``theta' = exp(y) theta / Z`` in log space; returns log-probs."""
        log_new_unnorm = F.log_softmax(params, dim=-1) + y
        return log_new_unnorm - torch.logsumexp(log_new_unnorm, dim=-1, keepdim=True)

    def _mask_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if not self._forbidden_tokens:
            return logits
        logits = logits.clone()
        indices = torch.tensor(
            sorted(self._forbidden_tokens), device=logits.device, dtype=torch.long
        )
        logits.index_fill_(-1, indices, -float("inf"))
        return logits

    def _sanitize_probs(self, probs: torch.Tensor) -> torch.Tensor:
        if not self._forbidden_tokens:
            return probs
        indices = torch.tensor(
            sorted(self._forbidden_tokens), device=probs.device, dtype=torch.long
        )
        probs = probs.clone()
        probs.index_fill_(-1, indices, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs

    def _sample_tokens(self, logits: torch.Tensor) -> torch.Tensor:
        """Draw one token per position from ``softmax(logits)``, never a forbidden token."""
        # Mask before the softmax: a posterior concentrated on a forbidden token would
        # otherwise leave every allowed token at probability 0 after underflow.
        probs = self._sanitize_probs(F.softmax(self._mask_logits(logits), dim=-1))
        return torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view(probs.shape[:-1])

    def _sample_flow_tokens(
        self, x_0: Int[torch.Tensor, "batch seq"], t: Float[torch.Tensor, "batch"]
    ) -> Int[torch.Tensor, "batch seq"]:
        """Network input during training: a token drawn from theta ~ p_F(theta | x_0; t)."""
        return self._sample_tokens(self.sample_sender_distribution(x_0, self._flow_accuracy(t)))

    def _compute_logits(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        *,
        temperature: float,
        condition: torch.Tensor | None = None,
        guidance_scale: float | None = None,
        null_condition: torch.Tensor | None = None,
        **model_kwargs,
    ) -> torch.Tensor:
        if guidance_scale is not None and condition is not None:
            logits_cond = self(x, t, y=condition, **model_kwargs)
            logits_uncond = self(x, t, y=null_condition, **model_kwargs)
            logits = logits_uncond + guidance_scale * (logits_cond - logits_uncond)
        else:
            logits = self(x, t, y=condition, **model_kwargs)

        logits = logits / temperature
        return self._mask_logits(logits)

    def _output_probs(self, x: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        logits = self._compute_logits(x, t, **kwargs)
        return self._sanitize_probs(F.softmax(logits, dim=-1))

    def sample_receiver_distribution(
        self,
        x_current: Int[torch.Tensor, "batch seq"],
        t: Float[torch.Tensor, "batch"],
        alpha: Float[torch.Tensor, "batch"],
        *,
        temperature: float = 1.0,
        condition: torch.Tensor | None = None,
        guidance_scale: float | None = None,
        null_condition: torch.Tensor | None = None,
        **model_kwargs,
    ) -> Float[torch.Tensor, "batch seq classes"]:
        """Draw y from the receiver ``sum_k p_O(k) N(alpha (K e_k - 1), alpha K I)``."""
        pred_probs = self._output_probs(
            x_current,
            t,
            temperature=temperature,
            condition=condition,
            guidance_scale=guidance_scale,
            null_condition=null_condition,
            **model_kwargs,
        )
        k = torch.multinomial(pred_probs.reshape(-1, pred_probs.size(-1)), 1)
        return self.sample_sender_distribution(k.view(x_current.shape), alpha)

    def _l2_to_target(self, x_0: torch.Tensor, pred_probs: torch.Tensor) -> torch.Tensor:
        return (F.one_hot(x_0, self.num_classes).to(pred_probs.dtype) - pred_probs).pow(2).sum(-1)

    def discrete_time_loss(
        self,
        x_0: Int[torch.Tensor, "batch seq"],
        *,
        temperature: float = 1.0,
        **model_kwargs,
    ) -> torch.Tensor:
        """n-step loss ``n E_i KL(sender || receiver)``, per token.

        The receiver is approximated by the Gaussian with the mixture's mean, giving the
        closed form ``KL = alpha_i K / 2 ||e_x - p_O||^2``.
        """
        batch_size = x_0.shape[0]
        steps = torch.randint(0, self.num_steps, (batch_size,), device=x_0.device)
        t = steps.float() / self.num_steps
        alpha = self.get_accuracy(steps.float(), continuous_time=False)

        x_in = self._sample_flow_tokens(x_0, t)
        pred_probs = self._output_probs(x_in, t, temperature=temperature, **model_kwargs)

        kl = 0.5 * alpha.view(-1, 1) * self.num_classes * self._l2_to_target(x_0, pred_probs)
        return self.num_steps * kl.mean()

    def continuous_time_loss(
        self,
        x_0: Int[torch.Tensor, "batch seq"],
        *,
        temperature: float = 1.0,
        **model_kwargs,
    ) -> torch.Tensor:
        """Continuous-time loss ``K beta(1) E_t[t ||e_x - p_O||^2]``, per token."""
        t = torch.rand(x_0.shape[0], device=x_0.device)
        alpha = self.get_accuracy(t, continuous_time=True)

        x_in = self._sample_flow_tokens(x_0, t)
        pred_probs = self._output_probs(x_in, t, temperature=temperature, **model_kwargs)

        loss = 0.5 * alpha.view(-1, 1) * self.num_classes * self._l2_to_target(x_0, pred_probs)
        return loss.mean()

    def compute_loss(
        self,
        x_0: Int[torch.Tensor, "batch seq"],
        *,
        loss_type: str = "discrete",
        temperature: float = 1.0,
        **model_kwargs,
    ) -> torch.Tensor:
        if loss_type == "discrete":
            return self.discrete_time_loss(x_0, temperature=temperature, **model_kwargs)
        if loss_type == "continuous":
            return self.continuous_time_loss(x_0, temperature=temperature, **model_kwargs)
        raise ValueError(f"Unknown loss_type: {loss_type}")

    def _sampling_step(
        self,
        params: torch.Tensor,
        i: int,
        num_steps: int,
        temperature: float,
        **receiver_kwargs,
    ) -> torch.Tensor:
        """One step of the n-step sampler (0-based ``i``); returns updated params."""
        batch_size = params.shape[0]
        device = params.device
        alpha = self.get_accuracy(
            torch.full((batch_size,), float(i), device=device),
            continuous_time=False,
            num_steps=num_steps,
        )
        x_current = self._sample_tokens(params / temperature)
        t = torch.full((batch_size,), i / num_steps, device=device)
        y = self.sample_receiver_distribution(
            x_current, t, alpha, temperature=temperature, **receiver_kwargs
        )
        return self.update_params_bayesian(params, y)

    def sample(
        self,
        shape: tuple[int, int],
        *,
        num_steps: int | None = None,
        temperature: float = 1.0,
        temperature_schedule: Callable[[int, int], float] | None = None,
        condition: torch.Tensor | None = None,
        guidance_scale: float | None = None,
        null_condition: torch.Tensor | None = None,
        **model_kwargs,
    ) -> Int[torch.Tensor, "batch seq"]:
        """Generate tokens with the n-step sampler (n defaults to ``self.num_steps``).

        ``temperature`` scales both the input-distribution draw and the network logits;
        ``temperature_schedule(i, n)`` overrides it per step.
        """
        batch_size, seq_len = shape
        steps = num_steps or self.num_steps

        def temp_at(i: int) -> float:
            return (
                temperature_schedule(i, steps) if temperature_schedule is not None else temperature
            )

        params = self.get_prior_params(batch_size, seq_len)
        for i in range(steps):
            params = self._sampling_step(
                params,
                i,
                steps,
                temp_at(i),
                condition=condition,
                guidance_scale=guidance_scale,
                null_condition=null_condition,
                **model_kwargs,
            )

        return self._sample_tokens(params / temp_at(steps - 1))


#: Preset BayesianFlowTransformer model configurations (nano/small/base/large/xl).
BFN_models = create_model_variants(BayesianFlowTransformer, "BFN")


__all__ = [
    "BayesianFlowTransformer",
    "BFN_models",
]
