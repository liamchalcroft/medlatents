"""MaskGIT: Bidirectional transformer for discrete latent sequence modeling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from beartype import beartype as beartype_decorator
from jaxtyping import Bool, Float, Int, jaxtyped
from torch.utils.checkpoint import checkpoint

from ..configs import create_model_variants
from ..networks.diffusion_transformer import DiscreteSequenceEmbedder
from ..networks.transformer import DiscreteTransformer, TransformerBlock, init_weights
from ..sampling.maskgit.compile import sample_with_gumbel
from ..utils import SpecialTokenIds, resolve_special_tokens


class MaskGIT(DiscreteTransformer):
    """Bidirectional transformer with RoPE and masked-token training (MaskGIT)."""

    def __init__(
        self,
        seq_length: int = 1024,
        vocab_size: int = 1024,
        hidden_size: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        mask_ratio: float = 0.15,
        rope_theta: float = 10000.0,
        allow_dynamic_seq_length: bool = True,
        chunk_size: int | None = None,
        gradient_checkpointing: bool = True,
        special_tokens: SpecialTokenIds | None = None,
        add_special_tokens: bool = True,
    ):
        if hidden_size % (2 * num_heads) != 0:
            raise ValueError(
                f"hidden_size {hidden_size} must be divisible by 2 * num_heads {num_heads}"
            )

        extended_vocab, resolved_special = resolve_special_tokens(
            vocab_size,
            special_tokens=special_tokens,
            add_special_tokens=add_special_tokens,
        )

        super().__init__(
            seq_length=seq_length,
            vocab_size=extended_vocab,
            hidden_size=hidden_size,
            num_heads=num_heads,
            rope_theta=rope_theta,
            allow_dynamic_seq_length=allow_dynamic_seq_length,
            chunk_size=chunk_size,
            gradient_checkpointing=gradient_checkpointing,
            special_tokens=resolved_special,
        )

        self.base_vocab_size = vocab_size
        self.vocab_size = extended_vocab
        self.special_tokens = resolved_special
        self.mask_token = resolved_special.mask
        self.mask_ratio = mask_ratio

        # Token embedding (+1 for mask token)
        self.x_embedder = DiscreteSequenceEmbedder(
            seq_length,
            extended_vocab,
            hidden_size,
            allow_dynamic_seq_length=allow_dynamic_seq_length,
        )

        # Transformer blocks with bidirectional attention
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_size, num_heads, mlp_ratio, causal=False)
                for _ in range(depth)
            ]
        )

        # Final layer
        self.final_layer = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, extended_vocab)
        )

        self.initialize_weights()

    def initialize_weights(self):
        self.apply(init_weights)

    def random_masking(
        self, x: Int[torch.Tensor, "batch seq"], mask_ratio: float | None = None
    ) -> tuple[Int[torch.Tensor, "batch seq"], Bool[torch.Tensor, "batch seq"]]:
        """Mask each position independently with probability ``mask_ratio``.

        Returns:
            ``(x_masked, mask)``.
        """
        B, L = x.shape
        if mask_ratio is None:
            mask_ratio = self.mask_ratio

        mask = torch.rand(B, L, device=x.device) < mask_ratio
        x_masked = x.clone()
        x_masked[mask] = self.mask_token

        return x_masked, mask

    @jaxtyped(typechecker=beartype_decorator)
    def forward(
        self,
        x: Int[torch.Tensor, "batch seq"],
        mask: Bool[torch.Tensor, "batch seq"] | None = None,
        mask_ratio: float | None = None,
    ) -> Float[torch.Tensor, "batch seq vocab"]:
        """Return logits ``[batch, seq, vocab]``.

        Args:
            x: Token ids ``[batch, seq]``.
            mask: Positions to replace with the mask token before the forward pass.
            mask_ratio: In training mode with ``mask=None``, positions are masked i.i.d. with
                this probability (default ``self.mask_ratio``).
        """
        seq_len = x.size(-1)
        if seq_len != self.seq_len_cached:
            if not self.allow_dynamic_seq_length:
                raise ValueError(
                    f"Input sequence length {seq_len} does not match "
                    f"model sequence length {self.seq_len_cached}"
                )
            if seq_len > self.seq_len_cached:
                self.update_rotary_cache(seq_len)

        if mask is None and self.training:
            x, mask = self.random_masking(x, mask_ratio)
        elif mask is not None:
            x = x.masked_fill(mask, self.mask_token)

        x = self.x_embedder(x)
        freqs_cis = self.freqs_cis[:seq_len]

        # Full bidirectional attention: every position (masked or not) attends to all.
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, freqs_cis, use_reentrant=False)
            else:
                x = block(x, freqs_cis)

        return self.final_layer(x)

    def generate(
        self,
        x: Int[torch.Tensor, "batch seq"],
        num_steps: int = 8,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token: int | None = None,
        critic: torch.nn.Module | None = None,
        use_critic: bool = False,
        critic_threshold: float = 0.5,
        num_candidates: int = 4,
        refinement_steps: int = 0,
        generator: torch.Generator | None = None,
    ) -> Int[torch.Tensor, "batch seq"]:
        """Iterative parallel decoding (MaskGIT) with the ``"cosine"`` schedule.

        Positions equal to ``self.mask_token`` in ``x`` are generated; the others are kept.
        Each step samples every masked position and commits the most confident ones so that
        ``MaskGITScheduler.get_mask_ratio(step)`` of the initially masked positions remain
        masked; the last step commits everything.

        Args:
            x: Initial tokens ``[batch, seq]``.
            num_steps: Number of decoding steps.
            temperature: Sampling temperature (> 0).
            top_k: If set, sample only from the top-k logits.
            eos_token: Unused; accepted for interface compatibility.
            critic: Token critic used when ``use_critic=True``.
            use_critic: Pick the best of ``num_candidates`` generations by mean critic score,
                then run ``refinement_steps`` critic-guided re-masking passes.
            critic_threshold: Critic probability below which a generated token is re-masked
                during refinement.
            num_candidates: Number of candidates for best-of-N selection.
            refinement_steps: Number of refinement passes.
            generator: Optional RNG for reproducible sampling (non-critic path).
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if use_critic and critic is None:
            raise ValueError("use_critic=True requires a trained critic model")
        if not 0.0 < critic_threshold < 1.0:
            raise ValueError(f"critic_threshold must be in (0, 1), got {critic_threshold}")

        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                x = x.to(self.device)
                if use_critic:
                    from ..sampling.maskgit.critic import CriticGuidedGenerator

                    critic_gen = CriticGuidedGenerator(
                        generator=self,
                        critic=critic,
                        rejection_threshold=math.log(critic_threshold / (1 - critic_threshold)),
                        num_candidates=num_candidates,
                        refinement_steps=refinement_steps,
                    )
                    tokens, _ = critic_gen.generate_with_rejection(
                        x, num_steps=num_steps, temperature=temperature, top_k=top_k
                    )
                    return critic_gen.refine(
                        tokens, x, self.mask_token, num_steps, temperature, top_k=top_k
                    )
                return self._generate(x, num_steps, temperature, top_k, generator)
        finally:
            if was_training:
                self.train()

    def _special_token_bias(self) -> torch.Tensor:
        """``-inf`` on the special ids and on any id beyond the data vocabulary."""
        bias = torch.zeros(self.vocab_size, device=self.device)
        bias[self.base_vocab_size :] = -float("inf")
        if self.special_tokens is not None:
            bias[list(self.special_tokens.as_dict().values())] = -float("inf")
        return bias

    def _generate(
        self,
        x: torch.Tensor,
        num_steps: int,
        temperature: float,
        top_k: int | None,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        from ..sampling.maskgit import MaskGITScheduler

        scheduler = MaskGITScheduler(num_steps=num_steps, mask_schedule="cosine")
        tokens = x.clone()
        mask = tokens == self.mask_token

        forbidden = self._special_token_bias()
        for step in range(num_steps):
            logits = self(tokens) + forbidden
            if top_k is not None:
                kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
                logits = logits.masked_fill(logits < kth, -float("inf"))
            tokens, mask = scheduler.step(
                logits, tokens, mask, step, temperature=temperature, generator=generator
            )
        return tokens

    def inpaint_anomalies(
        self,
        x: Int[torch.Tensor, "batch seq"],
        likelihood_threshold: float = 0.005,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Int[torch.Tensor, "batch seq"]:
        """Resample tokens whose likelihood is below ``likelihood_threshold``.

        Anomalous positions are masked and resampled in one pass from the model's
        prediction given the remaining (bidirectional) context.
        """
        anomaly_mask = self.detect_anomalies(x, likelihood_threshold)
        if not anomaly_mask.any():
            return x
        with torch.no_grad():
            logits = self(x, mask=anomaly_mask) + self._special_token_bias()
            if top_k is not None:
                kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
                logits = logits.masked_fill(logits < kth, -float("inf"))
            samples = sample_with_gumbel(logits, temperature)
            return torch.where(anomaly_mask, samples, x)


# Model size configurations
MaskGIT_models = create_model_variants(MaskGIT, "MaskGIT")
