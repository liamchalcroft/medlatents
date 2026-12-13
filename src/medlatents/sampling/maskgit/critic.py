"""Token critic for MaskGIT: best-of-N selection and critic-guided re-masking.

Reference: Lezama et al., "Improved Masked Image Generation with Token-Critic" (ECCV 2022).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return x.mean()
    return (x * mask).sum() / mask.sum().clamp(min=1)


class TokenCritic(nn.Module):
    """Per-token real-vs-generated classifier (Token-Critic style) for MaskGIT.

    A small pre-LN ``nn.TransformerEncoder`` with learned positions (``seq_len <= 4096``)
    and a per-token logit head; higher logits mean "looks real".
    """

    def __init__(
        self,
        hidden_size: int = 512,
        num_heads: int = 8,
        depth: int = 6,
        vocab_size: int = 1024,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        # Token embedding
        self.embed = nn.Embedding(vocab_size, hidden_size)

        # Positional encoding (learned)
        self.pos_embed = nn.Parameter(torch.randn(1, 4096, hidden_size) * 0.02)

        # Transformer layers
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=num_heads,
                    dim_feedforward=int(hidden_size * mlp_ratio),
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )

        # Output head: per-token real/fake prediction
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with small std for stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Score tokens as real or generated.

        Args:
            tokens: Input tokens [batch, seq_len]
            return_hidden: Also return hidden states

        Returns:
            scores: Per-token scores [batch, seq_len, 1] (higher = more likely real)
            hidden: (optional) Hidden states [batch, seq_len, hidden_size]
        """
        seq_len = tokens.size(1)

        # Embed tokens
        h = self.embed(tokens)
        h = h + self.pos_embed[:, :seq_len]

        # Apply transformer layers
        for layer in self.layers:
            h = layer(h)

        # Normalize and predict
        h = self.norm(h)
        scores = self.head(h)

        if return_hidden:
            return scores, h
        return scores

    def compute_loss(
        self,
        real_tokens: torch.Tensor,
        fake_tokens: torch.Tensor,
        real_mask: torch.Tensor | None = None,
        fake_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute critic training loss.

        Args:
            real_tokens: Ground truth tokens [batch, seq_len]
            fake_tokens: Generated tokens [batch, seq_len]
            real_mask: Optional mask for real tokens (True = include in loss)
            fake_mask: Optional mask for fake tokens

        Returns:
            Dict with 'loss', 'real_acc', 'fake_acc'
        """
        real_scores = self.forward(real_tokens)
        fake_scores = self.forward(fake_tokens)

        # Binary cross-entropy (real=1, fake=0)
        real_labels = torch.ones_like(real_scores)
        fake_labels = torch.zeros_like(fake_scores)

        real_loss = F.binary_cross_entropy_with_logits(real_scores, real_labels, reduction="none")
        fake_loss = F.binary_cross_entropy_with_logits(fake_scores, fake_labels, reduction="none")

        # Apply masks if provided
        if real_mask is not None:
            real_loss = real_loss * real_mask.unsqueeze(-1)
            real_loss = real_loss.sum() / real_mask.sum().clamp(min=1)
        else:
            real_loss = real_loss.mean()

        if fake_mask is not None:
            fake_loss = fake_loss * fake_mask.unsqueeze(-1)
            fake_loss = fake_loss.sum() / fake_mask.sum().clamp(min=1)
        else:
            fake_loss = fake_loss.mean()

        total_loss = (real_loss + fake_loss) / 2

        with torch.no_grad():
            real_hit = (real_scores.squeeze(-1) > 0).float()
            fake_hit = (fake_scores.squeeze(-1) <= 0).float()
            real_acc = _masked_mean(real_hit, real_mask)
            fake_acc = _masked_mean(fake_hit, fake_mask)

        return {
            "loss": total_loss,
            "real_loss": real_loss,
            "fake_loss": fake_loss,
            "real_acc": real_acc,
            "fake_acc": fake_acc,
        }


class CriticGuidedGenerator:
    """Critic-guided sampling: best-of-N selection and iterative re-masking refinement."""

    def __init__(
        self,
        generator: nn.Module,
        critic: TokenCritic,
        rejection_threshold: float = 0.0,
        num_candidates: int = 4,
        refinement_steps: int = 0,
    ):
        """Initialize critic-guided generator.

        Args:
            generator: MaskGIT or similar generator model
            critic: Trained token critic
            rejection_threshold: Critic logit below which a token is re-masked during
                refinement (0.0 = probability 0.5)
            num_candidates: Number of candidates for best-of-n sampling
            refinement_steps: Number of iterative refinement passes
        """
        if not isinstance(rejection_threshold, (int, float)):
            raise TypeError(f"rejection_threshold must be a float, got {type(rejection_threshold)}")
        if not isinstance(num_candidates, int) or num_candidates < 1:
            raise ValueError(f"num_candidates must be >= 1, got {num_candidates}")
        if not isinstance(refinement_steps, int) or refinement_steps < 0:
            raise ValueError(f"refinement_steps must be >= 0, got {refinement_steps}")

        self.generator = generator
        self.critic = critic
        self.rejection_threshold = rejection_threshold
        self.num_candidates = num_candidates
        self.refinement_steps = refinement_steps

    @torch.no_grad()
    def _score(self, tokens: torch.Tensor) -> torch.Tensor:
        """Per-token critic logits ``[batch, seq_len]``, computed in eval mode."""
        was_training = self.critic.training
        self.critic.eval()
        try:
            return self.critic(tokens).squeeze(-1)
        finally:
            self.critic.train(was_training)

    @torch.no_grad()
    def generate_with_rejection(
        self,
        x: torch.Tensor,
        num_steps: int = 8,
        temperature: float = 1.0,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Best-of-``num_candidates``: keep the candidate with the highest mean critic score.

        Args:
            x: Initial tokens (mask token where to generate) ``[batch, seq_len]``.
            num_steps: Generation steps.
            temperature: Sampling temperature.
            **kwargs: Forwarded to ``generator.generate``.

        Returns:
            ``(tokens, scores)``: best tokens and their per-token critic logits.
        """
        candidates = []
        all_scores = []
        for _ in range(self.num_candidates):
            generated = self.generator.generate(
                x.clone(), num_steps=num_steps, temperature=temperature, **kwargs
            )
            candidates.append(generated)
            all_scores.append(self._score(generated).mean(dim=-1))

        candidates = torch.stack(candidates, dim=0)  # [n, batch, seq_len]
        best_indices = torch.stack(all_scores, dim=0).argmax(dim=0)  # [batch]
        best_tokens = candidates[best_indices, torch.arange(x.size(0), device=x.device)]
        return best_tokens, self._score(best_tokens)

    @torch.no_grad()
    def refine(
        self,
        tokens: torch.Tensor,
        x: torch.Tensor,
        mask_token: int,
        num_steps: int = 8,
        temperature: float = 1.0,
        **kwargs,
    ) -> torch.Tensor:
        """Run ``refinement_steps`` passes of re-masking and regenerating low-score tokens.

        Only positions that were masked in the original input ``x`` can be re-masked. Each
        pass uses ``max(2, num_steps // 2)`` steps at ``0.9 * temperature``.
        """
        generated = x == mask_token
        for _ in range(self.refinement_steps):
            low_score = (self._score(tokens) < self.rejection_threshold) & generated
            if not low_score.any():
                break
            tokens = tokens.masked_fill(low_score, mask_token)
            tokens = self.generator.generate(
                tokens, num_steps=max(2, num_steps // 2), temperature=temperature * 0.9, **kwargs
            )
        return tokens

    @torch.no_grad()
    def generate_with_refinement(
        self,
        x: torch.Tensor,
        num_steps: int = 8,
        temperature: float = 1.0,
        mask_token: int | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate once, then :meth:`refine`.

        Args:
            x: Initial tokens (mask token where to generate) ``[batch, seq_len]``.
            num_steps: Generation steps.
            temperature: Sampling temperature.
            mask_token: Defaults to ``generator.mask_token``.
            **kwargs: Forwarded to ``generator.generate``.

        Returns:
            ``(tokens, scores)``: refined tokens and their per-token critic logits.
        """
        mask_tok = (
            mask_token if mask_token is not None else getattr(self.generator, "mask_token", None)
        )
        if mask_tok is None:
            raise ValueError("mask_token required for refinement")

        tokens = self.generator.generate(
            x.clone(), num_steps=num_steps, temperature=temperature, **kwargs
        )
        tokens = self.refine(tokens, x, mask_tok, num_steps, temperature, **kwargs)
        return tokens, self._score(tokens)

    @torch.no_grad()
    def score_samples(
        self,
        tokens: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Summary statistics of the critic logits for ``tokens``."""
        scores = self._score(tokens)
        probs = torch.sigmoid(scores)

        return {
            "raw_scores": scores,
            "probs": probs,
            "mean_score": scores.mean(dim=-1),
            "mean_prob": probs.mean(dim=-1),
            "min_score": scores.min(dim=-1).values,
            "low_quality_ratio": (scores < self.rejection_threshold).float().mean(dim=-1),
        }


def train_critic_step(
    critic: TokenCritic,
    generator: nn.Module,
    real_batch: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    mask_token: int,
    mask_ratio: float = 0.5,
) -> dict[str, float]:
    """Single training step for the token critic.

    Args:
        critic: Token critic model
        generator: Generator model (frozen during critic training)
        real_batch: Real token sequences [batch, seq_len]
        optimizer: Critic optimizer
        mask_token: Mask token ID
        mask_ratio: Ratio of tokens to mask for generation

    Returns:
        Dict with loss and accuracy metrics
    """
    critic.train()

    # Generate fake samples
    with torch.no_grad():
        # Create masked input
        mask = torch.rand_like(real_batch.float()) < mask_ratio
        masked = real_batch.clone()
        masked[mask] = mask_token

        # Generate with the generator
        if hasattr(generator, "generate"):
            fake_batch = generator.generate(masked, num_steps=8, temperature=1.0)
        else:
            # Fallback: use forward pass + sampling
            logits = generator(masked)
            fake_batch = logits.argmax(dim=-1)

    # Compute critic loss
    optimizer.zero_grad()
    loss_dict = critic.compute_loss(
        real_tokens=real_batch,
        fake_tokens=fake_batch,
        fake_mask=mask,  # Only score positions that were generated
    )

    loss_dict["loss"].backward()
    optimizer.step()

    return {k: v.item() for k, v in loss_dict.items()}


__all__ = [
    "TokenCritic",
    "CriticGuidedGenerator",
    "train_critic_step",
]
