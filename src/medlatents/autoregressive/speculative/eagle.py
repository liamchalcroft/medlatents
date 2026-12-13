"""EAGLE: speculative sampling with a feature-level draft head.

The draft head reads the base model's final features ``f_i`` together with the
next token ``t_{i+1}`` and predicts the next feature ``f_{i+1}`` (and from it a
distribution over ``t_{i+2}``). Drafting runs the head autoregressively on its
own predicted features; the drafts are then verified by one base-model forward
with the standard speculative sampling rule, so the output follows the base
model's distribution exactly. Drafts form a single chain; the draft trees of
EAGLE/EAGLE-2 are not implemented.

The base model must provide ``forward_features(ids) -> [batch, seq, hidden]``
and ``lm_head(features) -> logits``, as
:class:`~medlatents.autoregressive.AutoregressiveTransformer` does.

References:
- Li et al., "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"
  (https://arxiv.org/abs/2401.15077)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import filtered_probs, speculative_accept

if TYPE_CHECKING:
    from collections.abc import Callable


@dataclass
class EAGLEConfig:
    """Configuration for the EAGLE draft head.

    Attributes:
        hidden_size: feature dimension of the base model
        vocab_size: vocabulary size
        num_eagle_layers: transformer layers in the head
        eagle_hidden_size: internal width of the head (-1: same as hidden_size)
        num_heads: attention heads in the head
        max_draft_length: tokens drafted per verification step
        dropout: dropout probability
    """

    hidden_size: int
    vocab_size: int
    num_eagle_layers: int = 1
    eagle_hidden_size: int = -1
    num_heads: int = 8
    max_draft_length: int = 4
    dropout: float = 0.0

    def __post_init__(self):
        if self.eagle_hidden_size == -1:
            self.eagle_hidden_size = self.hidden_size


class EAGLEAttention(nn.Module):
    """Causal multi-head self-attention."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden = x.shape
        q, k, v = (
            self.qkv(x).view(batch_size, seq_len, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        )
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(out.transpose(1, 2).reshape(batch_size, seq_len, hidden))


class EAGLEBlock(nn.Module):
    """Pre-norm transformer block."""

    def __init__(
        self, hidden_size: int, num_heads: int, dropout: float = 0.0, mlp_ratio: float = 4.0
    ):
        super().__init__()
        self.attn = EAGLEAttention(hidden_size, num_heads, dropout)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class EAGLEHead(nn.Module):
    """Draft head: (feature f_i, token t_{i+1}) at each position -> predicted f_{i+1}."""

    def __init__(self, config: EAGLEConfig):
        super().__init__()
        self.config = config
        width = config.eagle_hidden_size

        self.token_embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.fusion = nn.Linear(2 * config.hidden_size, width)
        self.layers = nn.ModuleList(
            [
                EAGLEBlock(width, config.num_heads, config.dropout)
                for _ in range(config.num_eagle_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(width)
        self.feature_out = (
            nn.Identity() if width == config.hidden_size else nn.Linear(width, config.hidden_size)
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, input_tokens: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            hidden_states: [batch, seq, hidden] features f_i
            input_tokens: [batch, seq] the token after each feature, t_{i+1}

        Returns:
            Dict with ``hidden_states`` (predicted f_{i+1}, [batch, seq, hidden]) and
            ``logits`` (distribution of t_{i+2}, [batch, seq, vocab]).
        """
        x = self.fusion(torch.cat([hidden_states, self.token_embed(input_tokens)], dim=-1))
        for layer in self.layers:
            x = layer(x)
        features = self.feature_out(self.ln_f(x))
        return {"hidden_states": features, "logits": self.lm_head(features)}


class EAGLEDecoder:
    """Speculative sampling with an EAGLE draft head.

    Args:
        base_model: model with ``forward_features`` and ``lm_head``
        eagle_head: trained draft head
        config: EAGLE configuration (``max_draft_length`` drafts per step)
    """

    def __init__(self, base_model: nn.Module, eagle_head: EAGLEHead, config: EAGLEConfig):
        self.base_model = base_model
        self.eagle_head = eagle_head
        self.config = config

    @torch.no_grad()
    def _draft(
        self,
        features: torch.Tensor,
        tokens: torch.Tensor,
        k: int,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft k tokens from features f_0..f_{m-1} and tokens t_1..t_m.

        Returns drafted tokens [batch, k] and their distributions [batch, k, vocab].
        """
        drafts, draft_probs = [], []
        for _ in range(k):
            out = self.eagle_head(features, tokens)
            q = filtered_probs(out["logits"][:, -1], temperature)
            token = torch.multinomial(q, 1)
            drafts.append(token)
            draft_probs.append(q)
            features = torch.cat([features, out["hidden_states"][:, -1:]], dim=1)
            tokens = torch.cat([tokens, token], dim=1)
        if not drafts:
            vocab = self.config.vocab_size
            return tokens[:, :0], torch.zeros(tokens.shape[0], 0, vocab, device=tokens.device)
        return torch.cat(drafts, dim=1), torch.stack(draft_probs, dim=1)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
        callback: Callable[[torch.Tensor], None] | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Generate ``max_new_tokens`` tokens after ``input_ids``.

        Returns:
            generated: [batch, seq_len + generated]
            metrics: draft counts, acceptance rate and base-model calls
        """
        batch_size, prompt_len = input_ids.shape
        metrics = {"num_drafts": 0, "num_accepted": 0, "num_base_calls": 1, "total_tokens": 0}
        if max_new_tokens <= 0:
            metrics["acceptance_rate"] = 0.0
            return input_ids.clone(), metrics

        generated = input_ids.clone()
        features = self.base_model.forward_features(generated)
        # pending token: an exact base-model sample for the position after `generated`
        pending = torch.multinomial(
            filtered_probs(self.base_model.lm_head(features[:, -1]), temperature), 1
        )

        while True:
            remaining = max_new_tokens - (generated.shape[1] - prompt_len)
            done = (
                eos_token_id is not None
                and (
                    (generated == eos_token_id).any(dim=-1) | (pending[:, 0] == eos_token_id)
                ).all()
            )
            if remaining == 1 or done:
                generated = torch.cat([generated, pending], dim=1)
                break

            # this step appends `pending` plus n accepted drafts and leaves a new pending token
            k = min(self.config.max_draft_length, remaining - 2)
            head_tokens = torch.cat([generated[:, 1:], pending], dim=1)
            drafts, draft_probs = self._draft(features, head_tokens, k, temperature)

            prefix = torch.cat([generated, pending], dim=1)
            verify_features = self.base_model.forward_features(torch.cat([prefix, drafts], dim=1))
            metrics["num_base_calls"] += 1
            target_probs = filtered_probs(
                self.base_model.lm_head(verify_features[:, prefix.shape[1] - 1 :]), temperature
            )

            n, next_token, num_accepted = speculative_accept(drafts, draft_probs, target_probs)
            generated = torch.cat([prefix, drafts[:, :n]], dim=1)
            features = verify_features[:, : generated.shape[1]]
            pending = next_token.unsqueeze(1)

            metrics["num_drafts"] += k * batch_size
            metrics["num_accepted"] += int(num_accepted.sum())
            if callback is not None:
                callback(generated)

        metrics["total_tokens"] = (generated.shape[1] - prompt_len) * batch_size
        metrics["acceptance_rate"] = (
            metrics["num_accepted"] / metrics["num_drafts"] if metrics["num_drafts"] else 0.0
        )
        return generated, metrics


class EAGLETrainer:
    """Train an EAGLE head against a frozen base model.

    Loss = SmoothL1(predicted f_{i+1}, f_{i+1}) + ``cls_weight`` * CE(t_{i+2}),
    as in the EAGLE paper.

    Args:
        base_model: base model (frozen here)
        eagle_head: head to train
        optimizer: optimizer over the head's parameters
        config: EAGLE configuration
        cls_weight: weight of the token classification loss
    """

    def __init__(
        self,
        base_model: nn.Module,
        eagle_head: EAGLEHead,
        optimizer: torch.optim.Optimizer,
        config: EAGLEConfig,
        cls_weight: float = 0.1,
    ):
        self.base_model = base_model
        self.eagle_head = eagle_head
        self.optimizer = optimizer
        self.config = config
        self.cls_weight = cls_weight

        for param in self.base_model.parameters():
            param.requires_grad = False
        self.base_model.eval()

    def train_step(self, input_ids: torch.Tensor) -> dict[str, float]:
        """One optimisation step on a [batch, seq] token batch (seq >= 3)."""
        self.eagle_head.train()
        with torch.no_grad():
            features = self.base_model.forward_features(input_ids)

        # position i: input (f_i, t_{i+1}); targets f_{i+1} and t_{i+2}
        out = self.eagle_head(features[:, :-1], input_ids[:, 1:])
        reg_loss = F.smooth_l1_loss(out["hidden_states"], features[:, 1:])
        ce_loss = F.cross_entropy(
            out["logits"][:, :-1].reshape(-1, self.config.vocab_size),
            input_ids[:, 2:].reshape(-1),
        )
        total_loss = reg_loss + self.cls_weight * ce_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.eagle_head.parameters(), 1.0)
        self.optimizer.step()

        return {
            "reg_loss": reg_loss.item(),
            "ce_loss": ce_loss.item(),
            "total_loss": total_loss.item(),
        }


def create_eagle_from_base(
    base_model: nn.Module,
    num_layers: int = 1,
    max_draft_length: int = 4,
    num_heads: int | None = None,
) -> tuple[EAGLEHead, EAGLEConfig]:
    """Create an EAGLE head sized for ``base_model`` (read from its ``lm_head``)."""
    config = EAGLEConfig(
        hidden_size=base_model.lm_head.in_features,
        vocab_size=base_model.lm_head.out_features,
        num_eagle_layers=num_layers,
        num_heads=num_heads or getattr(base_model, "num_heads", 8),
        max_draft_length=max_draft_length,
    )
    return EAGLEHead(config), config


__all__ = [
    "EAGLEConfig",
    "EAGLEHead",
    "EAGLEDecoder",
    "EAGLETrainer",
    "EAGLEAttention",
    "EAGLEBlock",
    "create_eagle_from_base",
]
