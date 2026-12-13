"""Medusa: extra decoding heads that propose several future tokens at once.

Head ``k`` (offset ``k + 1``) reads the base model's final features at position
``t`` and predicts token ``t + k + 1``; the base model itself predicts ``t + 1``.
At generation time the base model samples the next token and the heads propose
the following ones as a single chain. The proposals are verified with the
speculative sampling rule (a head proposal is a point-mass draft), so the
output follows the base model's distribution exactly. Tree attention and the
"typical acceptance" heuristic of the paper are not implemented.

The base model must provide ``forward_features(ids) -> [batch, seq, hidden]``
and ``lm_head(features) -> logits``, as
:class:`~medlatents.autoregressive.AutoregressiveTransformer` does.

Reference:
- Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with
  Multiple Decoding Heads" (https://arxiv.org/abs/2401.10774)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import filtered_probs, speculative_accept


class MedusaHead(nn.Module):
    """One Medusa head: an MLP from base features to vocabulary logits.

    Args:
        hidden_size: feature dimension the head reads
        vocab_size: vocabulary size
        offset: how many tokens ahead of the current position this head predicts
            (the base model's own head has offset 1)
        dropout: dropout probability
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        offset: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.offset = offset
        self.vocab_size = vocab_size

        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, vocab_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """[batch, seq, hidden] features -> [batch, seq, vocab] logits."""
        return self.fc2(self.dropout(self.act(self.fc1(hidden_states))))


class MedusaModel(nn.Module):
    """Autoregressive base model plus Medusa heads.

    Args:
        base_model: model with ``forward_features`` and ``lm_head``
        num_medusa_heads: number of heads
        medusa_hidden_size: feature size the heads read (projected from the base
            hidden size if different)
        medusa_dropout: dropout in the heads
        medusa_offsets: prediction offset of each head; defaults to
            ``[2, 3, ..., num_medusa_heads + 1]``. Speculative generation needs
            exactly these consecutive offsets.
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_medusa_heads: int = 4,
        medusa_hidden_size: int | None = None,
        medusa_dropout: float = 0.0,
        medusa_offsets: list[int] | None = None,
    ):
        super().__init__()
        self.base_model = base_model

        vocab_size = base_model.lm_head.out_features
        hidden_size = base_model.lm_head.in_features
        self.vocab_size = vocab_size
        self.medusa_hidden_size = medusa_hidden_size or hidden_size

        if medusa_offsets is None:
            medusa_offsets = list(range(2, num_medusa_heads + 2))
        else:
            medusa_offsets = list(medusa_offsets[:num_medusa_heads])
        self.medusa_offsets = medusa_offsets
        self.num_medusa_heads = len(medusa_offsets)

        self.medusa_heads = nn.ModuleList(
            [
                MedusaHead(
                    hidden_size=self.medusa_hidden_size,
                    vocab_size=vocab_size,
                    offset=offset,
                    dropout=medusa_dropout,
                )
                for offset in medusa_offsets
            ]
        )

        if self.medusa_hidden_size != hidden_size:
            self.hidden_proj = nn.Linear(hidden_size, self.medusa_hidden_size)
        else:
            self.hidden_proj = nn.Identity()

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return base logits, per-head logits and the base features.

        Returns:
            Dict with ``base_logits`` [batch, seq, vocab], ``medusa_logits`` (list of
            [batch, seq, vocab], one per head) and ``hidden_states`` [batch, seq, hidden].
        """
        hidden_states = self.base_model.forward_features(input_ids)
        base_logits = self.base_model.lm_head(hidden_states)
        medusa_hidden = self.hidden_proj(hidden_states)
        return {
            "base_logits": base_logits,
            "medusa_logits": [head(medusa_hidden) for head in self.medusa_heads],
            "hidden_states": hidden_states,
        }

    @torch.no_grad()
    def generate_speculative(
        self,
        input_ids: torch.Tensor,
        max_length: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        max_medusa_tokens: int = 4,
    ) -> tuple[torch.Tensor, dict]:
        """Generate up to ``max_length`` total tokens with Medusa proposals.

        Each step samples the next token from the base model, takes the argmax of
        each head as a chain of proposals, and verifies them in one base forward.
        """
        if self.medusa_offsets != list(range(2, self.num_medusa_heads + 2)):
            raise ValueError(
                f"Speculative generation needs head offsets [2, 3, ...]; got {self.medusa_offsets}"
            )

        def probs(logits: torch.Tensor) -> torch.Tensor:
            return filtered_probs(logits, temperature, top_k, top_p)

        generated = input_ids.clone()
        metrics = {
            "base_model_calls": 0,
            "medusa_accepts": 0,
            "medusa_rejects": 0,
            "total_tokens": 0,
        }

        while generated.shape[1] < max_length:
            remaining = max_length - generated.shape[1]
            outputs = self.forward(generated)
            metrics["base_model_calls"] += 1

            next_token = torch.multinomial(probs(outputs["base_logits"][:, -1]), 1)
            if remaining == 1:
                generated = torch.cat([generated, next_token], dim=1)
                metrics["total_tokens"] += 1
                break

            k = min(self.num_medusa_heads, max_medusa_tokens, remaining - 2)
            head_logits = outputs["medusa_logits"][:k]
            drafts = (
                torch.stack([h[:, -1].argmax(-1) for h in head_logits], dim=1)
                if k
                else next_token[:, :0]
            )

            prefix = torch.cat([generated, next_token], dim=1)
            verify_logits = self.base_model(torch.cat([prefix, drafts], dim=1))
            metrics["base_model_calls"] += 1
            target_probs = probs(verify_logits[:, prefix.shape[1] - 1 :])

            n, last_token, num_accepted = speculative_accept(
                drafts, F.one_hot(drafts, self.vocab_size).to(target_probs.dtype), target_probs
            )
            generated = torch.cat([prefix, drafts[:, :n], last_token.unsqueeze(1)], dim=1)
            metrics["medusa_accepts"] += int(num_accepted.sum())
            metrics["medusa_rejects"] += int((k - num_accepted).sum())
            metrics["total_tokens"] += n + 2

        return generated, metrics

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_length: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        use_speculative: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Generate up to ``max_length`` total tokens, with or without the heads."""
        if use_speculative:
            generated, _ = self.generate_speculative(
                input_ids=input_ids,
                max_length=max_length,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                **kwargs,
            )
            return generated
        if top_p is not None:
            raise ValueError("top_p is only supported with use_speculative=True")
        return self.base_model.generate(
            input_ids, max_length=max_length, temperature=temperature, top_k=top_k, **kwargs
        )


class MultiTokenPredictionLoss(nn.Module):
    """Next-token cross-entropy plus an auxiliary loss on later tokens.

    The auxiliary term asks the *same* logits at position t to also predict
    tokens t + 2 ... t + 1 + num_future_tokens. It acts as a regulariser on
    the next-token head; it is not the separate-head multi-token prediction of
    Gloeckle et al. (2024).

    Args:
        vocab_size: vocabulary size
        num_future_tokens: number of later tokens in the auxiliary term
        loss_weight: weight of the auxiliary term
    """

    def __init__(
        self,
        vocab_size: int,
        num_future_tokens: int = 3,
        loss_weight: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_future_tokens = num_future_tokens
        self.loss_weight = loss_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """Return (total loss, metrics) for logits [batch, seq, vocab] and targets [batch, seq]."""
        vocab_size = logits.shape[2]

        base_ce = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size),
            targets[:, 1:].reshape(-1),
        )
        aux_loss = self.auxiliary_loss(logits, targets)
        total_loss = base_ce + self.loss_weight * aux_loss
        metrics = {
            "base_ce": base_ce.item(),
            "aux_loss": aux_loss.item(),
            "total_loss": total_loss.item(),
        }
        return total_loss, metrics

    def auxiliary_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Unweighted mean cross-entropy of the logits against the later tokens."""
        seq_len, vocab_size = logits.shape[1], logits.shape[2]
        aux_losses = [
            F.cross_entropy(
                logits[:, : -(i + 1)].reshape(-1, vocab_size),
                targets[:, i + 1 :].reshape(-1),
            )
            for i in range(1, self.num_future_tokens + 1)
            if seq_len > i + 1
        ]
        if not aux_losses:
            return torch.tensor(0.0, device=logits.device)
        return sum(aux_losses) / len(aux_losses)


class MedusaTrainer(nn.Module):
    """Loss for joint training of the base model and the Medusa heads.

    The base model is not frozen; freeze its parameters yourself to train the
    heads only (Medusa-1).

    Args:
        model: MedusaModel to train
        medusa_loss_weight: weight of the mean head loss
        multi_token_loss: optional auxiliary loss on the base logits
    """

    def __init__(
        self,
        model: MedusaModel,
        medusa_loss_weight: float = 1.0,
        multi_token_loss: MultiTokenPredictionLoss | None = None,
    ):
        super().__init__()
        self.model = model
        self.medusa_loss_weight = medusa_loss_weight
        self.multi_token_loss = multi_token_loss

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> dict:
        """Compute losses; ``targets`` defaults to ``input_ids`` (shifted internally)."""
        if targets is None:
            targets = input_ids

        outputs = self.model(input_ids)
        base_logits = outputs["base_logits"]
        vocab_size = self.model.vocab_size

        base_ce = F.cross_entropy(
            base_logits[:, :-1].reshape(-1, vocab_size),
            targets[:, 1:].reshape(-1),
        )

        # head with offset k at position t predicts targets[t + k]
        medusa_losses = [
            F.cross_entropy(
                head_logits[:, :-offset].reshape(-1, vocab_size),
                targets[:, offset:].reshape(-1),
            )
            for head_logits, offset in zip(outputs["medusa_logits"], self.model.medusa_offsets)
            if targets.shape[1] > offset
        ]
        if medusa_losses:
            medusa_loss = sum(medusa_losses) / len(medusa_losses)
        else:
            medusa_loss = torch.tensor(0.0, device=base_logits.device)

        # base_ce is already counted above, so only the weighted auxiliary term is added
        aux_loss = torch.tensor(0.0, device=base_logits.device)
        if self.multi_token_loss is not None:
            aux_loss = self.multi_token_loss.loss_weight * self.multi_token_loss.auxiliary_loss(
                base_logits, targets
            )

        total_loss = base_ce + self.medusa_loss_weight * medusa_loss + aux_loss

        return {
            "loss": total_loss,
            "base_ce": base_ce,
            "medusa_loss": medusa_loss,
            "aux_loss": aux_loss,
        }


__all__ = [
    "MedusaHead",
    "MedusaModel",
    "MultiTokenPredictionLoss",
    "MedusaTrainer",
]
