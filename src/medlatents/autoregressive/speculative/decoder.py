"""Speculative sampling with one or several draft models.

The acceptance rule is the one from Leviathan et al. (2023) and Chen et al.
(2023): a drafted token ``x`` with draft probability ``q(x)`` is accepted with
probability ``min(1, p(x) / q(x))`` under the target ``p``; at the first
rejection a replacement is drawn from ``normalize(max(0, p - q))``; if every
draft is accepted one extra token is drawn from the target. The generated
tokens then follow the target model's (temperature/top-k/top-p filtered)
distribution exactly, whatever the draft model is.

References:
- Leviathan et al., "Fast Inference from Transformers via Speculative Decoding"
  (https://arxiv.org/abs/2211.17192)
- Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling"
  (https://arxiv.org/abs/2302.01318)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Callable


def filtered_probs(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Sampling distribution for logits [..., vocab] after temperature, top-k and top-p."""
    shape = logits.shape
    logits = logits.reshape(-1, shape[-1]) / temperature
    if top_k is not None:
        kth = torch.topk(logits, min(top_k, shape[-1]), dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # drop a token once the mass before it already exceeds p (always keeps the first)
        sorted_remove = (cumulative - F.softmax(sorted_logits, dim=-1)) > top_p
        remove = sorted_remove.scatter(-1, sorted_indices, sorted_remove)
        logits = logits.masked_fill(remove, float("-inf"))
    return F.softmax(logits, dim=-1).reshape(shape)


def speculative_accept(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Verify a block of drafted tokens with the speculative sampling rule.

    Args:
        draft_tokens: [batch, K] drafted tokens.
        draft_probs: [batch, K, vocab] distributions the drafts were sampled from
            (a one-hot row is valid for a deterministic draft).
        target_probs: [batch, K + 1, vocab] target distributions at the K draft
            positions plus the position after the last draft.

    Returns:
        n: number of drafted tokens kept for every row (rows may accept more; the
            tail is discarded so the batch stays rectangular, which keeps the
            output distribution exact).
        next_token: [batch] token at position ``n``: the accepted draft, the
            residual resample, or the bonus token when ``n == K``.
        num_accepted: [batch] per-row count of drafts accepted before the first
            rejection (for acceptance-rate statistics).
    """
    batch_size, k = draft_tokens.shape
    if k == 0:
        next_token = torch.multinomial(target_probs[:, 0], 1).squeeze(-1)
        return 0, next_token, torch.zeros(batch_size, dtype=torch.long, device=draft_tokens.device)

    idx = draft_tokens.unsqueeze(-1)
    p = target_probs[:, :k].gather(-1, idx).squeeze(-1)
    q = draft_probs.gather(-1, idx).squeeze(-1)
    # u < p / q  <=>  u * q < p, which avoids dividing by q
    accepted = torch.rand_like(p) * q < p

    positions = torch.arange(k, device=draft_tokens.device).expand(batch_size, k)
    num_accepted = torch.where(accepted, k, positions).min(dim=1).values
    n = int(num_accepted.min())

    if n == k:
        next_token = torch.multinomial(target_probs[:, k], 1).squeeze(-1)
    else:
        residual = (target_probs[:, n] - draft_probs[:, n]).clamp_min(0)
        mass = residual.sum(-1, keepdim=True)
        # mass == 0 only when p == q, where rejection has probability 0
        residual = torch.where(mass > 0, residual / mass.clamp_min(1e-12), target_probs[:, n])
        resampled = torch.multinomial(residual, 1).squeeze(-1)
        next_token = torch.where(accepted[:, n], draft_tokens[:, n], resampled)

    return n, next_token, num_accepted


class SpeculativeDecoder:
    """Speculative sampling: a draft model proposes, the main model verifies.

    Args:
        main_model: target model; ``main_model(tokens)`` returns [batch, seq, vocab] logits
        draft_model: cheaper model with the same vocabulary and call signature
        vocab_size: vocabulary size
        max_speculation: number of tokens drafted per verification step (K)
        temperature: sampling temperature applied to both models
        top_k: optional top-k filter applied to both models
        top_p: optional nucleus filter applied to both models
    """

    def __init__(
        self,
        main_model: nn.Module,
        draft_model: nn.Module,
        vocab_size: int,
        max_speculation: int = 4,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ):
        self.main_model = main_model
        self.draft_model = draft_model
        self.vocab_size = vocab_size
        self.max_speculation = max_speculation
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

    def _probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Filtered sampling distribution for logits [..., vocab]."""
        return filtered_probs(logits, self.temperature, self.top_k, self.top_p)

    @torch.no_grad()
    def _sample_token(self, logits: torch.Tensor) -> torch.Tensor:
        """Sample [batch] tokens from [batch, vocab] logits."""
        return torch.multinomial(self._probs(logits), num_samples=1).squeeze(-1)

    @torch.no_grad()
    def generate(
        self,
        initial_tokens: torch.Tensor,
        max_new_tokens: int,
        eos_token: int | None = None,
        callback: Callable[[torch.Tensor], None] | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Generate ``max_new_tokens`` tokens after ``initial_tokens``.

        Args:
            initial_tokens: [batch, seq_len] context
            max_new_tokens: number of tokens to generate
            eos_token: stop once every row contains this token
            callback: called with the full token tensor after each verification step

        Returns:
            tokens: [batch, seq_len + generated]
            metrics: token counts and the draft acceptance rate
        """
        batch_size = initial_tokens.shape[0]
        tokens = initial_tokens.clone()
        total_generated = 0
        total_draft_tokens = 0
        total_accepted = 0

        while total_generated < max_new_tokens:
            if eos_token is not None and (tokens == eos_token).any(dim=-1).all():
                break

            # Each step emits up to K drafts plus one target token.
            k = min(self.max_speculation, max_new_tokens - total_generated - 1)
            draft_tokens, draft_probs = self._draft_generate(tokens, k)

            context_len = tokens.shape[1]
            main_logits = self.main_model(torch.cat([tokens, draft_tokens], dim=-1))
            target_probs = self._probs(main_logits[:, context_len - 1 :])

            n, next_token, num_accepted = speculative_accept(
                draft_tokens, draft_probs, target_probs
            )
            tokens = torch.cat([tokens, draft_tokens[:, :n], next_token.unsqueeze(-1)], dim=-1)
            total_generated += n + 1
            total_draft_tokens += k * batch_size
            total_accepted += int(num_accepted.sum())

            if callback is not None:
                callback(tokens)

        metrics = {
            "total_tokens": total_generated * batch_size,
            "draft_tokens": total_draft_tokens,
            "accepted_tokens": total_accepted,
            "acceptance_rate": total_accepted / total_draft_tokens if total_draft_tokens else 0,
        }
        return tokens, metrics

    @torch.no_grad()
    def _draft_generate(self, context: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft K tokens; returns tokens [batch, K] and their distributions [batch, K, vocab]."""
        return _autoregressive_draft(lambda x: self.draft_model(x)[:, -1], self, context, K)


def _autoregressive_draft(
    next_logits: Callable[[torch.Tensor], torch.Tensor],
    decoder: SpeculativeDecoder,
    context: torch.Tensor,
    K: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, probs = [], []
    current = context
    for _ in range(K):
        q = decoder._probs(next_logits(current))
        token = torch.multinomial(q, 1)
        tokens.append(token)
        probs.append(q)
        current = torch.cat([current, token], dim=-1)
    if not tokens:
        batch_size = context.shape[0]
        empty_tokens = context.new_zeros(batch_size, 0)
        return empty_tokens, torch.zeros(batch_size, 0, decoder.vocab_size, device=context.device)
    return torch.cat(tokens, dim=-1), torch.stack(probs, dim=1)


class MultiDraftSpeculativeDecoder(SpeculativeDecoder):
    """Speculative sampling with several draft models combined into one draft.

    This is not SpecTr-style multi-candidate verification: the drafts are
    merged into a single proposal, which is then verified with the standard
    rule, so the output still follows the target distribution exactly.

    Args:
        main_model: target model
        draft_models: list of draft models
        vocab_size: vocabulary size
        max_speculation: number of tokens drafted per step
        selection_strategy: how the drafts are combined
            - "ensemble": sample from the average of the draft logits
            - "voting": per-position majority vote over independent drafts
            - "best": the independent draft with the lowest perplexity
            Voting and best are deterministic given the drafts, so they are
            verified as point-mass proposals.
    """

    _STRATEGIES = ("ensemble", "voting", "best")

    def __init__(
        self,
        main_model: nn.Module,
        draft_models: list[nn.Module],
        vocab_size: int,
        max_speculation: int = 4,
        selection_strategy: str = "ensemble",
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ):
        if selection_strategy not in self._STRATEGIES:
            raise ValueError(
                f"selection_strategy must be one of {self._STRATEGIES}, got {selection_strategy!r}"
            )
        super().__init__(
            main_model=main_model,
            draft_model=draft_models[0],
            vocab_size=vocab_size,
            max_speculation=max_speculation,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        self.draft_models = draft_models
        self.selection_strategy = selection_strategy

    @torch.no_grad()
    def _draft_generate(self, context: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.selection_strategy == "ensemble":
            return _autoregressive_draft(
                lambda x: torch.stack([m(x)[:, -1] for m in self.draft_models]).mean(0),
                self,
                context,
                K,
            )

        drafts = [
            _autoregressive_draft(lambda x, m=m: m(x)[:, -1], self, context, K)
            for m in self.draft_models
        ]
        all_tokens = [t for t, _ in drafts]
        all_probs = [q for _, q in drafts]
        selected = self._select_draft(all_tokens, all_probs)
        return selected, F.one_hot(selected, all_probs[0].shape[-1]).to(all_probs[0].dtype)

    def _select_draft(
        self,
        all_draft_tokens: list[torch.Tensor],
        all_draft_probs: list[torch.Tensor],
    ) -> torch.Tensor:
        """Combine independent drafts by majority vote or lowest perplexity."""
        if self.selection_strategy == "voting":
            return torch.mode(torch.stack(all_draft_tokens, dim=0), dim=0).values

        nll = torch.stack(
            [
                -q.gather(-1, t.unsqueeze(-1)).squeeze(-1).clamp_min(1e-10).log().mean(-1)
                for t, q in zip(all_draft_tokens, all_draft_probs)
            ]
        )  # [num_drafts, batch]
        best = nll.argmin(dim=0)
        stacked = torch.stack(all_draft_tokens, dim=0)  # [num_drafts, batch, K]
        return stacked[best, torch.arange(stacked.shape[1])]


__all__ = [
    "SpeculativeDecoder",
    "MultiDraftSpeculativeDecoder",
    "filtered_probs",
    "speculative_accept",
]
