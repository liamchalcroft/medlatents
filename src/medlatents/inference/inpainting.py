"""Token-space inpainting for each discrete model family.

``mask`` is True for known tokens and False for tokens to generate.

- Autoregressive: left-to-right sampling of masked tokens
- MaskGIT: iterative confidence-based unmasking
- Flow matching: mixture-path Euler sampling with known tokens clamped
- D3PM: RePaint
- Bayesian flow: Bayesian updates on unknown tokens only
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Int

from .base import apply_token_mask


@torch.no_grad()
def inpaint_autoregressive(
    model: nn.Module,
    tokens: Int[torch.Tensor, "batch seq"],
    mask: torch.Tensor,
    mask_token: int,
    temperature: float = 1.0,
    top_p: float | None = 0.95,
) -> Int[torch.Tensor, "batch seq"]:
    """Inpaint with a causal model by sampling masked tokens left to right.

    Each masked token i is drawn from p(x_i | x_<i) (the logits at position
    i - 1), conditioned on the already-inpainted prefix. Context to the right of
    a masked token is not used. ``mask`` is True for known tokens, as a (seq,)
    or (batch, seq) tensor; the first token must be known.
    """
    from ..sampling import sample_nucleus

    keep = mask.expand_as(tokens) if mask.dim() == 1 else mask
    if not keep[:, 0].all():
        raise ValueError("The first token has no left context and must be known")

    result = apply_token_mask(tokens, mask, mask_token)
    for i in (~keep).any(dim=0).nonzero().flatten().tolist():
        logits = model(result[:, :i])[:, -1] / temperature
        if top_p is not None and top_p < 1.0:
            logits = sample_nucleus(logits, p=top_p)
        sampled = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1).squeeze(-1)
        result[:, i] = torch.where(keep[:, i], result[:, i], sampled)
    return result


@torch.no_grad()
def inpaint_maskgit(
    model: nn.Module,
    tokens: Int[torch.Tensor, "batch seq"],
    mask: torch.Tensor,
    mask_token: int,
    num_steps: int = 12,
    temperature: float = 1.0,
    schedule: Literal["cosine", "linear", "sqrt"] = "cosine",
) -> Int[torch.Tensor, "batch seq"]:
    """Inpaint using MaskGIT with confidence-based scheduling.

    ``mask`` is True at positions to keep (visible) and False at positions to
    inpaint. Accepts either a 1-D ``(seq,)`` mask (shared across the batch,
    natural for centre-mask demos) or a 2-D ``(batch, seq)`` mask (per-sample,
    natural for anomaly-detection pipelines where each image's anomaly is at a
    different location).
    """
    from ..sampling import MaskGITScheduler

    if mask.dim() not in (1, 2):
        raise ValueError(f"mask must be 1-D or 2-D; got shape {mask.shape}")
    # Promote a 1-D mask to (batch, seq) for downstream batched ops.
    mask_b = mask if mask.dim() == 2 else mask.unsqueeze(0).expand_as(tokens).contiguous()
    if mask_b.shape != tokens.shape:
        raise ValueError(f"mask shape {mask.shape} incompatible with tokens shape {tokens.shape}")

    result = tokens.clone()

    # Apply initial mask (apply_token_mask handles both 1-D and 2-D masks).
    result = apply_token_mask(result, mask, mask_token)

    # Create scheduler
    scheduler = MaskGITScheduler(num_iterations=num_steps, schedule=schedule)

    # scheduler.step takes the "still masked" mask and returns it shrunk; tokens
    # committed at earlier steps must not be resampled.
    still_masked = ~mask_b
    for step in range(num_steps):
        logits = model(result)
        result, still_masked = scheduler.step(
            logits, result, still_masked, step, temperature=temperature
        )

    return result


@torch.no_grad()
def inpaint_flow_matching(
    model: nn.Module,
    tokens: Int[torch.Tensor, "batch seq"],
    mask: torch.Tensor,
    mask_token: int,
    num_steps: int = 100,
    temperature: float = 1.0,
    path_exponent: float = 2.0,
    source_dist_type: str = "uniform",
    vocab_size: int = 1024,
) -> Int[torch.Tensor, "batch seq"]:
    """Inpaint with a discrete flow-matching model (mixture path, kappa(t) = t**exponent).

    Unknown tokens start from the source distribution (``mask_token`` for the
    "mask" source, uniform over ``vocab_size`` otherwise) and follow the Euler
    update of the mixture path: at each step a token jumps to a sample of
    p(x_1 | x_t) with probability (kappa(t+h) - kappa(t)) / (1 - kappa(t)).
    Known tokens (``mask`` True) stay clean throughout. ``model(x_t=..., time=...)``
    must return logits over x_1.
    """
    from ..flow_matching import get_path, get_source_distribution

    unknown = ~(mask.expand_as(tokens) if mask.dim() == 1 else mask)
    source = get_source_distribution(source_dist_type, vocab_size, mask_token=mask_token)
    kappa = get_path("polynomial", exponent=path_exponent).scheduler.kappa

    x = torch.where(unknown, source.sample_like(tokens), tokens)
    times = torch.linspace(0.0, 1.0, num_steps + 1, device=tokens.device)
    for t, t_next in zip(times[:-1], times[1:]):
        logits = model(x_t=x, time=t.expand(tokens.shape[0])) / temperature
        x1 = torch.multinomial(F.softmax(logits.float(), dim=-1).flatten(0, -2), 1).view_as(x)
        k_t, k_next = kappa(t), kappa(t_next)
        jump_prob = ((k_next - k_t) / (1 - k_t).clamp_min(1e-8)).clamp(max=1.0)
        jump = unknown & (torch.rand(x.shape, device=x.device) < jump_prob)
        x = torch.where(jump, x1, x)
    return x


def _repaint_schedule(num_levels: int, jump_length: int, jump_n_sample: int) -> list[int]:
    """Noise levels visited by RePaint (Lugmayr et al., 2022, Algorithm 1 + appendix)."""
    jumps = dict.fromkeys(range(0, num_levels - jump_length, jump_length), jump_n_sample - 1)
    level, levels = num_levels, [num_levels]
    while level >= 1:
        level -= 1
        levels.append(level)
        if jumps.get(level, 0) > 0:
            jumps[level] -= 1
            for _ in range(jump_length):
                level += 1
                levels.append(level)
    return levels


@torch.no_grad()
def inpaint_diffusion_repaint(
    model: nn.Module,
    diffusion,  # D3PM instance
    tokens: Int[torch.Tensor, "batch seq"],
    mask: torch.Tensor,
    jump_length: int = 10,
    jump_n_sample: int = 10,
) -> Int[torch.Tensor, "batch seq"]:
    """RePaint inpainting for a D3PM.

    At every reverse step the unknown tokens come from ``diffusion.p_sample``
    and the known tokens (``mask`` True) from ``q(x_{t-1} | x_0)``. Every
    ``jump_length`` steps the sample is re-noised ``jump_length`` steps with the
    forward process and denoised again, ``jump_n_sample - 1`` times
    (``jump_n_sample=1`` disables resampling). Uses all diffusion timesteps.
    """
    batch_size = tokens.shape[0]
    known = mask.expand_as(tokens) if mask.dim() == 1 else mask

    def at(t: int) -> torch.Tensor:
        return torch.full((batch_size,), t, device=tokens.device, dtype=torch.long)

    def forward_one_step(x: torch.Tensor, t: int) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_{t-1})."""
        if diffusion._matrix_free:  # absorbing: stay with prob alpha_t, else mask
            keep = torch.rand(x.shape, device=x.device) < diffusion.alphas[t]
            return torch.where(keep | (x == diffusion.mask_token), x, diffusion.mask_token)
        probs = diffusion.Q_t[t][x]  # rows of Q_t: P(x_t = . | x_{t-1})
        return torch.multinomial(probs.flatten(0, -2), 1).view_as(x)

    # level l holds x_{l-1} (l noise steps applied); level 0 is clean data
    num_levels = diffusion.num_timesteps
    levels = _repaint_schedule(num_levels, jump_length, jump_n_sample)
    x = diffusion.q_sample(tokens, at(num_levels - 1))
    for cur, nxt in zip(levels[:-1], levels[1:]):
        if nxt < cur:
            x_unknown = diffusion.p_sample(model, x, at(cur - 1))
            x_known = tokens if nxt == 0 else diffusion.q_sample(tokens, at(nxt - 1))
            x = torch.where(known, x_known, x_unknown)
        else:
            x = forward_one_step(x, cur)
    return x


@torch.no_grad()
def inpaint_bayesian_flow(
    model: nn.Module,
    tokens: Int[torch.Tensor, "batch seq"],
    mask: torch.Tensor,
    num_steps: int = 100,
    temperature: float = 1.0,
) -> Int[torch.Tensor, "batch seq"]:
    """Inpaint using Bayesian Flow Network with conditional refinement."""
    device = tokens.device
    batch_size, seq_len = tokens.shape

    # Initialize: uniform prior for masked, one-hot for known
    num_classes = getattr(model, "num_classes", model.vocab_size)
    params = torch.zeros(batch_size, seq_len, num_classes, device=device)

    # Set known tokens to high confidence (one-hot-like logits)
    known_tokens = tokens[:, mask]
    params[:, mask, :] = F.one_hot(known_tokens, num_classes).float() * 10.0

    # Iteratively refine masked regions
    for i in range(num_steps):
        # Get accuracy
        alpha = model.get_accuracy(
            torch.full((batch_size,), float(i), device=device), continuous_time=False
        )

        # Sample from current distribution; known tokens are fed in exactly
        probs = F.softmax(params / temperature, dim=-1)
        x_current = torch.multinomial(probs.view(-1, num_classes), num_samples=1).view(
            batch_size, seq_len
        )
        x_current = torch.where(mask, tokens, x_current)

        # Get network prediction
        t = torch.full((batch_size,), i / num_steps, device=device)
        y_receiver = model.sample_receiver_distribution(
            x_current,
            t,
            alpha,
            temperature=temperature,
        )

        # Bayesian update only for masked regions
        params_masked = model.update_params_bayesian(params[:, ~mask, :], y_receiver[:, ~mask, :])
        params[:, ~mask, :] = params_masked

        # Keep known regions fixed
        params[:, mask, :] = F.one_hot(tokens[:, mask], num_classes).float() * 10.0

    # Final sample
    final_probs = F.softmax(params / temperature, dim=-1)
    result = torch.multinomial(final_probs.view(-1, num_classes), num_samples=1).view(
        batch_size, seq_len
    )

    # Ensure known regions are preserved
    result[:, mask] = tokens[:, mask]

    return result


@torch.no_grad()
def inpaint_volume(
    model: nn.Module,
    tokenizer,  # DiscreteTokenizer
    volume: torch.Tensor,
    mask: torch.Tensor,
    model_type: Literal["autoreg", "maskgit", "flow", "diffusion", "bayesian_flow"],
    rasterization_method: str = "hilbert",
    **inpaint_kwargs,
) -> torch.Tensor:
    """End-to-end inpainting: volume -> tokens -> inpaint -> volume.

    ``tokenizer.encode(volume)`` must return a [batch, seq] token sequence
    rasterized with ``rasterization_method``, and ``mask`` (True = keep) must
    be given on the token grid, not at voxel resolution. ``model_type="diffusion"``
    also needs ``diffusion=<D3PM>`` in ``inpaint_kwargs``.
    """
    from .base import spatial_to_sequence_mask

    tokens = tokenizer.encode(volume)
    seq_mask = spatial_to_sequence_mask(mask, rasterization_method).to(volume.device)
    if seq_mask.shape[-1] != tokens.shape[-1]:
        raise ValueError(
            f"mask covers {seq_mask.shape[-1]} positions but the tokenizer produced "
            f"{tokens.shape[-1]} tokens; give the mask on the token grid"
        )

    # Inpaint in token space
    if model_type == "autoreg":
        inpainted_tokens = inpaint_autoregressive(model, tokens, seq_mask, **inpaint_kwargs)
    elif model_type == "maskgit":
        inpainted_tokens = inpaint_maskgit(model, tokens, seq_mask, **inpaint_kwargs)
    elif model_type == "flow":
        inpainted_tokens = inpaint_flow_matching(model, tokens, seq_mask, **inpaint_kwargs)
    elif model_type == "diffusion":
        inpainted_tokens = inpaint_diffusion_repaint(
            model, tokens=tokens, mask=seq_mask, **inpaint_kwargs
        )
    elif model_type == "bayesian_flow":
        inpainted_tokens = inpaint_bayesian_flow(model, tokens, seq_mask, **inpaint_kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Decode back to volume
    inpainted_volume = tokenizer.detokenize(inpainted_tokens)

    return inpainted_volume
