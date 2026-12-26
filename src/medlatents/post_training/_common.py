"""Shared trainer plumbing for the post-training methods."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from torch import Tensor

from .configs import PostTrainingConfig

# Floor for probabilities before taking logs / normalising.
LOG_EPS = 1e-12

_SHARDING_STRATEGIES = {
    "full": "FULL_SHARD",
    "shard_grad_op": "SHARD_GRAD_OP",
    "no_shard": "NO_SHARD",
}


def build_fsdp_plugin(config: PostTrainingConfig):
    """FSDP plugin for ``config``, or None when ``config.use_fsdp`` is False."""
    if not config.use_fsdp:
        return None
    from accelerate import FullyShardedDataParallelPlugin
    from torch.distributed.fsdp.fully_sharded_data_parallel import (
        FullOptimStateDictConfig,
        FullStateDictConfig,
    )

    return FullyShardedDataParallelPlugin(
        sharding_strategy=_SHARDING_STRATEGIES[config.fsdp_sharding_strategy],
        state_dict_config=FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
        optim_state_dict_config=FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False),
    )


def build_accelerator(config: PostTrainingConfig) -> Accelerator:
    """Accelerator configured from ``config`` (FSDP, mixed precision, wandb)."""
    return Accelerator(
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with="wandb" if config.wandb_project else None,
        mixed_precision=config.mixed_precision,
        fsdp_plugin=build_fsdp_plugin(config),
    )


def warmup_cosine_lr_scale(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup to 1 over ``warmup_steps``, then cosine decay to 0 at ``total_steps``."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def d3pm_reverse_probs(d3pm: Any, logits: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
    """p_theta(x_{t-1} | x_t) [batch, seq, classes] for an x_0-predicting D3PM model.

    The model's p_theta(x_0 | x_t) = softmax(logits) is marginalised through the
    true posterior: p(x_{t-1} | x_t) = sum_{x_0} q(x_{t-1} | x_t, x_0) p_theta(x_0 | x_t).
    This is the distribution ``D3PM.p_sample`` samples from (at temperature 1),
    written differentiably.
    """
    p_x0 = F.softmax(logits, dim=-1)
    num_classes = d3pm.effective_num_classes

    if d3pm._matrix_free:  # absorbing
        beta_t = d3pm.betas[t][:, None, None]
        alpha_bar_t = d3pm.alphas_cumprod[t][:, None, None]
        alpha_bar_tm1 = d3pm.alphas_cumprod_prev[t][:, None, None]
        denom = (1 - alpha_bar_t).clamp_min(LOG_EPS)
        is_mask_class = F.one_hot(torch.tensor(d3pm.mask_token), num_classes).bool().to(x_t.device)
        p_masked = torch.where(
            is_mask_class, (1 - alpha_bar_tm1) / denom, p_x0 * (beta_t * alpha_bar_tm1 / denom)
        )
        p_masked = p_masked / p_masked.sum(dim=-1, keepdim=True).clamp_min(LOG_EPS)
        # Unmasked tokens are kept deterministically.
        p_unmasked = F.one_hot(x_t, num_classes).to(p_masked.dtype)
        return torch.where((x_t == d3pm.mask_token).unsqueeze(-1), p_masked, p_unmasked)

    batch_size, seq_len = x_t.shape
    q_t = d3pm.Q_t[t]  # [B, C, C], q_t[b, j, k] = q(x_t = k | x_{t-1} = j)
    q_bar_tm1 = d3pm.Q_bar_t_minus_1[t]  # [B, C, C]
    # q(x_t | x_{t-1} = j) for the observed x_t: [B, L, C]
    q_xt_given_tm1 = torch.gather(
        q_t.unsqueeze(1).expand(-1, seq_len, -1, -1),
        dim=3,
        index=x_t.view(batch_size, seq_len, 1, 1).expand(-1, -1, num_classes, 1),
    ).squeeze(-1)
    # q(x_{t-1} = j | x_t, x_0 = i): [B, L, C_x0, C_tm1]
    posterior = q_xt_given_tm1.unsqueeze(2) * q_bar_tm1.unsqueeze(1)
    posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(LOG_EPS)
    return torch.einsum("bli,blij->blj", p_x0, posterior)


def move_diffusion_to_device(diffusion: Any, device: torch.device) -> None:
    """Move a D3PM's schedule tensors to ``device`` in place (absorbing D3PMs have no Q matrices)."""
    diffusion.device = device
    for name in (
        "betas",
        "alphas",
        "alphas_cumprod",
        "alphas_cumprod_prev",
        "Q_t",
        "Q_bar_t",
        "Q_bar_t_minus_1",
    ):
        tensor = getattr(diffusion, name, None)
        if isinstance(tensor, Tensor):
            setattr(diffusion, name, tensor.to(device))
