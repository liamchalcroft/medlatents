"""Conditional-training helpers built on ``ConditioningBundle``: batch
preparation with CFG dropout, and a loss wrapper adding REPA / VeCoR terms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from ..conditioning.bundle import ConditioningBundle, ConditioningConfig
from .losses import VelocityContrastiveRegularization
from .repa import HASTEScheduler, REPALoss


@dataclass
class ConditionalTrainingConfig:
    """Configuration for conditional training.

    Attributes:
        conditioning_config: Model conditioning capabilities. Class-labelled
            batches need ``use_class=True`` so the CFG null label
            (``num_classes``) is defined.
        class_dropout_prob: CFG dropout probability for class labels. This, not
            ``conditioning_config.class_dropout_prob``, is what
            ``prepare_batch_with_conditioning`` applies.
        text_dropout_prob: CFG dropout probability for text
        use_repa: Whether to use REPA alignment loss
        repa_weight: Weight for REPA loss
        repa_timestep_threshold: Only apply REPA at t > threshold (larger t = noisier)
        use_vecor: Whether to use VeCoR contrastive loss
        vecor_weight: Weight for VeCoR loss
        vecor_temperature: VeCoR softmax temperature
        use_haste: Whether to use HASTE termination scheduling
        haste_termination_step: Step to terminate alignment (default 100000)
        haste_termination_type: HASTE decay shape after ``haste_termination_step``
    """

    conditioning_config: ConditioningConfig | None = None

    # CFG dropout
    class_dropout_prob: float = 0.1
    text_dropout_prob: float = 0.1

    # REPA alignment
    use_repa: bool = False
    repa_weight: float = 0.5
    repa_timestep_threshold: float = 0.5

    # VeCoR contrastive loss
    use_vecor: bool = False
    vecor_weight: float = 0.1
    vecor_temperature: float = 0.1

    # HASTE termination
    use_haste: bool = False
    haste_termination_step: int | None = None
    haste_termination_type: Literal["hard", "linear", "cosine"] = "linear"


def prepare_batch_with_conditioning(
    batch: dict[str, torch.Tensor] | tuple | torch.Tensor,
    timesteps: torch.Tensor,
    config: ConditionalTrainingConfig,
    training: bool = True,
) -> tuple[torch.Tensor, ConditioningBundle]:
    """Prepare a batch for conditional training.

    Extracts data and conditioning from the batch, creates a ConditioningBundle,
    and optionally applies CFG dropout during training.

    Args:
        batch: Input batch (dict, tuple, or tensor)
        timesteps: Sampled timesteps for diffusion/flow
        config: Training configuration
        training: Whether in training mode (applies dropout)

    Returns:
        Tuple of (data_tensor, conditioning_bundle)
    """
    # Extract data from batch
    if isinstance(batch, dict):
        # Dict-style batch
        data = batch.get("data", batch.get("tokens", batch.get("x")))
        if data is None:
            raise ValueError(f"Could not find data in batch dict. Keys: {list(batch.keys())}")
        bundle = ConditioningBundle.from_batch(
            batch,
            timesteps=timesteps,
            config=config.conditioning_config,
        )
    elif isinstance(batch, (list, tuple)):
        # Tuple-style batch: (data, labels) or (data, labels, ...)
        data = batch[0]
        batch_dict = {"data": data}
        if len(batch) > 1:
            batch_dict["class_labels"] = batch[1]
        bundle = ConditioningBundle.from_batch(
            batch_dict,
            timesteps=timesteps,
            config=config.conditioning_config,
        )
    else:
        # Plain tensor batch
        data = batch
        bundle = ConditioningBundle(timesteps=timesteps)

    # Apply CFG dropout during training
    if training:
        bundle = bundle.apply_cfg_dropout(
            class_dropout_prob=config.class_dropout_prob,
            text_dropout_prob=config.text_dropout_prob,
        )

    return data, bundle


class ConditionalLossWrapper(nn.Module):
    """Adds optional REPA and VeCoR terms to a base denoising loss.

    The REPA term is ``repa_weight * REPALoss`` (scaled further by the HASTE
    schedule if enabled; call :meth:`step` once per optimizer step). The VeCoR
    term is computed on ``pred`` and ``target``.

    Example:
        >>> wrapper = ConditionalLossWrapper(
        ...     base_loss_fn=nn.MSELoss(),
        ...     config=ConditionalTrainingConfig(use_repa=True),
        ...     repa_projection=REPAProjection(1024, 768),
        ...     frozen_encoder=encoder,
        ... )
        >>> losses = wrapper(pred, target, hidden_states=h, original_data=x, timesteps=t)
        >>> losses["total"].backward()
    """

    def __init__(
        self,
        base_loss_fn: nn.Module,
        config: ConditionalTrainingConfig,
        repa_projection: nn.Module | None = None,
        frozen_encoder: nn.Module | None = None,
    ):
        super().__init__()
        self.base_loss_fn = base_loss_fn
        self.config = config
        self.repa_projection = repa_projection
        self.frozen_encoder = frozen_encoder

        if config.use_repa:
            if repa_projection is None or frozen_encoder is None:
                raise ValueError("REPA requires repa_projection and frozen_encoder to be provided")
            self.repa_loss = REPALoss(
                hidden_dim=repa_projection.hidden_dim,  # type: ignore[arg-type]
                target_dim=repa_projection.target_dim,  # type: ignore[arg-type]
                timestep_threshold=config.repa_timestep_threshold,
                weight=config.repa_weight,
                projection=repa_projection,  # type: ignore[arg-type]
            )

        if config.use_vecor:
            self.vecor_loss = VelocityContrastiveRegularization(
                temperature=config.vecor_temperature,
                weight=config.vecor_weight,
            )

        # HASTE weight is used as a multiplier on repa_weight, hence initial weight 1.
        self.haste_scheduler = None
        if config.use_haste:
            self.haste_scheduler = HASTEScheduler(
                termination_step=config.haste_termination_step or 100000,
                termination_mode=config.haste_termination_type,
                initial_repa_weight=1.0,
            )

        self.current_step = 0

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        original_data: torch.Tensor | None = None,
        timesteps: torch.Tensor | None = None,
        **base_loss_kwargs,
    ) -> dict[str, torch.Tensor]:
        """Compute the combined loss.

        Args:
            pred: Model prediction (velocity, noise, or x0)
            target: Regression target for ``pred``
            hidden_states: DiT hidden states for REPA (REPA is skipped if None)
            original_data: Clean data fed to the frozen encoder (REPA skipped if None)
            timesteps: ``[batch]`` timesteps for the REPA threshold; all samples
                are used if None
            **base_loss_kwargs: Extra arguments for ``base_loss_fn``

        Returns:
            Dict with ``"total"``, ``"base"`` and, when computed, ``"repa"``/``"vecor"``.
        """
        base_loss = self.base_loss_fn(pred, target, **base_loss_kwargs)
        losses = {"base": base_loss}
        total_loss = base_loss

        if self.config.use_repa and hidden_states is not None and original_data is not None:
            haste_weight = 1.0
            if self.haste_scheduler is not None:
                haste_weight = self.haste_scheduler.get_repa_weight(self.current_step)

            if haste_weight > 0:
                with torch.no_grad():
                    encoder_features = self.frozen_encoder(original_data)  # type: ignore[misc]
                if timesteps is None:
                    timesteps = torch.ones(hidden_states.shape[0], device=hidden_states.device)
                repa_loss = self.repa_loss(hidden_states, encoder_features, timesteps)
                losses["repa"] = repa_loss
                total_loss = total_loss + haste_weight * repa_loss

        if self.config.use_vecor:
            vecor_loss = self.vecor_loss(pred, target)
            losses["vecor"] = vecor_loss
            total_loss = total_loss + vecor_loss

        losses["total"] = total_loss
        return losses

    def step(self) -> None:
        """Advance the HASTE step counter (call after each optimizer step)."""
        self.current_step += 1


def compute_conditional_loss(
    model: nn.Module,
    data: torch.Tensor,
    bundle: ConditioningBundle,
    noise_process: nn.Module,
    loss_fn: nn.Module | ConditionalLossWrapper,
    return_hidden: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict]:
    """Noise the data, run the model with conditioning, and compute the loss.

    ``noise_process.add_noise(data, t)`` must return an object with ``x_t`` and
    ``target`` attributes; none of the medlatents diffusion/flow classes expose
    this interface, so callers supply their own adapter. Hidden states are not
    extracted, so a ``ConditionalLossWrapper`` contributes no REPA term here.

    Args:
        model: Denoising model (``forward_with_bundle`` is used if present)
        data: Clean data tensor
        bundle: Conditioning bundle (``bundle.timesteps`` is used as t)
        noise_process: Object implementing ``add_noise`` as described above
        loss_fn: Loss module, optionally a ``ConditionalLossWrapper``
        return_hidden: Also return the dict of loss terms (misnamed; kept for
            compatibility)

    Returns:
        Loss tensor, or ``(loss, loss_terms)`` if ``return_hidden``.
    """
    # Sample noisy data
    t = bundle.timesteps
    noise_output = noise_process.add_noise(data, t)  # type: ignore[operator]

    # Forward pass
    model_kwargs: dict[str, torch.Tensor] = {}
    if hasattr(model, "forward_with_bundle"):
        # Model natively supports ConditioningBundle
        pred = model.forward_with_bundle(noise_output.x_t, bundle, **model_kwargs)  # type: ignore[operator]
    else:
        # Fall back to standard interface
        pred = model(
            noise_output.x_t,
            t,
            y=bundle.class_labels,
            **model_kwargs,
        )

    # Compute loss
    if isinstance(loss_fn, ConditionalLossWrapper):
        losses = loss_fn(
            pred=pred,
            target=noise_output.target,
            original_data=data,
            timesteps=t,
        )
        loss = losses["total"]
        if return_hidden:
            return loss, losses
    else:
        loss = loss_fn(pred, noise_output.target)
        if return_hidden:
            return loss, {"total": loss, "base": loss}

    return loss


__all__ = [
    "ConditionalTrainingConfig",
    "ConditionalLossWrapper",
    "prepare_batch_with_conditioning",
    "compute_conditional_loss",
]
