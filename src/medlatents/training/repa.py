"""Representation-alignment losses for diffusion/flow transformers.

- ``REPAProjection`` / ``REPALoss``: REPA (Yu et al., arXiv:2410.06940).
- ``MultiEncoderREPA``: REPA against several frozen encoders at once.
- ``AttentionAlignmentLoss`` / ``HASTEScheduler``: attention distillation and
  stage-wise termination of alignment from HASTE (arXiv:2505.16792).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class REPAProjection(nn.Module):
    """MLP projector mapping DiT hidden states into the encoder feature space.

    As in REPA, only the DiT side is projected; encoder features are compared as
    they are. A learnable map on the encoder side would let both branches
    collapse to a shared constant and drive the cosine loss to its minimum
    without aligning anything.

    Args:
        hidden_dim: DiT hidden size (input).
        target_dim: Encoder feature size (output), e.g. 768 for DINOv2-B.
        proj_dim: Width of the MLP's hidden layers (unused when ``num_layers == 1``).
        num_layers: Number of linear layers.
        activation: ``"gelu"`` or ``"silu"``.
        dropout: Dropout after each hidden activation.
    """

    projection: nn.Sequential

    def __init__(
        self,
        hidden_dim: int,
        target_dim: int = 768,
        proj_dim: int = 256,
        num_layers: int = 2,
        activation: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        activations = {"gelu": nn.GELU, "silu": nn.SiLU}
        if activation not in activations:
            raise ValueError(f"activation must be one of {sorted(activations)}, got {activation}")

        self.hidden_dim = hidden_dim
        self.target_dim = target_dim
        self.proj_dim = proj_dim

        layers: list[nn.Module] = []
        in_dim = hidden_dim
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(in_dim, proj_dim), activations[activation]()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = proj_dim
        layers.append(nn.Linear(in_dim, target_dim))
        self.projection = nn.Sequential(*layers)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project ``[..., hidden_dim]`` hidden states to ``[..., target_dim]``."""
        return self.projection(hidden_states)

    def project_target(self, target_features: torch.Tensor) -> torch.Tensor:
        """Return encoder features unchanged (targets are not projected; see class docs)."""
        return target_features


def _alignment_loss(
    proj_hidden: torch.Tensor,
    target: torch.Tensor,
    normalize: bool = True,
    loss_type: str = "cosine",
) -> torch.Tensor:
    """Per-token alignment loss between projected hidden states and encoder features."""
    if normalize:
        proj_hidden = F.normalize(proj_hidden, dim=-1)
        target = F.normalize(target, dim=-1)
    if loss_type == "cosine":
        return -(proj_hidden * target).sum(dim=-1).mean()
    if loss_type == "mse":
        return F.mse_loss(proj_hidden, target)
    raise ValueError(f"loss_type must be 'cosine' or 'mse', got {loss_type}")


class REPALoss(nn.Module):
    """REPA alignment loss: negative cosine similarity between projected DiT
    hidden states and frozen encoder features (Yu et al., ICLR 2025,
    arXiv:2410.06940).

    Encoder features are detached, so the encoder never receives gradients.

    ``timestep_threshold`` restricts the loss to samples with
    ``timesteps > timestep_threshold``. This is a medlatents extension (REPA itself
    aligns at every timestep; use ``0.0`` to reproduce it), and it assumes that
    larger ``timesteps`` mean *more* noise. Medlatents' rectified flow uses the
    opposite convention (t=0 is noise), so pass ``1 - t`` there.

    Args:
        hidden_dim: DiT hidden size.
        target_dim: Encoder feature size.
        proj_dim: Hidden width of the projector MLP.
        timestep_threshold: Only samples with ``t > threshold`` contribute.
        weight: Multiplier applied to the returned loss.
        normalize: L2-normalise both sides before comparing.
        loss_type: ``"cosine"`` (REPA) or ``"mse"``.
        num_proj_layers: Number of linear layers in the projector.
        projection: Use this projector instead of building one (e.g. to share it
            with an optimizer group created elsewhere).
    """

    def __init__(
        self,
        hidden_dim: int,
        target_dim: int = 768,
        proj_dim: int = 256,
        timestep_threshold: float = 0.5,
        weight: float = 0.5,
        normalize: bool = True,
        loss_type: Literal["cosine", "mse"] = "cosine",
        num_proj_layers: int = 2,
        projection: REPAProjection | None = None,
    ):
        super().__init__()

        if timestep_threshold < 0 or timestep_threshold > 1:
            raise ValueError(f"timestep_threshold must be in [0, 1], got {timestep_threshold}")
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        if loss_type not in ("cosine", "mse"):
            raise ValueError(f"loss_type must be 'cosine' or 'mse', got {loss_type}")

        self.timestep_threshold = timestep_threshold
        self.weight = weight
        self.normalize = normalize
        self.loss_type = loss_type
        self.projection = projection or REPAProjection(
            hidden_dim=hidden_dim,
            target_dim=target_dim,
            proj_dim=proj_dim,
            num_layers=num_proj_layers,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_features: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the weighted alignment loss.

        Args:
            hidden_states: DiT hidden states ``[batch, seq, hidden_dim]``.
            target_features: Encoder features ``[batch, seq, target_dim]``.
            timesteps: ``[batch]`` in ``[0, 1]``, larger = noisier.

        Returns:
            Scalar loss (zero if no sample passes the timestep threshold).
        """
        mask = timesteps > self.timestep_threshold
        if not mask.any():
            return hidden_states.new_zeros(())

        proj_hidden = self.projection(hidden_states[mask])
        loss = _alignment_loss(
            proj_hidden, target_features[mask].detach(), self.normalize, self.loss_type
        )
        return self.weight * loss


class AttentionAlignmentLoss(nn.Module):
    """Attention map alignment loss for HASTE holistic alignment.

    Distills attention patterns from teacher encoder to DiT.
    Provides relational priors that complement feature alignment.

    Reference:
        Wang et al., "REPA Works Until It Doesn't" (arXiv:2505.16792)

    Args:
        temperature: Temperature for attention softmax
        weight: Loss weight

    Usage:
        attn_loss = AttentionAlignmentLoss()

        # Extract attention maps from both models
        dit_attn = extract_attention_maps(dit_model)
        teacher_attn = extract_attention_maps(teacher_encoder)

        loss = attn_loss(dit_attn, teacher_attn, timesteps)
    """

    def __init__(
        self,
        temperature: float = 1.0,
        weight: float = 0.1,
        timestep_threshold: float = 0.5,
    ):
        super().__init__()
        self.temperature = temperature
        self.weight = weight
        self.timestep_threshold = timestep_threshold

    def forward(
        self,
        student_attn: torch.Tensor,
        teacher_attn: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Compute attention alignment loss.

        Args:
            student_attn: DiT attention maps [batch, heads, seq, seq]
            teacher_attn: Teacher attention maps [batch, heads, seq, seq]
            timesteps: Current timesteps [batch]

        Returns:
            Attention distillation loss
        """
        mask = timesteps > self.timestep_threshold

        if not mask.any():
            return student_attn.new_zeros(())

        student_masked = student_attn[mask]
        teacher_masked = teacher_attn[mask]

        # Ensure same shape (may need to interpolate if different resolutions)
        if student_masked.shape[-1] != teacher_masked.shape[-1]:
            # Interpolate teacher to match student
            teacher_masked = F.interpolate(
                teacher_masked,
                size=student_masked.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # KL divergence on attention distributions
        student_log_probs = F.log_softmax(student_masked / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_masked / self.temperature, dim=-1)

        loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="batchmean",
        )

        return self.weight * loss


class HASTEScheduler:
    """HASTE: Holistic Alignment with Stage-wise Termination for Efficient training.

    Implements a two-phase training schedule:
    - Phase I: Apply full alignment (REPA + attention) for rapid convergence
    - Phase II: Terminate alignment to free generative capacity

    The key insight is that alignment helps early but hurts later due to
    capacity mismatch - the teacher's lower-dimensional embeddings become
    a straitjacket once the student starts modeling the full data distribution.

    Reference:
        Wang et al., "REPA Works Until It Doesn't" (arXiv:2505.16792)

    Args:
        termination_step: Step at which to terminate alignment
        termination_mode: How to terminate
            - 'hard': Immediate cutoff (recommended)
            - 'linear': Linear decay over transition_steps
            - 'cosine': Cosine decay over transition_steps
        transition_steps: Steps over which to decay (for 'linear'/'cosine')
        use_attention_alignment: Whether to use attention distillation in Phase I

    Usage:
        scheduler = HASTEScheduler(termination_step=50000)

        for step in range(total_steps):
            # Get current weights
            repa_weight = scheduler.get_repa_weight(step)
            attn_weight = scheduler.get_attention_weight(step)

            if repa_weight > 0:
                loss += repa_weight * repa_loss
            if attn_weight > 0:
                loss += attn_weight * attention_loss

            # Log phase
            if scheduler.phase == 1:
                log("Phase I: Alignment active")
            else:
                log("Phase II: Pure denoising")
    """

    def __init__(
        self,
        termination_step: int,
        termination_mode: Literal["hard", "linear", "cosine"] = "hard",
        transition_steps: int = 1000,
        use_attention_alignment: bool = True,
        initial_repa_weight: float = 0.5,
        initial_attention_weight: float = 0.1,
    ):
        if termination_step <= 0:
            raise ValueError(f"termination_step must be positive, got {termination_step}")
        if termination_mode not in ("hard", "linear", "cosine"):
            raise ValueError(
                f"termination_mode must be 'hard', 'linear' or 'cosine', got {termination_mode}"
            )

        self.termination_step = termination_step
        self.termination_mode = termination_mode
        self.transition_steps = transition_steps
        self.use_attention_alignment = use_attention_alignment
        self.initial_repa_weight = initial_repa_weight
        self.initial_attention_weight = initial_attention_weight

        self._phase = 1

    @property
    def phase(self) -> int:
        """Current training phase (1 = alignment, 2 = pure denoising)."""
        return self._phase

    def get_repa_weight(self, step: int) -> float:
        """Get REPA loss weight at current step.

        Args:
            step: Current training step

        Returns:
            Weight for REPA loss (0 if terminated)
        """
        if step >= self.termination_step + self.transition_steps:
            self._phase = 2
            return 0.0

        if step < self.termination_step:
            self._phase = 1
            return self.initial_repa_weight

        # In transition
        if self.termination_mode == "hard":
            self._phase = 2
            return 0.0

        progress = (step - self.termination_step) / self.transition_steps

        if self.termination_mode == "linear":
            return self.initial_repa_weight * (1 - progress)

        elif self.termination_mode == "cosine":
            return self.initial_repa_weight * 0.5 * (1 + math.cos(math.pi * progress))

        return 0.0

    def get_attention_weight(self, step: int) -> float:
        """Get attention alignment loss weight at current step."""
        if not self.use_attention_alignment:
            return 0.0

        # Same schedule as REPA
        repa_weight = self.get_repa_weight(step)
        if repa_weight == 0:
            return 0.0

        return self.initial_attention_weight * (repa_weight / self.initial_repa_weight)

    def should_compute_alignment(self, step: int) -> bool:
        """Check if alignment should be computed at this step.

        Useful for skipping expensive encoder forward passes.
        """
        return self.get_repa_weight(step) > 0

    def state_dict(self) -> dict:
        """Get scheduler state for checkpointing."""
        return {
            "termination_step": self.termination_step,
            "termination_mode": self.termination_mode,
            "transition_steps": self.transition_steps,
            "use_attention_alignment": self.use_attention_alignment,
            "initial_repa_weight": self.initial_repa_weight,
            "initial_attention_weight": self.initial_attention_weight,
            "phase": self._phase,
        }

    def load_state_dict(self, state: dict) -> None:
        """Load scheduler state from checkpoint."""
        self._phase = state.get("phase", 1)


class MultiEncoderREPA(nn.Module):
    """REPA with multiple encoder targets (as in original implementation).

    Supports aligning to multiple encoders simultaneously (e.g., DINOv2 + SigLIP)
    with separate projection heads for each.

    Args:
        hidden_dim: DiT hidden dimension
        encoder_dims: List of encoder dimensions
        proj_dim: Shared projection dimension
        timestep_threshold: Only apply at t > threshold
        weight: Total loss weight (distributed across encoders)

    Usage:
        repa = MultiEncoderREPA(
            hidden_dim=1024,
            encoder_dims=[768, 768],  # DINOv2-B + SigLIP-B
        )

        # Get features from multiple encoders
        dino_features = dino_encoder(images)
        siglip_features = siglip_encoder(images)

        loss = repa(hidden_states, [dino_features, siglip_features], timesteps)
    """

    def __init__(
        self,
        hidden_dim: int,
        encoder_dims: list[int],
        proj_dim: int = 256,
        timestep_threshold: float = 0.5,
        weight: float = 0.5,
    ):
        super().__init__()

        self.timestep_threshold = timestep_threshold
        self.weight = weight
        self.num_encoders = len(encoder_dims)

        # Separate projection for each encoder
        self.projections = nn.ModuleList(
            [
                REPAProjection(
                    hidden_dim=hidden_dim,
                    target_dim=enc_dim,
                    proj_dim=proj_dim,
                )
                for enc_dim in encoder_dims
            ]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_features_list: list[torch.Tensor],
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Compute multi-encoder REPA loss.

        Args:
            hidden_states: DiT hidden states [batch, seq, hidden_dim]
            target_features_list: List of encoder features, each [batch, seq, enc_dim]
            timesteps: Current timesteps [batch]

        Returns:
            Combined alignment loss
        """
        if len(target_features_list) != self.num_encoders:
            raise ValueError(
                f"Expected {self.num_encoders} encoder features, got {len(target_features_list)}"
            )

        mask = timesteps > self.timestep_threshold

        if not mask.any():
            return hidden_states.new_zeros(())

        hidden_masked = hidden_states[mask]
        total_loss = sum(
            _alignment_loss(projection(hidden_masked), target_features[mask].detach())
            for projection, target_features in zip(self.projections, target_features_list)
        )

        # Average over encoders
        total_loss = total_loss / self.num_encoders

        return self.weight * total_loss


__all__ = [
    "REPAProjection",
    "REPALoss",
    "AttentionAlignmentLoss",
    "HASTEScheduler",
    "MultiEncoderREPA",
]
