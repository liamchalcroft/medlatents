"""Auxiliary training losses and token-level metrics.

- Discrete-token objectives: focal loss, label smoothing, logit temperature
  scaling, token dropout, logit distillation, perplexity / token accuracy.
- Flow matching: VeCoR velocity contrastive regularisation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance.

    Down-weights easy examples and focuses on hard ones.
    Useful when some tokens are much more common than others.

    Reference:
    - "Focal Loss for Dense Object Detection" (arXiv:1708.02002)
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | torch.Tensor | None = None,
        reduction: str = "mean",
    ):
        """Initialize focal loss.

        Args:
            gamma: Focusing parameter (higher = more focus on hard examples)
            alpha: Class weights (None for uniform)
            reduction: Reduction method ('none', 'mean', 'sum')
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: Predicted logits [batch, num_classes] or [batch, seq, num_classes]
            targets: Target indices [batch] or [batch, seq]

        Returns:
            Focal loss value
        """
        # Flatten if needed
        if logits.dim() == 3:
            logits = logits.view(-1, logits.size(-1))
            targets = targets.view(-1)

        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        probs = F.softmax(logits, dim=-1)
        pt = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        focal_weight = (1 - pt) ** self.gamma
        loss = focal_weight * ce_loss

        # Apply alpha weighting
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha.to(targets.device)[targets]
            else:
                alpha_t = self.alpha
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy loss with label smoothing.

    Smooths one-hot targets by mixing with uniform distribution.
    """

    def __init__(
        self,
        smoothing: float = 0.1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute label-smoothed cross entropy."""
        vocab_size = logits.size(-1)

        # Flatten if needed
        if logits.dim() == 3:
            batch, seq_len, _ = logits.shape
            logits = logits.view(-1, vocab_size)
            targets = targets.view(-1)
        else:
            batch, seq_len = logits.size(0), 1

        log_probs = F.log_softmax(logits, dim=-1)

        # Smooth targets
        smooth_targets = torch.zeros_like(log_probs)
        smooth_targets.fill_(self.smoothing / vocab_size)
        smooth_targets.scatter_(
            1, targets.unsqueeze(1), 1 - self.smoothing + self.smoothing / vocab_size
        )

        loss = -(smooth_targets * log_probs).sum(dim=-1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss.view(batch, seq_len)


class AdaptiveTemperatureScaling(nn.Module):
    """Learnable temperature scaling for logits."""

    def __init__(
        self,
        mode: str = "global",
        init_temp: float = 1.0,
        seq_length: int | None = None,
        vocab_size: int | None = None,
    ):
        super().__init__()
        self.mode = mode

        if mode == "global":
            self.temperature = nn.Parameter(torch.tensor(init_temp))
        elif mode == "per_position":
            if seq_length is None:
                raise ValueError("seq_length required for per_position mode")
            self.temperature = nn.Parameter(torch.full((seq_length,), init_temp))
        elif mode == "per_class":
            if vocab_size is None:
                raise ValueError("vocab_size required for per_class mode")
            self.temperature = nn.Parameter(torch.full((vocab_size,), init_temp))
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        if self.mode == "global":
            return logits / self.temperature
        elif self.mode == "per_position":
            return logits / self.temperature.view(1, -1, 1)
        elif self.mode == "per_class":
            return logits / self.temperature.view(1, 1, -1)
        return logits


class TokenDropout(nn.Module):
    """Token-level dropout for regularization."""

    def __init__(
        self,
        p: float = 0.1,
        mask_token: int | None = None,
        vocab_size: int | None = None,
        mode: str = "mask",  # 'mask' or 'random'
    ):
        super().__init__()
        self.p = p
        self.mask_token = mask_token
        self.vocab_size = vocab_size
        self.mode = mode

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0:
            return tokens

        mask = torch.rand_like(tokens.float()) < self.p
        output = tokens.clone()

        if self.mode == "mask":
            if self.mask_token is None:
                raise ValueError("mask_token required for mask mode")
            output[mask] = self.mask_token
        elif self.mode == "random":
            if self.vocab_size is None:
                raise ValueError("vocab_size required for random mode")
            random_tokens = torch.randint(0, self.vocab_size, tokens.shape, device=tokens.device)
            output[mask] = random_tokens[mask]

        return output


class DistillationLoss(nn.Module):
    """Knowledge distillation loss."""

    def __init__(
        self,
        temperature: float = 3.0,
        alpha: float = 0.5,
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute distillation loss."""
        # Soft loss (KL divergence between soft predictions)
        soft_student = F.log_softmax(student_logits / self.temperature, dim=-1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=-1)
        soft_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (
            self.temperature**2
        )

        # Hard loss (cross entropy with true labels)
        hard_loss = F.cross_entropy(
            student_logits.view(-1, student_logits.size(-1)), targets.view(-1)
        )

        return self.alpha * soft_loss + (1 - self.alpha) * hard_loss


def compute_perplexity(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute perplexity from logits and targets."""
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=ignore_index,
    )
    return torch.exp(loss)


def compute_token_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute token-level accuracy."""
    preds = logits.argmax(dim=-1)
    mask = targets != ignore_index
    if mask.sum() == 0:
        return torch.tensor(0.0)
    correct = (preds == targets) & mask
    return correct.sum().float() / mask.sum().float()


class VelocityContrastiveRegularization(nn.Module):
    """VeCoR: Velocity Contrastive Regularization for Flow Matching.

    Extends standard flow matching with two-sided supervision:
    - Positive: Push predicted velocity toward correct target (standard FM)
    - Negative: Push predicted velocity away from incorrect targets

    This contrastive formulation regularizes trajectory evolution and improves
    perceptual fidelity, especially in low-step and lightweight configurations.

    Reference:
        Hong et al., "VeCoR - Velocity Contrastive Regularization for Flow Matching"
        arXiv:2511.18942

    Args:
        temperature: Temperature for contrastive softmax (lower = harder negatives)
        weight: Weight for VeCoR loss term relative to main loss
        negative_mode: How to pick each sample's negative target
            - 'roll': the next sample in the batch
            - 'shuffle': a random other sample (derangement)
        margin: Subtracted from the positive cosine similarity (0 = no margin)

    Usage:
        vecor = VelocityContrastiveRegularization(temperature=0.1, weight=0.1)

        # In training loop:
        v_pred = model(x_t, t)
        v_target = x_1 - x_0  # True velocity

        fm_loss = F.mse_loss(v_pred, v_target)
        vecor_loss = vecor(v_pred, v_target)

        total_loss = fm_loss + vecor_loss
    """

    def __init__(
        self,
        temperature: float = 0.1,
        weight: float = 0.1,
        negative_mode: str = "roll",
        margin: float = 0.0,
    ):
        super().__init__()

        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        if weight < 0:
            raise ValueError(f"weight must be non-negative, got {weight}")
        if negative_mode not in ("roll", "shuffle"):
            raise ValueError(f"negative_mode must be 'roll' or 'shuffle', got {negative_mode}")

        self.temperature = temperature
        self.weight = weight
        self.negative_mode = negative_mode
        self.margin = margin

    def forward(
        self,
        v_pred: torch.Tensor,
        v_target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute VeCoR contrastive loss.

        Args:
            v_pred: Predicted velocity [batch, seq_len, dim] or [batch, C, H, W]
            v_target: Target velocity, same shape as v_pred

        Returns:
            Weighted contrastive loss (scalar)
        """
        batch_size = v_pred.shape[0]
        if batch_size < 2:
            # Need at least 2 samples for contrastive learning
            return torch.tensor(0.0, device=v_pred.device, dtype=v_pred.dtype)

        # Create negative targets by rolling/shuffling batch
        if self.negative_mode == "roll":
            v_negative = torch.roll(v_target, shifts=1, dims=0)
        else:  # shuffle: random permutation without fixed points (no host sync)
            keys = torch.rand(batch_size, device=v_target.device)
            order = keys.argsort()
            # Map each sample to the next one in a random cyclic order.
            perm = torch.empty_like(order)
            perm[order] = order.roll(-1)
            v_negative = v_target[perm]

        # Flatten spatial/sequence dimensions for similarity computation
        v_pred_flat = v_pred.flatten(start_dim=1)  # [batch, dim]
        v_target_flat = v_target.flatten(start_dim=1)
        v_negative_flat = v_negative.flatten(start_dim=1)

        # L2 normalize for cosine similarity
        v_pred_norm = F.normalize(v_pred_flat, dim=-1, p=2)
        v_target_norm = F.normalize(v_target_flat, dim=-1, p=2)
        v_negative_norm = F.normalize(v_negative_flat, dim=-1, p=2)

        # Compute similarities (dot product of normalized vectors = cosine similarity)
        pos_sim = (v_pred_norm * v_target_norm).sum(dim=-1)  # [batch]
        neg_sim = (v_pred_norm * v_negative_norm).sum(dim=-1)  # [batch]

        # Apply margin if specified
        if self.margin > 0:
            pos_sim = pos_sim - self.margin

        # Scale by temperature
        pos_sim = pos_sim / self.temperature
        neg_sim = neg_sim / self.temperature

        # InfoNCE-style contrastive loss
        # Loss = -log(exp(pos) / (exp(pos) + exp(neg)))
        # Rewritten using log-sum-exp trick for numerical stability:
        # = -pos + log(exp(pos) + exp(neg)) = -pos + logsumexp([pos, neg])
        # = logsumexp([pos, neg]) - pos
        stacked = torch.stack([pos_sim, neg_sim], dim=-1)
        loss = torch.logsumexp(stacked, dim=-1) - pos_sim

        return self.weight * loss.mean()


class ContrastiveFlowMatchingLoss(nn.Module):
    """Contrastive Flow Matching Loss combining standard FM with VeCoR.

    A complete loss function for flow matching that includes:
    1. Standard MSE velocity prediction loss
    2. VeCoR contrastive regularization

    This is a convenience wrapper that combines both losses with proper weighting.

    Args:
        vecor_temperature: Temperature for VeCoR contrastive loss
        vecor_weight: Weight for VeCoR term (relative to MSE loss)
        reduction: Reduction mode for MSE loss ('mean', 'sum', 'none')

    Usage:
        loss_fn = ContrastiveFlowMatchingLoss(vecor_weight=0.1)

        # In training:
        v_pred = model(x_t, t)
        v_target = x_1 - x_0

        loss = loss_fn(v_pred, v_target)
    """

    def __init__(
        self,
        vecor_temperature: float = 0.1,
        vecor_weight: float = 0.1,
        reduction: str = "mean",
    ):
        super().__init__()
        self.vecor = VelocityContrastiveRegularization(
            temperature=vecor_temperature,
            weight=vecor_weight,
        )
        self.reduction = reduction

    def forward(
        self,
        v_pred: torch.Tensor,
        v_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute combined flow matching loss.

        Args:
            v_pred: Predicted velocity
            v_target: Target velocity

        Returns:
            Tuple of (total_loss, mse_loss, vecor_loss)
        """
        # Standard MSE loss
        mse_loss = F.mse_loss(v_pred, v_target, reduction=self.reduction)

        # VeCoR contrastive loss
        vecor_loss = self.vecor(v_pred, v_target)

        total_loss = mse_loss + vecor_loss

        return total_loss, mse_loss, vecor_loss


__all__ = [
    "FocalLoss",
    "LabelSmoothingCrossEntropy",
    "AdaptiveTemperatureScaling",
    "TokenDropout",
    "DistillationLoss",
    "VelocityContrastiveRegularization",
    "ContrastiveFlowMatchingLoss",
    "compute_perplexity",
    "compute_token_accuracy",
]
