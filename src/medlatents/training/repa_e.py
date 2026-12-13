"""REPA-E: end-to-end VAE + DiT training with representation alignment.

Leng et al., "REPA-E: Unlocking VAE for End-to-End Tuning with Latent Diffusion
Transformers", arXiv:2504.10483. The diffusion loss trains the DiT only (the
latents are stop-gradiented); the REPA alignment loss trains the DiT, the
projector and, through a second pass with the DiT frozen, the VAE encoder.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .repa import REPALoss, REPAProjection


@dataclass
class REPAEConfig:
    """Configuration for REPA-E end-to-end training.

    Attributes:
        repa_weight: Weight of the REPA alignment loss.
        diffusion_weight: Weight of the denoising loss.
        vae_recon_weight: Weight of an optional VAE reconstruction (MSE) loss.
        kl_weight: Weight of an optional VAE KL loss.
        timestep_threshold: REPA is applied to samples with ``t > threshold``
            (``t = 1`` is pure noise). REPA-E aligns at every timestep, hence 0.
        freeze_vae_encoder: Freeze ``vae.encoder`` (only the decoder is trained).
        freeze_vae_decoder: Freeze ``vae.decoder``.
    """

    repa_weight: float = 1.0
    diffusion_weight: float = 1.0
    vae_recon_weight: float = 0.0
    kl_weight: float = 0.0

    timestep_threshold: float = 0.0

    freeze_vae_encoder: bool = False
    freeze_vae_decoder: bool = False


@contextmanager
def _no_param_grads(*modules: nn.Module) -> Iterator[None]:
    """Temporarily stop gradients from accumulating in the modules' parameters."""
    params = [p for m in modules for p in m.parameters() if p.requires_grad]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in params:
            p.requires_grad_(True)


class VAEWrapper(nn.Module):
    """Wrapper for VAE models to provide a consistent interface.

    Handles both continuous VAEs (standard) and discrete tokenizers.
    """

    vae: nn.Module

    def __init__(
        self,
        vae: nn.Module,
        vae_type: Literal["continuous", "discrete"] = "continuous",
    ):
        super().__init__()
        self.vae = vae
        self.vae_type = vae_type

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode input to latent space.

        Returns:
            Dict with 'latent' and optionally 'mu', 'logvar' for continuous VAE
            or 'indices' for discrete tokenizer.
        """
        if self.vae_type == "continuous":
            # Standard VAE encoding
            if hasattr(self.vae, "encode"):
                enc_output = self.vae.encode(x)  # type: ignore[operator]
                if isinstance(enc_output, tuple):
                    mu, logvar = enc_output
                    # Reparameterization
                    std = torch.exp(0.5 * logvar)
                    eps = torch.randn_like(std)
                    latent = mu + eps * std
                    return {"latent": latent, "mu": mu, "logvar": logvar}
                else:
                    # Direct latent output
                    return {"latent": enc_output}
            else:
                raise ValueError("VAE must have encode method")

        elif self.vae_type == "discrete":
            # Discrete tokenizer
            if hasattr(self.vae, "encode"):
                indices = self.vae.encode(x)  # type: ignore[operator]
                return {"latent": indices, "indices": indices}
            elif hasattr(self.vae, "tokenize"):
                indices = self.vae.tokenize(x)  # type: ignore[operator]
                return {"latent": indices, "indices": indices}
            else:
                raise ValueError("Discrete VAE must have encode or tokenize method")

        else:
            raise ValueError(f"Unknown VAE type: {self.vae_type}")

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode latent to image space."""
        if hasattr(self.vae, "decode"):
            return self.vae.decode(latent)  # type: ignore[operator]
        elif hasattr(self.vae, "detokenize"):
            return self.vae.detokenize(latent)  # type: ignore[operator]
        else:
            raise ValueError("VAE must have decode or detokenize method")

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Full VAE forward pass."""
        enc_output = self.encode(x)
        recon = self.decode(enc_output["latent"])
        return {**enc_output, "reconstruction": recon}


class REPAELoss(nn.Module):
    """Weighted sum of the REPA-E loss terms.

    Terms: REPA alignment, denoising MSE, and optional VAE reconstruction and KL.
    Each term is returned unweighted; ``"total"`` applies the config weights.
    """

    def __init__(
        self,
        config: REPAEConfig,
        hidden_dim: int,
        target_dim: int,
        proj_dim: int = 256,
        projection: REPAProjection | None = None,
    ):
        super().__init__()
        self.config = config
        self.repa_loss = REPALoss(
            hidden_dim=hidden_dim,
            target_dim=target_dim,
            proj_dim=proj_dim,
            timestep_threshold=config.timestep_threshold,
            weight=1.0,
            projection=projection,
        )

    def forward(
        self,
        # DiT outputs
        dit_hidden: torch.Tensor,
        dit_pred: torch.Tensor,
        # Targets
        encoder_features: torch.Tensor,
        diffusion_target: torch.Tensor,
        # VAE outputs (optional)
        vae_mu: torch.Tensor | None = None,
        vae_logvar: torch.Tensor | None = None,
        vae_recon: torch.Tensor | None = None,
        original_images: torch.Tensor | None = None,
        # Timesteps
        timesteps: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute combined REPA-E loss.

        Args:
            dit_hidden: DiT hidden states (before projection) [batch, seq, hidden]
            dit_pred: DiT prediction (noise/velocity) [batch, seq, channels]
            encoder_features: Frozen encoder features [batch, seq, target_dim]
            diffusion_target: Target for diffusion loss [batch, seq, channels]
            vae_mu: VAE encoder mean (for KL loss)
            vae_logvar: VAE encoder log variance (for KL loss)
            vae_recon: VAE reconstruction (for reconstruction loss)
            original_images: Original images (for reconstruction loss)
            timesteps: Diffusion timesteps [batch]

        Returns:
            Dict with individual losses and total
        """
        if timesteps is None:
            timesteps = torch.ones(dit_hidden.shape[0], device=dit_hidden.device)

        losses = {
            "repa": self.repa_loss(dit_hidden, encoder_features, timesteps=timesteps),
            "diffusion": F.mse_loss(dit_pred, diffusion_target.detach()),
        }

        if (
            self.config.vae_recon_weight > 0
            and vae_recon is not None
            and original_images is not None
        ):
            recon_loss = F.mse_loss(vae_recon, original_images)
            losses["vae_recon"] = recon_loss
        else:
            losses["vae_recon"] = torch.tensor(0.0, device=dit_hidden.device)

        if self.config.kl_weight > 0 and vae_mu is not None and vae_logvar is not None:
            kl_loss = -0.5 * torch.mean(1 + vae_logvar - vae_mu.pow(2) - vae_logvar.exp())
            losses["vae_kl"] = kl_loss
        else:
            losses["vae_kl"] = torch.tensor(0.0, device=dit_hidden.device)

        total = (
            self.config.repa_weight * losses["repa"]
            + self.config.diffusion_weight * losses["diffusion"]
            + self.config.vae_recon_weight * losses["vae_recon"]
            + self.config.kl_weight * losses["vae_kl"]
        )
        losses["total"] = total

        return losses


class REPAETrainer:
    """End-to-end trainer for VAE + DiT using REPA alignment.

    ``compute_loss`` runs the DiT twice on the same noisy sample:

    1. on stop-gradiented latents, giving the denoising and REPA losses for the
       DiT and the projector;
    2. on latents that carry gradient, with the DiT and projector frozen, giving
       a REPA loss (``"repa_vae"``) whose gradient reaches only the VAE.

    The DiT must implement ``forward_with_hidden(x, t)`` returning
    ``{"prediction", "hidden_states"}``. Without a ``noise_scheduler`` the
    noisy latent is ``(1 - t) * z + t * noise`` (``t = 1`` is noise) and the
    target is the velocity ``noise - z``.

    Example:
        >>> trainer = REPAETrainer(dit, vae, frozen_encoder, projection)
        >>> opt = torch.optim.AdamW(trainer.create_optimizer_groups())
        >>> loss = trainer.compute_loss(images)["total"]
        >>> loss.backward(); opt.step()
    """

    def __init__(
        self,
        dit: nn.Module,
        vae: nn.Module,
        frozen_encoder: nn.Module,
        repa_projection: REPAProjection,
        config: REPAEConfig | None = None,
        vae_type: Literal["continuous", "discrete"] = "continuous",
        noise_scheduler: nn.Module | None = None,
    ):
        """
        Args:
            dit: Diffusion transformer exposing ``forward_with_hidden``.
            vae: VAE or discrete tokenizer.
            frozen_encoder: Pretrained encoder (DINOv2, SigLIP, ...); frozen here.
            repa_projection: Projector from DiT hidden states to encoder features.
            config: Training configuration.
            vae_type: ``"continuous"`` or ``"discrete"``.
            noise_scheduler: Optional object with ``add_noise(latents, noise, t)``;
                the target is then the noise (epsilon prediction).
        """
        self.dit = dit
        self.vae = VAEWrapper(vae, vae_type)
        self.frozen_encoder = frozen_encoder
        self.repa_projection = repa_projection
        self.config = config or REPAEConfig()
        self.noise_scheduler = noise_scheduler

        self.frozen_encoder.eval()
        for param in self.frozen_encoder.parameters():
            param.requires_grad = False

        if self.config.freeze_vae_encoder and hasattr(self.vae.vae, "encoder"):
            for param in self.vae.vae.encoder.parameters():  # type: ignore[union-attr]
                param.requires_grad = False
        if self.config.freeze_vae_decoder and hasattr(self.vae.vae, "decoder"):
            for param in self.vae.vae.decoder.parameters():  # type: ignore[union-attr]
                param.requires_grad = False

        self.loss_fn = REPAELoss(
            config=self.config,
            hidden_dim=repa_projection.hidden_dim,
            target_dim=repa_projection.target_dim,
            proj_dim=repa_projection.proj_dim,
            projection=repa_projection,
        )

        self.step = 0

    def _add_noise(
        self,
        latents: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(noisy_latents, regression_target)``."""
        if self.noise_scheduler is not None:
            noisy = self.noise_scheduler.add_noise(latents, noise, timesteps)  # type: ignore[operator]
            return noisy, noise
        t = timesteps.view(-1, *([1] * (latents.ndim - 1)))
        return (1 - t) * latents + t * noise, noise - latents

    def compute_loss(
        self,
        images: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compute REPA-E losses for a batch of images.

        Args:
            images: Input images [batch, channels, H, W]
            timesteps: [batch] in [0, 1] (1 = noise). Sampled uniformly if None.
            return_intermediates: Also return intermediate tensors.

        Returns:
            Dict with ``"repa"``, ``"repa_vae"``, ``"diffusion"``, ``"vae_recon"``,
            ``"vae_kl"`` (unweighted) and the weighted ``"total"``.
        """
        if timesteps is None:
            timesteps = torch.rand(images.shape[0], device=images.device)

        vae_output = self.vae.encode(images)
        latents = vae_output["latent"]
        if latents.ndim == 4:  # [B, C, H, W] -> [B, H*W, C]
            B, C, H, W = latents.shape
            latents_seq = latents.permute(0, 2, 3, 1).reshape(B, H * W, C)
        else:
            latents_seq = latents
        noise = torch.randn_like(latents_seq)

        with torch.no_grad():
            encoder_features = self.frozen_encoder(images)
            if isinstance(encoder_features, dict):
                encoder_features = encoder_features.get(
                    "last_hidden_state", encoder_features.get("features")
                )
        encoder_features = cast(torch.Tensor, encoder_features)

        # Pass 1 (DiT + projector): stop-gradient on the latents.
        noisy_latents, target = self._add_noise(latents_seq.detach(), noise, timesteps)
        dit_output = self._forward_dit_with_hidden(noisy_latents, timesteps)

        # Pass 2 (VAE only): REPA gradient through the frozen DiT into the latents.
        noisy_latents_vae, _ = self._add_noise(latents_seq, noise, timesteps)
        with _no_param_grads(self.dit, self.repa_projection):
            hidden_vae = self._forward_dit_with_hidden(noisy_latents_vae, timesteps)[
                "hidden_states"
            ]
            repa_vae = self.loss_fn.repa_loss(hidden_vae, encoder_features, timesteps)

        vae_recon = None
        if self.config.vae_recon_weight > 0:
            vae_recon = self.vae.decode(latents)

        losses = self.loss_fn(
            dit_hidden=dit_output["hidden_states"],
            dit_pred=dit_output["prediction"],
            encoder_features=encoder_features,
            diffusion_target=target,
            vae_mu=vae_output.get("mu"),
            vae_logvar=vae_output.get("logvar"),
            vae_recon=vae_recon,
            original_images=images,
            timesteps=timesteps,
        )
        losses["repa_vae"] = repa_vae
        losses["total"] = losses["total"] + self.config.repa_weight * repa_vae

        self.step += 1

        if return_intermediates:
            losses["intermediates"] = {  # type: ignore[assignment]
                "latents": latents_seq,
                "noisy_latents": noisy_latents,
                "dit_hidden": dit_output["hidden_states"],
                "encoder_features": encoder_features,
            }

        return losses

    def _forward_dit_with_hidden(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward pass through the DiT, extracting intermediate hidden states.

        The DiT must expose ``forward_with_hidden(x, t)`` returning a dict with
        ``"prediction"`` and ``"hidden_states"``. REPA-E aligns *internal* features
        to the encoder, so substituting the network output as a stand-in would
        train a meaningless alignment; we fail loudly instead.
        """
        if hasattr(self.dit, "forward_with_hidden"):
            return self.dit.forward_with_hidden(x, t)  # type: ignore[operator]

        raise NotImplementedError(
            "REPA-E requires the DiT to expose intermediate features via "
            "`forward_with_hidden(x, t) -> {'prediction', 'hidden_states'}`. "
            "The configured DiT does not implement it."
        )

    def get_vae_parameters(self) -> list[nn.Parameter]:
        """Get VAE parameters for separate optimizer group."""
        return [p for p in self.vae.parameters() if p.requires_grad]

    def get_dit_parameters(self) -> list[nn.Parameter]:
        """Get DiT parameters for separate optimizer group."""
        return [*self.dit.parameters(), *self.repa_projection.parameters()]

    def create_optimizer_groups(
        self,
        dit_lr: float = 1e-4,
        vae_lr: float = 1e-5,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        """Create optimizer parameter groups with different learning rates.

        VAE typically uses a lower learning rate to prevent catastrophic forgetting.
        """
        return [
            {
                "params": self.get_dit_parameters(),
                "lr": dit_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": self.get_vae_parameters(),
                "lr": vae_lr,
                "weight_decay": weight_decay,
            },
        ]


__all__ = [
    "REPAEConfig",
    "REPAELoss",
    "REPAETrainer",
    "VAEWrapper",
]
