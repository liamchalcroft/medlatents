"""Heuristic step-skipping samplers for discrete diffusion.

These schedulers borrow the names of continuous-diffusion samplers but are not
discretisations of them. Each ``step`` draws a *whole new sequence* from the
model's predicted clean-token distribution p(x0 | x_t), after perturbing its
log-probabilities with timestep-dependent Gaussian noise; the current sample
``x_t`` is not used. For a sampler that follows the D3PM reverse process use
``medlatents.diffusion.D3PM.sample``.

Deprecated: instantiating any of them emits a ``DeprecationWarning``. Use
``D3PM.sample``, ``SEDD.sample``, ``MDLM.sample`` (``medlatents.diffusion``) or
``MixtureDiscreteEulerSolver`` (``medlatents.flow_matching``) instead.
"""

import math
import warnings
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class DiscreteScheduler(ABC):
    """Base class for discrete diffusion schedulers."""

    def __init__(
        self,
        num_train_steps: int = 1000,
        num_inference_steps: int = 50,
        beta_schedule: str = "linear",
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
    ):
        warnings.warn(
            f"{type(self).__name__} is a heuristic that does not sample the diffusion reverse "
            "process and will be removed. Use medlatents.diffusion.D3PM.sample, SEDD.sample or "
            "MDLM.sample, or medlatents.flow_matching.MixtureDiscreteEulerSolver.",
            DeprecationWarning,
            stacklevel=2,
        )
        if num_train_steps <= 0:
            raise ValueError(f"num_train_steps must be > 0, got {num_train_steps}")
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be > 0, got {num_inference_steps}")
        if not (0.0 < beta_start < 1.0) or not (0.0 < beta_end < 1.0):
            raise ValueError(
                f"beta_start and beta_end must be in (0, 1), got {beta_start} and {beta_end}"
            )
        if beta_end <= beta_start:
            raise ValueError(f"beta_end must be > beta_start, got {beta_end} <= {beta_start}")

        self.num_train_steps = num_train_steps
        self.num_inference_steps = num_inference_steps
        self._validated_probs = False

        # Create beta schedule
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_steps)
        elif beta_schedule == "scaled_linear":
            # Used in Stable Diffusion
            self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_steps) ** 2
        elif beta_schedule == "cosine":
            # Cosine schedule from "Improved Denoising Diffusion Probabilistic Models"
            steps = num_train_steps + 1
            x = torch.linspace(0, num_train_steps, steps)
            alphas_cumprod = torch.cos(((x / num_train_steps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            self.betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clamp(self.betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    @abstractmethod
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Single denoising step."""
        raise NotImplementedError

    def set_timesteps(self, num_inference_steps: int):
        """Set the number of inference steps."""
        if num_inference_steps <= 0:
            raise ValueError(f"num_inference_steps must be > 0, got {num_inference_steps}")
        if num_inference_steps > self.num_train_steps:
            raise ValueError(
                "num_inference_steps must be <= num_train_steps "
                f"({self.num_train_steps}), got {num_inference_steps}"
            )
        self.num_inference_steps = num_inference_steps
        # Create timestep schedule (uniform spacing)
        self.timesteps = torch.linspace(
            self.num_train_steps - 1, 0, num_inference_steps, dtype=torch.long
        )

    def _ensure_timesteps(self, timestep: int | torch.Tensor) -> int:
        if not hasattr(self, "timesteps"):
            raise RuntimeError("set_timesteps must be called before step().")
        if self.timesteps.numel() == 0:
            raise RuntimeError("scheduler.timesteps is empty; call set_timesteps with > 0.")
        if isinstance(timestep, torch.Tensor):
            if timestep.numel() != 1:
                raise ValueError("timestep must be a scalar value")
            timestep_value = int(timestep.item())
        else:
            if not isinstance(timestep, int):
                raise TypeError(f"timestep must be an int, got {type(timestep)}")
            timestep_value = timestep
        matches = (self.timesteps == timestep_value).nonzero(as_tuple=True)[0]
        if matches.numel() != 1:
            raise ValueError(
                f"timestep {timestep_value} is not in scheduler.timesteps; "
                "call set_timesteps() and use its values."
            )
        return int(matches.item())

    def _looks_like_probs(self, tensor: torch.Tensor) -> bool:
        if tensor.dim() == 0 or tensor.size(-1) == 0:
            return False
        if not torch.isfinite(tensor).all():
            return False
        min_val = tensor.min().item()
        max_val = tensor.max().item()
        if min_val < -1e-6 or max_val > 1.0 + 1e-6:
            return False
        sums = tensor.sum(dim=-1)
        return torch.allclose(sums, torch.ones_like(sums), rtol=1e-3, atol=1e-3)

    def _validate_probs_once(self, tensor: torch.Tensor) -> None:
        if self._validated_probs:
            return
        if tensor.dim() == 0 or tensor.size(-1) == 0:
            raise ValueError("model_output must have a non-empty vocab dimension")
        if not torch.isfinite(tensor).all():
            raise ValueError("model_output contains NaN or Inf values")
        if not self._looks_like_probs(tensor):
            raise ValueError(
                "model_output must be probabilities that sum to 1 along the last dimension. "
                "Apply softmax before calling this scheduler."
            )
        self._validated_probs = True


class DDIMScheduler(DiscreteScheduler):
    """Samples x0 ~ p(x0 | x_t), with log-prob noise of variance ``eta * sigma_DDIM^2``.

    Named after DDIM (Song et al., 2020) for its eta-controlled variance only.
    """

    def __init__(self, eta: float = 0.0, **kwargs):
        """
        Args:
            eta: stochasticity parameter (0 = deterministic DDIM, 1 = DDPM)
        """
        if not isinstance(eta, (int, float)) or not (0.0 <= eta <= 1.0):
            raise ValueError(f"eta must be in [0, 1], got {eta}")
        super().__init__(**kwargs)
        self.eta = eta

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        prev_timestep: int | None = None,
    ) -> torch.Tensor:
        """
        DDIM sampling step for discrete data.

        Args:
            model_output: [batch, seq_len, vocab_size] predicted probabilities
            timestep: current timestep
            sample: [batch, seq_len] current discrete sample
            prev_timestep: previous timestep (for skipping)

        Returns:
            prev_sample: [batch, seq_len] denoised sample
        """
        self._validate_probs_once(model_output)
        timestep_idx = self._ensure_timesteps(timestep)
        # Get alpha values
        alpha_prod_t = self.alphas_cumprod[timestep]

        if prev_timestep is None:
            # Find next timestep
            if timestep_idx < len(self.timesteps) - 1:
                prev_timestep = self.timesteps[timestep_idx + 1]
            else:
                prev_timestep = 0

        alpha_prod_t_prev = (
            self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else torch.tensor(1.0)
        )

        # Predict x_0 from model output (probabilities)
        # For discrete: model predicts categorical distribution over clean data
        pred_x0_probs = model_output

        # DDIM update (adapted for discrete)
        # Sample from pred_x0_probs with noise scaled by eta
        if self.eta > 0:
            # Stochastic sampling
            variance = (
                (1 - alpha_prod_t_prev)
                / (1 - alpha_prod_t)
                * (1 - alpha_prod_t / alpha_prod_t_prev)
            )
            variance = variance * self.eta

            # Add noise to probabilities (use clamp for fp16 stability)
            noise = torch.randn_like(pred_x0_probs) * variance.sqrt()
            pred_x0_probs = F.softmax(torch.log(pred_x0_probs.clamp(min=1e-6)) + noise, dim=-1)

        # Sample from predicted distribution
        prev_sample = torch.multinomial(
            pred_x0_probs.view(-1, pred_x0_probs.size(-1)), num_samples=1
        ).view(sample.shape)

        return prev_sample


class DPMSolverScheduler(DiscreteScheduler):
    """Samples from a sharpened or extrapolated p(x0 | x_t).

    The first step scales log-probabilities by ``alpha_bar_s / alpha_bar_t``; later
    steps (``solver_order > 1``) extrapolate log-probabilities from the previous
    prediction. Not an implementation of DPM-Solver (Lu et al., 2022).
    """

    def __init__(self, solver_order: int = 2, prediction_type: str = "epsilon", **kwargs):
        """
        Args:
            solver_order: order of DPM-Solver (1, 2, or 3)
            prediction_type: 'epsilon' or 'sample'
        """
        if solver_order not in {1, 2, 3}:
            raise ValueError(f"solver_order must be 1, 2, or 3, got {solver_order}")
        if prediction_type not in {"epsilon", "sample"}:
            raise ValueError(
                f"prediction_type must be 'epsilon' or 'sample', got {prediction_type}"
            )
        super().__init__(**kwargs)
        self.solver_order = solver_order
        self.prediction_type = prediction_type
        self.lower_order_samples = []

    def set_timesteps(self, num_inference_steps: int):
        super().set_timesteps(num_inference_steps)
        self.lower_order_samples = []
        self.__dict__.pop("prev_lambda", None)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """
        DPM-Solver sampling step adapted for discrete data.

        Uses multi-step method for improved quality.
        """
        # Get timestep info
        self._validate_probs_once(model_output)
        timestep_idx = self._ensure_timesteps(timestep)

        if timestep_idx < len(self.timesteps) - 1:
            prev_timestep = self.timesteps[timestep_idx + 1]
        else:
            prev_timestep = 0

        # Get alpha values
        lambda_t = -torch.log(self.alphas_cumprod[timestep])
        lambda_s = -torch.log(
            self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else torch.tensor(1.0)
        )

        h = lambda_s - lambda_t

        # First-order update (exponential integrator)
        if len(self.lower_order_samples) < self.solver_order - 1 or self.solver_order == 1:
            # Use first-order method
            pred_probs = model_output
            sample_coeff = torch.exp(lambda_s) / torch.exp(lambda_t)

            # For discrete: interpolate in probability space (use clamp for fp16 stability)
            prev_probs = F.softmax(torch.log(pred_probs.clamp(min=1e-6)) * sample_coeff, dim=-1)

            prev_sample = torch.multinomial(
                prev_probs.view(-1, prev_probs.size(-1)), num_samples=1
            ).view(sample.shape)

            self.lower_order_samples.append(model_output)

        else:
            # Multi-step DPM-Solver
            # Use previous predictions for higher-order update
            prev_output = self.lower_order_samples[-1]

            # Second-order correction
            r = (lambda_s - self.prev_lambda) / h if hasattr(self, "prev_lambda") else 0

            log_d = torch.log(model_output.clamp(min=1e-6))
            log_d_prev = torch.log(prev_output.clamp(min=1e-6))
            pred_probs = F.softmax(log_d + (log_d - log_d_prev) * r / (2 * r + 1), dim=-1)

            prev_sample = torch.multinomial(
                pred_probs.view(-1, pred_probs.size(-1)), num_samples=1
            ).view(sample.shape)

            # Update history
            self.lower_order_samples.pop(0)
            self.lower_order_samples.append(model_output)

        self.prev_lambda = lambda_t
        return prev_sample


class EulerDiscreteScheduler(DiscreteScheduler):
    """Samples x0 ~ p(x0 | x_t) with log-prob noise scaled by the step in sigma = sqrt((1-abar)/abar)."""

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """
        Euler method step for discrete sampling.

        Args:
            model_output: [batch, seq_len, vocab_size] predicted probabilities
            timestep: current timestep
            sample: [batch, seq_len] current sample

        Returns:
            prev_sample: [batch, seq_len] denoised sample
        """
        # Get timestep info
        self._validate_probs_once(model_output)
        timestep_idx = self._ensure_timesteps(timestep)

        if timestep_idx < len(self.timesteps) - 1:
            prev_timestep = self.timesteps[timestep_idx + 1]
        else:
            prev_timestep = 0

        # Compute sigmas from alphas
        sigma_t = ((1 - self.alphas_cumprod[timestep]) / self.alphas_cumprod[timestep]).sqrt()
        sigma_prev = (
            ((1 - self.alphas_cumprod[prev_timestep]) / self.alphas_cumprod[prev_timestep]).sqrt()
            if prev_timestep >= 0
            else torch.tensor(0.0)
        )

        # Euler update
        dt = sigma_prev - sigma_t

        # Get predicted x_0 probabilities
        pred_probs = model_output

        # Add scaled noise (for discrete: perturb log-probabilities)
        if dt.abs() > 1e-6:  # Use fp16-safe threshold
            noise = torch.randn_like(pred_probs)
            perturbed_logprobs = torch.log(pred_probs.clamp(min=1e-6)) + noise * dt.abs()
            pred_probs = F.softmax(perturbed_logprobs, dim=-1)

        # Sample from predicted distribution
        prev_sample = torch.multinomial(
            pred_probs.view(-1, pred_probs.size(-1)), num_samples=1
        ).view(sample.shape)

        return prev_sample


class AncestralSamplingScheduler(DiscreteScheduler):
    """Samples x0 ~ p(x0 | x_t) with log-prob noise scaled by the DDPM posterior std."""

    def __init__(self, noise_scale: float = 1.0, **kwargs):
        """
        Args:
            noise_scale: scale of added noise (1.0 = standard, >1.0 = more noise)
        """
        if not isinstance(noise_scale, (int, float)) or noise_scale < 0:
            raise ValueError(f"noise_scale must be >= 0, got {noise_scale}")
        super().__init__(**kwargs)
        self.noise_scale = noise_scale

    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """
        Ancestral sampling step with added noise.

        Args:
            model_output: [batch, seq_len, vocab_size] predicted probabilities
            timestep: current timestep
            sample: [batch, seq_len] current sample

        Returns:
            prev_sample: [batch, seq_len] noisy denoised sample
        """
        # Get alpha values
        self._validate_probs_once(model_output)
        alpha_prod_t = self.alphas_cumprod[timestep]

        # Find next timestep
        timestep_idx = self._ensure_timesteps(timestep)
        if timestep_idx < len(self.timesteps) - 1:
            prev_timestep = self.timesteps[timestep_idx + 1]
        else:
            prev_timestep = 0

        alpha_prod_t_prev = (
            self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else torch.tensor(1.0)
        )

        # Get predicted clean probabilities
        pred_probs = model_output

        # Compute posterior variance (for ancestral sampling)
        variance = (
            (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)
        )

        # Add noise scaled by variance (use clamp for fp16 stability)
        noise = torch.randn_like(pred_probs) * variance.sqrt() * self.noise_scale
        noisy_logprobs = torch.log(pred_probs.clamp(min=1e-6)) + noise
        noisy_probs = F.softmax(noisy_logprobs, dim=-1)

        # Sample from noisy distribution
        prev_sample = torch.multinomial(
            noisy_probs.view(-1, noisy_probs.size(-1)), num_samples=1
        ).view(sample.shape)

        return prev_sample
