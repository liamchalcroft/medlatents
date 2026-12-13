"""D3PM: Discrete Denoising Diffusion Probabilistic Models.

Based on "Structured Denoising Diffusion Models in Discrete State-Spaces"
https://arxiv.org/abs/2107.03006
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float, Int

from ..utils.numerics import EPS_PROB
from .schedules import compute_transition_matrices, get_beta_schedule


class D3PM:
    """
    Discrete Denoising Diffusion Probabilistic Model.

    Supports multiple transition types:
    - absorbing: Transitions to a mask state (like masked language modeling)
    - uniform: Uniform transitions to all classes (original D3PM)
    - gaussian: Discretized Gaussian transitions (smooth blurring)
    """

    def __init__(
        self,
        num_classes: int,
        num_timesteps: int = 1000,
        schedule_type: Literal["linear", "cosine", "quadratic", "sigmoid"] = "cosine",
        transition_type: Literal["absorbing", "uniform", "gaussian"] = "absorbing",
        hybrid_loss_coeff: float = 0.001,
        device: torch.device | None = None,
    ):
        self.num_classes = num_classes
        self.num_timesteps = num_timesteps
        self.transition_type = transition_type
        self.hybrid_loss_coeff = hybrid_loss_coeff
        self.device = device or torch.device("cpu")

        betas = get_beta_schedule(schedule_type, num_timesteps)

        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # For absorbing diffusion, track the mask token
        if transition_type == "absorbing":
            self.mask_token = num_classes
            self.effective_num_classes = num_classes + 1
        else:
            self.mask_token = None
            self.effective_num_classes = num_classes

        # Use matrix-free path for absorbing transitions to avoid O(K^2) memory.
        # Absorbing transitions have closed-form structure that only needs the
        # scalar beta/alpha schedules, not full (K+1)x(K+1) matrices.
        self._matrix_free = transition_type == "absorbing"

        if self._matrix_free:
            alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
            for name, t in [
                ("betas", betas),
                ("alphas", alphas),
                ("alphas_cumprod", alphas_cumprod),
                ("alphas_cumprod_prev", alphas_cumprod_prev),
            ]:
                setattr(self, name, t.to(device, non_blocking=True))
            self.Q_t = self.Q_bar_t = self.Q_bar_t_minus_1 = None
        else:
            Q_t, Q_bar_t, Q_bar_t_minus_1 = compute_transition_matrices(
                betas, num_classes, transition_type
            )
            schedule_tensors = [betas, alphas, alphas_cumprod, Q_t, Q_bar_t, Q_bar_t_minus_1]
            moved = [t.to(device, non_blocking=True) for t in schedule_tensors]
            (
                self.betas,
                self.alphas,
                self.alphas_cumprod,
                self.Q_t,
                self.Q_bar_t,
                self.Q_bar_t_minus_1,
            ) = moved

        # Compiled sampling step (set via compile_sampling())
        self._compiled_p_sample_step: Callable | None = None

    def compile_sampling(
        self,
        mode: str = "reduce-overhead",
        fullgraph: bool = False,
        dynamic: bool = True,
    ) -> bool:
        """Compile the matrix-based reverse step with ``torch.compile``.

        Absorbing transitions use a cheap closed-form step and are not compiled.
        Returns True if a compiled step is now in use.
        """
        if self._matrix_free:
            return False
        self._compiled_p_sample_step = torch.compile(
            self._p_sample_step, mode=mode, fullgraph=fullgraph, dynamic=dynamic
        )
        return True

    def _validate_model_vocab(self, model: nn.Module) -> None:
        model_vocab = getattr(model, "vocab_size", None)
        if model_vocab is None:
            return
        if model_vocab != self.effective_num_classes:
            if self.transition_type == "absorbing":
                hint = (
                    "For absorbing transitions, set the model output vocab to "
                    "num_classes + 1 (mask token). For DiscreteDiT, use masked=True "
                    "with base vocab_size."
                )
            else:
                hint = "Set the model output vocab to match num_classes."
            raise ValueError(
                "D3PM model vocab mismatch: "
                f"model.vocab_size={model_vocab}, "
                f"effective_num_classes={self.effective_num_classes}. "
                f"{hint}"
            )

    def q_sample(
        self,
        x_0: Int[torch.Tensor, "batch seq"],
        t: Int[torch.Tensor, "batch"],
        noise: torch.Tensor | None = None,
    ) -> Int[torch.Tensor, "batch seq"]:
        """
        Sample from q(x_t | x_0) - the forward diffusion process.

        Args:
            x_0: Clean data [batch, seq_len]
            t: Timesteps [batch]
            noise: Optional pre-sampled noise

        Returns:
            x_t: Noisy data at timestep t
        """
        if self._matrix_free:
            return self._q_sample_absorbing(x_0, t)

        batch_size, seq_len = x_0.shape

        # Convert to one-hot
        x_0_onehot = F.one_hot(x_0, num_classes=self.effective_num_classes).float()  # [B, L, C]

        # Get Q_bar_t for each sample in batch
        Q_bar = self.Q_bar_t[t]  # [B, C, C]

        # Apply transition: x_t_onehot = x_0_onehot @ Q_bar^T
        x_t_probs = torch.einsum("blc,bcd->bld", x_0_onehot, Q_bar)  # [B, L, C]

        # Sample from categorical distribution
        x_t_probs = x_t_probs.reshape(-1, self.effective_num_classes)  # [B*L, C]
        x_t = torch.multinomial(x_t_probs.clamp_min(EPS_PROB), num_samples=1).squeeze(-1)  # [B*L]
        x_t = x_t.reshape(batch_size, seq_len)  # [B, L]

        return x_t

    def _q_sample_absorbing(
        self,
        x_0: Int[torch.Tensor, "batch seq"],
        t: Int[torch.Tensor, "batch"],
    ) -> Int[torch.Tensor, "batch seq"]:
        """Forward diffusion for absorbing transitions (matrix-free).

        Each token independently stays with prob alpha_bar_t or absorbs to
        mask with prob 1 - alpha_bar_t.
        """
        alpha_bar_t = self.alphas_cumprod[t].unsqueeze(-1)  # [B, 1]
        keep = torch.rand_like(x_0.float()) < alpha_bar_t
        return torch.where(keep, x_0, self.mask_token)

    def q_posterior(
        self,
        x_0: Int[torch.Tensor, "batch seq"],
        x_t: Int[torch.Tensor, "batch seq"],
        t: Int[torch.Tensor, "batch"],
    ) -> Float[torch.Tensor, "batch seq num_classes"]:
        """Compute the posterior distribution q(x_{t-1} | x_t, x_0).

        This computes the true posterior for the reverse process, which is used
        for training. The posterior is computed using Bayes' rule:

        q(x_{t-1} | x_t, x_0) ∝ q(x_t | x_{t-1}) · q(x_{t-1} | x_0)

        Where:
        - q(x_t | x_{t-1}) comes from the transition matrix Q_t
        - q(x_{t-1} | x_0) comes from the cumulative transition Q̄_{t-1}

        Args:
            x_0: Clean data [batch, seq_len]
            x_t: Noisy data at timestep t [batch, seq_len]
            t: Timesteps [batch]

        Returns:
            Normalized posterior probabilities [batch, seq_len, num_classes]
        """
        if self._matrix_free:
            return self._q_posterior_absorbing(x_0, x_t, t)

        batch_size, seq_len = x_0.shape

        # Convert discrete tokens to one-hot vectors for matrix operations
        x_0_onehot = F.one_hot(x_0, num_classes=self.effective_num_classes).float()  # [B, L, C]

        # Get transition matrices for this timestep
        Q_t = self.Q_t[t]  # Single-step transitions [B, C, C]
        Q_bar_t_minus_1 = self.Q_bar_t_minus_1[t]  # Cumulative transitions [B, C, C]

        # Step 1: Compute q(x_{t-1} | x_0) for all possible x_{t-1}
        # This gives us the prior distribution over x_{t-1} given the clean data
        q_tm1_given_0 = torch.einsum("blc,bcd->bld", x_0_onehot, Q_bar_t_minus_1)  # [B, L, C]

        # Step 2: Compute q(x_t | x_{t-1}) for all possible x_{t-1}
        # We need to extract the column corresponding to the observed x_t
        # Q_t[b, i, j] = P(x_t=j | x_{t-1}=i), so we want Q_t[b, :, x_t[b,l]]
        Q_t_expanded = Q_t.unsqueeze(1).expand(-1, seq_len, -1, -1)  # [B, L, C, C]
        x_t_indices = x_t.view(batch_size, seq_len, 1, 1).expand(
            -1, -1, self.effective_num_classes, 1
        )
        q_t_given_tm1 = torch.gather(Q_t_expanded, dim=3, index=x_t_indices).squeeze(
            -1
        )  # [B, L, C]

        # Step 3: Apply Bayes' rule (multiply and normalize)
        # q(x_{t-1} | x_t, x_0) ∝ q(x_t | x_{t-1}) · q(x_{t-1} | x_0)
        posterior = q_t_given_tm1 * q_tm1_given_0
        posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(EPS_PROB)

        return posterior

    def _q_posterior_absorbing(
        self,
        x_0: Int[torch.Tensor, "batch seq"],
        x_t: Int[torch.Tensor, "batch seq"],
        t: Int[torch.Tensor, "batch"],
    ) -> Float[torch.Tensor, "batch seq num_classes"]:
        """Posterior q(x_{t-1} | x_t, x_0) for absorbing transitions (matrix-free).

        For absorbing diffusion the posterior has closed form:
        - If x_t != MASK: x_{t-1} = x_t with certainty (token survived).
        - If x_t == MASK: x_{t-1} = x_0 with prob ∝ β_t·ᾱ_{t-1},
                          x_{t-1} = MASK with prob ∝ 1 - ᾱ_{t-1}.
        """
        B, L = x_0.shape
        beta_t = self.betas[t][:, None]  # [B, 1]
        alpha_bar_tm1 = self.alphas_cumprod_prev[t][:, None]  # [B, 1]

        is_masked = (x_t == self.mask_token).float()  # [B, L]

        x_t_oh = F.one_hot(x_t, self.effective_num_classes).float()  # [B, L, C]
        x_0_oh = F.one_hot(x_0, self.effective_num_classes).float()  # [B, L, C]

        # Posterior for masked positions: support on {x_0, MASK}
        p_unmask = beta_t * alpha_bar_tm1  # [B, 1]
        p_stay = 1 - alpha_bar_tm1  # [B, 1]
        Z = (p_unmask + p_stay).clamp_min(EPS_PROB)

        posterior_masked = (p_unmask / Z).unsqueeze(-1) * x_0_oh  # [B, L, C]
        posterior_masked[:, :, self.mask_token] += (p_stay / Z).expand(B, L)

        # Combine: unmasked → deterministic x_t, masked → posterior_masked
        posterior = (1 - is_masked.unsqueeze(-1)) * x_t_oh + is_masked.unsqueeze(
            -1
        ) * posterior_masked
        return posterior

    def p_sample(
        self,
        model: nn.Module,
        x_t: Int[torch.Tensor, "batch seq"],
        t: Int[torch.Tensor, "batch"],
        temperature: float = 1.0,
        **model_kwargs,
    ) -> Int[torch.Tensor, "batch seq"]:
        """Sample x_{t-1} ~ p(x_{t-1} | x_t) = sum_x0 p(x0 | x_t) q(x_{t-1} | x_t, x0).

        ``model(x=x_t, t=t)`` returns logits of p(x0 | x_t); ``temperature`` scales them.
        """
        self._validate_model_vocab(model)
        logits = model(x=x_t, t=t, **model_kwargs)  # [B, L, C]

        if self._matrix_free:
            return self._p_sample_step_absorbing(logits, x_t, t, temperature)

        step = self._compiled_p_sample_step or self._p_sample_step
        return step(logits, x_t, self.Q_t[t], self.Q_bar_t_minus_1[t], temperature)

    def _p_tm1_probs_matrix(
        self,
        logits: torch.Tensor,
        x_t: torch.Tensor,
        Q_t: torch.Tensor,
        Q_bar_t_minus_1: torch.Tensor,
    ) -> torch.Tensor:
        """p(x_{t-1} | x_t) for general transition matrices. O(B·L·C²) memory."""
        batch_size, seq_len = x_t.shape
        p_x0 = F.softmax(logits, dim=-1)  # [B, L, C]

        # q(x_t | x_{t-1}=j) for the observed x_t: column x_t of Q_t, Q_t[b, j, k] = P(k | j).
        index = x_t.view(batch_size, seq_len, 1, 1).expand(-1, -1, self.effective_num_classes, 1)
        q_t_given_tm1 = torch.gather(
            Q_t.unsqueeze(1).expand(-1, seq_len, -1, -1), dim=3, index=index
        ).squeeze(-1)  # [B, L, C_tm1]

        # q(x_{t-1}=j | x_t, x0=i) ∝ q(x_t | x_{t-1}=j) q(x_{t-1}=j | x0=i), normalised over j.
        unnorm = q_t_given_tm1.unsqueeze(2) * Q_bar_t_minus_1.unsqueeze(1)  # [B, L, C_x0, C_tm1]
        q_posterior_all = unnorm / unnorm.sum(dim=-1, keepdim=True).clamp_min(EPS_PROB)
        return torch.einsum("bli,blij->blj", p_x0, q_posterior_all)

    def _p_tm1_probs_absorbing(
        self, logits: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """p(x_{t-1} | x_t) for absorbing transitions. O(B·L·K) memory.

        Unmasked tokens stay. A masked token unmasks to j with probability
        p(x0=j | x_t) β_t ᾱ_{t-1} / (1 - ᾱ_t) and stays masked with probability
        (1 - ᾱ_{t-1}) / (1 - ᾱ_t). The model's mask-token logit is ignored.
        """
        beta_t = self.betas[t][:, None, None]
        alpha_bar_t = self.alphas_cumprod[t][:, None, None]
        alpha_bar_tm1 = self.alphas_cumprod_prev[t][:, None, None]

        logits = logits.clone()
        logits[..., self.mask_token] = float("-inf")
        p_x0 = F.softmax(logits, dim=-1)

        denom = (1 - alpha_bar_t).clamp_min(EPS_PROB)
        p_masked = p_x0 * (beta_t * alpha_bar_tm1 / denom)
        p_masked[..., self.mask_token] = ((1 - alpha_bar_tm1) / denom).squeeze(-1)

        x_t_onehot = F.one_hot(x_t, self.effective_num_classes).to(p_masked.dtype)
        is_masked = (x_t == self.mask_token).unsqueeze(-1)
        return torch.where(is_masked, p_masked, x_t_onehot)

    def _p_sample_step(
        self,
        logits: torch.Tensor,
        x_t: torch.Tensor,
        Q_t: torch.Tensor,
        Q_bar_t_minus_1: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        p_tm1 = self._p_tm1_probs_matrix(logits / temperature, x_t, Q_t, Q_bar_t_minus_1)
        x_tm1 = torch.multinomial(
            p_tm1.reshape(-1, self.effective_num_classes).clamp_min(EPS_PROB), num_samples=1
        )
        return x_tm1.view_as(x_t)

    def _p_sample_step_absorbing(
        self,
        logits: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        p_tm1 = self._p_tm1_probs_absorbing(logits / temperature, x_t, t)
        x_tm1 = torch.multinomial(
            p_tm1.reshape(-1, self.effective_num_classes).clamp_min(EPS_PROB), num_samples=1
        ).view_as(x_t)
        return torch.where(x_t == self.mask_token, x_tm1, x_t)

    def _vb_term(
        self,
        logits: torch.Tensor,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Mean per-token KL(q(x_{t-1} | x_t, x0) || p(x_{t-1} | x_t)).

        At t=0 (Q̄_{-1} = I) this reduces to -log p(x0 | x_1), the D3PM decoder term.
        """
        q = self.q_posterior(x_0, x_t, t)
        if self._matrix_free:
            p = self._p_tm1_probs_absorbing(logits, x_t, t)
        else:
            p = self._p_tm1_probs_matrix(logits, x_t, self.Q_t[t], self.Q_bar_t_minus_1[t])
        kl = q * (q.clamp_min(EPS_PROB).log() - p.clamp_min(EPS_PROB).log())
        return kl.sum(dim=-1).mean()

    def compute_loss(
        self,
        model: nn.Module,
        x_0: Int[torch.Tensor, "batch seq"],
        t: Int[torch.Tensor, "batch"] | None = None,
        loss_type: Literal["vb", "hybrid", "cross_entropy"] = "hybrid",
        **model_kwargs,
    ) -> torch.Tensor:
        """Training loss, averaged over tokens.

        - ``cross_entropy``: -log p(x0 | x_t).
        - ``vb``: KL(q(x_{t-1} | x_t, x0) || p(x_{t-1} | x_t)) (the L_{t-1} terms of the ELBO).
        - ``hybrid``: ``cross_entropy + hybrid_loss_coeff * vb``. Note that this weights the
          VB term, whereas D3PM's L_λ = L_vb + λ·CE weights the cross-entropy.
        """
        self._validate_model_vocab(model)
        batch_size = x_0.shape[0]
        if t is None:
            t = torch.randint(0, self.num_timesteps, (batch_size,), device=x_0.device)

        x_t = self.q_sample(x_0, t)
        logits = model(x=x_t, t=t, **model_kwargs)  # [B, L, C]

        if loss_type == "cross_entropy":
            return F.cross_entropy(logits.reshape(-1, self.effective_num_classes), x_0.reshape(-1))
        if loss_type == "vb":
            return self._vb_term(logits, x_0, x_t, t)
        if loss_type == "hybrid":
            ce_loss = F.cross_entropy(
                logits.reshape(-1, self.effective_num_classes), x_0.reshape(-1)
            )
            return ce_loss + self.hybrid_loss_coeff * self._vb_term(logits, x_0, x_t, t)
        raise ValueError(f"Unknown loss type: {loss_type}")

    @torch.no_grad()
    def sample(
        self, model: nn.Module, shape: tuple, temperature: float = 1.0, **model_kwargs
    ) -> Int[torch.Tensor, "batch seq"]:
        """
        Generate samples using the reverse diffusion process.

        Args:
            model: Trained denoising model
            shape: Shape of samples (batch_size, seq_len)
            temperature: Sampling temperature
            **model_kwargs: Additional model arguments

        Returns:
            x_0: Generated samples
        """
        batch_size, seq_len = shape
        device = self.device

        # Ensure model is in eval mode during sampling
        was_training = model.training
        model.eval()

        try:
            # Start from pure noise
            if self.transition_type == "absorbing":
                # Start from all mask tokens (mask_token is guaranteed set when transition_type == absorbing)
                mask_token: int = self.mask_token  # type: ignore[assignment]
                x_t = torch.full((batch_size, seq_len), mask_token, dtype=torch.long, device=device)
            else:
                # Start from uniform random
                x_t = torch.randint(0, self.num_classes, (batch_size, seq_len), device=device)

            # Reverse diffusion
            for t_idx in reversed(range(self.num_timesteps)):
                t = torch.full((batch_size,), t_idx, dtype=torch.long, device=device)
                x_t = self.p_sample(model, x_t, t, temperature=temperature, **model_kwargs)
        finally:
            if was_training:
                model.train()

        return x_t


class D3PMKLASS:
    """D3PM sampling with KL-based early stopping.

    Runs the D3PM reverse chain and stops once the mean KL between consecutive
    p(x0 | x_t) predictions stays below ``kl_threshold`` for ``window_size`` steps
    (after at least ``min_steps`` steps). On stopping, the remaining noisy/masked
    tokens are set to the argmax of the current prediction.

    Inspired by "KL-Guided Fast Inference in Masked Diffusion Models" (arXiv:2511.05664).
    """

    def __init__(
        self,
        d3pm: D3PM,
        kl_threshold: float = 0.01,
        min_steps: int = 50,
        window_size: int = 5,
    ):
        self.d3pm = d3pm
        self.kl_threshold = kl_threshold
        self.min_steps = min_steps
        self.window_size = window_size
        self._kl_history_tensors: list[torch.Tensor] = []

    def reset(self) -> None:
        """Reset state for a new sampling run."""
        self._kl_history_tensors = []

    def should_stop(self, step: int, max_steps: int, kl_divergence: torch.Tensor) -> bool:
        """Whether the windowed mean KL has dropped below the threshold.

        ``step`` is the current timestep index (counting down from ``max_steps - 1``).
        """
        steps_taken = max_steps - step
        if steps_taken < self.min_steps:
            return False

        self._kl_history_tensors.append(kl_divergence)
        self._kl_history_tensors = self._kl_history_tensors[-self.window_size :]
        if len(self._kl_history_tensors) < self.window_size:
            return False
        return bool(torch.stack(self._kl_history_tensors).mean() < self.kl_threshold)

    def _finalize(self, x_t: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Replace still-noisy tokens with the argmax of p(x0 | x_t)."""
        d3pm = self.d3pm
        if d3pm.transition_type == "absorbing":
            logits = logits.clone()
            logits[..., d3pm.mask_token] = float("-inf")
            return torch.where(x_t == d3pm.mask_token, logits.argmax(-1), x_t)
        return logits.argmax(-1)

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: tuple,
        temperature: float = 1.0,
        **model_kwargs,
    ) -> tuple[torch.Tensor, dict]:
        """Generate samples; returns ``(x_0, metrics)``.

        ``metrics`` has ``steps_taken``, ``early_stopped``, ``final_kl`` and
        ``kl_history`` (KL(current || previous prediction) per step).
        """
        self.reset()
        d3pm = self.d3pm
        d3pm._validate_model_vocab(model)
        batch_size, seq_len = shape
        device = d3pm.device
        max_steps = d3pm.num_timesteps

        metrics: dict = {
            "steps_taken": max_steps,
            "final_kl": 0.0,
            "kl_history": [],
            "early_stopped": False,
        }
        kl_tensors: list[torch.Tensor] = []

        was_training = model.training
        model.eval()
        try:
            if d3pm.transition_type == "absorbing":
                x_t = torch.full(
                    (batch_size, seq_len), d3pm.mask_token, dtype=torch.long, device=device
                )
            else:
                x_t = torch.randint(0, d3pm.num_classes, (batch_size, seq_len), device=device)

            prev_logits = None
            for t_idx in reversed(range(max_steps)):
                t = torch.full((batch_size,), t_idx, dtype=torch.long, device=device)
                logits = model(x=x_t, t=t, **model_kwargs)

                if prev_logits is not None:
                    kl_div = (
                        F.kl_div(
                            F.log_softmax(prev_logits, dim=-1),
                            F.log_softmax(logits, dim=-1),
                            reduction="none",
                            log_target=True,
                        )
                        .sum(-1)
                        .mean()
                    )
                    kl_tensors.append(kl_div)
                    if t_idx > 0 and self.should_stop(t_idx, max_steps, kl_div):
                        x_t = self._finalize(x_t, logits)
                        metrics["early_stopped"] = True
                        metrics["steps_taken"] = max_steps - t_idx
                        break

                if d3pm._matrix_free:
                    x_t = d3pm._p_sample_step_absorbing(logits, x_t, t, temperature)
                else:
                    step = d3pm._compiled_p_sample_step or d3pm._p_sample_step
                    x_t = step(logits, x_t, d3pm.Q_t[t], d3pm.Q_bar_t_minus_1[t], temperature)
                prev_logits = logits
        finally:
            if was_training:
                model.train()

        metrics["kl_history"] = [kl.item() for kl in kl_tensors]
        if kl_tensors:
            metrics["final_kl"] = metrics["kl_history"][-1]
        return x_t, metrics
