"""Masked and uniform discrete diffusion: SEDD and MDLM.

- ``SEDD``: score entropy discrete diffusion (Lou et al., ICML 2024). The network
  outputs log concentration ratios ``log s(x_t)_y ~ log p_t(y) / p_t(x_t)``; training
  minimises the denoising score entropy (DSE), an upper bound on -log p(x_0).
  Absorbing and uniform graphs; log-linear and geometric noise; Euler (tau-leaping)
  and analytic ("Tweedie") samplers. Follows the official implementation
  (github.com/louaaron/Score-Entropy-Discrete-Diffusion).
- ``MDLM``: masked diffusion language model (Sahoo et al., NeurIPS 2024) with the
  SUBS parameterisation, the continuous-time Rao-Blackwellised NELBO and the
  ancestral sampler with caching. The ``"cosine"`` schedule is MD4's (Shi et al., 2024).

Both take models ``model(x_t, t) -> [B, L, C]`` (e.g. ``DiscreteDiT``; use
``masked=True`` for absorbing/MDLM so ``C = vocab_size + 1``), with ``t`` in [0, 1]
and t=0 the data. ``compute_loss`` returns the NELBO per token in nats (a Monte
Carlo estimate over one t per sequence), so values are comparable across models.

For an absorbing graph with ``posterior`` parameterisation SEDD's DSE reduces exactly
to MDLM's NELBO, ``sigma(t) / (e^{sigma_bar(t)} - 1) * CE`` on masked tokens.
"""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ---------------------------------------------------------------------------
# Noise schedules: sigma_bar(t) = total noise, sigma(t) = d sigma_bar / dt.

_MAX_TOTAL_NOISE = 50.0  # e^{-50} ~ 2e-22: numerically "fully noised"


class LogLinearNoise:
    """``sigma_bar(t) = -log(1 - (1 - eps) t)``; masking probability ``(1 - eps) t``."""

    def __init__(self, eps: float = 1e-3) -> None:
        if not 0.0 <= eps < 1.0:
            raise ValueError(f"eps must be in [0, 1), got {eps}")
        self.eps = eps

    def total(self, t: Tensor) -> Tensor:
        return (-torch.log1p(-(1 - self.eps) * t)).clamp(max=_MAX_TOTAL_NOISE)

    def rate(self, t: Tensor) -> Tensor:
        return (1 - self.eps) / (1 - (1 - self.eps) * t).clamp_min(1e-12)


class GeometricNoise:
    """``sigma_bar(t) = sigma_min^(1-t) sigma_max^t`` (SEDD's default for uniform graphs)."""

    def __init__(self, sigma_min: float = 1e-4, sigma_max: float = 20.0) -> None:
        if not 0.0 < sigma_min < sigma_max:
            raise ValueError("need 0 < sigma_min < sigma_max")
        self.sigma_min, self.sigma_max = sigma_min, sigma_max

    def total(self, t: Tensor) -> Tensor:
        return self.sigma_min ** (1 - t) * self.sigma_max**t

    def rate(self, t: Tensor) -> Tensor:
        return self.total(t) * math.log(self.sigma_max / self.sigma_min)


def _get_noise(noise: str | LogLinearNoise | GeometricNoise) -> LogLinearNoise | GeometricNoise:
    if isinstance(noise, str):
        if noise == "loglinear":
            return LogLinearNoise()
        if noise == "geometric":
            return GeometricNoise()
        raise ValueError(f"Unknown noise schedule: {noise}")
    return noise


def _sample_categorical(probs: Tensor) -> Tensor:
    """Sample from unnormalised non-negative weights along the last dim."""
    probs = probs.clamp_min(0)
    gumbel = -torch.log(-torch.log(torch.rand_like(probs).clamp(1e-10, 1.0)))
    return (probs.log() + gumbel).argmax(dim=-1)


def _expand(x: Tensor, like: Tensor) -> Tensor:
    return x.view(-1, *([1] * (like.ndim - 1)))


# ---------------------------------------------------------------------------
# Graphs (forward CTMC generators Q, scaled by sigma(t)).


class AbsorbingGraph:
    """Every token jumps to the mask state ``vocab_size`` at unit rate."""

    absorb = True

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.dim = vocab_size + 1
        self.mask_token = vocab_size

    def sample_limit(self, shape: tuple[int, ...], device) -> Tensor:
        return torch.full(shape, self.mask_token, dtype=torch.long, device=device)

    def q_sample(self, x_0: Tensor, sigma_bar: Tensor) -> Tensor:
        move = torch.rand(x_0.shape, device=x_0.device) < -torch.expm1(-_expand(sigma_bar, x_0))
        return torch.where(move, self.mask_token, x_0)

    def score_entropy(
        self, log_score: Tensor, sigma_bar: Tensor, x_t: Tensor, x_0: Tensor
    ) -> Tensor:
        """Per-token sum over y != x_t of ``Q(x_t, y)[s_y - a_y log s_y + K(a_y)]``.

        Only masked tokens contribute; for them ``a_y = 1 / (e^{sigma_bar} - 1)`` at
        ``y = x_0`` and 0 otherwise.
        """
        masked = x_t == self.mask_token
        ratio = 1.0 / torch.expm1(_expand(sigma_bar, x_t)).expand_as(x_t)
        pos = log_score[..., : self.vocab_size].exp().sum(-1)
        neg = ratio * log_score.gather(-1, x_0.unsqueeze(-1)).squeeze(-1)
        const = ratio * (ratio.log() - 1)
        return torch.where(masked, pos - neg + const, torch.zeros_like(pos))

    def transp_rate(self, x_t: Tensor) -> Tensor:
        """Column ``x_t`` of Q: rates into ``x_t`` from every y, with -total on the diagonal."""
        edge = -F.one_hot(x_t, self.dim).float()
        edge[x_t == self.mask_token] += 1
        return edge

    def transp_transition(self, x_t: Tensor, sigma: Tensor) -> Tensor:
        """``exp(sigma Q)[y, x_t]`` for every y."""
        sigma = _expand(sigma, x_t).unsqueeze(-1)
        edge = (-sigma).exp() * F.one_hot(x_t, self.dim).float()
        edge = edge + torch.where(
            (x_t == self.mask_token).unsqueeze(-1), -torch.expm1(-sigma), torch.zeros_like(sigma)
        )
        return edge

    def staggered_score(self, score: Tensor, dsigma: Tensor) -> Tensor:
        """``exp(-dsigma Q) s`` (the score propagated back by ``dsigma``)."""
        dsigma = _expand(dsigma, score[..., 0])
        extra = -torch.expm1(dsigma) * score.sum(dim=-1)
        score = score * dsigma.exp().unsqueeze(-1)
        score[..., -1] += extra
        return score


class UniformGraph:
    """Every token jumps to a uniformly random token at rate 1 (``Q = 11^T / N - I``)."""

    absorb = False

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.dim = vocab_size
        self.mask_token = None

    def sample_limit(self, shape: tuple[int, ...], device) -> Tensor:
        return torch.randint(0, self.dim, shape, device=device)

    def q_sample(self, x_0: Tensor, sigma_bar: Tensor) -> Tensor:
        move = torch.rand(x_0.shape, device=x_0.device) < -torch.expm1(-_expand(sigma_bar, x_0))
        return torch.where(move, torch.randint_like(x_0, self.dim), x_0)

    def score_entropy(
        self, log_score: Tensor, sigma_bar: Tensor, x_t: Tensor, x_0: Tensor
    ) -> Tensor:
        """Per-token ``(1/N) sum_{y != x_t} [s_y - a_y log s_y + K(a_y)]``.

        With ``e = e^{sigma_bar} - 1``: if ``x_t = x_0`` every ``a_y = e / (e + N)``;
        otherwise ``a_{x_0} = 1 + N / e`` and ``a_y = 1`` for the other ``N - 2`` states.
        """
        n = self.dim
        em1 = torch.expm1(_expand(sigma_bar, x_t)).expand_as(x_t)
        same = x_t == x_0
        score_xt = log_score.gather(-1, x_t.unsqueeze(-1)).squeeze(-1)
        score_x0 = log_score.gather(-1, x_0.unsqueeze(-1)).squeeze(-1)

        pos = (log_score.exp().sum(-1) - score_xt.exp()) / n
        sum_log = (log_score.sum(-1) - score_xt) / n  # (1/N) sum_{y != x_t} log s_y
        ratio_same = em1 / (em1 + n)
        neg = torch.where(same, ratio_same * sum_log, sum_log + score_x0 / em1)

        def k(a: Tensor) -> Tensor:
            return a * (a.log() - 1)

        const = torch.where(same, (n - 1) / n * k(ratio_same), (k(1 + n / em1) - (n - 2)) / n)
        return pos - neg + const

    def transp_rate(self, x_t: Tensor) -> Tensor:
        edge = torch.full((*x_t.shape, self.dim), 1.0 / self.dim, device=x_t.device)
        return edge.scatter(-1, x_t.unsqueeze(-1), -(self.dim - 1) / self.dim)

    def transp_transition(self, x_t: Tensor, sigma: Tensor) -> Tensor:
        sigma = _expand(sigma, x_t).unsqueeze(-1)
        trans = (-torch.expm1(-sigma) / self.dim).expand(*x_t.shape, self.dim).clone()
        trans = trans.scatter(-1, x_t.unsqueeze(-1), 0.0)
        return trans.scatter(-1, x_t.unsqueeze(-1), 1 - trans.sum(-1, keepdim=True))

    def staggered_score(self, score: Tensor, dsigma: Tensor) -> Tensor:
        epow = (-_expand(dsigma, score[..., 0])).exp().unsqueeze(-1)
        return (epow - 1) / (self.dim * epow) * score.sum(-1, keepdim=True) + score / epow

    def prior_kl(self, sigma_bar_1: Tensor) -> Tensor:
        """KL(p_1(. | x_0) || Uniform) per token (independent of x_0)."""
        n = self.dim
        keep = torch.exp(-sigma_bar_1)
        p_same = keep + (1 - keep) / n
        p_other = (1 - keep) / n
        kl = p_same * torch.log(p_same * n)
        return kl + (n - 1) * p_other * torch.log((p_other * n).clamp_min(1e-30))


# ---------------------------------------------------------------------------


def _model_call(model, x: Tensor, t: Tensor) -> Tensor:
    return model(x, t).float()


class SEDD:
    """Score entropy discrete diffusion (Lou et al., 2024).

    Args:
        vocab_size: Number of data tokens ``V``. Absorbing graphs add mask id ``V``.
        graph: ``"absorbing"`` or ``"uniform"``.
        noise: ``"loglinear"`` (default for absorbing), ``"geometric"`` (default for
            uniform) or a noise object.
        absorbing_param: For absorbing graphs, how network outputs map to log-scores at
            masked positions. ``"posterior"``: ``log_softmax`` over data tokens minus
            ``log(e^{sigma_bar} - 1)``, i.e. the network predicts p(x_0 | x_t) and the
            score is exact for an exact posterior. ``"scaled"``: the official code,
            ``logits - log(e^{sigma_bar} - 1) - log V`` without normalisation.
        t_min: Training times are drawn from ``U(t_min, 1)``.
    """

    def __init__(
        self,
        vocab_size: int,
        graph: str = "absorbing",
        noise: str | LogLinearNoise | GeometricNoise | None = None,
        absorbing_param: str = "posterior",
        t_min: float = 1e-4,
    ) -> None:
        if graph == "absorbing":
            self.graph = AbsorbingGraph(vocab_size)
        elif graph == "uniform":
            self.graph = UniformGraph(vocab_size)
        else:
            raise ValueError(f"Unknown graph: {graph}")
        if absorbing_param not in {"posterior", "scaled"}:
            raise ValueError(f"Unknown absorbing_param: {absorbing_param}")
        if noise is None:
            noise = "loglinear" if graph == "absorbing" else "geometric"
        self.noise = _get_noise(noise)
        self.vocab_size = vocab_size
        self.num_classes = self.graph.dim
        self.mask_token = self.graph.mask_token
        self.absorbing_param = absorbing_param
        self.t_min = t_min

    def q_sample(self, x_0: Tensor, t: Tensor) -> Tensor:
        return self.graph.q_sample(x_0, self.noise.total(t))

    def log_score(self, model, x_t: Tensor, t: Tensor) -> Tensor:
        """Log-scores ``[B, L, dim]``; the entry at ``x_t`` itself is 0 (ratio 1).

        For absorbing graphs only the first ``vocab_size`` outputs are used (a
        ``DiscreteDiT(masked=True)`` returns exactly these); the mask entry is 0.
        """
        logits = _model_call(model, x_t, t)[..., : self.graph.dim]
        sigma_bar = _expand(self.noise.total(t), logits)
        if self.graph.absorb:
            v = self.vocab_size
            log_em1 = torch.log(torch.expm1(sigma_bar))
            if self.absorbing_param == "posterior":
                data = logits[..., :v].log_softmax(-1) - log_em1
            else:
                data = logits[..., :v] - log_em1 - math.log(v)
            logits = torch.cat([data, torch.zeros_like(data[..., :1])], dim=-1)
        return logits.scatter(-1, x_t.unsqueeze(-1), 0.0)

    def compute_loss(
        self, model, x_0: Tensor, t: Tensor | None = None, reduction: str = "mean"
    ) -> Tensor:
        """DSE loss: ``sigma(t) * score_entropy`` per token, in nats.

        ``reduction="none"`` returns ``[B, L]``. Its expectation over t ~ U(0, 1) plus
        ``prior_term()`` upper-bounds -log p(x_0) per token.
        """
        if t is None:
            t = self.t_min + (1 - self.t_min) * torch.rand(x_0.shape[0], device=x_0.device)
        x_t = self.q_sample(x_0, t)
        log_score = self.log_score(model, x_t, t)
        entropy = self.graph.score_entropy(log_score, self.noise.total(t), x_t, x_0)
        loss = _expand(self.noise.rate(t), entropy) * entropy
        if reduction == "none":
            return loss
        if reduction == "sum":
            return loss.sum()
        return loss.mean()

    def prior_term(self, device=None) -> Tensor:
        """Per-token KL(p_1(. | x_0) || base). Zero for absorbing graphs only when
        ``sigma_bar(1) = inf`` (log-linear with ``eps=0``); with ``eps > 0`` the
        missing term, at most ``eps * log V``, is omitted."""
        if self.graph.absorb:
            return torch.zeros((), device=device)
        return self.graph.prior_kl(self.noise.total(torch.ones((), device=device)))

    @torch.no_grad()
    def nelbo(self, model, x_0: Tensor, num_t: int = 16) -> Tensor:
        """Per-sequence NELBO per token in nats ``[B]``, using ``num_t`` stratified times."""
        b = x_0.shape[0]
        total = torch.zeros(b, device=x_0.device)
        u = torch.rand(b, device=x_0.device)
        for k in range(num_t):
            t = self.t_min + (1 - self.t_min) * (k + u) / num_t
            total += self.compute_loss(model, x_0, t, reduction="none").mean(-1)
        return (1 - self.t_min) * total / num_t + self.prior_term(x_0.device)

    @torch.no_grad()
    def sample(
        self,
        model,
        shape: tuple[int, int],
        num_steps: int = 128,
        method: str = "tweedie",
        eps: float = 1e-5,
        denoise: bool = True,
        device=None,
    ) -> Tensor:
        """Sample ``shape`` tokens by integrating the reverse CTMC from t=1 to ``eps``.

        ``method="euler"`` is SEDD's Euler / tau-leaping step (each token jumps with
        probabilities ``dt * sigma(t) * Q(y, x_t) s_y``); ``"tweedie"`` is the analytic
        step ``exp(-dsigma Q) s * exp(dsigma Q)[., x_t]``. ``denoise`` finishes with
        an analytic step from ``eps`` to 0 (never emitting the mask token).
        """
        if method not in {"euler", "tweedie"}:
            raise ValueError(f"Unknown method: {method}")
        if device is None:
            device = next(model.parameters()).device if isinstance(model, nn.Module) else "cpu"
        was_training = getattr(model, "training", False)
        if was_training:
            model.eval()
        try:
            x = self.graph.sample_limit(shape, device)
            times = torch.linspace(1.0, eps, num_steps + 1, device=device)
            ones = torch.ones(shape[0], device=device)
            for i in range(num_steps):
                t, s = times[i] * ones, times[i + 1] * ones
                score = self.log_score(model, x, t).exp()
                if method == "euler":
                    rate = self.graph.transp_rate(x) * score
                    rate = rate.scatter(-1, x.unsqueeze(-1), 0.0)
                    rate = rate.scatter(-1, x.unsqueeze(-1), -rate.sum(-1, keepdim=True))
                    dt = (t - s) * self.noise.rate(t)
                    probs = (
                        F.one_hot(x, self.graph.dim).float() + _expand(dt, x).unsqueeze(-1) * rate
                    )
                else:
                    dsigma = self.noise.total(t) - self.noise.total(s)
                    probs = self.graph.staggered_score(
                        score, dsigma
                    ) * self.graph.transp_transition(x, dsigma)
                x = _sample_categorical(probs)
            if denoise:
                t = times[-1] * ones
                sigma = self.noise.total(t)
                score = self.log_score(model, x, t).exp()
                probs = self.graph.staggered_score(score, sigma) * self.graph.transp_transition(
                    x, sigma
                )
                if self.graph.absorb:
                    probs = probs[..., : self.vocab_size]
                x = _sample_categorical(probs)
        finally:
            if was_training:
                model.train()
        return x


# ---------------------------------------------------------------------------
# MDLM


class MDLM:
    """Masked diffusion LM (Sahoo et al., 2024) with the SUBS parameterisation.

    ``alpha(t)`` is the probability a token is still unmasked at time t:
    ``"loglinear"``: ``1 - (1 - eps) t`` (MDLM); ``"linear"``: ``1 - t``;
    ``"cosine"``: ``1 - cos(pi/2 (1 - t))`` (MD4).

    SUBS: the mask logit is set to ``-inf`` and unmasked tokens are copied, so
    ``p_theta(x_0 | x_t)`` is a distribution over data tokens.
    """

    def __init__(
        self, vocab_size: int, schedule: str = "loglinear", eps: float = 1e-3, t_min: float = 1e-4
    ):
        if schedule not in {"loglinear", "linear", "cosine"}:
            raise ValueError(f"Unknown schedule: {schedule}")
        self.vocab_size = vocab_size
        self.num_classes = vocab_size + 1
        self.mask_token = vocab_size
        self.schedule = schedule
        self.eps = eps if schedule == "loglinear" else 0.0
        self.t_min = t_min

    def alpha(self, t: Tensor) -> Tensor:
        if self.schedule == "cosine":
            return 1 - torch.cos(math.pi / 2 * (1 - t))
        return 1 - (1 - self.eps) * t

    def d_alpha(self, t: Tensor) -> Tensor:
        if self.schedule == "cosine":
            return -math.pi / 2 * torch.sin(math.pi / 2 * (1 - t))
        return torch.full_like(t, -(1 - self.eps))

    def q_sample(self, x_0: Tensor, t: Tensor) -> Tensor:
        masked = torch.rand(x_0.shape, device=x_0.device) >= _expand(self.alpha(t), x_0)
        return torch.where(masked, self.mask_token, x_0)

    def subs_log_probs(self, logits: Tensor, x_t: Tensor) -> Tensor:
        """SUBS log p(x_0 | x_t) over data tokens ``[B, L, V]``."""
        log_p = logits[..., : self.vocab_size].float().log_softmax(-1)
        carry = torch.full_like(log_p, -1e9).scatter(
            -1, x_t.clamp(max=self.vocab_size - 1).unsqueeze(-1), 0.0
        )
        return torch.where((x_t == self.mask_token).unsqueeze(-1), log_p, carry)

    def compute_loss(
        self, model, x_0: Tensor, t: Tensor | None = None, reduction: str = "mean"
    ) -> Tensor:
        """Continuous-time NELBO per token in nats:
        ``alpha'(t) / (1 - alpha(t)) * log p_theta(x_0 | x_t)`` on masked tokens."""
        if t is None:
            t = self.t_min + (1 - self.t_min) * torch.rand(x_0.shape[0], device=x_0.device)
        x_t = self.q_sample(x_0, t)
        log_p = self.subs_log_probs(_model_call(model, x_t, t), x_t)
        nll = -log_p.gather(-1, x_0.unsqueeze(-1)).squeeze(-1)
        weight = -self.d_alpha(t) / (1 - self.alpha(t)).clamp_min(1e-12)
        loss = torch.where(
            x_t == self.mask_token, _expand(weight, nll) * nll, torch.zeros_like(nll)
        )
        if reduction == "none":
            return loss
        if reduction == "sum":
            return loss.sum()
        return loss.mean()

    @torch.no_grad()
    def nelbo(self, model, x_0: Tensor, num_t: int = 16) -> Tensor:
        """Per-sequence NELBO per token in nats ``[B]`` (stratified over t).

        With ``schedule="loglinear"`` and ``eps > 0``, tokens unmasked at t=1
        (probability ``eps``) are not accounted for; the omitted term is at most
        ``eps * log V``.
        """
        b = x_0.shape[0]
        total = torch.zeros(b, device=x_0.device)
        u = torch.rand(b, device=x_0.device)
        for k in range(num_t):
            t = self.t_min + (1 - self.t_min) * (k + u) / num_t
            total += self.compute_loss(model, x_0, t, reduction="none").mean(-1)
        return (1 - self.t_min) * total / num_t

    @torch.no_grad()
    def sample(
        self,
        model,
        shape: tuple[int, int],
        num_steps: int = 128,
        cache: bool = True,
        temperature: float = 1.0,
        device=None,
    ) -> Tensor:
        """Ancestral sampling from t=1 to 0.

        From t to s a masked token becomes y with probability
        ``(alpha_s - alpha_t) / (1 - alpha_t) * p_theta(y | x_t)`` and stays masked
        otherwise. With ``cache=True`` the model is re-evaluated only after some token
        changed; this is exact only for denoisers that ignore t (MDLM's default).
        """
        if device is None:
            device = next(model.parameters()).device if isinstance(model, nn.Module) else "cpu"
        was_training = getattr(model, "training", False)
        if was_training:
            model.eval()
        try:
            x = torch.full(shape, self.mask_token, dtype=torch.long, device=device)
            times = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
            ones = torch.ones(shape[0], device=device)
            p_x0 = None
            for i in range(num_steps):
                t, s = times[i] * ones, times[i + 1] * ones
                if p_x0 is None or not cache:
                    logits = _model_call(model, x, t) / temperature
                    p_x0 = self.subs_log_probs(logits, x).exp()
                a_t, a_s = _expand(self.alpha(t), x), _expand(self.alpha(s), x)
                unmask = ((a_s - a_t) / (1 - a_t)).unsqueeze(-1)
                probs = torch.cat([p_x0 * unmask, (1 - unmask).expand(*shape, 1)], dim=-1)
                x_new = torch.where(x == self.mask_token, _sample_categorical(probs), x)
                if not torch.equal(x_new, x):
                    p_x0 = None
                x = x_new
        finally:
            if was_training:
                model.train()
        return x


class SEDDLoss(nn.Module):
    """``nn.Module`` wrapper around ``SEDD`` DSE for an externally sampled ``x_t``.

    ``x_t`` must come from ``SEDD.q_sample`` with the same ``t`` (log-linear noise);
    ``vocab_size`` includes the mask token for absorbing graphs. ``hybrid_coeff``
    adds cross-entropy of ``x_0`` under the data-token logits (not part of the ELBO).
    """

    def __init__(self, vocab_size: int, noise_schedule: str = "uniform", hybrid_coeff: float = 0.0):
        super().__init__()
        if noise_schedule not in {"uniform", "absorbing"}:
            raise ValueError(f"Unknown noise schedule: {noise_schedule}")
        data_vocab = vocab_size - 1 if noise_schedule == "absorbing" else vocab_size
        self.sedd = SEDD(data_vocab, graph=noise_schedule, noise="loglinear")
        self.vocab_size = vocab_size
        self.hybrid_coeff = hybrid_coeff

    def forward(self, score_logits: Tensor, x_0: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        log_score = self.sedd.log_score(lambda x, t: score_logits, x_t, t)
        sedd = self.sedd
        entropy = sedd.graph.score_entropy(log_score, sedd.noise.total(t), x_t, x_0)
        loss = (_expand(sedd.noise.rate(t), entropy) * entropy).mean()
        if self.hybrid_coeff > 0:
            v = sedd.vocab_size
            loss = loss + self.hybrid_coeff * F.cross_entropy(
                score_logits[..., :v].reshape(-1, v), x_0.reshape(-1)
            )
        return loss


def _deprecated(name: str) -> None:
    warnings.warn(
        f"{name} does not implement MDLM/SEDD and will be removed; use medlatents.diffusion.MDLM "
        "or SEDD.",
        DeprecationWarning,
        stacklevel=3,
    )


class MDLMLoss(nn.Module):
    """Cross-entropy on ``x_0`` over all tokens, weighted by ``t * w(t)``.

    Not the MDLM objective: it does not know which tokens are masked (no ``x_t``)
    and lacks the ``alpha'_t / (1 - alpha_t)`` ELBO weight.

    Args:
        vocab_size: Number of discrete classes
        mask_token: Index of mask token (default: vocab_size - 1)
        time_reweighting: Type of time reweighting ('uniform', 'importance', 'snr')
    """

    def __init__(
        self,
        vocab_size: int,
        mask_token: int | None = None,
        time_reweighting: str = "uniform",
    ):
        super().__init__()
        _deprecated("MDLMLoss")
        self.vocab_size = vocab_size
        self.mask_token = mask_token if mask_token is not None else vocab_size - 1
        self.time_reweighting = time_reweighting

    def get_time_weights(self, t: torch.Tensor) -> torch.Tensor:
        """Get importance weights for different time values.

        Args:
            t: Time values [batch] in [0, 1]

        Returns:
            weights: [batch] importance weights
        """
        if self.time_reweighting == "uniform":
            return torch.ones_like(t)

        elif self.time_reweighting == "importance":
            # Weight more at intermediate times where learning is harder
            # U-shaped: high at t=0 and t=1, low in middle
            return 1.0 + 4 * t * (1 - t)

        elif self.time_reweighting == "snr":
            # Weight by signal-to-noise ratio proxy
            # Higher weight at high noise (low t) where signal is weak
            eps = 1e-5
            return 1.0 / (t + eps)

        else:
            raise ValueError(f"Unknown time reweighting: {self.time_reweighting}")

    def forward(
        self,
        logits: torch.Tensor,
        x_0: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute MDLM Rao-Blackwellized loss.

        Args:
            logits: [batch, seq_len, vocab_size] predicted logits
            x_0: [batch, seq_len] clean data
            t: [batch] time values in [0, 1]

        Returns:
            loss: Scalar MDLM loss
        """
        batch_size, seq_len = x_0.shape

        # Compute mask probability at time t
        # P(masked at time t) = 1 - exp(-integral_0^t beta(s) ds)
        # For linear schedule: mask_prob = t
        mask_prob = t.view(-1, 1)  # [batch, 1]

        # Create per-token mask probabilities
        # Each token is independently masked with probability mask_prob
        per_token_mask_prob = mask_prob.expand(batch_size, seq_len)

        # Rao-Blackwellized loss:
        # E_{x_t ~ q(x_t|x_0)} [log p(x_0|x_t)]
        # = sum_i mask_prob * log p(x_0[i] | masked) + (1 - mask_prob) * log p(x_0[i] | x_0[i])

        # For masked positions: standard cross-entropy
        log_probs = F.log_softmax(logits, dim=-1)
        target_log_probs = log_probs.gather(-1, x_0.unsqueeze(-1)).squeeze(-1)

        # For unmasked positions: should predict the same token (high confidence)
        # This is automatically handled since input = output for unmasked

        # Weighted combination
        loss_per_token = -target_log_probs  # Negative log likelihood

        # Weight by mask probability
        weighted_loss = per_token_mask_prob * loss_per_token

        # Apply time weights
        time_weights = self.get_time_weights(t).view(-1, 1)
        weighted_loss = weighted_loss * time_weights

        # Mean over batch and sequence
        return weighted_loss.mean()


class ContinuousTimeMDLM(nn.Module):
    """Cross-entropy on ``x_0`` over all tokens, weighted by ``1 - alpha(t)``.

    Normalised by the expected number of masked tokens. Not the MDLM ELBO: it
    does not know which tokens are masked and lacks the ``alpha'_t / (1 - alpha_t)``
    weight.
    """

    def __init__(
        self,
        vocab_size: int,
        mask_token: int | None = None,
        schedule_type: str = "linear",
    ):
        super().__init__()
        _deprecated("ContinuousTimeMDLM")
        self.vocab_size = vocab_size
        self.mask_token = mask_token if mask_token is not None else vocab_size - 1
        self.schedule_type = schedule_type

    def alpha_schedule(self, t: torch.Tensor) -> torch.Tensor:
        """Compute alpha(t) = P(not masked at time t).

        Args:
            t: Time values [batch] in [0, 1]

        Returns:
            alpha: [batch] probability of being unmasked
        """
        if self.schedule_type == "linear":
            return 1.0 - t

        elif self.schedule_type == "cosine":
            return torch.cos(t * math.pi / 2)

        elif self.schedule_type == "sqrt":
            return torch.sqrt(1.0 - t)

        else:
            raise ValueError(f"Unknown schedule: {self.schedule_type}")

    def forward(
        self,
        logits: torch.Tensor,
        x_0: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute continuous-time MDLM ELBO.

        Args:
            logits: [batch, seq_len, vocab_size] predicted logits
            x_0: [batch, seq_len] clean data
            t: [batch] time values in [0, 1]

        Returns:
            loss: Scalar ELBO loss
        """
        batch_size, seq_len = x_0.shape

        # Get mask probability
        alpha_t = self.alpha_schedule(t).view(-1, 1)  # P(unmasked)
        mask_prob = 1.0 - alpha_t

        # Log probabilities
        log_probs = F.log_softmax(logits, dim=-1)

        # Target log probability
        target_log_prob = log_probs.gather(-1, x_0.unsqueeze(-1)).squeeze(-1)

        # ELBO loss: weighted by masking probability
        # Only masked tokens contribute to the loss
        loss = -mask_prob * target_log_prob

        # Normalize by expected number of masked tokens
        expected_masked = mask_prob.sum()
        if expected_masked > 0:
            loss = loss.sum() / expected_masked
        else:
            loss = loss.mean()

        return loss


class ScoreEntropyLoss(nn.Module):
    """Cross-entropy plus ``entropy_weight`` times the mean prediction entropy.

    Unrelated to SEDD's score entropy despite the name.

    Args:
        vocab_size: Number of discrete classes
        entropy_weight: Weight for entropy regularization
        temperature: Temperature for softmax
    """

    def __init__(
        self,
        vocab_size: int,
        entropy_weight: float = 0.1,
        temperature: float = 1.0,
    ):
        super().__init__()
        _deprecated("ScoreEntropyLoss")
        self.vocab_size = vocab_size
        self.entropy_weight = entropy_weight
        self.temperature = temperature

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute score entropy loss.

        Args:
            logits: [batch, seq_len, vocab_size] predicted logits
            targets: [batch, seq_len] target tokens
            t: [batch] optional time values for weighting

        Returns:
            loss: Scalar loss
            metrics: Dict with loss components
        """
        # Standard cross-entropy loss
        ce_loss = F.cross_entropy(
            logits.view(-1, self.vocab_size),
            targets.view(-1),
        )

        # Entropy of predictions (encourage confidence)
        probs = F.softmax(logits / self.temperature, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
        mean_entropy = entropy.mean()

        # Cross-entropy plus an entropy penalty that encourages confident
        # (low-entropy) predictions, weighted by ``entropy_weight``.
        loss = ce_loss + self.entropy_weight * mean_entropy

        metrics = {
            "loss": loss.item(),
            "ce_loss": ce_loss.item(),
            "entropy": mean_entropy.item(),
            "perplexity": torch.exp(ce_loss).item(),
        }

        return loss, metrics


__all__ = [
    "SEDD",
    "MDLM",
    "AbsorbingGraph",
    "UniformGraph",
    "LogLinearNoise",
    "GeometricNoise",
    "SEDDLoss",
    "MDLMLoss",
    "ContinuousTimeMDLM",
    "ScoreEntropyLoss",
]
