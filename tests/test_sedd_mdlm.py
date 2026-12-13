"""SEDD (Lou et al., 2024) and MDLM (Sahoo et al., 2024) against known ground truth.

The toy data is a stationary Markov chain over V=3 tokens of length L=4, small
enough to enumerate (81 sequences), so exact denoisers/scores and the true entropy
are available. Oracle models check the losses (the NELBO of an exact model must
equal the data entropy) and the samplers (samples must reproduce the chain's
unigram/bigram statistics); a short CPU fit of a small DiscreteDiT checks training
end to end.
"""

import itertools
import math

import pytest
import torch

from medlatents.diffusion import MDLM, SEDD, SEDDLoss
from medlatents.diffusion.sedd import AbsorbingGraph, UniformGraph
from medlatents.networks.diffusion_transformer import DiscreteDiT

V, L = 3, 4
INIT = torch.tensor([0.5, 0.3, 0.2])
TRANS = torch.tensor([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]])
SEQS = torch.tensor(list(itertools.product(range(V), repeat=L)))  # [81, L]


def _seq_probs() -> torch.Tensor:
    p = INIT[SEQS[:, 0]]
    for i in range(1, L):
        p = p * TRANS[SEQS[:, i - 1], SEQS[:, i]]
    return p


PROBS = _seq_probs()


def _data(n: int, generator=None) -> torch.Tensor:
    idx = torch.multinomial(PROBS, n, replacement=True, generator=generator)
    return SEQS[idx]


def _nll_per_token(x: torch.Tensor) -> float:
    """Exact mean -log p(x) / L of a batch (sharper reference than the population entropy)."""
    powers = V ** torch.arange(L - 1, -1, -1)
    return float(-PROBS[(x * powers).sum(-1)].log().mean() / L)


def _unigram_bigram(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    uni = torch.bincount(x.flatten(), minlength=V).float() / x.numel()
    pairs = x[:, :-1] * V + x[:, 1:]
    bi = torch.bincount(pairs.flatten(), minlength=V * V).float().view(V, V)
    return uni, bi / bi.sum(-1, keepdim=True)


def _true_unigram_bigram() -> tuple[torch.Tensor, torch.Tensor]:
    marg = torch.stack(
        [(PROBS[:, None] * (SEQS[:, i : i + 1] == torch.arange(V))).sum(0) for i in range(L)]
    )
    pair = torch.zeros(V, V)
    for i in range(L - 1):
        pair.index_put_((SEQS[:, i], SEQS[:, i + 1]), PROBS, accumulate=True)
    return marg.mean(0), pair / pair.sum(-1, keepdim=True)


class _PosteriorOracle:
    """Exact p(x_0^i | x_t) for a masked-token x_t (absorbing graph / MDLM)."""

    def __init__(self, mask_token: int):
        self.mask_token = mask_token

    def __call__(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        visible = x_t != self.mask_token
        consistent = ((SEQS[None] == x_t[:, None]) | ~visible[:, None]).all(-1)  # [B, 81]
        weight = consistent.float() * PROBS  # [B, 81]
        onehot = torch.nn.functional.one_hot(SEQS, V).float()  # [81, L, V]
        post = torch.einsum("bs,slv->blv", weight, onehot)
        return (post / post.sum(-1, keepdim=True)).clamp_min(1e-30).log()


class _UniformScoreOracle:
    """Exact log concentration ratios ``log p_t(y) / p_t(x_t)`` for the uniform graph."""

    def __init__(self, sedd: SEDD):
        self.sedd = sedd

    def __call__(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_unique, inverse = torch.unique(t, return_inverse=True)
        keep = torch.exp(-self.sedd.noise.total(t_unique))
        kern = keep[:, None, None] * torch.eye(V) + (1 - keep)[:, None, None] / V  # [T, V, V]
        # p_t(s) = sum_{s0} p(s0) prod_i kern[s0_i, s_i]
        trans = torch.ones(len(t_unique), len(SEQS), len(SEQS))
        for i in range(L):
            trans = trans * kern[:, SEQS[:, i][:, None], SEQS[:, i][None, :]]
        log_pt = torch.einsum("s,bsz->bz", PROBS, trans).log()[inverse]  # [B, 81]
        powers = V ** torch.arange(L - 1, -1, -1)
        idx = (x_t * powers).sum(-1)  # [B]
        base = idx[:, None, None] - (x_t * powers)[..., None]
        neighbours = base + torch.arange(V) * powers[None, :, None]  # [B, L, V]
        log_nb = log_pt.gather(1, neighbours.flatten(1)).view_as(neighbours.float())
        return log_nb - log_pt.gather(1, idx[:, None])[..., None]


# ---------------------------------------------------------------------------
# Losses: exact values


def _bruteforce_dse(rate_matrix, sigma_bar, log_score, x_t, x_0):
    """sum_{y != x_t} R[y, x_t] (s_y - a_y log s_y + K(a_y)), a_y = P[x0, y] / P[x0, x_t]."""
    trans = torch.linalg.matrix_exp(sigma_bar * rate_matrix.double())
    total = 0.0
    for y in range(rate_matrix.shape[0]):
        if y == x_t or rate_matrix[y, x_t] == 0:
            continue
        a = float(trans[x_0, y] / trans[x_0, x_t])
        k = a * (math.log(a) - 1) if a > 0 else 0.0
        s = float(log_score[y])
        total += float(rate_matrix[y, x_t]) * (math.exp(s) - a * s + k)
    return total


@pytest.mark.parametrize("graph_name", ["absorbing", "uniform"])
def test_score_entropy_matches_definition(graph_name):
    n = 4
    if graph_name == "absorbing":
        graph = AbsorbingGraph(n)
        rate = torch.zeros(n + 1, n + 1)
        rate[:n, n] = 1.0
        rate[range(n), range(n)] = -1.0
    else:
        graph = UniformGraph(n)
        rate = torch.full((n, n), 1.0 / n) - torch.eye(n)
    dim = graph.dim
    torch.manual_seed(0)
    for sigma_bar in (0.05, 0.7, 3.0):
        for x_t, x_0 in itertools.product(range(dim), range(n)):
            trans = torch.linalg.matrix_exp(sigma_bar * rate.double())
            if trans[x_0, x_t] == 0:
                continue
            log_score = torch.randn(dim).scatter(0, torch.tensor([x_t]), 0.0)
            got = graph.score_entropy(
                log_score.view(1, 1, dim),
                torch.tensor([sigma_bar]),
                torch.tensor([[x_t]]),
                torch.tensor([[x_0]]),
            )
            want = _bruteforce_dse(rate, sigma_bar, log_score, x_t, x_0)
            assert float(got) == pytest.approx(want, rel=1e-4, abs=1e-5), (sigma_bar, x_t, x_0)


def test_absorbing_dse_hand_computed():
    # sigma_bar = log 2: e^sigma_bar - 1 = 1, so a_{x0} = 1, K(1) = -1.
    # score = (2, 0.5): DSE = (2 + 0.5) - 1 * log 2 - 1.
    graph = AbsorbingGraph(2)
    log_score = torch.tensor([[[math.log(2.0), math.log(0.5), 0.0]]])
    got = graph.score_entropy(
        log_score, torch.tensor([math.log(2.0)]), torch.tensor([[2]]), torch.tensor([[0]])
    )
    assert float(got) == pytest.approx(1.5 - math.log(2.0), abs=1e-6)
    # Log-linear noise with eps=0 reaches sigma_bar = log 2 at t = 1/2, where sigma = 2.
    sedd = SEDD(2, noise=SEDD(2).noise.__class__(eps=0.0))
    assert float(sedd.noise.total(torch.tensor(0.5))) == pytest.approx(math.log(2.0))
    assert float(sedd.noise.rate(torch.tensor(0.5))) == pytest.approx(2.0)


def test_mdlm_loss_hand_computed():
    mdlm = MDLM(V, schedule="linear")
    torch.manual_seed(0)
    logits = torch.randn(2, L, V + 1)
    seen = {}

    def model(x_t, t):
        seen["x_t"] = x_t
        return logits

    x_0 = _data(2)
    loss = mdlm.compute_loss(model, x_0, torch.tensor([0.25, 0.5]), reduction="none")
    x_t = seen["x_t"]
    nll = -logits[..., :V].log_softmax(-1).gather(-1, x_0[..., None]).squeeze(-1)
    want = torch.where(x_t == V, nll / torch.tensor([0.25, 0.5])[:, None], torch.zeros_like(nll))
    torch.testing.assert_close(loss, want)
    assert ((x_t == V) | (x_t == x_0)).all()


@pytest.mark.parametrize("schedule", ["loglinear", "linear"])
def test_absorbing_sedd_posterior_param_equals_mdlm(schedule):
    """Lou et al. / Sahoo et al.: absorbing DSE with x0-posterior scores is MDLM's NELBO."""
    from medlatents.diffusion import LogLinearNoise

    eps = 1e-3 if schedule == "loglinear" else 0.0
    sedd = SEDD(V, graph="absorbing", noise=LogLinearNoise(eps))
    mdlm = MDLM(V, schedule=schedule)
    torch.manual_seed(0)
    x_0 = _data(16)
    x_t = torch.where(torch.rand(16, L) < 0.5, V, x_0)
    sedd.q_sample = mdlm.q_sample = lambda x0, t: x_t
    logits = torch.randn(16, L, V + 1)
    t = torch.rand(16) * 0.9 + 0.05
    a = sedd.compute_loss(lambda x, s: logits, x_0, t, reduction="none")
    b = mdlm.compute_loss(lambda x, s: logits, x_0, t, reduction="none")
    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_sedd_loss_module_matches_sedd():
    torch.manual_seed(0)
    module = SEDDLoss(V + 1, noise_schedule="absorbing")
    x_0 = _data(8)
    t = torch.rand(8) * 0.9 + 0.05
    x_t = module.sedd.q_sample(x_0, t)
    logits = torch.randn(8, L, V + 1)
    module.sedd.q_sample = lambda x0, s: x_t
    want = module.sedd.compute_loss(lambda x, s: logits, x_0, t)
    torch.testing.assert_close(module(logits, x_0, x_t, t), want)


# ---------------------------------------------------------------------------
# Oracle models: exact NELBO and exact samplers


def test_mdlm_nelbo_of_exact_denoiser_is_entropy():
    mdlm = MDLM(V, schedule="linear")
    torch.manual_seed(0)
    x_0 = _data(4000)
    nelbo = mdlm.nelbo(_PosteriorOracle(V), x_0, num_t=16).mean()
    assert float(nelbo) == pytest.approx(_nll_per_token(x_0), abs=0.01)


def test_absorbing_sedd_nelbo_of_exact_score_is_entropy():
    sedd = SEDD(V, graph="absorbing")
    torch.manual_seed(0)
    x_0 = _data(4000)
    nelbo = sedd.nelbo(_PosteriorOracle(V), x_0, num_t=16).mean()
    # log-linear eps=1e-3 stops at 99.9% masking: the bound misses ~eps * H.
    assert float(nelbo) == pytest.approx(_nll_per_token(x_0), abs=0.01)


def test_uniform_sedd_nelbo_of_exact_score_is_entropy():
    sedd = SEDD(V, graph="uniform")
    torch.manual_seed(0)
    x_0 = _data(2000)
    nelbo = sedd.nelbo(_UniformScoreOracle(sedd), x_0, num_t=16).mean()
    assert float(nelbo) == pytest.approx(_nll_per_token(x_0), abs=0.02)


def test_nelbo_of_wrong_model_exceeds_entropy():
    mdlm = MDLM(V)
    torch.manual_seed(0)
    uniform = lambda x, t: torch.zeros(*x.shape, V + 1)  # noqa: E731
    x_0 = _data(2000)
    nelbo = mdlm.nelbo(uniform, x_0, num_t=8).mean()
    assert float(nelbo) == pytest.approx(math.log(V), abs=0.03)
    assert float(nelbo) > _nll_per_token(x_0) + 0.1


def _assert_matches_chain(samples: torch.Tensor, tol: float):
    assert samples.shape[1] == L and samples.min() >= 0 and samples.max() < V
    uni, bi = _unigram_bigram(samples)
    true_uni, true_bi = _true_unigram_bigram()
    assert (uni - true_uni).abs().max() < tol, (uni, true_uni)
    assert (bi - true_bi).abs().max() < 2 * tol, (bi, true_bi)


@pytest.mark.parametrize(
    "graph_name,method",
    [
        ("absorbing", "tweedie"),
        ("absorbing", "euler"),
        ("uniform", "tweedie"),
        ("uniform", "euler"),
    ],
)
def test_sedd_samplers_with_exact_score_match_chain(graph_name, method):
    sedd = SEDD(V, graph=graph_name)
    oracle = _PosteriorOracle(V) if graph_name == "absorbing" else _UniformScoreOracle(sedd)
    torch.manual_seed(0)
    samples = sedd.sample(oracle, (3000, L), num_steps=64, method=method)
    _assert_matches_chain(samples, tol=0.03)


@pytest.mark.parametrize("cache", [True, False])
def test_mdlm_sampler_with_exact_denoiser_matches_chain(cache):
    mdlm = MDLM(V)
    torch.manual_seed(0)
    calls = []

    def model(x, t):
        calls.append(1)
        return _PosteriorOracle(V)(x, t)

    samples = mdlm.sample(model, (3000, L), num_steps=64, cache=cache)
    _assert_matches_chain(samples, tol=0.03)
    assert len(calls) <= 64
    if not cache:
        assert len(calls) == 64


def test_mdlm_cache_skips_model_when_nothing_changes():
    mdlm = MDLM(V)
    calls = []

    def model(x, t):
        calls.append(1)
        return _PosteriorOracle(V)(x, t)

    torch.manual_seed(0)
    mdlm.sample(model, (1, L), num_steps=256, cache=True)
    assert len(calls) <= L + 1


# ---------------------------------------------------------------------------
# End to end: short CPU fit of a DiscreteDiT


def _fit(method, steps: int, masked: bool):
    torch.manual_seed(0)
    model = DiscreteDiT(
        seq_length=L,
        vocab_size=V,
        hidden_size=64,
        depth=2,
        num_heads=2,
        class_dropout_prob=0.0,
        masked=masked,
        gradient_checkpointing=False,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(1)
    for _ in range(steps):
        loss = method.compute_loss(model, _data(256, gen))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


@pytest.mark.slow
@pytest.mark.parametrize("name", ["mdlm", "sedd_absorbing", "sedd_uniform"])
def test_dit_fit_reaches_entropy_and_samples_match_chain(name):
    if name == "mdlm":
        method, masked, steps, bigram_tol = MDLM(V), True, 600, 0.05
    elif name == "sedd_absorbing":
        method, masked, steps, bigram_tol = SEDD(V, graph="absorbing"), True, 600, 0.05
    else:
        # Geometric noise (sigma_max=20) is covered by the oracle tests; it fits too
        # slowly for a CPU test budget, log-linear noise does not.
        method, masked, steps = SEDD(V, graph="uniform", noise="loglinear"), False, 1500
        bigram_tol = 0.08
    model = _fit(method, steps=steps, masked=masked)
    torch.manual_seed(0)
    x_0 = _data(2000)
    nelbo = float(method.nelbo(model, x_0, num_t=32).mean())
    nll = _nll_per_token(x_0)
    assert nll - 0.015 < nelbo < nll + 0.04, (nelbo, nll)
    samples = method.sample(model, (4000, L), num_steps=64)
    uni, bi = _unigram_bigram(samples)
    true_uni, true_bi = _true_unigram_bigram()
    assert (uni - true_uni).abs().max() < 0.03, (uni, true_uni)
    assert (bi - true_bi).abs().max() < bigram_tol, (bi, true_bi)
