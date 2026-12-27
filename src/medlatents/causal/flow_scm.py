"""A structural causal model whose mechanisms are conditional rectified flows.

Each variable ``x_i`` has a mechanism ``x_i = f_i(u_i; parents)``, the
time-one map of an ODE ``dy/dt = v_i(y, t, parents)`` started from noise
``u_i ~ N(0, I)``. The map is invertible, which gives the three steps of a
counterfactual directly:

1. **Abduction**: integrate each observed value back to its noise under the
   factual parents.
2. **Action**: replace the intervened variables.
3. **Prediction**: integrate the same noise forward under the new parents,
   in causal order.

Categorical variables are transported as one-hot vectors and read out with an
argmax. This follows the metadata model of Ribeiro et al., "Scaling
Counterfactual Image Generation" (arXiv 2606.19460), and the identifiability
argument of Ribeiro, Santhirasekaram and Glocker (NeurIPS 2025).

Two things go beyond that recipe:

* A class is a region of noise space, not a point, so inverting the flow from
  a one-hot vertex returns one fixed noise per class. Counterfactuals from it
  move every row of a class together, so their rates are wrong. Abduction therefore
  draws the noise of a categorical variable from its posterior, and does the
  same for the sign pattern of a ``binary`` vector variable. The posterior is
  the standard normal restricted to the noise that maps to the observed value.
  Rejection gives an exact draw where it succeeds; elliptical slice sampling
  (Murray, Adams and MacKay, AISTATS 2010), which leaves that restricted
  normal invariant, then moves every row, including those where rejection
  failed and the vertex inverse was the only noise known to map correctly.
  Rejection alone fails for most rows of a many-slot sign pattern.
* A two-class categorical variable is, by default, a threshold (probit)
  mechanism and not a flow: ``x = 1`` iff ``u < z(parents)`` with ``u ~ N(0, 1)``
  and ``z`` the probit of the learned probability. It is monotone in its noise,
  so its counterfactuals are the canonical ones for a binary variable, and its
  posterior noise is an exact truncated normal.
* An ``optional`` variable has a second mechanism, a Bernoulli "is it
  recorded" with uniform noise ``r``: recorded iff ``r < p(parents)``.
  Generation returns missing where it is not recorded, so sampled rows have
  the same gaps as real ones and children see the conditioning they were
  trained on.

Data are dictionaries of tensors keyed by variable name: continuous values as
floats of shape ``[B]``, or ``[B, size]`` for a vector (``NaN`` where missing,
already standardised), categorical values as integers of shape ``[B]`` (``-1``
where missing). Noise dictionaries hold ``[B, dim]`` per variable, plus
``[B]`` under :meth:`FlowSCM.recorded_key` for each optional variable.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import CausalGraph, Variable

Batch = Mapping[str, torch.Tensor]


def _fourier(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """``[B, S]`` -> ``[B, S * (1 + 2 * len(freqs))]``: the values and their sin/cos features."""
    a = x[:, :, None] * freqs
    return torch.cat([x, a.sin().flatten(1), a.cos().flatten(1)], dim=1)


def _where(mask: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row-wise ``torch.where`` for values of shape ``[B]`` or ``[B, size]``."""
    return torch.where(mask.reshape(-1, *([1] * (a.dim() - 1))), a, b)


class _ValueEmbedding(nn.Module):
    """Embeds a variable's value as a conditioning vector, with a null for unknown.

    For an optional variable "not recorded" is a value of its own, with its own
    embedding. Sharing the null, which parent dropout also uses, would teach the
    children a blend of "not recorded" and "could be anything".
    """

    def __init__(self, var: Variable, dim: int) -> None:
        super().__init__()
        self.kind = var.kind
        if var.kind == "categorical":
            self.table = nn.Embedding(var.num_classes + 1, dim)  # index 0 is the null class
        else:
            self.register_buffer("freqs", 2.0 ** torch.linspace(-2.0, 3.0, 8), persistent=False)
            self.proj = nn.Linear(17 * var.size, dim)
            self.null = nn.Parameter(torch.zeros(dim))
        self.absent = nn.Parameter(torch.zeros(dim)) if var.optional else None

    def _load_from_state_dict(self, state_dict, prefix, *args) -> None:  # noqa: ANN001, ANN002
        # Checkpoints from before "absent" existed used the null for it.
        if self.absent is not None and f"{prefix}absent" not in state_dict:
            table = state_dict.get(f"{prefix}table.weight")
            null = state_dict.get(f"{prefix}null") if table is None else table[0]
            if null is not None:
                state_dict[f"{prefix}absent"] = null.clone()
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x: torch.Tensor, drop: torch.Tensor | None = None) -> torch.Tensor:
        if self.kind == "categorical":
            missing = x < 0
            e = self.table(x.long().clamp_min(-1) + 1)
            null = self.table.weight[0]
        else:
            x = x.float().reshape(len(x), -1)
            missing = torch.isnan(x).any(dim=1)
            e = self.proj(_fourier(torch.nan_to_num(x), self.freqs))
            null = self.null
        empty = null if self.absent is None else self.absent
        e = torch.where(missing[:, None], empty.expand_as(e), e)
        return e if drop is None else torch.where(drop[:, None], null.expand_as(e), e)


class _Velocity(nn.Module):
    """Residual MLP ``v(y, t, cond)``; the output layer starts at zero."""

    def __init__(self, dim: int, cond_dim: int, width: int, blocks: int) -> None:
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(0.0, 6.0) * math.pi, persistent=False)
        self.inp = nn.Linear(dim + 13 + cond_dim, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(blocks)
        )
        self.out = nn.Linear(width, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, y: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.inp(torch.cat([y, _fourier(t[:, None], self.freqs), cond], dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.out(F.silu(h))


class FlowSCM(nn.Module):
    """Structural causal model with one conditional rectified flow per variable.

    Args:
        graph: The causal graph.
        embed_dim: Size of each parent's embedding.
        width: Hidden width of the velocity networks.
        blocks: Residual blocks per velocity network.
        parent_dropout: Probability, during training, of replacing a parent by
            its null embedding. It teaches each mechanism to work when a
            parent is unknown. "Not recorded", for an optional parent, has an
            embedding of its own.
        ode_steps: Fixed RK4 steps used for abduction and generation.
        posterior_tries: Rounds of rejection sampling (four candidates per row
            and round) for the noise of a categorical or binary variable. Rows
            still unresolved start the slice sampler from the inverse of the
            encoded value.
        slice_steps: Elliptical slice sampling steps run after rejection on
            every row; 0 turns it off.
        slice_shrinks: Most bracket shrinks per slice step. A row that runs
            out keeps its current noise for that step, which is still valid.
        binary_mechanism: ``"threshold"`` (default) models two-class
            categorical variables as a probit threshold on one normal noise;
            ``"flow"`` transports their one-hot vectors like any categorical.
    """

    def __init__(
        self,
        graph: CausalGraph,
        embed_dim: int = 64,
        width: int = 256,
        blocks: int = 3,
        parent_dropout: float = 0.1,
        ode_steps: int = 16,
        posterior_tries: int = 32,
        slice_steps: int = 8,
        slice_shrinks: int = 24,
        binary_mechanism: str = "threshold",
    ) -> None:
        super().__init__()
        self.graph = graph
        self.embed_dim = embed_dim
        self.parent_dropout = parent_dropout
        self.ode_steps = ode_steps
        self.posterior_tries = posterior_tries
        self.slice_steps = slice_steps
        self.slice_shrinks = slice_shrinks
        if binary_mechanism not in ("threshold", "flow"):
            raise ValueError("binary_mechanism must be 'threshold' or 'flow'")
        self.thresholded = frozenset(
            n
            for n in graph.order
            if binary_mechanism == "threshold"
            and graph[n].kind == "categorical"
            and graph[n].num_classes == 2
        )
        if any("?" in n for n in graph.order):
            raise ValueError("variable names must not contain '?'")
        has_children = {p for v in graph.variables.values() for p in v.parents}
        self.embed = nn.ModuleDict(
            {n: _ValueEmbedding(graph[n], embed_dim) for n in graph.order if n in has_children}
        )
        self.velocity = nn.ModuleDict(
            {
                n: _Velocity(graph[n].dim, embed_dim, width, blocks)
                for n in graph.order
                if n not in self.thresholded
            }
        )

        def head() -> nn.Module:
            return nn.Sequential(nn.Linear(embed_dim, width), nn.SiLU(), nn.Linear(width, 1))

        self.logit = nn.ModuleDict({n: head() for n in graph.order if n in self.thresholded})
        self.recorded = nn.ModuleDict({n: head() for n in graph.order if graph[n].optional})
        self.context: str | None = None
        self.support: dict[str, torch.Tensor] = {}

    # -- encoding ---------------------------------------------------------

    def noise_dim(self, name: str) -> int:
        """Size of the noise behind one value of the variable."""
        return 1 if name in self.thresholded else self.graph[name].dim

    @staticmethod
    def recorded_key(name: str) -> str:
        """Key, in a noise dictionary, of an optional variable's "is it recorded" noise."""
        return f"{name}?"

    @staticmethod
    def observed(var: Variable, x: torch.Tensor) -> torch.Tensor:
        """Boolean mask ``[B]`` of the rows where the variable has a value."""
        if var.kind == "categorical":
            return x >= 0
        return ~torch.isnan(x.reshape(len(x), -1)).any(dim=1)

    @staticmethod
    def missing(var: Variable, n: int, device: torch.device | None = None) -> torch.Tensor:
        """``n`` rows of the variable's missing value."""
        if var.kind == "categorical":
            return torch.full((n,), -1, dtype=torch.long, device=device)
        return torch.full((n,) if var.size == 1 else (n, var.size), math.nan, device=device)

    @staticmethod
    def encode(var: Variable, x: torch.Tensor) -> torch.Tensor:
        """Value -> flow endpoint ``[B, dim]`` (one-hot in {-1, +1} if categorical)."""
        if var.kind == "categorical":
            return F.one_hot(x.long().clamp_min(0), var.num_classes).float() * 2 - 1
        return torch.nan_to_num(x.float()).reshape(len(x), -1)

    @staticmethod
    def decode(var: Variable, y: torch.Tensor) -> torch.Tensor:
        """Flow endpoint -> value."""
        if var.kind == "categorical":
            return y.argmax(dim=1)
        return y[:, 0] if var.size == 1 else y

    def _condition(self, name: str, values: Batch, n: int, train: bool = False) -> torch.Tensor:
        """Magnitude-preserving sum of the parents' embeddings, ``[B, embed_dim]``."""
        parents = self.graph[name].parents
        device = next(self.parameters()).device
        if not parents:
            return torch.zeros(n, self.embed_dim, device=device)
        total = torch.zeros(n, self.embed_dim, device=device)
        for p in parents:
            drop = None
            if train and self.parent_dropout > 0:
                drop = torch.rand(n, device=device) < self.parent_dropout
            total = total + self.embed[p](values[p], drop)
        return total / math.sqrt(len(parents))

    # -- support ----------------------------------------------------------

    def fit_support(
        self, batch: Batch, context: str, min_share: float = 0.0, exempt: Iterable[str] = ()
    ) -> dict[str, torch.Tensor]:
        """Learn which variables are never recorded in which context, such as a data source.

        Where a source never records a variable, its mechanism has no data
        there, and the variable's children were trained in that source with
        the parent missing. Sampling a value anyway would hand them a
        combination they never saw. Afterwards :meth:`generate` and
        :meth:`impute` leave such variables missing; an intervention still sets
        them. The result is not part of the state dict: store the returned
        table, with ``context``, and assign both to restore it.

        Args:
            batch: The training rows.
            context: A categorical variable with no parents.
            min_share: A variable is unsupported where its recorded share is
                at most this.
            exempt: Variables to generate everywhere, for mechanisms that are
                meant to carry over to contexts that do not record them.

        Returns:
            ``[num_classes]`` booleans per variable that is unsupported somewhere.
        """
        var = self.graph[context]
        if var.kind != "categorical" or var.parents:
            raise ValueError("context must be a categorical variable without parents")
        exempt = set(exempt) | {context}
        if unknown := exempt - set(self.graph.order):
            raise ValueError(f"unknown variables: {sorted(unknown)}")
        c = batch[context]
        rows = c >= 0
        count = torch.bincount(c[rows], minlength=var.num_classes)
        support = {}
        for name in self.graph.order:
            if name in exempt:
                continue
            seen = rows & self.observed(self.graph[name], batch[name])
            share = torch.bincount(c[seen], minlength=var.num_classes) / count.clamp_min(1)
            ok = (share > min_share) | (count == 0)  # nothing is known about a context without rows
            if not bool(ok.all()):
                support[name] = ok
        late = [n for n in support if self.graph.order.index(n) < self.graph.order.index(context)]
        if late:
            raise ValueError(f"{context!r} must come before {late} in the graph")
        self.context, self.support = context, support
        return support

    def _drop_unsupported(self, name: str, x: torch.Tensor, values: Batch) -> torch.Tensor:
        """``x`` with the missing value in rows whose context never records the variable."""
        if name not in self.support:
            return x
        c = values[self.context]
        ok = self.support[name].to(c.device)[c.clamp_min(0)] | (c < 0)
        return _where(ok, x, self.missing(self.graph[name], len(c), x.device).to(x.dtype))

    # -- training ---------------------------------------------------------

    def loss(
        self, batch: Batch, parent_dropout: bool = True, names: Iterable[str] | None = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Loss summed over variables, and each variable's term.

        The term is flow matching for a flow and cross-entropy for a
        thresholded variable. Rows where a variable is missing do not
        contribute to it. An optional variable adds a cross-entropy term, keyed
        by :meth:`recorded_key`, for whether it is recorded. Turn
        ``parent_dropout`` off to score a model.

        ``names`` limits the loss to these variables. A mechanism depends on its
        parents only, so it can be trained further on rows drawn by any weights
        that are a function of those parents, for example to see rare
        combinations more often. Optimise :meth:`mechanism_parameters` then: the
        parents' embeddings are shared with other mechanisms.
        """
        n = next(iter(batch.values())).shape[0]
        terms: dict[str, torch.Tensor] = {}
        chosen = self.graph.order if names is None else list(names)
        for name in chosen:
            var = self.graph[name]
            mask = self.observed(var, batch[name])
            cond = self._condition(name, batch, n, train=parent_dropout)
            if name in self.thresholded:
                err = F.binary_cross_entropy_with_logits(
                    self.logit[name](cond)[:, 0], (batch[name] == 1).float(), reduction="none"
                )
            else:
                y1 = self.encode(var, batch[name])
                u = torch.randn_like(y1)
                t = torch.rand(n, device=y1.device)
                yt = (1 - t[:, None]) * u + t[:, None] * y1
                v = self.velocity[name](yt, t, cond)
                err = ((v - (y1 - u)) ** 2).mean(dim=1)
            terms[name] = (err * mask).sum() / mask.sum().clamp_min(1)
            if var.optional:
                logit = self.recorded[name](cond)[:, 0]
                terms[self.recorded_key(name)] = F.binary_cross_entropy_with_logits(
                    logit, mask.float()
                )
        return torch.stack(list(terms.values())).sum(), terms

    def mechanism_parameters(self, name: str) -> list[nn.Parameter]:
        """The parameters that only this variable's mechanism uses."""
        parts = (self.velocity, self.logit, self.recorded)
        return [p for part in parts if name in part for p in part[name].parameters()]

    # -- integration ------------------------------------------------------

    def _solve(self, name: str, y: torch.Tensor, cond: torch.Tensor, reverse: bool) -> torch.Tensor:
        """RK4 from t=0 to 1, or from 1 to 0 when ``reverse``."""
        net = self.velocity[name]
        t0, t1 = (1.0, 0.0) if reverse else (0.0, 1.0)
        h = (t1 - t0) / self.ode_steps
        if y.shape[0] == 0:
            return y
        for i in range(self.ode_steps):
            t = torch.full((y.shape[0],), t0 + i * h, device=y.device)
            k1 = net(y, t, cond)
            k2 = net(y + 0.5 * h * k1, t + 0.5 * h, cond)
            k3 = net(y + 0.5 * h * k2, t + 0.5 * h, cond)
            k4 = net(y + h * k3, t + h, cond)
            y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return y

    def _recorded_probability(self, name: str, cond: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.recorded[name](cond)[:, 0])

    def _cut(self, name: str, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Threshold ``z`` and ``P(x = 1) = Phi(z)`` of a thresholded variable."""
        p = torch.sigmoid(self.logit[name](cond)[:, 0]).clamp(1e-6, 1 - 1e-6)
        return torch.special.ndtri(p), p

    def _threshold_decode(self, name: str, u: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return (u[:, 0] < self._cut(name, cond)[0]).long()

    def _threshold_abduct(
        self, name: str, x: torch.Tensor, cond: torch.Tensor, posterior: bool
    ) -> torch.Tensor:
        """Noise from ``N(0, 1)`` truncated to the side of the threshold that gives ``x``."""
        _, p = self._cut(name, cond)
        v = torch.rand_like(p) if posterior else torch.full_like(p, 0.5)
        v = v.clamp(1e-6, 1 - 1e-6)
        q = torch.where(x == 1, v * p, p + v * (1 - p))
        return torch.special.ndtri(q)[:, None]

    def _matches(self, var: Variable, out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Rows where the flow endpoint ``out`` decodes to the value ``x``."""
        if var.kind == "categorical":
            return out.argmax(dim=1) == x
        return ((out > 0) == (x.reshape(len(x), -1) > 0)).all(dim=1)

    def _slice_noise(
        self, name: str, x: torch.Tensor, cond: torch.Tensor, u: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        """Elliptical slice sampling of ``N(0, I)`` restricted to the noise that maps to ``x``.

        The likelihood is an indicator, so each step draws an ellipse through
        the current noise and a fresh normal draw, then shrinks an angle bracket
        until a point on the ellipse maps to the observed value. Rows whose
        current noise does not map correctly are left alone.
        """
        var = self.graph[name]
        idx = torch.nonzero(rows)[:, 0]
        if len(idx) == 0 or self.slice_steps <= 0:
            return u
        ok = self._matches(var, self._solve(name, u[idx], cond[idx], False), x[idx])
        idx = idx[ok]
        if len(idx) == 0:
            return u
        cur, c, xv = u[idx].clone(), cond[idx], x[idx]
        two_pi = 2 * math.pi
        for _ in range(self.slice_steps):
            nu = torch.randn_like(cur)
            theta = torch.rand(len(cur), device=cur.device) * two_pi
            lo, hi = theta - two_pi, theta.clone()
            todo = torch.ones(len(cur), dtype=torch.bool, device=cur.device)
            for _ in range(self.slice_shrinks):
                j = torch.nonzero(todo)[:, 0]
                if len(j) == 0:
                    break
                th = theta[j, None]
                prop = cur[j] * th.cos() + nu[j] * th.sin()
                hit = self._matches(var, self._solve(name, prop, c[j], False), xv[j])
                cur[j[hit]] = prop[hit]
                todo[j[hit]] = False
                miss = j[~hit]
                neg = theta[miss] < 0
                lo[miss] = torch.where(neg, theta[miss], lo[miss])
                hi[miss] = torch.where(neg, hi[miss], theta[miss])
                theta[miss] = lo[miss] + torch.rand(len(miss), device=cur.device) * (
                    hi[miss] - lo[miss]
                )
        u[idx] = cur
        return u

    def _posterior_noise(
        self, name: str, x: torch.Tensor, cond: torch.Tensor, u: torch.Tensor, todo: torch.Tensor
    ) -> torch.Tensor:
        """Replace ``u`` by noise drawn from ``p(u | value, parents)`` for the rows in ``todo``.

        The value is a class for a categorical variable and a sign pattern for a
        binary one. Rejection sampling runs first; elliptical slice sampling
        then moves every row, starting from the accepted draw or, where none was
        accepted, from the ``u`` the row came with.
        """
        var, per_round = self.graph[name], 4
        dim = var.dim
        rows = todo.clone()
        todo = todo.clone()
        for _ in range(self.posterior_tries):
            idx = torch.nonzero(todo)[:, 0]
            if len(idx) == 0:
                break
            rep = idx.repeat_interleave(per_round)
            cand = torch.randn(len(rep), dim, device=u.device)
            out = self._solve(name, cand, cond[rep], False)
            hit = self._matches(var, out, x[rep])
            hit, cand = hit.view(-1, per_round), cand.view(-1, per_round, dim)
            found = hit.any(dim=1)
            first = hit.float().argmax(dim=1)
            u[idx[found]] = cand[torch.arange(len(idx), device=u.device), first][found]
            todo[idx[found]] = False
        return self._slice_noise(name, x, cond, u, rows)

    @torch.no_grad()
    def abduct(
        self, batch: Batch, names: Iterable[str] | None = None, posterior: bool = True
    ) -> dict[str, torch.Tensor]:
        """The noise behind each observed value, ``[B, dim]`` per variable.

        A continuous value has exactly one noise, found by integrating
        backwards. A class has a region of them: with ``posterior`` the noise
        is drawn from that region (so repeated calls differ, and all of them
        regenerate the class); without it, the one-hot vertex is inverted. A
        binary vector is treated the same way, by its sign pattern (see
        :meth:`_posterior_noise`).
        Rows where the variable is missing get fresh standard-normal noise, so
        generating from the result imputes them. Optional variables also get
        their "is it recorded" noise, drawn uniformly from the side of the
        threshold that reproduces what was observed.

        Args:
            batch: Values of every variable.
            names: Abduct only these variables (default: all).
            posterior: Sample the noise of categorical and binary variables from its posterior.
        """
        n = next(iter(batch.values())).shape[0]
        wanted = set(self.graph.order if names is None else names)
        noise = {}
        for name in self.graph.order:
            if name not in wanted:
                continue
            var = self.graph[name]
            cond = self._condition(name, batch, n)
            mask = self.observed(var, batch[name])
            if name in self.thresholded:
                u = self._threshold_abduct(name, batch[name], cond, posterior)
            else:
                u = self._solve(name, self.encode(var, batch[name]), cond, True)
            if (
                posterior
                and name not in self.thresholded
                and (var.kind == "categorical" or var.binary)
            ):
                u = self._posterior_noise(name, batch[name], cond, u, mask)
            noise[name] = torch.where(mask[:, None], u, torch.randn_like(u))
            if var.optional:
                p, r = self._recorded_probability(name, cond), torch.rand(n, device=u.device)
                noise[self.recorded_key(name)] = torch.where(mask, r * p, p + r * (1 - p))
        return noise

    @torch.no_grad()
    def generate(
        self,
        noise: Mapping[str, torch.Tensor],
        interventions: Batch | None = None,
        keep: Batch | None = None,
    ) -> dict[str, torch.Tensor]:
        """Push noise through the mechanisms in causal order.

        Args:
            noise: ``[B, dim]`` per variable, and ``[B]`` in ``[0, 1)`` under
                :meth:`recorded_key` for each optional variable.
            interventions: Values to set, ``do(x = value)``; their mechanisms are
                skipped. The missing value sets an optional variable to "not recorded".
            keep: Values to copy unchanged for every variable given here that is
                neither intervened on nor downstream of an intervention.
        """
        interventions = interventions or {}
        n = next(iter({**(keep or {}), **noise}.values())).shape[0]
        frozen = set(keep or {}) - set(interventions) - self.graph.descendants(interventions)
        values: dict[str, torch.Tensor] = {}
        for name in self.graph.order:
            if name in interventions:
                values[name] = interventions[name]
            elif name in frozen:
                values[name] = keep[name]
            else:
                var = self.graph[name]
                cond = self._condition(name, values, n)
                if name in self.thresholded:
                    x = self._threshold_decode(name, noise[name], cond)
                else:
                    x = self.decode(var, self._solve(name, noise[name], cond, False))
                if var.optional:
                    on = noise[self.recorded_key(name)] < self._recorded_probability(name, cond)
                    x = _where(on, x, self.missing(var, n, x.device))
                values[name] = self._drop_unsupported(name, x, values)
        return values

    @torch.no_grad()
    def sample(self, n: int, interventions: Batch | None = None) -> dict[str, torch.Tensor]:
        """Draw ``n`` joint samples, optionally under interventions."""
        device = next(self.parameters()).device
        noise = {k: torch.randn(n, self.noise_dim(k), device=device) for k in self.graph.order}
        noise.update({self.recorded_key(k): torch.rand(n, device=device) for k in self.recorded})
        return self.generate(noise, interventions)

    @torch.no_grad()
    def impute(self, batch: Batch) -> dict[str, torch.Tensor]:
        """Fill the missing values by sampling each from its mechanism, in causal order.

        Observed values are returned unchanged, and so are the gaps of
        optional variables, where missing is a value in its own right, and of
        variables the row's context never records (:meth:`fit_support`). Any
        other missing value is drawn given its parents only, not its children,
        so this is ancestral imputation and not the exact posterior.
        """
        n = next(iter(batch.values())).shape[0]
        values: dict[str, torch.Tensor] = {}
        for name in self.graph.order:
            var, x = self.graph[name], batch[name]
            mask = self.observed(var, x)
            if var.optional or bool(mask.all()):
                values[name] = x
                continue
            cond = self._condition(name, values, n)
            u = torch.randn(n, self.noise_dim(name), device=x.device)
            if name in self.thresholded:
                y = self._threshold_decode(name, u, cond)
            else:
                y = self.decode(var, self._solve(name, u, cond, False))
            y = self._drop_unsupported(name, y.to(x.dtype), values)
            values[name] = _where(mask, x, y)
        return values

    @torch.no_grad()
    def counterfactual(self, batch: Batch, interventions: Batch) -> dict[str, torch.Tensor]:
        """What ``batch`` would have been under ``do(interventions)``.

        Missing values are imputed first (see :meth:`impute`). Variables that
        are not downstream of an intervention then keep their values exactly;
        downstream variables are recomputed from their abducted noise, which
        for a categorical variable is one draw from its posterior. An optional
        variable downstream can become recorded or stop being recorded.
        """
        complete = self.impute(batch)
        noise = self.abduct(complete, self.graph.descendants(interventions))  # the rest are kept
        return self.generate(noise, interventions, keep=complete)
