"""Checks of a fitted :class:`FlowSCM` that do not need ground-truth counterfactuals.

* :func:`variable_scores`: each variable's held-out loss, for comparing graphs
  (edge ablation: drop an edge, refit, compare the child's score).
* :func:`noise_dependence`: whether the abducted noise of a variable still
  depends on its parents (HSIC with a permutation test). A correct mechanism
  leaves noise independent of the parents; dependence points to a missing
  edge, a confounder, or a mechanism that has not fitted.
* :func:`consistency`: composition (intervening on a variable's own value
  changes nothing) and reversibility (undoing an intervention returns the
  original), per variable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .flow_scm import Batch, FlowSCM
from .graph import Variable


@torch.no_grad()
def variable_scores(
    model: FlowSCM, batch: Batch, repeats: int = 8, seed: int = 0
) -> dict[str, float]:
    """Mean loss term per variable (and per "recorded" term) over ``repeats`` noise draws.

    Parent dropout is off and the random state is fixed by ``seed``, so two
    models scored on the same batch are compared on the same draws.
    """
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    try:
        total: dict[str, float] = {}
        for _ in range(repeats):
            _, terms = model.loss(batch, parent_dropout=False)
            for k, v in terms.items():
                total[k] = total.get(k, 0.0) + float(v) / repeats
    finally:
        torch.random.set_rng_state(state)
    return total


def _features(var: Variable, x: torch.Tensor) -> torch.Tensor:
    if var.kind == "categorical":
        return F.one_hot(x.long().clamp_min(0), var.num_classes).float()
    return x.float().reshape(len(x), -1)


def _rbf(x: torch.Tensor) -> torch.Tensor:
    d = torch.cdist(x, x).pow(2)
    med = d[d > 0].median() if (d > 0).any() else torch.tensor(1.0)
    return torch.exp(-d / med)


def _hsic(gram_u: torch.Tensor, gram_a: torch.Tensor) -> torch.Tensor:
    """Biased HSIC; ``gram_a`` may be a batch ``[P, n, n]``."""
    n = gram_u.shape[0]
    h = torch.eye(n) - 1.0 / n
    return ((h @ gram_u @ h) * gram_a).sum(dim=(-2, -1)) / (n - 1) ** 2


@torch.no_grad()
def noise_dependence(
    model: FlowSCM, batch: Batch, max_rows: int = 1000, permutations: int = 200, seed: int = 0
) -> list[dict]:
    """HSIC between each variable's abducted noise and each of its parents.

    Only rows where both are observed count. Returns one record per edge with
    the statistic, a permutation p-value and the number of rows used, sorted
    by p-value. With many edges, correct for multiple testing before reading
    any single p-value.
    """
    gen = torch.Generator().manual_seed(seed)
    noise = model.abduct(batch)
    out = []
    for parent, child in model.graph.edges():
        cv, pv = model.graph[child], model.graph[parent]
        rows = model.observed(cv, batch[child]) & model.observed(pv, batch[parent])
        idx = torch.nonzero(rows)[:, 0]
        if len(idx) < 20:
            continue
        idx = idx[torch.randperm(len(idx), generator=gen)[:max_rows]]
        u = noise[child][idx].float()
        a = _features(pv, batch[parent][idx])
        if a.std(dim=0).max() == 0 or u.std(dim=0).max() == 0:
            continue
        gu, ga = _rbf(u), _rbf(a)
        stat = _hsic(gu, ga)
        exceed = 0
        for start in range(0, permutations, 16):  # chunks keep memory at 16 Gram matrices
            perms = torch.stack(
                [
                    torch.randperm(len(idx), generator=gen)
                    for _ in range(min(16, permutations - start))
                ]
            )
            exceed += int((_hsic(gu, ga[perms[:, :, None], perms[:, None, :]]) >= stat).sum())
        p = (1 + exceed) / (1 + permutations)
        out.append(
            {"child": child, "parent": parent, "hsic": float(stat), "p_value": p, "n": len(idx)}
        )
    return sorted(out, key=lambda r: r["p_value"])


def _disagreement(model: FlowSCM, var: Variable, a: torch.Tensor, b: torch.Tensor) -> float:
    """Share of rows that differ (categorical, missingness) or mean absolute difference."""
    oa, ob = model.observed(var, a), model.observed(var, b)
    both = oa & ob
    err = (oa != ob).float()
    if var.kind == "categorical":
        err = torch.where(both, (a != b).float(), err)
    else:
        diff = (a.float() - b.float()).abs().reshape(len(a), -1).mean(dim=1)
        err = torch.where(both, torch.nan_to_num(diff), err)
    return float(err.mean())


@torch.no_grad()
def consistency(model: FlowSCM, batch: Batch, interventions: Batch) -> dict[str, dict[str, float]]:
    """Composition and reversibility errors per downstream variable.

    Composition sets each intervened variable to its own (imputed) value;
    reversibility applies ``interventions`` and then sets the intervened
    variables back. Both should return the imputed factual values, up to ODE
    error for continuous variables and posterior draws for categorical ones.
    """
    factual = model.impute(batch)
    names = model.graph.descendants(interventions)
    own = {k: factual[k] for k in interventions}
    composed = model.counterfactual(factual, own)
    changed = model.counterfactual(factual, interventions)
    back = model.counterfactual(changed, own)
    return {
        n: {
            "composition": _disagreement(model, model.graph[n], composed[n], factual[n]),
            "reversibility": _disagreement(model, model.graph[n], back[n], factual[n]),
        }
        for n in model.graph.order
        if n in names
    }


__all__ = ["consistency", "noise_dependence", "variable_scores"]
