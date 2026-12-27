"""Second training stage for a :class:`FlowSCM`: rare parents and parents with gaps.

Joint training on random rows leaves two weak spots, both seen when sampling:

* Rare combinations of parents. An exception that holds for 1% of the rows is half-learned.
* Parents that are never recorded together. A sampled row has a value for every variable, but in real
  data a disease may come from a source that records no age. The mechanism of the disease's type then
  meets "this source, with an age" for the first time when sampling, and guesses.

A mechanism is a distribution given its parents, so it can be trained on rows drawn by any function
of those parents without bias, and with the parents' gaps filled by draws from the model (multiple
imputation). :func:`refine_mechanisms` does both, one mechanism at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import torch

from .flow_scm import FlowSCM

Batch = Mapping[str, torch.Tensor]


@dataclass(frozen=True)
class Refinement:
    """Held-out losses of one mechanism, as ``(before, after)``, and whether the change was kept."""

    name: str
    rare: tuple[float, float]
    plain: tuple[float, float]
    kept: bool


def _take(data: Batch, rows: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[rows] for k, v in data.items()}


@torch.no_grad()
def fill_gaps(
    model: FlowSCM, data: Batch, ode_steps: int = 8, chunk: int = 16384
) -> dict[str, torch.Tensor]:
    """:meth:`FlowSCM.impute` in chunks and with a coarser solver, for a whole training set."""
    keep, training = model.ode_steps, model.training
    model.ode_steps = ode_steps
    model.eval()
    try:
        n = len(next(iter(data.values())))
        parts = [
            model.impute(_take(data, torch.arange(i, min(i + chunk, n))))
            for i in range(0, n, chunk)
        ]
    finally:
        model.ode_steps = keep
        model.train(training)
    return {k: torch.cat([p[k] for p in parts]) for k in data}


def _strata(model: FlowSCM, data: Batch, names: list[str]) -> torch.Tensor:
    """One integer per combination of the categorical variables ``names`` (missing is a value)."""
    code = torch.zeros(len(data[names[0]]), dtype=torch.long)
    for name in names:
        code = code * (model.graph[name].num_classes + 1) + data[name].cpu() + 1
        code = torch.unique(code, return_inverse=True)[1]
    return code


def refine_mechanisms(
    model: FlowSCM,
    train: Batch,
    held_out: Batch,
    steps: int = 2000,
    batch_size: int = 1024,
    lr: float = 5e-4,
    names: Iterable[str] | None = None,
    fill: bool = True,
    power: float = 0.5,
    eval_rows: int = 32768,
    seed: int = 1,
    log: Callable[[Refinement], None] | None = None,
) -> list[Refinement]:
    """Train each mechanism further, in place, on rare parents and on parents with their gaps filled.

    Rows are drawn so that a combination of categorical parents with ``n`` rows is seen in proportion
    to ``n ** (1 - power)``. In half of each batch the parents' gaps are filled by the model; the
    variable itself is never filled in. Parents' embeddings, which mechanisms share, do not change.

    A change is kept if the held-out loss falls on such rows (averaged over raw and filled parents)
    and rises on plain rows by no more than 0.2% or a tenth of that gain. The held-out rows therefore
    take part in training: judge the final model on others, or expect a slightly flattering score.

    Args:
        model: A trained model, on the CPU or with ``train`` and ``held_out`` on its device.
        train: Encoded training rows.
        held_out: Encoded rows that decide what is kept.
        steps: Updates per mechanism.
        batch_size: Rows per update.
        lr: Peak learning rate of a one-cycle schedule.
        names: Mechanisms to refine (default: all with a categorical parent).
        fill: Whether to fill gaps; off, only the drawing of rows changes.
        power: 0 keeps the data's own mix, 1 draws every combination equally often.
        eval_rows: Held-out rows drawn for each of the two losses.
        seed: Of the draws.
        log: Called after each mechanism.
    """
    graph = model.graph
    g = torch.Generator().manual_seed(seed)
    full = fill_gaps(model, train) if fill else train
    full_held = fill_gaps(model, held_out) if fill else held_out
    results = []
    for name in graph.order if names is None else list(names):
        var = graph[name]
        cats = [p for p in var.parents if graph[p].kind == "categorical"]
        if not cats:
            continue
        need = (name, *var.parents)

        def columns(raw: Batch, filled: Batch, keys=need, own=name) -> tuple[dict, dict]:
            return {k: raw[k] for k in keys}, {k: (raw if k == own else filled)[k] for k in keys}

        def drawer(data: Batch, var=var, cats=cats) -> tuple[torch.Tensor, torch.Tensor]:
            n = len(data[var.name])
            usable = torch.ones(n, dtype=torch.bool)
            if not var.optional:  # a missing value teaches an optional variable something
                usable = model.observed(var, data[var.name]).cpu()
            rows = torch.nonzero(usable)[:, 0]
            code = _strata(model, _take(data, rows), cats)
            return rows, (torch.bincount(code).double()[code] ** -power).cumsum(0)

        def draw(rows: torch.Tensor, cum: torch.Tensor, n: int) -> torch.Tensor:
            u = torch.rand(n, generator=g, dtype=torch.float64) * cum[-1]
            return rows[torch.searchsorted(cum, u).clamp_max(len(rows) - 1)]

        @torch.no_grad()
        def score(data: Batch, rows: torch.Tensor, name=name) -> float:
            model.eval()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 1)
                total = sum(
                    float(model.loss(_take(data, r), parent_dropout=False, names=[name])[0])
                    * len(r)
                    for r in rows.split(8192)
                )
            return total / len(rows)

        raw, filled = columns(train, full)
        raw_h, filled_h = columns(held_out, full_held)
        rows, cum = drawer(raw)
        rows_h, cum_h = drawer(raw_h)
        if not len(rows) or not len(rows_h):
            continue
        rare = draw(rows_h, cum_h, min(eval_rows, 4 * len(rows_h)))
        plain = rows_h[torch.randperm(len(rows_h), generator=g)[:eval_rows]]

        def scores(raw_h=raw_h, filled_h=filled_h, rare=rare, plain=plain, score=score):
            return (score(raw_h, rare) + score(filled_h, rare)) / 2, score(raw_h, plain)

        before = scores()
        params = model.mechanism_parameters(name)
        old = [p.detach().clone() for p in params]
        opt = torch.optim.Adam(params, lr=lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
        model.train()
        for _ in range(steps):
            r = draw(rows, cum, batch_size)
            a, b = _take(raw, r[: batch_size // 2]), _take(filled, r[batch_size // 2 :])
            loss, _ = model.loss({k: torch.cat([a[k], b[k]]) for k in need}, names=[name])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        after = scores()
        gain = before[0] - after[0]
        kept = gain > 0 and after[1] - before[1] <= max(0.002 * before[1], 0.1 * gain)
        if not kept:
            with torch.no_grad():
                for p, o in zip(params, old, strict=True):
                    p.copy_(o)
        results.append(Refinement(name, (before[0], after[0]), (before[1], after[1]), kept))
        if log is not None:
            log(results[-1])
    model.zero_grad(set_to_none=True)
    model.eval()
    return results
