"""Turns a table of raw attributes into the tensors :class:`FlowSCM` expects."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from .graph import CausalGraph

_MISSING = (None, "")


class TabularCodec:
    """Standardises continuous columns and indexes categorical ones.

    Continuous values are optionally log-transformed, then shifted and scaled
    to zero mean and unit variance; missing values become ``NaN``. Categorical
    values become class indices in order of frequency; missing or unseen
    values become ``-1``. Values are missing when ``None``, ``""`` or ``NaN``.
    A vector variable (``size > 1``) is given as an ``[N, size]`` tensor and
    passes through unscaled.

    Args:
        graph: The causal graph; every variable is a column.
        log: Names of continuous variables to model on a log scale.
    """

    def __init__(self, graph: CausalGraph, log: Sequence[str] = ()) -> None:
        self.graph = graph
        self.log = tuple(log)
        self.stats: dict[str, tuple[float, float]] = {}
        self.classes: dict[str, list[str]] = {}

    @staticmethod
    def _number(v: object) -> float:
        if v in _MISSING:
            return math.nan
        try:
            return float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return math.nan

    def _raw(self, name: str, column: Sequence[object]) -> torch.Tensor:
        x = torch.tensor([self._number(v) for v in column], dtype=torch.float64)
        if name in self.log:
            x = torch.where(x > 0, x, torch.full_like(x, math.nan)).log()
        return x

    def fit(self, table: Mapping[str, Sequence[object]]) -> TabularCodec:
        """Learn the statistics and vocabularies from columns of raw values."""
        for name, var in self.graph.variables.items():
            if var.kind == "continuous" and var.size > 1:
                self.stats[name] = (0.0, 1.0)
            elif var.kind == "continuous":
                x = self._raw(name, table[name])
                x = x[~torch.isnan(x)]
                if len(x) < 2:
                    raise ValueError(f"{name}: fewer than two observed values")
                self.stats[name] = (float(x.mean()), float(x.std().clamp_min(1e-6)))
            else:
                counts = Counter(str(v) for v in table[name] if v not in _MISSING)
                classes = [k for k, _ in counts.most_common()]
                if len(classes) != var.num_classes:
                    raise ValueError(
                        f"{name}: {len(classes)} classes in the data, "
                        f"{var.num_classes} in the graph: {classes[:12]}"
                    )
                self.classes[name] = classes
        return self

    def encode(self, table: Mapping[str, Sequence[object]]) -> dict[str, torch.Tensor]:
        """Raw columns -> model tensors. Columns not in the table are all missing."""
        n = len(next(iter(table.values())))
        out = {}
        for name, var in self.graph.variables.items():
            if var.kind == "continuous" and var.size > 1:
                if name in table:
                    out[name] = torch.as_tensor(table[name]).float().reshape(n, var.size)
                else:
                    out[name] = torch.full((n, var.size), math.nan)
            elif var.kind == "continuous":
                if name in table:
                    mean, std = self.stats[name]
                    out[name] = ((self._raw(name, table[name]) - mean) / std).float()
                else:
                    out[name] = torch.full((n,), math.nan)
            else:
                index = {c: i for i, c in enumerate(self.classes[name])}
                column = table.get(name, [None] * n)
                out[name] = torch.tensor(
                    [-1 if v in _MISSING else index.get(str(v), -1) for v in column],
                    dtype=torch.long,
                )
        return out

    def decode(self, batch: Mapping[str, torch.Tensor]) -> dict[str, list]:
        """Model tensors -> raw values (``None`` where missing)."""
        out: dict[str, list] = {}
        for name, x in batch.items():
            if self.graph[name].size > 1:
                rows = x.double().cpu()
                out[name] = [None if bool(torch.isnan(r).any()) else r.tolist() for r in rows]
            elif self.graph[name].kind == "continuous":
                mean, std = self.stats[name]
                y = x.double().cpu() * std + mean
                y = y.exp() if name in self.log else y
                out[name] = [None if math.isnan(v) else v for v in y.tolist()]
            else:
                classes = self.classes[name]
                out[name] = [None if i < 0 else classes[i] for i in x.cpu().tolist()]
        return out

    def state(self) -> dict:
        """A JSON-serialisable description of the fitted codec."""
        return {"log": list(self.log), "stats": self.stats, "classes": self.classes}

    def load_state(self, state: Mapping) -> TabularCodec:
        self.log = tuple(state["log"])
        self.stats = {k: (float(v[0]), float(v[1])) for k, v in state["stats"].items()}
        self.classes = {k: list(v) for k, v in state["classes"].items()}
        return self

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.state(), indent=1))
