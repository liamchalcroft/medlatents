"""Variables and the directed acyclic graph of a structural causal model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal


@dataclass(frozen=True)
class Variable:
    """One node of the graph.

    Args:
        name: Unique name.
        kind: ``"continuous"`` (a scalar, or a vector when ``size > 1``) or
            ``"categorical"``.
        parents: Names of the variables this one is caused by.
        num_classes: Number of classes of a categorical variable.
        size: Length of a continuous variable; a vector is observed or missing
            as a whole.
        optional: The variable can be legitimately absent (not applicable, or
            never recorded by a source). The model then also learns, from the
            same parents, whether it is recorded, and generates "missing"
            where it is not. A variable that always exists but is sometimes
            unknown should not be optional: its gaps are imputed instead.
        binary: A continuous variable whose elements are each -1 or +1 (a
            set of yes/no flags, such as which regions a lesion touches).
            Abduction then draws its noise from the posterior, as for a
            categorical variable, because one sign pattern has a region of
            noise and not a single point.
        tier: Optional position in a tiered ordering (for example population,
            disease, brain state, acquisition). A parent may not sit in a later
            tier than its child; see :class:`CausalGraph` for forbidden edges.
    """

    name: str
    kind: Literal["continuous", "categorical"] = "continuous"
    parents: tuple[str, ...] = ()
    num_classes: int = 0
    size: int = 1
    optional: bool = False
    binary: bool = False
    tier: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("continuous", "categorical"):
            raise ValueError(f"{self.name}: kind must be 'continuous' or 'categorical'")
        if self.kind == "categorical" and self.num_classes < 2:
            raise ValueError(f"{self.name}: a categorical variable needs num_classes >= 2")
        if self.size < 1 or (self.kind == "categorical" and self.size != 1):
            raise ValueError(f"{self.name}: size must be >= 1, and 1 for a categorical variable")
        if self.binary and self.kind != "continuous":
            raise ValueError(f"{self.name}: only a continuous variable can be binary")
        if len(set(self.parents)) != len(self.parents) or self.name in self.parents:
            raise ValueError(f"{self.name}: parents must be distinct and exclude the variable")

    @property
    def dim(self) -> int:
        """Size of the vector the variable's flow transports."""
        return self.num_classes if self.kind == "categorical" else self.size


class CausalGraph:
    """A validated DAG over :class:`Variable` objects.

    ``order`` lists the names so that every variable follows its parents.

    Args:
        variables: The nodes; parents are named on each variable.
        forbidden: Background knowledge as ``(parent, child)`` pairs that must
            not be edges. ``child`` is a variable name, or a tier number to
            forbid edges from ``parent`` into every variable of that tier (for
            example, from a dataset-of-origin node into measured anatomy).
    """

    def __init__(
        self, variables: Iterable[Variable], forbidden: Iterable[tuple[str, str | int]] = ()
    ) -> None:
        self.variables: dict[str, Variable] = {}
        for v in variables:
            if v.name in self.variables:
                raise ValueError(f"duplicate variable {v.name!r}")
            self.variables[v.name] = v
        for v in self.variables.values():
            for p in v.parents:
                if p not in self.variables:
                    raise ValueError(f"{v.name}: unknown parent {p!r}")
                tp, tc = self.variables[p].tier, v.tier
                if tp is not None and tc is not None and tp > tc:
                    raise ValueError(f"edge {p} -> {v.name} goes from tier {tp} back to tier {tc}")
        self.forbidden = tuple(forbidden)
        for p, c in self.forbidden:
            for v in self.variables.values():
                if p in v.parents and c in (v.name, v.tier):
                    raise ValueError(f"edge {p} -> {v.name} is forbidden")
        self.order = self._topological_order()

    def _topological_order(self) -> tuple[str, ...]:
        remaining = {n: set(v.parents) for n, v in self.variables.items()}
        order: list[str] = []
        while remaining:
            ready = [n for n, parents in remaining.items() if not parents]
            if not ready:
                raise ValueError(f"the graph has a cycle among {sorted(remaining)}")
            for n in ready:  # insertion order, so the result is deterministic
                order.append(n)
                del remaining[n]
            for parents in remaining.values():
                parents.difference_update(ready)
        return tuple(order)

    def __getitem__(self, name: str) -> Variable:
        return self.variables[name]

    def __contains__(self, name: object) -> bool:
        return name in self.variables

    def __len__(self) -> int:
        return len(self.variables)

    def edges(self) -> list[tuple[str, str]]:
        """Every ``(parent, child)`` pair, in causal order of the child."""
        return [(p, n) for n in self.order for p in self.variables[n].parents]

    def without_edge(self, parent: str, child: str) -> CausalGraph:
        """A copy with one edge removed, for edge ablation."""
        v = self.variables[child]
        if parent not in v.parents:
            raise KeyError(f"{parent} -> {child} is not an edge")
        kept = tuple(p for p in v.parents if p != parent)
        nodes = [replace(v, parents=kept) if n == child else v for n, v in self.variables.items()]
        return CausalGraph(nodes, self.forbidden)

    def descendants(self, names: Iterable[str]) -> set[str]:
        """Every variable downstream of ``names`` (excluding ``names`` themselves)."""
        names = set(names)
        for n in names:
            if n not in self.variables:
                raise KeyError(n)
        changed: set[str] = set()
        for n in self.order:
            if n not in names and (set(self.variables[n].parents) & (names | changed)):
                changed.add(n)
        return changed
