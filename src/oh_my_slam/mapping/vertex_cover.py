"""The minimum vertex covers of the depth-consistency limit's failing pairs (map.md §4
"Resolution", step 2): in each connected component every new frame that belongs to at least one
smallest set touching every pair (oms/2.22: nothing tells which of the tied sets is the wrong
frames, so an isolated pair loses both, a star only its centre).

The outcome is always that set. A search finds it for the usual component; one that takes it
more than ``MAX_STEPS`` steps goes to an integer programme (SciPy's HiGHS), as exact. The problem
is exponential in the worst case: README "Depth consistency: the fewest frames" has the times."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from oh_my_slam.mapping.anchored import natural_key

MAX_STEPS = 2000  # search steps per connected component, before the integer programme

Graph = dict[str, set[str]]


class _TooHardError(Exception):
    """The component's budget is spent."""


def _without(g: Graph, gone: Iterable[str]) -> Graph:
    """The pairs that touch no frame of ``gone``."""
    out = set(gone)
    left = {v: n - out for v, n in g.items() if v not in out}
    return {v: n for v, n in left.items() if n}


def _covered(g: Graph, k: int, steps: list[int]) -> bool:
    """Whether ``k`` frames touch every pair of ``g`` (branching on the frame with the most pairs:
    it is rejected, or all it contradicts are)."""
    steps[0] -= 1
    if steps[0] < 0:
        raise _TooHardError
    if not g:
        return True
    v = max(sorted(g), key=lambda x: len(g[x]))
    if sum(len(n) for n in g.values()) > 2 * k * len(g[v]):
        return False  # k frames of that many pairs each cannot touch them all
    if len(g[v]) == 1:  # separate pairs only: one frame each
        return len(g) <= 2 * k
    return _covered(_without(g, [v]), k - 1, steps) or (
        len(g[v]) <= k and _covered(_without(g, g[v]), k - len(g[v]), steps))


def _components(g: Graph) -> list[Graph]:
    out, seen = [], set[str]()
    for v in sorted(g, key=natural_key):
        if v in seen:
            continue
        part, todo = set[str](), [v]
        while todo:
            x = todo.pop()
            if x not in part:
                part.add(x)
                todo += g[x]
        seen |= part
        out.append({x: g[x] for x in part})
    return out


def _searched(g: Graph) -> set[str]:
    """Every frame of one component that some cover of the least size holds: it does when what it
    does not touch has a cover one smaller. ``_TooHardError`` past the budget."""
    steps = [MAX_STEPS]
    size = next(k for k in range(1, len(g)) if _covered(g, k, steps))
    return {v for v in g if _covered(_without(g, [v]), size - 1, steps)}


def _cliques(g: Graph) -> list[list[str]]:
    """Sets of frames that all contradict each other, every pair of ``g`` in one: a cover holds
    all but one of each, a far tighter programme than pair by pair."""
    left = {(a, b) for a in g for b in g[a] if a < b}
    out = []
    for a, b in sorted(left):
        if (a, b) not in left:
            continue
        clique, common = [a, b], g[a] & g[b]
        while common:
            v = max(sorted(common), key=lambda x: len(common & g[x]))
            clique.append(v)
            common = common & g[v]
        out.append(clique)
        left -= {(x, y) for x in clique for y in clique}
    return out


def _solved(g: Graph) -> set[str]:
    """``_searched`` by integer programmes: a cover of the least size, then, among those of that
    size, one holding the most frames not seen yet, until none holds any."""
    names = sorted(g)
    at = {v: i for i, v in enumerate(names)}
    cliques = _cliques(g)
    holds = np.zeros((len(cliques), len(names)))
    for row, c in zip(holds, cliques, strict=True):
        row[[at[v] for v in c]] = 1.0
    covers = LinearConstraint(holds, lb=[len(c) - 1 for c in cliques])

    def best(cost: np.ndarray, *more: LinearConstraint) -> np.ndarray:
        got = milp(cost, integrality=np.ones(len(names)), bounds=Bounds(0, 1),
                   constraints=[covers, *more], options={"mip_rel_gap": 0.0})
        assert got.status == 0, got.message  # feasible and bounded, with no limit set
        return np.asarray(got.x) > 0.5

    seen = best(np.ones(len(names)))
    size = LinearConstraint(np.ones((1, len(names))), seen.sum(), seen.sum())
    while (new := best(-(~seen).astype(float), size) & ~seen).any():
        seen |= new
    return {v for v, x in zip(names, seen, strict=True) if x}


def minimum_covers(pairs: Iterable[tuple[str, str]]) -> set[str]:
    """The frames to reject for the failing ``pairs`` (names), the union of each component's
    minimum covers."""
    g: Graph = {}
    for a, b in pairs:
        g.setdefault(a, set()).add(b)
        g.setdefault(b, set()).add(a)
    out: set[str] = set()
    for part in _components(g):
        try:
            out |= _searched(part)
        except _TooHardError:
            out |= _solved(part)
    return out
