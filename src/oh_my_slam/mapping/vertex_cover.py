"""A minimum vertex cover of the depth-consistency limit's failing pairs (map.md §4 "Resolution",
step 2): the fewest new frames whose rejection leaves no failing pair, per connected component;
among ties the lexicographically last list of names in canonical order.

The problem is exponential in the worst case, so each component has a budget of ``MAX_STEPS``
search steps (a count, never a time: the outcome does not depend on the machine). A component
that exceeds it loses both frames of every pair, the conservative outcome (README "Depth
consistency: the fewest frames")."""

from __future__ import annotations

from collections.abc import Iterable

from oh_my_slam.mapping.anchored import natural_key

MAX_STEPS = 20000  # search steps per connected component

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


def _minimum(g: Graph) -> set[str]:
    """One component's cover: the least size, then each frame in canonical order left out when a
    cover of that size without it (so with all it contradicts) exists."""
    steps = [MAX_STEPS]
    size = next(k for k in range(1, len(g)) if _covered(g, k, steps))
    out: set[str] = set()
    for v in sorted(g, key=natural_key):
        if v not in g:
            continue  # its pairs are touched already
        near = g[v]
        if len(near) <= size and _covered(_without(g, near), size - len(near), steps):
            out |= near
            size -= len(near)
            g = _without(g, near)
        else:
            out.add(v)
            size -= 1
            g = _without(g, [v])
    return out


def minimum_cover(pairs: Iterable[tuple[str, str]]) -> set[str]:
    """The frames to reject for the failing ``pairs`` (names); both of every pair in a component
    whose search exceeds its budget."""
    g: Graph = {}
    for a, b in pairs:
        g.setdefault(a, set()).add(b)
        g.setdefault(b, set()).add(a)
    out: set[str] = set()
    for part in _components(g):
        try:
            out |= _minimum(part)
        except _TooHardError:
            out |= set(part)
    return out
