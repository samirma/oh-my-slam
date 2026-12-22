"""The minimum vertex covers of the depth-consistency limit's failing pairs (map.md §4
"Resolution", step 2): in each connected component every new frame that belongs to at least one
smallest set touching every pair (oms/2.22: nothing tells which of the tied sets is the wrong
frames, so an isolated pair loses both, a star only its centre).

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


def _tied(g: Graph) -> set[str]:
    """Every frame of one component that some cover of the least size holds: it does when what it
    does not touch has a cover one smaller."""
    steps = [MAX_STEPS]
    size = next(k for k in range(1, len(g)) if _covered(g, k, steps))
    return {v for v in g if _covered(_without(g, [v]), size - 1, steps)}


def minimum_covers(pairs: Iterable[tuple[str, str]]) -> set[str]:
    """The frames to reject for the failing ``pairs`` (names), the union of each component's
    minimum covers; both of every pair in a component whose search exceeds its budget."""
    g: Graph = {}
    for a, b in pairs:
        g.setdefault(a, set()).add(b)
        g.setdefault(b, set()).add(a)
    out: set[str] = set()
    for part in _components(g):
        try:
            out |= _tied(part)
        except _TooHardError:
            out |= set(part)
    return out
