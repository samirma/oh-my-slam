"""A depth pair fails only on a supported contradiction (map.md §4 "Depth consistency")."""

from __future__ import annotations

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping import standpoint as sp


def _pair(agree: int, through: int) -> sp.DepthPair:
    ok = an.DepthCounts(3071, 500, 0, 0, 2571)
    return sp.DepthPair("a", "b", an.DepthCounts(3071, agree, through, 0, 3071 - agree - through),
                        ok, 0.1)


def test_a_contradiction_needs_support() -> None:
    """Below the agreement threshold, a direction fails when fewer than the clear share agree
    (a few points suffice) or with at least the minimum of see-through points; a few scattered
    see-through points between the two are the background of a correct pose."""
    assert sp.CONTRADICTION_CLEAR < an.DEPTH_CONFIRM_AGREEMENT
    # the correct views' background (README "Contradiction support"): 87 of 530, 22 of 177
    assert not _pair(443, 87).fails and not _pair(155, 22).fails
    assert _pair(443, 87).agrees  # a measured agreement for the suspect test
    # as many points as the minimum fail it; so does a clear contradiction on a few points
    assert _pair(800, sp.CONTRADICTION_MIN_POINTS).fails
    assert not _pair(800, sp.CONTRADICTION_MIN_POINTS - 1).fails
    assert _pair(30, 20).fails and _pair(0, 55).fails
    # the lattice turn's (README "Depth-consistency resolution"): hundreds of points
    assert _pair(2136, 534).fails and _pair(690, 496).fails
    # under the minimum count nothing is measured; at the threshold nothing fails
    assert not _pair(20, 19).fails and not _pair(900, 100).fails


