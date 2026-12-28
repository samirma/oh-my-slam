"""Round 8: the pose duplicates that served a job undone by a second registration, and MapAnything
re-inference when the other engine adds anchors."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from oh_my_slam.mapping import anchored as an
from oh_my_slam.mapping.anchored import AnchoredMap
from oh_my_slam.service import prior_first
from tests.synth.room import base_pose
from tests.unit.test_anchored import K, frame, new_map
from tests.unit.test_service_api import Client
from tests.unit.test_service_prior_first import CAM, frames_for
from tests.unit.test_service_prior_first import client as _client  # noqa: F401


@pytest.fixture
def ma(_client: Client, monkeypatch: pytest.MonkeyPatch) -> Iterator[Client]:  # noqa: F811
    monkeypatch.setenv(prior_first.NONE_ENGINE_ENV, "mapanything")
    yield _client


def _status(job: dict[str, Any]) -> dict[str, tuple[str, str | None]]:
    return {i["name"]: (i["status"], i["reason"]) for i in job["inputs"]}


# -- pose duplicates that served the job --------------------------------------------------


def test_a_duplicate_that_served_the_job_is_undone_by_a_second_registration(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """map.md §2 step 6: a rejected duplicate that gave scale evidence leaves none of it:
    the job registers once more without it, and ends as if it had never been sent."""
    runs: list[int] = []
    reg = an.AnchoredMap._register_job

    def counted(self: AnchoredMap, *a: Any) -> Any:
        runs.append(1)
        return reg(self, *a)

    monkeypatch.setattr(an.AnchoredMap, "_register_job", counted)
    m = new_map(tmp_path / "a")
    m.update([frame("s", base_pose(60)), frame("s1", base_pose(30))])
    runs.clear()
    pls = m.update([frame("f10", base_pose(0)), frame("f2", base_pose(0))])
    assert len(runs) == 2
    assert {pl.name: (pl.status, pl.reason) for pl in pls} == {
        "f2": ("registered", None), "f10": ("rejected", "duplicate")}
    assert pls[0].duplicate_of == "f2" and m.reran == set()
    ref = new_map(tmp_path / "b")
    ref.update([frame("s", base_pose(60)), frame("s1", base_pose(30))])
    ref.update([frame("f2", base_pose(0))])
    assert m.scale.depth_residuals == ref.scale.depth_residuals
    assert [k.name for k in m.keyframes] == [k.name for k in ref.keyframes]


def test_a_duplicate_that_served_nothing_needs_no_second_registration(tmp_path: Path) -> None:
    """Without any effect (no reference or scale evidence rests on it), the pass's rejection stands
    alone; the plan is made once per job."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0)), frame("a1", base_pose(30))])
    pls = m.update([frame("z", base_pose(15))], hold=True)
    b = frame("b", base_pose(15))
    m.add(b, an.features(b.rgb), an.Placement("b", "registered", None, pls[0].T, 0.01, 0.1,
                                              500, "mapanything"),
          b.depth, K, "sensor", None)  # type: ignore[arg-type]
    m._evidence_from.discard("z")
    assert not m._dup_effects(m._job_duplicates(), pls)
    assert not m.plan_rerun(pls)
    m._evidence_from.add("z")
    assert m.plan_rerun(pls) and "z" in m.excluded()
    assert not m.plan_rerun(pls)  # once per job
    m.end_job(pls, False)
    assert m.excluded() == {} and m.reran == set()


def test_what_a_duplicate_can_have_served(tmp_path: Path) -> None:
    """``_dup_effects``: a reference of another placement, or scale evidence."""
    m = new_map(tmp_path)
    m.update([frame("a0", base_pose(0))])
    m.begin_job()
    d = frame("d", base_pose(15))
    pl = an.Placement("d", "registered", None, base_pose(15), 0.01, 0.1, 500, "pnp")
    kf = m.add(d, an.features(d.rgb), pl, d.depth, K, "sensor", None)  # type: ignore[arg-type]
    dups = {"d": an.Placement("d", "rejected", "duplicate", keyframe=kf.id)}
    other = an.Placement("o", "registered", refs=(kf.id,))
    assert not m._dup_effects(dups, [pl])
    assert m._dup_effects(dups, [pl, other])
    m._evidence_from = {"d"}
    assert m._dup_effects(dups, [pl])


def test_the_mapanything_path_registers_once_more_without_a_planned_frame(
        ma: Client, monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_anchored``: both engines run again from the job's start when a plan asks it, a
    MapAnything frame the plan forces taking its placement."""
    calls: list[int] = []

    def plan(self: AnchoredMap, pls: list[an.Placement]) -> bool:
        calls.append(1)
        if len(calls) > 1:
            return False
        self._exclude["n0"] = an.Placement("n0", "rejected", "duplicate", duplicate_of="a0")
        return True

    def dups(self: AnchoredMap) -> dict[str, an.Placement]:
        k = next((k for k in self.keyframes if k.name == "p0"
                  and k.id not in self._stored_ids), None)
        return {} if k is None else {"p0": an.Placement("p0", "rejected", "duplicate",
                                                        duplicate_of="a0", keyframe=k.id)}

    monkeypatch.setattr(an.AnchoredMap, "plan_rerun", plan)
    fr, files = frames_for(ma, [base_pose(0, 0.0)], tag="a")
    for f, T in zip(fr, [base_pose(0, 0.0)], strict=True):
        ma.backend.mv_add(files[f["image"]], T)
    assert ma.update("m", fr, files, cameras={"cam": CAM})["state"] == "committed"
    calls.clear()
    nposes = [base_pose(20, 0.0), base_pose(-20, 0.0)]
    nf, nfiles = frames_for(ma, nposes, tag="n", depth=False)
    for f, T in zip(nf, nposes, strict=True):
        ma.backend.mv_add(nfiles[f["image"]], T)
    pf, pfiles = frames_for(ma, [base_pose(40, 0.0)], tag="p")
    monkeypatch.setattr(an.AnchoredMap, "_job_duplicates", dups)
    job = ma.update("m", nf + pf, {**nfiles, **pfiles})
    assert len(calls) == 2
    st = _status(job)
    assert st["n0"] == ("rejected", "duplicate") and st["p0"] == ("rejected", "duplicate")
    assert st["n1"][0] != "rejected" or st["n1"][1] != "duplicate"
