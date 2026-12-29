"""Metric paths on hand-made replay records: alignment, latency, reasons, grid, objects, scans."""

from __future__ import annotations

import base64
import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rpl_floorplan as fp
import rpl_metrics as rm
from rpl_api import Call, Log
from rpl_episode import Episode, load_episode
from rpl_layout import load_layout
from rpl_replay import JobObs, LocateObs, Record
from rpl_targets import Targets

from . import synth
from .fake_server import Sim


@pytest.fixture
def world(tmp_path: Path) -> tuple[Episode, synth.Synth, fp.FloorPlan, fp.Raster]:
    syn = synth.build(tmp_path)
    ep = load_episode(syn.root, load_layout(None))
    plan = fp.load_house(synth.house(), ["Bowl"], 0.0)
    return ep, syn, plan, fp.rasterise(plan)


AT = [f"2026-01-01T00:00:0{k}.000Z" for k in range(10)]  # the updated_at of commits
ANCHOR = Sim(1.0, 0.0, (0.8, 1.45, 0.0))


def rows(ep: Episode, names: list[str], sim: Sim = ANCHOR,
         cam: str = "cam0") -> list[dict[str, Any]]:
    by = {f.name: f for f in ep.all_frames()}
    return [{"name": n, "camera_id": cam, "T_map_cam": sim.pose_to_map(by[n].truth).tolist()}
            for n in names]


def job(names: list[str], **kw: Any) -> JobObs:
    j = JobObs("r1/start", names, 0.0, t_posted=0.1, t_readable=0.5, t_end=2.0)
    j.job = {"state": "committed", "updated_at": AT[1],
             "inputs": [{"name": n, "status": "registered", "reason": None,
                         "T_map_cam": np.eye(4).tolist(), "sigma_pos_m": 0.01,
                         "sigma_rot_deg": 0.1} for n in names],
             "quality": None, **kw}
    return j


def record(caps: list[str], **kw: Any) -> Record:
    return Record("e041", "m", caps, **kw)


def measure(rec: Record, ep: Episode, plan: fp.FloorPlan | None = None,
            raster: fp.Raster | None = None, objs: list[fp.TruthObject] | None = None,
            log: Log | None = None, **p: Any) -> rm.Samples:
    return rm.Measure(rec, ep, plan, raster, objs or [], log or Log(), rm.Params(**p)).run()


def keyframes(syn: synth.Synth) -> list[str]:
    return syn.names["r1/start"] + syn.names["r1/chain1"]


def test_alignment_fallbacks(world: Any) -> None:
    ep, syn, _, _ = world
    scan = syn.names["r1/scan1"]
    start = syn.names["r1/start"]
    same = rows(ep, [start[0], start[3]])
    for r in same:
        r["T_map_cam"] = np.eye(4).tolist()
    rec = record(["O1"], frames={AT[2]: {"frames": rows(ep, start[:1])},
                                 AT[3]: {"frames": rows(ep, scan[:2])},
                                 AT[4]: {"frames": same}})
    rec.jobs = [JobObs("a", [], 0.0), job([], updated_at=AT[2]),
                job([], updated_at=AT[3]), job([], updated_at=AT[4])]
    s = measure(rec, ep)
    assert s.info["alignment"] is None
    assert "scale.error_by_direction#error" not in s.values
    # fitted once, at the first commit that spans enough (here with poses at one point, which fix
    # no similarity): never again on a later one
    rec.frames[AT[5]] = {"frames": rows(ep, start)}
    rec.jobs.append(job([], updated_at=AT[5]))
    by = {f.name: f for f in ep.all_frames()}
    assert rm.alignment(rec, by, 0.5) is None
    del rec.jobs[3]
    fitted = rm.alignment(rec, by, 0.5)
    assert fitted is not None and fitted[0].s == pytest.approx(1.0) and fitted[1] == AT[5]


def test_scene_depth_and_reasons(world: Any) -> None:
    ep, syn, plan, _ = world
    f = ep.all_frames()[0]
    away = dataclasses.replace(f, truth=synth.make_T(synth.R_BODY_OPT, [-1.0, 1.5, 0.5]))
    away.truth[:3, :3] = synth.rot_z(math.pi) @ synth.R_BODY_OPT  # outside, facing -x
    down = dataclasses.replace(f, truth=synth.make_T(np.diag([1.0, -1.0, -1.0]), [1, 1, 1.0]))
    assert rm.scene_depth(ep, plan, [away]) == 1.0
    assert rm.scene_depth(ep, plan, [down]) == pytest.approx(1 - 0.776)  # above the worktop
    bare = dataclasses.replace(ep, worktop_z=None, floor_z=None)
    assert rm.scene_depth(bare, None, [down]) == 1.0
    p = rm.Params()
    # facing the wall x = 0 from 1 m with an object in between: not plain
    facing = dataclasses.replace(f, truth=synth.make_T(synth.rot_z(math.pi) @ synth.R_BODY_OPT,
                                                       [1.0, 2.5, 0.5]))
    plan.objects.append(fp.TruthObject("o", "Box", np.array([0.5, 2.5, 0.2])))
    assert rm.truth_reason(facing, [], plan, 77.0, p) is None
    plan.objects.pop()
    assert rm.truth_reason(facing, [], plan, 77.0, p) == "plain"
    assert rm.truth_reason(facing, [away], None, 77.0, p) == "no_overlap"
    assert rm.truth_reason(facing, [facing], None, 77.0, p) is None


def test_latency_inputs_and_contracts(world: Any) -> None:
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    long = job(names)
    long.t_fusing, long.t_end, long.eta_queued = 1.0, 30.0, None
    rejected = job(names, state="rejected")
    rejected.t_readable = None
    other = syn.names["r2/start"][0]
    ins = job([*names, "ghost"], inputs=[
        {"name": names[0], "status": "rejected", "reason": "blur"},
        {"name": "ghost", "status": "rejected", "reason": "no_overlap"},
        {"name": other, "status": "rejected", "reason": "no_overlap"}])
    ins.t_end = 0.1
    ins.t_posted = 0.1  # measured 0: no eta sample
    ins.eta_queued = 1.0
    rec = record(["O3"], frames={AT[1]: {"frames": rows(ep, names)}},
                 probe_commits=[(0.5, AT[1]), (5.0, AT[2]), (5.1, AT[2]), (25.0, AT[3])])
    rec.sent = [*names, other]
    rec.jobs = [long, rejected, ins]
    log = Log([Call("GET x", 200, 0.1, False, None, []), Call("GET y", 200, 0.1, True, "Frames",
                                                              ["bad"])])
    s = measure(rec, ep, log=log, probe_interval_s=0.5)
    assert s.values["fusion.intermediate_interval"] == [pytest.approx(19.5)]
    # the interval is the target's value (data, not code): fusion of 29 s is not longer than 30
    assert "fusion.intermediate_interval" not in measure(
        rec, ep, log=log, probe_interval_s=0.5, intermediate_interval_s=30.0).values
    assert "jobs.eta_accuracy" not in s.values
    assert s.values["update.readable_latency"] == [0.5, 0.5]
    assert s.values["inputs.reason_agreement"] == [1.0]  # r2's first frame: no overlap
    assert s.values["contract.schema_valid"] == [0.0]
    assert s.values["contract.server_timing"] == [0.0, 1.0]
    assert s.info["schema_errors"] == ["GET y: bad"]


def test_fusion_time_per_frame_source_and_house_bound(world: Any) -> None:
    """fusion.time_per_frame (evaluation.md, maps up to 500 keyframes): the fusing wall time,
    else the job's own fusion stage, else upload to commit; none beyond a house-sized map."""
    ins = [{"name": "a", "status": "registered"}, {"name": "b", "status": "provisional"},
           {"name": "c", "status": "rejected"}]
    j = {"inputs": ins, "timings_s": {"registration": 5.0, "fusion": 1.0}}
    assert rm.fusion_per_frame(j, 0.0, 6.0, 10.0, 12) == pytest.approx(2.0)  # O3: fusing seen
    assert rm.fusion_per_frame(j, 0.0, None, 10.0, None) == pytest.approx(0.5)  # its stage
    bare = {"inputs": ins, "timings_s": {"fusion": True}}  # not seconds: the whole job
    assert rm.fusion_per_frame(bare, 0.0, None, 10.0, 500) == pytest.approx(5.0)
    assert rm.fusion_per_frame({}, 0.0, None, 3.0, None) == pytest.approx(3.0)
    assert rm.fusion_per_frame(j, 0.0, None, 10.0, rm.HOUSE_KEYFRAMES + 1) is None
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    small, large = job(names, timings_s={"fusion": 0.4}), job(names, updated_at=AT[2])
    rec = record([], frames={AT[1]: {"frames": rows(ep, names)},
                             AT[2]: {"frames": [{"name": f"k{i}"}
                                            for i in range(rm.HOUSE_KEYFRAMES + 1)]}})
    rec.jobs = [small, large]
    assert measure(rec, ep).values["fusion.time_per_frame"] == [
        pytest.approx(0.4 / len(names))]


def test_dry_runs_under_load_are_judged_by_c12(world: Any) -> None:
    """high_level_spec.md §12: the C12 latency target stays O10's test, so the one-frame dry
    runs while an update runs join interactive.latency_under_load (ratio and absolute)."""
    ep, _, _, _ = world
    rec = record(["O10"], idle_dry_s=[0.5, 0.5, 0.7], busy_dry_s=[1.0, 2.0])
    s = measure(rec, ep)
    assert s.values["interactive.latency_under_load#abs_s"] == [1.0, 2.0]
    assert s.values["interactive.latency_under_load#ratio"] == [pytest.approx(3.0)]
    assert "interactive.latency_under_load#ratio" not in measure(
        record(["O10"], busy_dry_s=[1.0]), ep).values
    assert "interactive.latency_under_load#abs_s" not in measure(
        record(["O5"], busy_dry_s=[1.0]), ep).values


def b64(a: np.ndarray) -> dict[str, Any]:
    return {"dtype": str(a.dtype), "shape": list(a.shape),
            "data": base64.b64encode(a.tobytes()).decode()}


def grid(state: np.ndarray, origin: tuple[float, float], cell: float = 0.5,
         **kw: Any) -> dict[str, Any]:
    return {"updated_at": AT[1], "origin_m": list(origin), "cell_m": cell,
            "shape": list(state.shape), "z_band_m": [0.05, 1.8], "floor_z_m": 0.0,
            "layers": {"state": b64(state.astype(np.uint8)),
                       "observations": b64(np.ones(state.shape, np.uint16)),
                       "height_m": b64(np.zeros(state.shape, np.float32)),
                       "floor_observed": b64(np.ones(state.shape, np.uint8))},
            "regions": [], "passages": [], "frontiers": [], **kw}


def test_grid_edge_cases(world: Any) -> None:
    ep, syn, plan, raster = world
    names = syn.names["r1/start"]
    fr = rows(ep, names[:3])
    fr[0]["camera_id"] = "unknown"
    up = np.array(fr[1]["T_map_cam"])
    up[:3, :3] = up[:3, :3] @ np.diag([1.0, -1.0, -1.0])  # looking up and back
    fr[1]["T_map_cam"] = up.tolist()
    fr[2]["T_map_cam"][0][3] = 99.0  # outside the grid
    rec = record(["O6"], frames={AT[1]: {"frames": fr}})
    rec.grid = grid(np.ones((4, 4)), (-1.0, -1.0))
    s = measure(rec, ep)  # no alignment: nothing compared with the floor plan
    assert s.values["grid.camera_cells_free"] == [1.0, 1.0, 0.0]
    assert "reads.latency" not in s.values and "grid.floor_height" not in s.values
    # aligned, the door unobserved; then observed with no passage; no floor height
    rec = record(["O6"], frames={AT[1]: {"frames": rows(ep, names)}})
    rec.jobs = [job(names)]
    rec.grid = grid(np.zeros((8, 8)), (-1.0, -1.0))
    s = measure(rec, dataclasses.replace(ep, floor_z=None), plan, raster)
    assert "passages.door_recall" not in s.values and "grid.floor_height" not in s.values
    big = np.ones((10, 20))
    rec.grid = grid(big, (-1.0, -1.45))
    s = measure(rec, ep, plan, raster)
    assert s.values["passages.door_recall"] == [0.0]


def test_objects_and_scans_edge_cases(world: Any) -> None:
    ep, syn, plan, _ = world
    names = syn.names["r1/start"]
    obj = {"id": 1, "label": "Sofa", "centre_m": [5.2, 1.05, 0.4], "state": "confirmed",
           "region": None, "supported_by": None, "inside_of": None}
    rec = record(["O8", "O7"], objects={AT[1]: {"objects": [obj]}},
                 frames={AT[1]: {"frames": rows(ep, names)}})
    s = measure(rec, ep, plan, objs=plan.objects)  # no alignment
    assert "objects.centre_error" not in s.values and "reads.latency" not in s.values
    rec.jobs = [job(names)]
    loose = [fp.TruthObject("s", "Sofa", np.array([6.0, 2.5, 0.4]))]  # no parent, no support
    outside = syn.names["r1/loc"][0]
    by = {f.name: f for f in ep.all_frames()}
    by[outside].truth = synth.make_T(synth.rot_z(math.pi) @ synth.R_BODY_OPT, [-5.0, 0.0, 0.5])
    # facing away from every wall: no truth range
    rec.analyses = [(names[0], {"T_level_cam": synth.make_T(synth.R_BODY_OPT, [0, 0, 0])}),
                    (outside, {"T_level_cam": synth.make_T(synth.R_BODY_OPT, [0, 0, 0]),
                               "range_scan": [
                        {"bearing_deg": 0.0, "range_m": 1.0, "kind": "obstacle"}]})]
    s = measure(rec, ep, plan, objs=loose)
    assert s.values["objects.centre_error"] == [pytest.approx(0.0, abs=1e-9)]
    assert "objects.relations" not in s.values and "analysis.range_scan_error" not in s.values


def test_locate_in_a_state_no_job_reported(world: Any) -> None:
    ep, syn, _, _ = world
    n = syn.names["r1/loc"][0]
    lo = LocateObs([n], {"updated_at": AT[9], "frames": [
        {"name": n, "status": "rejected", "reason": "no_overlap", "T_map_cam": None,
         "ambiguity": None}]}, 0.1, "plan")
    rec = record(["O5"], locates=[lo, dataclasses.replace(lo, names=["other"])])
    s = measure(rec, ep)
    assert s.values["contract.inputs"] == [1.0, 0.0]  # the second answers an image not sent
    assert "locate.recall" not in s.values
    assert s.info["locate_tolerance_m"] == 0.02


def test_range_scan_error_is_placed_by_the_level_and_the_truth_pose(world: Any) -> None:
    """analysis.range_scan_error: a beam's end goes through T_level_cam and the frame's truth pose
    to the floor plan's wall, in the analysis's own metres; it needs no alignment. A wrong level is
    an error of the analysis."""
    ep, syn, plan, _ = world
    n = syn.names["r1/start"][0]
    f = next(f for f in ep.all_frames() if f.name == n)
    T = synth.make_T(synth.rot_z(math.pi) @ synth.R_BODY_OPT, [1.0, 2.5, 0.5])
    f.truth = T  # facing the wall x = 0 from 1 m
    beams = [{"bearing_deg": 0.0, "range_m": 1.0, "kind": "obstacle"},
             {"bearing_deg": 60.0, "range_m": 2.2, "kind": "obstacle"},  # the wall is 2 m away
             {"bearing_deg": 0.0, "range_m": 3.0, "kind": "free"},
             {"bearing_deg": 90.0, "range_m": None, "kind": "unseen"}]

    def errors(level: np.ndarray) -> list[float]:
        rec = record(["O7"])
        rec.analyses = [(n, {"T_level_cam": synth.make_T(level, [0, 0, 0]).tolist(),
                             "range_scan": beams})]
        return measure(rec, ep, plan).values["analysis.range_scan_error"]

    assert errors(synth.R_BODY_OPT) == [pytest.approx(0.0, abs=1e-9), pytest.approx(0.1)]
    # levelled 60 degrees off: the beam ahead ends short of the wall
    pitch = np.array([[0.5, 0, math.sqrt(0.75)], [0, 1, 0], [-math.sqrt(0.75), 0, 0.5]])
    assert errors(pitch @ synth.R_BODY_OPT)[0] == pytest.approx(0.5)
    f.truth = None  # no truth pose: not measured
    rec = record(["O7"], analyses=[(n, {"T_level_cam": np.eye(4).tolist(), "range_scan": beams,
                                        "matches": [{"label": "cup", "object_id": None}]})])
    s = measure(rec, ep, plan, objs=plan.objects)
    assert not {"analysis.range_scan_error", "analysis.label_match"} & set(s.values)


def test_frame_shift_from_the_located_images(world: Any) -> None:
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    pair = {"updated_at": AT[2], "images": 3, "left_out": 1, "samples": [(0.01, 0.2), (0.0, 0.0)]}
    rec = record(["O5"], frames={AT[1]: {"frames": rows(ep, names, Sim(2.0))}}, shifts=[pair])
    rec.jobs = [job(names)]
    s = measure(rec, ep)
    assert s.values["frame.shift#pos_m"] == [pytest.approx(0.02), 0.0]  # world metres
    assert s.values["frame.shift#rot_deg"] == [0.2, 0.0]
    assert s.info["frame_shift"] == [{"updated_at": AT[2], "images": 3, "left_out": 1}]


def test_verdicts_and_overall() -> None:
    t = Targets({"update.readable_latency": {"op": "<=", "value": 2.0},
                 "frame.shift": {"parts": {"pos_m": {"op": "<=", "value": 0.02},
                                           "rot_deg": {"op": "<=", "value": 0.5}}}})
    d = rm.BY_ID["update.readable_latency"]
    assert rm.verdict(d, {d.id: [1.0, 3.0]}, None, t)["status"] == "fail"
    assert rm.verdict(d, {}, None, t)["status"] == "no_samples"
    assert rm.verdict(d, {d.id: [1.0]}, None, Targets({}))["status"] == "no_target"
    info = rm.verdict(d, {d.id: [1.0]}, None, Targets({d.id: {"info": True}}))
    assert info["status"] == "info"
    assert rm.reduce([1, 2, 10], "max") == 10 and rm.reduce([], "share") is None
    shift = rm.BY_ID["frame.shift"]
    v = rm.verdict(shift, {"frame.shift#pos_m": [0.01], "frame.shift#rot_deg": [0.1]}, None, t)
    assert v["status"] == "pass" and v["value"] == {"pos_m": 0.01, "rot_deg": 0.1}
    v = rm.verdict(shift, {"frame.shift#pos_m": [0.03]}, None, t)
    assert v["status"] == "fail" and v["value"]["rot_deg"] is None
    assert rm.verdict(shift, {"frame.shift#pos_m": [0.01]}, None, t)["status"] == "no_samples"
    assert rm.verdict(rm.BY_ID["diag.locate_first_s"], {"diag.locate_first_s": [1.0]}, None,
                      t)["status"] == "info"
    assert rm.verdict(rm.BY_ID["contract.inputs"], {"contract.inputs": [1.0, 0.0]}, None,
                      t)["status"] == "fail"
    na = rm.verdict(d, None, "capability O3", t)
    smp = rm.Samples()
    smp.add("frame.shift#pos_m", 0.01)
    out = rm.overall([(smp, {"update.readable_latency": na,
                             "frame.shift": rm.verdict(shift, smp.values, None, t)})], t)
    assert out["update.readable_latency"]["status"] == "not_measurable"
    assert out["frame.shift"]["value"]["pos_m"] == 0.01
    rule = rm.Params().labels
    assert rule.same("DiningTable", "table") and not rule.same("", "x")


def test_gate_warping_and_other_updates(world: Any) -> None:
    """evaluation.md "Gate parameters": a warping update is one whose poses, as its job answers
    them (those a rejected job would have committed too), slip >= 0.3 m against the truth after
    its first frame; every other update of a passing episode must not end rejected."""
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    by = {f.name: f for f in ep.all_frames()}

    def images(slip: float, state: str = "committed") -> JobObs:
        j = job(names, state=state)
        for i, (inp, n) in enumerate(zip(j.job["inputs"], names, strict=True)):
            T = by[n].truth.copy()
            T[1, 3] += 0.7 + slip * i / (len(names) - 1)  # 0.7: the first frame's own error
            inp["T_map_cam"] = ANCHOR.pose_to_map(T).tolist()
        return j

    one = images(0.6)
    for inp in one.job["inputs"][1:]:
        inp["status"] = "rejected"  # one pose: no slip
    nothing = job(names, state="rejected", inputs=None)
    rec = record(["O9"], frames={AT[1]: {"frames": rows(ep, keyframes(syn))}})
    rec.jobs = [images(0.6, "rejected"), images(0.5), images(0.0), images(0.2, "rejected"), one,
                nothing, images(0.0, "failed"), images(0.6, "fusing"),
                JobObs("x", names, 0.0, error="boom")]  # never answered: no state
    s = measure(rec, ep, passing=("e041",))
    assert s.values["gate.warping_rejected"] == [1.0, 0.0]
    assert s.values["gate.others_accepted"] == [1.0, 0.0, 1.0, 0.0, 1.0]
    assert measure(rec, ep).values["gate.others_accepted"] == s.values["gate.others_accepted"]
    assert "gate.others_accepted" not in measure(rec, ep, passing=("e999",)).values
    rec.frames = {}  # no alignment: neither is measured
    assert not any(k.startswith("gate.") for k in measure(rec, ep).values)
    m = rm.Measure(record(["O9"], frames={AT[1]: {"frames": rows(ep, names)}}, jobs=[job(names)]),
                   ep, None, None, [], Log(), rm.Params())
    assert m.slip(images(0.5)) == pytest.approx(0.5)


def test_scale_error_goes_by_the_maps_scale_source(world: Any) -> None:
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    fr = rows(ep, names, Sim(1.05))
    ids = {"camera_height": "scale.error_camera_height",
           "monocular": "diag.scale_error_monocular"}
    for source in (*ids, None):  # None: the service stated none
        rec = record(["O1"], frames={AT[1]: {"frames": fr, "scale_source": source}},
                     jobs=[job(names)])
        got = {k: v for k, v in measure(rec, ep).values.items() if "scale" in k}
        assert got == ({ids[source]: [pytest.approx(0.05)]} if source else {})


def test_locate_sigmas_and_update_containment(world: Any) -> None:
    ep, syn, _, _ = world
    kf = keyframes(syn)
    by = {f.name: f for f in ep.all_frames()}
    rec = record(["O5"], frames={AT[1]: {"frames": rows(ep, kf)}})
    j = job(kf[:2])
    T = ANCHOR.pose_to_map(by[kf[1]].truth)
    T[0, 3] += 0.2
    refused = job(kf[:2], state="rejected", updated_at=None)  # it committed no pose
    unsure = LocateObs([kf[5]], {"updated_at": AT[1], "frames": [  # it states no sigma
        {"name": kf[5], "status": "located", "T_map_cam": rows(ep, [kf[5]])[0]["T_map_cam"]}]},
        0.1, "plan")
    j.job["inputs"] = [
        {"name": kf[0], "status": "registered", "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1,
         "T_map_cam": ANCHOR.pose_to_map(by[kf[0]].truth).tolist()},
        {"name": kf[1], "status": "registered", "sigma_pos_m": 0.05, "sigma_rot_deg": 1.0,
         "T_map_cam": T.tolist()},
        {"name": kf[2], "status": "rejected", "T_map_cam": None, "sigma_pos_m": None},
        {"name": "unknown", "status": "registered", "T_map_cam": T.tolist(),
         "sigma_pos_m": 0.1, "sigma_rot_deg": 1.0},
        {"name": kf[4], "status": "provisional", "sigma_pos_m": 0.0, "sigma_rot_deg": 0.0,
         "T_map_cam": ANCHOR.pose_to_map(by[kf[4]].truth).tolist()}]
    rec.jobs = [j, refused]
    far = ANCHOR.pose_to_map(by[kf[3]].truth)
    far[0, 3] += 0.3
    lo = LocateObs([kf[2], kf[3]], {"updated_at": AT[1], "frames": [
        {"name": kf[2], "status": "located", "T_map_cam": ANCHOR.pose_to_map(
            by[kf[2]].truth).tolist(), "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5,
         "ambiguity": None, "rivals": []},
        {"name": kf[3], "status": "located", "T_map_cam": far.tolist(), "sigma_pos_m": 0.0,
         "sigma_rot_deg": 0.0, "ambiguity": {"pos_m": 0.3, "rot_deg": 0.0},
         "rivals": [{"pos_m": 0.3, "rot_deg": 0.0, "support": 0.5}]}]}, 0.1, "plan")
    rec.locates = [lo, unsure]
    s = measure(rec, ep)
    # the second frame is 0.2 m off with a 5 cm sigma
    assert s.values["update.sigma_containment"][:2] == [1.0, 0.0]
    assert s.values["locate.sigma_right_median"] == [pytest.approx(0.01)]
    assert s.values["locate.sigma_containment"] == [1.0, 0.0]
    assert s.values["locate.sigma_tightness#pos"] == [pytest.approx(0.0, abs=1e-6)]
    assert s.values["locate.sigma_tightness_bound#pos"] == [pytest.approx(0.0, abs=1e-6)]
    assert s.values["update.sigma_tightness#pos"] == [pytest.approx(0.0, abs=1e-6),
                                                      pytest.approx(4.0)]
    assert s.values["update.sigma_tightness_bound#rot"] == [pytest.approx(0.0, abs=1e-4)] * 2
    assert s.values["locate.ambiguity_flagged"] == [1.0]


def test_monocular_map_exempt_from_lower_tightness_bound(world: Any) -> None:
    ep, syn, _, _ = world
    kf = keyframes(syn)
    by = {f.name: f for f in ep.all_frames()}
    rec = record(["O5"], frames={AT[1]: {"frames": rows(ep, kf[:3])}})
    j = job(kf[:3])
    j.job["inputs"] = [
        {"name": n, "status": "registered", "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1,
         "T_map_cam": ANCHOR.pose_to_map(by[n].truth).tolist()} for n in kf[:3]]
    rec.jobs = [j]
    exact = ANCHOR.pose_to_map(by[kf[3]].truth).tolist()  # error 0: ratio 0, under the 0.3 bound

    def locates(source: str) -> None:
        rec.locates = [LocateObs([kf[3]], {"updated_at": AT[1], "scale_source": source, "frames": [
            {"name": kf[3], "status": "located", "T_map_cam": exact, "sigma_pos_m": 0.65,
             "sigma_rot_deg": 5.0, "ambiguity": None, "rivals": []}]}, 0.1, "plan")]
    tg = Targets({"locate.sigma_tightness_bound": {"parts": {
        "pos": {"op": "between", "value": [0.3, 1.5]},
        "rot": {"op": "between", "value": [0.3, 1.5]}}}})

    def status(source: str) -> tuple[str, Any]:
        locates(source)
        s = measure(rec, ep)
        v = rm.run_metrics(s, {"O5"}, None, tg)
        return v["locate.sigma_tightness_bound"]["status"], v["locate.sigma_tightness_bound"]
    assert status("camera_height")[0] == "fail"
    st, v = status("monocular")
    assert st == "pass" and v["target"]["parts"]["pos"] == {"op": "<=", "value": 1.5}
    assert rm.upper_only({"info": True}) == {"info": True} and rm.upper_only(None) is None
    assert rm.upper_only({"op": "between", "value": [1, 2]}) == {"op": "<=", "value": 2}
    assert rm.upper_only({"op": ">=", "value": 2}) == {"op": ">=", "value": 2}


def test_analysis_label_match(world: Any) -> None:
    """analysis.label_match (evaluation.md): per client label, a match naming an object whose
    centre_m, through T_level_cam and the frame's truth pose, and whose centre_cam_m, through that
    truth pose, are each within 0.10 m of the same truth object of that label in view; a null
    entry, a far centre or a camera centre off are misses; a label of no truth object in view (even
    one elsewhere in the world) is skipped. It needs no alignment."""
    ep, syn, plan, _ = world
    seen = syn.names["r2/start"][0]  # sees the dining table, the mug, the bowl and the apple
    T = next(f for f in ep.all_frames() if f.name == seen).truth
    assert T is not None
    level = synth.make_T(synth.R_BODY_OPT, [0, 0, 0])  # +x the camera's heading
    cup, bowl, apple, sofa = (np.array(c) for c in (
        [2.0, 2.5, 0.85], [2.3, 2.5, 0.83], [2.3, 2.5, 0.86], [6.0, 2.5, 0.4]))

    def obj(oid: int, c: Any, off: float = 0.0, cam_off: float = 0.0) -> dict[str, Any]:
        """An object at world ``c``, its centre_m ``off`` and its centre_cam_m ``cam_off`` away
        along world x."""
        cam, cam_c = (T[:3, :3].T @ (c + [d, 0, 0] - T[:3, 3]) for d in (off, cam_off))
        return {"id": oid, "centre_m": (level[:3, :3] @ cam).tolist(), "size_m": [0.1, 0.1, 0.1],
                "centre_cam_m": cam_c.tolist()}

    body = {"T_level_cam": level.tolist(),
            "objects": [obj(1, cup, 0.05, -0.05), obj(2, apple, off=0.5, cam_off=0.5),
                        obj(3, bowl, cam_off=0.15), obj(4, sofa), obj(5, cup, off=0.15)],
            "matches": [{"label": "cup", "object_id": 1, "score": 0.9},  # right
                        {"label": "Apple", "object_id": 2, "score": 0.9},  # 0.5 m off
                        {"label": "bowl", "object_id": 3, "score": 0.9},  # camera centre off
                        {"label": "mug", "object_id": 5, "score": 0.9},  # centre_m off
                        {"label": "diningtable", "object_id": None, "score": None},  # none
                        {"label": "bowl", "object_id": 9, "score": 0.9},  # an object not given
                        {"label": "sofa", "object_id": 4, "score": 0.9},  # not in view
                        {"label": "unicorn", "object_id": None, "score": None}]}  # no truth
    rec = record(["O7"], analyses=[(seen, body), (seen, {"T_level_cam": level.tolist()})])
    s = measure(rec, ep, objs=plan.objects)
    assert s.values["analysis.label_match"] == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    # a truth position at the object's base is compared with the box's bottom
    at_base = [fp.TruthObject("m", "Mug", cup - [0, 0, 0.05], origin="base")]
    rec.analyses = [(seen, {**body, "objects": [obj(1, cup)], "matches": body["matches"][:1]})]
    assert measure(rec, ep, objs=at_base).values["analysis.label_match"] == [1.0]
    assert rm.placed_error(T, obj(1, cup)["centre_cam_m"], obj(1, cup), at_base[0]) == \
        pytest.approx(0.0, abs=1e-9)


def test_labels_in_view(world: Any) -> None:
    ep, syn, plan, _ = world
    by = {f.name: f for f in ep.all_frames()}
    rule = rm.LabelRule()
    f = by[syn.names["r2/start"][0]]  # at (6, 1) looking along -x, at the dining table
    cam = ep.cameras[f.camera_id]
    assert rm.labels_in_view(f, cam, plan.objects, rule) == ["apple", "bowl", "cup",
                                                              "diningtable"]
    assert rm.labels_in_view(f, cam, plan.objects, rule, plan) == ["apple", "bowl", "cup",
                                                                    "diningtable"]
    assert rm.labels_in_view(f, None, plan.objects, rule) == []
    assert rm.labels_in_view(dataclasses.replace(f, truth=None), cam, plan.objects, rule) == []
    long = [fp.TruthObject("x", "x" * 65, np.array([4.0, 1.0, 0.5]))]  # an invalid label
    assert rm.labels_in_view(f, cam, long, rule) == []
    # the sofa from r1's chain1 frame at (2.4, 1.45): in the image, but behind the x = 4 wall
    g = by[syn.names["r1/chain1"][0]]
    assert rm.labels_in_view(g, cam, plan.objects, rule) == ["sofa"]
    assert rm.labels_in_view(g, cam, plan.objects, rule, plan) == []


def test_pooled_tightness_bound_keeps_the_monocular_exemption() -> None:
    """overall(): a monocular map's samples are judged against the upper bound only, also when
    pooled with other maps' (whose lower bound still holds, reported as lower_bound)."""
    tg = Targets({"locate.sigma_tightness_bound": {"parts": {
        "pos": {"op": "between", "value": [0.3, 1.5]},
        "rot": {"op": "between", "value": [0.3, 1.5]}}}})
    mid = "locate.sigma_tightness_bound"

    def run(ratio: float, mono: bool) -> tuple[rm.Samples, dict[str, Any]]:
        s = rm.Samples()
        for _ in range(3):
            s.add(f"{mid}#pos", ratio)
            s.add(f"{mid}#rot", ratio)
        if mono:
            s.info["locate_monocular"] = True
        return s, rm.run_metrics(s, {"O5"}, None, tg)

    # a monocular map far under the lower bound, beside a map within both bounds
    ov = rm.overall([run(0.05, True), run(0.8, False), run(0.9, False)], tg)[mid]
    assert ov["status"] == "pass" and ov["target"]["parts"]["pos"]["op"] == "<="
    assert ov["lower_bound"]["status"] == "pass" and ov["lower_bound"]["runs"] == 2
    # the other maps' lower bound still fails
    ov = rm.overall([run(0.05, True), run(0.1, False)], tg)[mid]
    assert ov["status"] == "fail" and ov["lower_bound"]["status"] == "fail"
    # monocular maps only: the upper bound alone; none: two-sided, no lower_bound
    ov = rm.overall([run(0.05, True)], tg)[mid]
    assert ov["status"] == "pass" and "lower_bound" not in ov
    ov = rm.overall([run(0.05, False)], tg)[mid]
    assert ov["status"] == "fail" and "lower_bound" not in ov


def test_grid_id_stability(world: Any) -> None:
    ep, _, _, _ = world
    reg = {"id": 1, "area_m2": 4.0, "polygon_m": [[0, 0], [2, 0], [2, 2], [0, 2]],
           "coverage_share": 1.0}
    pas = {"id": 7, "centre_m": [1.0, 2.0], "width_m": 0.9}
    g1 = {"cell_m": 0.05, "regions": [reg], "passages": [pas]}
    g2 = {"cell_m": 0.05, "regions": [{**reg, "id": 2}, {**reg, "id": 3, "area_m2": 9.0}],
          "passages": [pas, {**pas, "id": 8, "centre_m": [5.0, 5.0]}]}
    rec = record(["O6"], grids={1: g1, 2: g2})
    assert measure(rec, ep).values["grid.id_stability"] == [0.0, 1.0]


def test_floor_reference_and_floor_observed_by_rule(world: Any) -> None:
    """grid.floor_height's reference (evaluation.md): when a camera height fixed z = 0, the truth's
    large horizontal plane below that camera at that height, else the lowest one below the cameras
    at most the furniture step below the nearest; grid.floor_observed counts every free floor cell, one free by rule
    (floor_observed 2) a miss."""
    ep, syn, plan, raster = world
    names = syn.names["r1/start"]
    rec = record(["O6"], frames={AT[1]: {"frames": rows(ep, names)}})
    rec.jobs = [job(names)]
    rec.grid = grid(np.ones((10, 20)), (-1.0, -1.45), floor_z_m=0.2)
    by = {f.name: f for f in ep.all_frames()}
    for f in by.values():
        f.height_m = None
    base = measure(rec, ep)  # no heights: the lowest plane below the cameras, the floor (0.0)
    assert base.values["grid.floor_height"] == [pytest.approx(0.2)]
    arm = dataclasses.replace(ep, kind="arm", worktop_z=0.2)
    assert measure(rec, arm).values["grid.floor_height"] == [pytest.approx(0.2)]  # still lowest
    from oh_my_slam.mapping import floor

    assert rm.FURNITURE_STEP_M == floor.FURNITURE_STEP_M  # the evaluator imports no package
    over = dataclasses.replace(arm, floor_z=-2.0)  # a level far below the surface stood on
    assert measure(rec, over).values["grid.floor_height"] == [pytest.approx(0.0)]
    high = dataclasses.replace(ep, floor_z=5.0)  # no plane below the cameras: not measured
    assert "grid.floor_height" not in measure(rec, high).values
    # the camera height that fixed z = 0 is the first frame's by name, 0.5 m above the floor
    first = by[names[0]]
    first.height_m = 0.31  # it stands on the worktop
    assert measure(rec, arm).values["grid.floor_height"] == [pytest.approx(0.0)]
    first.height_m = 0.48  # ... on the floor
    assert measure(rec, arm).values["grid.floor_height"] == [pytest.approx(0.2)]
    first.height_m = 0.31
    # heights not sent, or not used by a monocular map: the rule without one
    assert measure(rec, arm, heights=False).values["grid.floor_height"] == [pytest.approx(0.2)]
    rec.frames[AT[1]]["scale_source"] = "monocular"
    assert measure(rec, arm).values["grid.floor_height"] == [pytest.approx(0.2)]
    rec.frames[AT[1]]["scale_source"] = "camera_height"
    bare = dataclasses.replace(ep, kind="arm", worktop_z=None, floor_z=None)
    assert "grid.floor_height" not in measure(rec, bare).values
    # floor_observed 2 (free by rule: a camera stood there) is no observation of the floor
    rec.jobs = [job(names)]
    fo = np.ones((10, 20), np.uint8)
    rec.grid["layers"]["floor_observed"] = b64(fo)
    seen = measure(rec, ep, plan, raster).values["grid.floor_observed"]
    fo[:, :10] = 2
    rec.grid["layers"]["floor_observed"] = b64(fo)
    by_rule = measure(rec, ep, plan, raster).values["grid.floor_observed"]
    assert len(by_rule) == len(seen) and all(seen) and 0.0 in by_rule


def test_first_locate_and_o3_jobs(world: Any) -> None:
    ep, syn, _, _ = world
    kf = syn.names["r1/start"][0]
    rec = record(["O5", "O3-jobs"], frames={AT[1]: {"frames": rows(ep, [kf])}},
                 idle_locate_s=[0.5, 0.1], first_locate_s=0.5)
    j = job([kf])
    j.eta_queued = 1.9
    rec.jobs = [j]
    s = measure(rec, ep)
    assert s.values["diag.locate_first_s"] == [0.5]
    assert s.values["jobs.eta_accuracy"] == [1.0]  # O3-jobs serves eta_s
    assert rm.missing_for(rm.BY_ID["fusion.intermediate_interval"], {"O3-jobs"}, None) == \
        "capability O3"
    assert rm.missing_for(rm.BY_ID["jobs.eta_accuracy"], {"O3-jobs"}, None) is None


def test_floor_height_goes_through_the_alignment(world: Any) -> None:
    """The floor's map z is compared after the map -> world similarity. Cameras at one height
    along a line leave a 3-D rotation's roll free; the gravity-aligned (yaw) fit does not."""
    ep, syn, _, _ = world
    names = syn.names["r1/start"] + syn.names["r1/chain1"]
    sim = Sim(1.05, 30.0, (1.0, 2.0, 0.3))  # world = 1.05 R map + t
    fr = rows(ep, names, sim)
    for k, r in enumerate(fr):  # registration noise: 2 cm sideways and up together
        T = np.array(r["T_map_cam"])
        T[1, 3] += 0.02 if k % 2 else -0.02
        T[2, 3] += 0.02 if k % 2 else -0.02
        r["T_map_cam"] = T.tolist()
    rec = record(["O6"], frames={AT[1]: {"frames": fr}})
    rec.jobs = [job(names)]
    floor_map = float(sim.to_map([0.0, 0.0, 0.0])[2])  # the true floor in the map frame
    rec.grid = grid(np.ones((4, 4)), (-1.0, -1.0), floor_z_m=floor_map)
    yaw = measure(rec, ep)
    assert yaw.values["grid.floor_height"][0] < 0.02
    assert yaw.info["floor_reference_m"] == 0.0
    full = measure(rec, ep, align_full_rotation=True)
    assert full.values["grid.floor_height"][0] > 0.1  # the roll tips the floor


def test_camera_cells_use_map_poses_and_rows_y(world: Any) -> None:
    """A grid that is free only under the cameras, in a map frame that is not the world's, on a
    non-square grid with a non-zero origin: right only with map-frame poses, rows = y, cols = x
    and origin_m as the corner of cell [0, 0]."""
    ep, syn, _, _ = world
    names = syn.names["r1/start"][:2]
    sim = Sim(1.05, 30.0, (1.0, 2.0, 0.0))
    fr = rows(ep, names, sim)
    for r in fr:  # looking up: no blind ring, only the stand cell is required free
        T = np.array(r["T_map_cam"])
        T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        r["T_map_cam"] = T.tolist()
    origin, cell, shape = (-3.0, -2.5), 0.1, (40, 70)  # rows (y) x cols (x)
    state = np.full(shape, 2, np.uint8)
    for r in fr:
        x, y = r["T_map_cam"][0][3], r["T_map_cam"][1][3]
        state[math.floor((y - origin[1]) / cell), math.floor((x - origin[0]) / cell)] = 1
    rec = record(["O6"], frames={AT[1]: {"frames": fr}})
    rec.grid = grid(state, origin, cell)
    s = measure(rec, ep)
    assert s.values["grid.camera_cells_free"] == [1.0, 1.0]
    assert s.values["diag.camera_stand_free"] == [1.0, 1.0]
    # the same cameras with world poses, or the grid read as rows = x, would miss
    rec.frames = {AT[1]: {"frames": rows(ep, names)}}
    assert measure(rec, ep).values["diag.camera_stand_free"] == [0.0, 0.0]
    rec.frames = {AT[1]: {"frames": fr}}
    rec.grid = grid(np.ascontiguousarray(state.T), (origin[1], origin[0]), cell)
    assert 1.0 not in measure(rec, ep).values.get("diag.camera_stand_free", [])


def test_object_report_rows(world: Any) -> None:
    ep, syn, plan, _ = world
    names = syn.names["r1/start"]
    base = {"state": "confirmed", "region": None, "supported_by": None, "inside_of": None,
            "size_m": [0.1, 0.1, 0.1], "mean_rgb": [1, 2, 3], "detected_as": ["x"]}
    objs = [  # map frame = world - (0.8, 1.45, 0)
        {**base, "id": 1, "label": "orange", "centre_m": [1.2, 1.05, 0.85]},  # at the Mug
        {**base, "id": 2, "label": "sofa", "centre_m": [5.2, 1.05, 0.4],
         "supported_by": {"kind": "surface", "id": 1}},
        {**base, "id": 3, "label": "sofa", "centre_m": [5.25, 1.05, 0.4]},  # a duplicate
        {**base, "id": 4, "label": "lamp", "centre_m": [-5.0, -5.0, 0.4]},
    ]
    rec = record(["O8"], frames={AT[1]: {"frames": rows(ep, names)}},
                 objects={AT[1]: {"objects": objs, "surfaces": [
                     {"id": 1, "height_m": 0.03, "polygon_m": [[0, 0], [1, 0], [1, 1]],
                      "area_m2": 1.0}]}})
    rec.jobs = [job(names)]
    truth = [o for o in plan.objects if o.label in ("Mug", "Sofa", "Apple")]
    truth.append(fp.TruthObject("far", "Vase", np.array([20.0, 20.0, 0.0]),
                                size=np.array([0.1, 0.2, 0.3])))
    rep = measure(rec, ep, objs=truth).info["objects"]
    rows_ = {r["name"]: r for r in rep["truth"]}
    mug = rows_["Mug|1|2"]
    assert mug["matched"]["id"] == 1 and mug["label_agreed"] is False  # nearest, other label
    sofa = rows_["Sofa|2|1"]
    assert sofa["matched"]["id"] == 2 and sofa["label_agreed"] is True
    assert sofa["support_height_error_m"] == pytest.approx(0.03)
    assert rows_["far"]["matched"] is None and rows_["far"]["size_world"] == [0.1, 0.2, 0.3]
    assert {u["id"] for u in rep["unmatched_map"]} == {3, 4}


@pytest.mark.parametrize("origin, err, xy, z_key", [("base", 0.0, 0.0, "bottom_z_error_m"),
                                                    ("centre", 0.1, 0.0, "centre_z_error_m")])
def test_object_origin(world: Any, origin: str, err: float, xy: float, z_key: str) -> None:
    """A truth position at the object's base (MuJoCo body origin of a staged object) is compared
    with the box's centre xy and bottom z; a centre position with the box centre."""
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    obj = {"id": 1, "label": "apple", "centre_m": [0.4, 0.05, 0.8], "size_m": [0.1, 0.1, 0.2],
           "state": "confirmed", "region": None, "supported_by": None, "inside_of": None}
    rec = record(["O8"], frames={AT[1]: {"frames": rows(ep, names)}},
                 objects={AT[1]: {"objects": [obj]}})
    rec.jobs = [job(names)]  # map = world - (0.8, 1.45, 0)
    truth = [fp.TruthObject("apple_1", "apple", np.array([1.2, 1.5, 0.7]), origin=origin)]
    s = measure(rec, ep, objs=truth)
    assert s.values["objects.centre_error"] == [pytest.approx(err)]
    row = s.info["objects"]["truth"][0]
    assert row["origin"] == origin and row["centre_error_m"] == pytest.approx(err)
    assert row["xy_error_m"] == pytest.approx(xy) and row[z_key] == pytest.approx(err)


def test_sweeps_split_by_stand_and_flat(world: Any) -> None:
    ep, syn, _, _ = world
    names = syn.names["r1/start"] + syn.names["r1/chain1"]
    rec = record(["O1"], frames={AT[1]: {"frames": rows(ep, names)}})
    rec.jobs = [job(names)]
    # start frames 0.4 m apart: one frame per stand, no sweep
    s = measure(rec, ep, sweep_prefixes=("start",))
    assert s.info["sweeps"] == [] and "diag.sweep_yaw_error_deg" not in s.values
    # chain frames as one stand that never turns: errors, but no span ratio
    s = measure(rec, ep, sweep_prefixes=("chain",), sweep_stand_m=5.0)
    assert s.values["diag.sweep_yaw_error_deg"] == [pytest.approx(0.0, abs=1e-6)] * 5
    assert s.info["sweeps"][0]["ratio"] is None and "diag.sweep_yaw_span_ratio" not in s.values


def test_sweep_span_over_count(world: Any) -> None:
    """A registration that over-turns a sweep by 10 % shows as a span ratio of 1.1."""
    ep, syn, _, _ = world
    names = syn.names["r1/scan1"] + syn.names["r1/start"][:1]
    fr = rows(ep, names)
    for r in fr[:4]:
        T = np.array(r["T_map_cam"])
        yaw = math.atan2(T[1, 2], T[0, 2])
        T[:3, :3] = synth.rot_z(0.1 * yaw) @ T[:3, :3]
        r["T_map_cam"] = T.tolist()
    rec = record(["O1"], frames={AT[1]: {"frames": fr}})
    rec.jobs = [job(names)]
    s = measure(rec, ep, sweep_prefixes=("scan",))
    assert s.values["diag.sweep_yaw_span_ratio"] == [pytest.approx(1.1, abs=0.02)]


def spread_keyframes(ep: Episode, syn: synth.Synth) -> list[str]:
    """The keyframes, every other one moved 1 m across the synthetic line (y), so that their
    horizontal positions span all four directions of scale.error_by_direction."""
    names = keyframes(syn)
    by = {f.name: f for f in ep.all_frames()}
    for n in names[1::2]:
        by[n].truth[1, 3] += 1.0  # type: ignore[index]
    return names


def test_scale_by_direction(world: Any) -> None:
    """scale.error_by_direction: the keyframes' map positions against the truth along
    four horizontal directions, over 3 x the stated sigma; a map stretched 5 % along one axis
    fails at a 1 % sigma and passes at a 5 % one."""
    ep, syn, _, _ = world
    names = spread_keyframes(ep, syn)
    fr = rows(ep, names)
    rec = record(["O6"], frames={AT[1]: {"frames": fr, "scale_sigma_rel": 0.01}})
    rec.jobs = [job(names)]
    assert measure(rec, ep).values["scale.error_by_direction#within"][0] < 0.2
    stretched = [dict(r) for r in fr]
    for r in stretched:
        T = np.array(r["T_map_cam"])
        T[0, 3] *= 1.05
        r["T_map_cam"] = T.tolist()
    rec.frames = {AT[1]: {"frames": stretched, "scale_sigma_rel": 0.01}}
    worst = measure(rec, ep).values["scale.error_by_direction#within"][0]
    rec.frames = {AT[1]: {"frames": stretched, "scale_sigma_rel": 0.05}}
    assert worst > 1.0 >= measure(rec, ep).values["scale.error_by_direction#within"][0]
    # a stated sigma of 0 allows no error at all
    rec.frames = {AT[1]: {"frames": stretched, "scale_sigma_rel": 0.0}}
    s = measure(rec, ep)
    assert s.values["scale.error_by_direction#within"] == [math.inf]
    assert len(s.info["scale_by_direction"]) == 4  # every one of the four directions
    # without a stated sigma or two keyframes: no sample
    rec.frames = {AT[1]: {"frames": fr}}
    assert "scale.error_by_direction#within" not in measure(rec, ep).values
    rec.frames[AT[2]] = {"frames": fr[:1], "scale_sigma_rel": 0.01}
    assert "scale.error_by_direction#within" not in measure(rec, ep).values


def test_scale_by_direction_on_a_line_and_floor(world: Any) -> None:
    """Keyframes along a line cannot measure all four directions: no sample, the reason in the
    info (a reduced one-direction result is never judged); when a camera height fixed z = 0 the
    floor_z_m offset from 0 counts beside the four directions."""
    ep, syn, _, _ = world
    names = spread_keyframes(ep, syn)
    fr = rows(ep, names)
    rec = record(["O6"], frames={AT[1]: {"frames": fr, "scale_sigma_rel": 0.5}})
    rec.jobs = [job(names)]
    rec.grid = grid(np.ones((4, 4)), (-1.0, -1.0), floor_z_m=0.04)
    for f in ep.all_frames():
        f.height_m = None
    assert len(measure(rec, ep).info["scale_by_direction"]) == 4  # the four directions
    for f in ep.all_frames():
        f.height_m = 1.0
    s = measure(rec, ep)
    assert len(s.info["scale_by_direction"]) == 5  # and the floor
    assert s.values["scale.error_by_direction#within"][0] == pytest.approx(2.0)  # 0.04 m / 0.02 m
    line = [dict(r) for r in fr]
    for r in line:  # every keyframe on the map's x axis
        T = np.array(r["T_map_cam"])
        T[1, 3] = 0.0
        r["T_map_cam"] = T.tolist()
    rec.frames = {AT[1]: {"frames": line, "scale_sigma_rel": 0.5}}
    s = measure(rec, ep)
    assert "scale.error_by_direction#within" not in s.values
    assert "scale.error_by_direction#error" not in s.values
    assert "along a line" in s.info["scale_by_direction"]


def test_false_obstacles_are_those_a_camera_sees(world: Any) -> None:
    """grid.floor_false_obstacles: occupied cells and low floor-standing objects on open floor,
    inside some keyframe camera's view."""
    ep, syn, plan, raster = world
    names = syn.names["r1/start"]
    rec = record(["O6", "O8"], frames={AT[1]: {"frames": rows(ep, names)}}, jobs=[job(names)])
    rec.grid = grid(np.full((20, 40), 1), (-1.0, -1.45), 0.1)

    def count() -> float:
        return measure(rec, ep, plan, raster).values["grid.floor_false_obstacles"][0]

    low = {"size_m": [0.1, 0.1, 0.04], "label": "rug", "id": 1, "supported_by": None}
    ahead = [1.0, 0.0, 0.02]  # world (1.8, 1.45), in front of the first camera
    rec.objects = {AT[1]: {"objects": [
        {**low, "centre_m": ahead}, {**low, "centre_m": ahead, "state": "struck"},
        {**low, "centre_m": [1.0, 0.0, 0.5]},  # on something
        {**low, "centre_m": [-0.7, 0.0, 0.02]},  # behind every camera
        {**low, "centre_m": ahead, "size_m": [0.1, 0.1, 0.5]}]}}
    assert count() == 1
    rec.objects = {}
    assert count() == 0
    rec.grid = grid(np.full((20, 40), 2), (-1.0, -1.45), 0.1)
    assert count() > 0
    rec.frames[AT[1]]["frames"] = rows(ep, names, cam="unknown")  # no intrinsics: no view
    assert count() == 0


# A robot on a worktop 0.3 m above the room floor; the top spans world x 0.3..2.3, y 0.95..1.95
# around the start cameras (world x 0.8..2.0, y 1.45, looking along +x).
TOP = np.array([[0.3, 0.95], [2.3, 1.95]])


def drop_world(ep: Episode, **kw: Any) -> Episode:
    return dataclasses.replace(ep, **{"placement": "worktop", "floor_z": -0.3, "worktop_z": 0.0,
                                      "worktop_bounds": TOP, **kw})


def drop_grid(cell: float = 0.1, fo_over: int = 3, state_over: int = 2) -> dict[str, Any]:
    """A grid in ANCHOR's map frame: the drop cells (centre past the top's edge) as asked, the
    rest free floor."""
    origin, shape = (-3.0, -3.0), (60, 80)
    cx = origin[0] + (np.arange(shape[1]) + 0.5) * cell
    cy = origin[1] + (np.arange(shape[0]) + 0.5) * cell
    gx, gy = np.meshgrid(cx, cy)
    W = np.array([ANCHOR.to_world([x, y, 0.0])[:2] for x, y in zip(gx.ravel(), gy.ravel(),
                                                                   strict=True)])
    over = (rm.rect_signed_distance(W, TOP) > 0).reshape(shape)
    state = np.where(over, state_over, 1).astype(np.uint8)
    g = grid(state, origin, cell)
    g["layers"]["floor_observed"] = b64(np.where(over, fo_over, 1).astype(np.uint8))
    return g


def tilted(fr: list[dict[str, Any]], deg: float) -> list[dict[str, Any]]:
    """The map poses pitched down by ``deg`` (a near blind disc that reaches past the top)."""
    a = math.radians(deg)
    pitch = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    for r in fr:
        T = np.array(r["T_map_cam"])
        T[:3, :3] = T[:3, :3] @ pitch
        r["T_map_cam"] = T.tolist()
    return fr


def test_rect_signed_distance() -> None:
    P = np.array([[0.8, 1.45], [3.3, 1.45], [3.3, 2.95], [2.2, 1.45]])
    assert rm.rect_signed_distance(P, TOP) == pytest.approx([-0.5, 1.0, math.sqrt(2), -0.1])


def test_drops_marked_and_free_by_rule(world: Any) -> None:
    ep, syn, plan, raster = world
    names = syn.names["r1/start"]
    fr = rows(ep, names)
    rec = record(["O6"], frames={AT[1]: {"frames": fr}})
    rec.jobs = [job(names)]
    rec.grid = drop_grid()
    dep = drop_world(ep)
    s = measure(rec, dep)
    marked = s.values["grid.drops#marked"]
    assert marked and all(marked)
    assert "grid.drops#free_by_rule" not in s.values  # no footprint grid read
    # a drop cell left free is a miss; cells the cameras cannot see are not judged
    rec.grid = drop_grid(state_over=1, fo_over=0)
    s = measure(rec, dep)
    assert len(s.values["grid.drops#marked"]) == len(marked)
    assert not any(s.values["grid.drops#marked"])
    # the hidden strip: a camera on the top never sees the floor just past its edge
    far = drop_world(ep, worktop_bounds=np.array([[0.3, -5.0], [5.0, 8.0]]))
    assert "grid.drops#marked" not in measure(rec, far).values
    # the footprint grid: free-by-rule cells over the drop counted
    rec.grid = drop_grid()
    rec.grid_footprint = drop_grid(fo_over=2, state_over=1)
    n_over = int((layer_fo(rec.grid_footprint) == 2).sum())
    s = measure(rec, dep)
    assert 0 < s.values["grid.drops#free_by_rule"][0] < n_over  # the edge band is not judged
    rec.grid_footprint = drop_grid()
    assert measure(rec, dep).values["grid.drops#free_by_rule"] == [0.0]
    # with a floor plan, only floor-plan floor counts
    with_plan = measure(rec, dep, plan, raster)
    assert 0 < len(with_plan.values["grid.drops#marked"]) < len(marked)
    # with a floor plan, floor seen through a wall is not observed (evaluation.md, Truth drops)
    walled = fp.FloorPlan(walls=[(np.array([3.5, -10.0]), np.array([3.5, 10.0]))])
    n_walled = len(measure(rec, dep, walled).values.get("grid.drops#marked", []))
    assert 0 < n_walled < len(marked)
    assert len(measure(rec, dep, fp.FloorPlan()).values["grid.drops#marked"]) == len(marked)
    # no truth drop: a floor robot, a top within the floor band, no extent
    for other in (dataclasses.replace(dep, placement="p1"),
                  dataclasses.replace(dep, worktop_z=-0.27),
                  dataclasses.replace(dep, worktop_bounds=None)):
        assert "grid.drops#marked" not in measure(rec, other).values
    # bounds the hello block cannot vouch for: grid.drops not measured, with the reason
    for issue, ep2 in (("worktop.bounds absent", dataclasses.replace(dep, worktop_bounds=None)),
                       ("outside", dataclasses.replace(dep, worktop_issue="centroid outside"))):
        s = measure(rec, ep2)
        assert "grid.drops#marked" not in s.values and issue in s.missing["grid.drops"]
        m = rm.run_metrics(s, {"O6"}, None, Targets({}))
        assert m["grid.drops"]["status"] == "not_measurable"
        assert issue in m["grid.drops"]["missing"]
    assert "grid.drops" not in measure(rec, dataclasses.replace(dep, placement="p1")).missing
    # keyframes that observe nothing: an unknown camera, a camera below the top
    unknown = rows(ep, names, cam="unknown")
    rec.frames = {AT[1]: {"frames": unknown}}
    assert "grid.drops#marked" not in measure(rec, dep).values
    rec.frames = {AT[1]: {"frames": fr}}
    assert "grid.drops#marked" not in measure(rec, drop_world(ep, worktop_z=0.6,
                                                              floor_z=0.0)).values


def test_wall_between() -> None:
    plan = fp.FloorPlan(walls=[(np.array([1.0, -1.0]), np.array([1.0, 1.0]))])
    P = np.array([[2.0, 0.0], [0.5, 0.0], [2.0, 5.0], [1.0, 0.0], [-2.0, 0.0]])
    assert fp.wall_between(plan, np.array([0.0, 0.0]), P).tolist() == \
        [True, False, False, False, False]
    assert not fp.wall_between(plan, np.array([0.0, 2.0]), np.array([[0.0, -2.0]])).any()


def layer_fo(g: dict[str, Any]) -> np.ndarray:
    return rm.layer(g, "floor_observed")


def test_camera_cells_exclude_truth_drops(world: Any) -> None:
    """The near blind disc of a camera at the top's edge reaches over the drop: those cells,
    occupied, are left out on a worktop episode, and fail it without the truth drop."""
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    fr = tilted(rows(ep, names), -10.0)
    rec = record(["O6"], frames={AT[1]: {"frames": fr}})
    rec.jobs = [job(names)]
    rec.grid = drop_grid()
    assert all(measure(rec, drop_world(ep)).values["grid.camera_cells_free"])
    plain = dataclasses.replace(drop_world(ep), worktop_bounds=None)
    assert not all(measure(rec, plain).values["grid.camera_cells_free"])


def test_canonical_name_order(world: Any) -> None:
    """The order of names: digit runs compare as numbers, before any other character; names
    alike so go by their characters."""
    want = ["2a", "10a", "f2", "f02x", "f10", "fa", "g1"]
    assert sorted(reversed(want), key=rm.natural_key) == want
    assert sorted(["f2", "f02"], key=rm.natural_key) == ["f02", "f2"]
    ep, _, _, _ = world  # a first commit that holds no frame of the episode fixes no floor
    rec = record(["O1"], frames={AT[1]: {"frames": [{"name": "ghost"}]}})
    assert rm.Measure(rec, ep, None, None, [], Log(), rm.Params()).floor_camera() is None


def test_grid_ids_are_judged_where_the_geometry_stays() -> None:
    region = {"id": 1, "area_m2": 1.0, "polygon_m": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    door = {"id": 2, "centre_m": [2.0, 0.0], "width_m": 0.9}
    a = {"cell_m": 0.05, "regions": [region], "passages": [door]}
    assert rm.grid_id_matches(a, a) == [True, True]
    assert rm.grid_id_matches(a, {**a, "regions": [{**region, "id": 5}],
                                  "passages": [{**door, "id": 6}]}) == [False, False]
    assert rm.grid_id_matches(a, {**a, "regions": [{**region, "area_m2": 2.0}],
                                  "passages": [{**door, "width_m": 1.5}]}) == []
