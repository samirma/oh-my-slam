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


def rows(ep: Episode, names: list[str], sim: Sim = ANCHOR, cam: str = "cam0",
         state: str = "fused") -> list[dict[str, Any]]:
    by = {f.name: f for f in ep.all_frames()}
    return [{"name": n, "camera_id": cam, "T_map_cam": sim.pose_to_map(by[n].truth).tolist(),
             "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1, "pose_state": state} for n in names]


def unplaced(ep: Episode, names: list[str], **kw: Any) -> list[dict[str, Any]]:
    """``rows`` of keyframes whose pose in the map is not known (rpl_keyframes.Ledger)."""
    return [{k: v for k, v in r.items() if k != "T_map_cam"} for r in rows(ep, names, **kw)]


def job(names: list[str], **kw: Any) -> JobObs:
    j = JobObs("r1/start", names, 0.0, t_posted=0.1, t_readable=0.5, t_end=2.0)
    j.job = {"state": "committed", "updated_at": AT[1],
             "inputs": [{"name": n, "status": "registered", "reason": None} for n in names],
             "quality": None, **kw}
    return j


def record(caps: list[str], **kw: Any) -> Record:
    return Record("e041", "metric", "m", caps, **kw)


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
    assert "scale.error_metric" not in s.values
    assert rm.alignment(rec, {f.name: f for f in ep.all_frames()}, 0.5) is None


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
    ins = [{"name": "a", "status": "registered"}, {"name": "b", "status": "kept_at_prior"},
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
    T = np.array(rows(ep, names[:1])[0]["T_map_cam"])
    T[:3, 3] = [-5.0, 0.0, 0.5]
    T[:3, :3] = synth.rot_z(math.pi) @ synth.R_BODY_OPT  # outside, facing away
    rec.analyses = [("a", T.tolist(), {"frame": "gravity_camera", "range_scan": []}),
                    ("b", T.tolist(), {"frame": "map", "range_scan": [
                        {"bearing_deg": 180.0, "range_m": 1.0, "kind": "obstacle"}]})]
    s = measure(rec, ep, plan, objs=loose)
    assert s.values["objects.centre_error"] == [pytest.approx(0.0, abs=1e-9)]
    assert "objects.relations" not in s.values and "analysis.range_scan_error" not in s.values


def test_locate_in_a_state_no_job_reported(world: Any) -> None:
    ep, syn, _, _ = world
    n = syn.names["r1/loc"][0]
    lo = LocateObs([n], {"updated_at": AT[9], "frames": [
        {"name": n, "status": "rejected", "reason": "no_overlap", "ambiguity": None}]},
        0.1, "plan")
    rec = record(["O5"], locates=[lo])
    s = measure(rec, ep)
    assert "locate.recall" not in s.values
    assert s.info["locate_tolerance_m"] == 0.02


def test_a_keyframe_without_a_known_pose_still_counts(world: Any) -> None:
    """evaluation.md "Camera poses": a keyframe that may have moved and was not located has no
    pose, but the map holds it: locate.recall and the map's size count it."""
    ep, syn, _, _ = world
    n, kf = syn.names["r1/start"][1], syn.names["r1/start"][0]
    by = {f.name: f for f in ep.all_frames()}
    by[n].truth[:3, 3] = by[kf].truth[:3, 3]  # type: ignore[index]
    lo = LocateObs([n], {"updated_at": AT[1], "frames": [
        {"name": n, "status": "rejected", "reason": "no_overlap", "ambiguity": None}]},
        0.1, "plan")
    rec = record(["O5"], locates=[lo], frames={AT[1]: {"frames": [], "unplaced": unplaced(ep, [kf])}})
    assert measure(rec, ep).values["locate.recall"] == [0.0]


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


def test_gate_warping_and_clean_updates(world: Any) -> None:
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    by = {f.name: f for f in ep.all_frames()}

    def priors(slip: float, sigma: float | None = 0.05) -> dict[str, dict[str, Any]]:
        out = {}
        for i, n in enumerate(names):
            T = by[n].truth.copy()
            T[0, 3] += slip * i / (len(names) - 1)
            out[n] = {"trust": "metric", "T_map_cam": T.tolist()}
            if sigma is not None:
                out[n]["sigma_pos_m"] = sigma
        return out

    warping = job(names, state="rejected")
    warping.priors = priors(0.5)
    warped_ok = job(names)
    warped_ok.priors = priors(0.4)
    clean = job(names)
    clean.priors = priors(0.0)
    loose = job(names)  # slips beyond its sigmas, but less than the warping slip
    loose.priors = priors(0.2, None)
    loose.priors[names[-1]]["sigma_pos_m"] = 0.01
    queued = job(names, state="queued")
    rec = record(["O9"])
    rec.jobs = [warping, warped_ok, clean, loose, queued, job(names)]
    s = measure(rec, ep, passing=("e041",))
    assert s.values["gate.warping_rejected"] == [1.0, 0.0]
    assert s.values["gate.others_accepted"] == [1.0, 1.0]  # clean, and the one without priors
    assert "gate.others_accepted" not in measure(rec, ep, passing=("e999",)).values


def test_gate_warping_by_the_images_geometry(world: Any) -> None:
    """A warping update is also one whose images' geometry slips >= 0.3 m after its first
    frame: its inputs' image-confirmed poses (those a rejected job would have committed) in the
    world against the truth, with or without priors."""
    ep, syn, _, _ = world
    kf = keyframes(syn)
    names = syn.names["r1/start"]
    by = {f.name: f for f in ep.all_frames()}

    def images(slip: float, state: str = "committed") -> JobObs:
        j = job(names, state=state)
        for i, (inp, n) in enumerate(zip(j.job["inputs"], names, strict=True)):
            T = by[n].truth.copy()
            T[1, 3] += slip * i / (len(names) - 1)
            inp["T_map_cam"] = ANCHOR.pose_to_map(T).tolist()
        return j

    kept = images(0.0)
    kept.job["inputs"][0]["status"] = "kept_at_prior"  # not image-confirmed: left out
    one = images(0.6)
    for inp in one.job["inputs"][1:]:
        inp["status"] = "rejected"  # one image pose: no slip known
    rec = record(["O9"], frames={AT[1]: {"frames": rows(ep, kf)}})
    rec.jobs = [images(0.6, "rejected"), images(0.5), images(0.0), kept, one]
    s = measure(rec, ep, passing=("e041",))
    assert s.values["gate.warping_rejected"] == [1.0, 0.0]
    assert s.values["gate.others_accepted"] == [1.0, 1.0, 1.0]
    m = rm.Measure(rec, ep, None, None, [], Log(), rm.Params())
    assert m.image_slip(images(0.5)) == pytest.approx(0.5)
    m.al = None
    assert m.image_slip(images(0.5)) is None


def test_locate_sigmas_and_update_containment(world: Any) -> None:
    ep, syn, _, _ = world
    kf = keyframes(syn)
    by = {f.name: f for f in ep.all_frames()}
    rec = record(["O5"], frames={AT[1]: {"frames": rows(ep, kf)}})
    j = job(kf[:2])
    T = ANCHOR.pose_to_map(by[kf[1]].truth)
    T[0, 3] += 0.2
    j.job["inputs"] = [
        {"name": kf[0], "status": "registered", "sigma_pos_m": 0.01, "sigma_rot_deg": 0.1,
         "T_map_cam": ANCHOR.pose_to_map(by[kf[0]].truth).tolist()},
        {"name": kf[1], "status": "kept_at_prior", "sigma_pos_m": 0.05, "sigma_rot_deg": 1.0,
         "T_map_cam": T.tolist()},
        {"name": kf[2], "status": "rejected", "T_map_cam": None, "sigma_pos_m": None},
        {"name": "unknown", "status": "registered", "T_map_cam": T.tolist(),
         "sigma_pos_m": 0.1, "sigma_rot_deg": 1.0}]
    rec.jobs = [j]
    far = ANCHOR.pose_to_map(by[kf[3]].truth)
    far[0, 3] += 0.3
    lo = LocateObs([kf[2], kf[3]], {"updated_at": AT[1], "frames": [
        {"name": kf[2], "status": "located", "T_map_cam": ANCHOR.pose_to_map(
            by[kf[2]].truth).tolist(), "sigma_pos_m": 0.01, "sigma_rot_deg": 0.5,
         "ambiguity": None, "rivals": []},
        {"name": kf[3], "status": "located", "T_map_cam": far.tolist(), "sigma_pos_m": 0.0,
         "sigma_rot_deg": 0.0, "ambiguity": {"pos_m": 0.3, "rot_deg": 0.0},
         "rivals": [{"pos_m": 0.3, "rot_deg": 0.0, "support": 0.5}]}]}, 0.1, "plan")
    rec.locates = [lo]
    s = measure(rec, ep)
    # registered only (the kept frame, 0.2 m off with 5 cm sigmas, is in the kept metric)
    assert s.values["update.sigma_containment"] == [1.0]
    assert s.values["update.sigma_containment_kept"] == [0.0]
    assert s.values["locate.sigma_right_median"] == [pytest.approx(0.01)]
    assert s.values["locate.sigma_containment"] == [1.0, 0.0]
    assert s.values["locate.sigma_tightness#pos"] == [pytest.approx(0.0, abs=1e-6)]
    assert s.values["locate.sigma_tightness_bound#pos"] == [pytest.approx(0.0, abs=1e-6)]
    assert s.values["update.sigma_tightness#pos"] == [pytest.approx(0.0, abs=1e-6)]
    assert s.values["update.sigma_tightness_bound#rot"] == [pytest.approx(0.0, abs=1e-4)]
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
        v = rm.run_metrics(s, {"O5"}, None, "metric", "e", rm.Params(), tg)
        return v["locate.sigma_tightness_bound"]["status"], v["locate.sigma_tightness_bound"]
    assert status("priors")[0] == "fail"
    st, v = status("monocular")
    assert st == "pass" and v["target"]["parts"]["pos"] == {"op": "<=", "value": 1.5}
    assert rm.upper_only({"info": True}) == {"info": True} and rm.upper_only(None) is None
    assert rm.upper_only({"op": "between", "value": [1, 2]}) == {"op": "<=", "value": 2}
    assert rm.upper_only({"op": ">=", "value": 2}) == {"op": ">=", "value": 2}


def test_analysis_label_match(world: Any) -> None:
    """analysis.label_match: per client label, a match naming an object whose centre_m is within
    0.10 m of the truth object of that label in the frame's view, and whose centre_cam_m, through
    the pose sent, is within 0.10 m of that truth object's centre (evaluation.md: consistent with
    it), not merely of centre_m; a null entry, a far centre or a camera centre off are misses;
    a label of no truth object in view (even one elsewhere in the world) and an unknown frame are
    skipped."""
    ep, syn, plan, _ = world
    names = syn.names["r1/start"]
    rec = record(["O7"], frames={AT[1]: {"frames": rows(ep, names)}})
    rec.jobs = [job(names)]
    seen = syn.names["r2/start"][0]  # sees the dining table, the mug, the bowl and the apple
    T = np.array(rows(ep, [seen])[0]["T_map_cam"])
    cup = ANCHOR.to_map([2.0, 2.5, 0.85])
    bowl = ANCHOR.to_map([2.3, 2.5, 0.83])
    apple = ANCHOR.to_map([2.3, 2.5, 0.86])
    sofa = ANCHOR.to_map([6.0, 2.5, 0.4])  # out of view

    def obj(oid: int, c: Any, cam_off: float = 0.0) -> dict[str, Any]:
        cam = (np.linalg.inv(T) @ np.append(np.asarray(c) + [cam_off, 0, 0], 1.0))[:3]
        return {"id": oid, "centre_m": list(c), "size_m": [0.1, 0.1, 0.1],
                "centre_cam_m": cam.tolist()}

    body = {"frame": "map", "objects": [obj(1, cup), obj(2, apple + [0.5, 0, 0]),
                                        obj(3, bowl, cam_off=0.3), obj(4, sofa)],
            "matches": [{"label": "cup", "object_id": 1, "score": 0.9},  # right
                        {"label": "Apple", "object_id": 2, "score": 0.9},  # 0.5 m off
                        {"label": "bowl", "object_id": 3, "score": 0.9},  # camera centre off
                        {"label": "diningtable", "object_id": None, "score": None},  # none
                        {"label": "sofa", "object_id": 4, "score": 0.9},  # not in view
                        {"label": "unicorn", "object_id": None, "score": None}]}  # no truth
    # centre_m 0.08 m off the truth either way: through the pose, centre_cam_m 0.16 m off the
    # truth but 0.08 m from centre_m is a miss; 0.05 m off the truth but 0.13 m from centre_m
    # is a match
    near = {"frame": "map",
            "objects": [obj(5, cup + [0.08, 0, 0], cam_off=0.08),
                        obj(6, bowl + [0.08, 0, 0], cam_off=-0.13)],
            "matches": [{"label": "cup", "object_id": 5, "score": 0.9},
                        {"label": "bowl", "object_id": 6, "score": 0.9}]}
    rec.analyses = [(seen, T.tolist(), body), (seen, T.tolist(), {**body, "frame": "camera"}),
                    (seen, T.tolist(), {"frame": "map", "range_scan": []}),
                    ("unknown", T.tolist(), body), (seen, T.tolist(), near)]
    s = measure(rec, ep, objs=plan.objects)
    assert s.values["analysis.label_match"] == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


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
        return s, rm.run_metrics(s, {"O5"}, None, "none", "e", rm.Params(), tg)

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


def test_other_updates_accepted(world: Any) -> None:
    ep, syn, _, _ = world
    names = syn.names["r1/start"]
    failed = JobObs("x", names, 0.0, error="boom")  # never answered: no state
    rec = record(["O9"])
    rec.jobs = [job(names), job(names, state="rejected"), failed]
    assert measure(rec, ep).values["gate.others_accepted"] == [1.0, 0.0]
    assert "gate.others_accepted" not in measure(rec, ep, passing=("e999",)).values
    assert measure(rec, ep, passing=("e041",)).values["gate.others_accepted"] == [1.0, 0.0]


def test_floor_reference_and_floor_observed_by_rule(world: Any) -> None:
    """grid.floor_height's reference (evaluation.md): the truth's large horizontal plane nearest
    the priors' origin height, else the lowest one below the cameras at most the furniture step
    below the nearest; grid.floor_observed counts every free floor cell, one free by rule
    (floor_observed 2) a miss."""
    ep, syn, plan, raster = world
    names = syn.names["r1/start"]
    rec = record(["O6"], frames={AT[1]: {"frames": rows(ep, names)}})
    rec.jobs = [job(names)]
    rec.grid = grid(np.ones((10, 20)), (-1.0, -1.45), floor_z_m=0.2)
    base = measure(rec, ep)  # no priors: the lowest plane below the cameras, the floor (0.0)
    assert base.values["grid.floor_height"] == [pytest.approx(0.2)]
    arm = dataclasses.replace(ep, kind="arm", worktop_z=0.2)
    assert measure(rec, arm).values["grid.floor_height"] == [pytest.approx(0.2)]  # still lowest
    from oh_my_slam.mapping import anchored

    assert rm.FURNITURE_STEP_M == anchored.FURNITURE_STEP_M  # the evaluator imports no package
    over = dataclasses.replace(arm, floor_z=-2.0)  # a level far below the surface stood on
    assert measure(rec, over).values["grid.floor_height"] == [pytest.approx(0.0)]
    high = dataclasses.replace(ep, floor_z=5.0)  # no plane below the cameras: not measured
    assert "grid.floor_height" not in measure(rec, high).values
    by = {f.name: f for f in ep.all_frames()}

    def priors(origin_z: float) -> dict[str, dict[str, Any]]:
        """Priors in a frame whose origin is ``origin_z`` above the world's."""
        out = {}
        for n in names:
            T = np.array(by[n].truth)
            T[2, 3] -= origin_z
            out[n] = {"trust": "metric", "T_map_cam": T.tolist()}
        return out

    rec.jobs = [job(names[:1]), job(names)]  # the first job sent no prior
    rec.jobs[1].priors = priors(0.19)  # an arm's base link on the worktop: the worktop
    assert measure(rec, arm).values["grid.floor_height"] == [pytest.approx(0.0)]
    rec.jobs[1].priors = priors(0.05)  # a base's origin on the floor: the floor
    assert measure(rec, arm).values["grid.floor_height"] == [pytest.approx(0.2)]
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
    """scale.error_by_direction: the confirmed keyframes' map positions against the truth along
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
    # without a stated sigma or two keyframes: no sample; kept frames are no evidence
    rec.frames = {AT[1]: {"frames": fr}}
    assert "scale.error_by_direction#within" not in measure(rec, ep).values
    kept = [{**r, "pose_state": "kept_at_prior"} for r in fr[1:]]
    rec.frames = {AT[1]: {"frames": [fr[0], *kept], "scale_sigma_rel": 0.01}}
    assert "scale.error_by_direction#within" not in measure(rec, ep).values


def test_scale_by_direction_on_a_line_and_floor(world: Any) -> None:
    """Keyframes along a line cannot measure all four directions: no sample, the reason in the
    info (a reduced one-direction result is never judged); with camera heights and no priors
    the floor_z_m offset from 0 counts beside the four directions."""
    ep, syn, _, _ = world
    names = spread_keyframes(ep, syn)
    fr = rows(ep, names)
    rec = Record("e041", "none", "m", ["O6"], frames={AT[1]: {"frames": fr,
                                                          "scale_sigma_rel": 0.5}})
    rec.jobs = [job(names)]
    rec.sent = names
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


def test_unconfirmed_occupancy(world: Any) -> None:
    """grid.unconfirmed_occupancy: occupied open-floor cells seen only by kept_at_prior frames
    count; the same cells seen by a confirmed frame do not."""
    ep, syn, plan, raster = world
    names = syn.names["r1/start"]
    rec = record(["O6"], frames={AT[1]: {"frames": rows(ep, names, state="kept_at_prior")}})
    rec.jobs = [job(names)]
    rec.grid = grid(np.full((20, 40), 2), (-1.0, -1.45), 0.1)
    kept = measure(rec, ep, plan, raster).values["grid.unconfirmed_occupancy"][0]
    rec.frames = {AT[1]: {"frames": rows(ep, names)}}
    assert kept > 0 == measure(rec, ep, plan, raster).values["grid.unconfirmed_occupancy"][0]
    # kept only for too_close with a metric prior: confirmed here (api.md §4); not in a run
    # without metric priors
    rec.frames = {AT[1]: {"frames": rows(ep, names, state="kept_at_prior")}}
    rec.jobs = [job(names)]
    rec.jobs[0].job["inputs"] = [{"name": n, "status": "kept_at_prior", "reason": "too_close"}
                                 for n in names]
    assert measure(rec, ep, plan, raster).values["grid.unconfirmed_occupancy"][0] == 0
    # too_close with detail conflict_unsupported carried no content: still unconfirmed
    for i in rec.jobs[0].job["inputs"]:
        i["detail"] = "conflict_unsupported"
    assert measure(rec, ep, plan, raster).values["grid.unconfirmed_occupancy"][0] == kept
    rec.mode = "none"
    assert measure(rec, ep, plan, raster).values["grid.unconfirmed_occupancy"][0] == kept


def test_a_keyframe_without_a_known_pose_still_sees_the_grid(world: Any) -> None:
    """evaluation.md "Camera poses": what a keyframe sees is judged from its truth pose when
    locate did not find its pose in the map; where that pose is measured it is left out."""
    ep, syn, plan, raster = world
    names = syn.names["r1/start"]
    blind = rows(ep, names[1:], cam="unknown")  # they fix the alignment, and see nothing
    kept = blind[:-1] + rows(ep, names[-1:], state="kept_at_prior")
    one = unplaced(ep, names[:1])  # behind the kept one, looking the same way
    full = grid(np.full((20, 40), 2), (-1.0, -1.45), 0.1)
    drop = drop_world(ep)

    def values(g: dict[str, Any], e: Episode, *house: Any, **frames: Any) -> dict[str, Any]:
        rec = record(["O6"], frames={AT[1]: frames})
        rec.jobs, rec.grid = [job(names)], g
        return measure(rec, e, *house).values

    alone = values(full, ep, plan, raster, frames=kept)
    assert alone["grid.unconfirmed_occupancy"][0] > 0
    both = values(full, ep, plan, raster, frames=kept, unplaced=one)
    assert both["grid.unconfirmed_occupancy"] == [0.0]
    assert both["grid.camera_cells_free"] == alone["grid.camera_cells_free"]
    # seen by it alone: false obstacles and drops
    for key, g, e, house in (("grid.floor_false_obstacles", full, ep, (plan, raster)),
                             ("grid.drops#marked", drop_grid(), drop, ())):
        assert not any(values(g, e, *house, frames=blind).get(key, []))
        assert any(values(g, e, *house, frames=blind, unplaced=one)[key])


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
        m = rm.run_metrics(s, {"O6"}, None, "metric", "e", rm.Params(), Targets({}))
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
