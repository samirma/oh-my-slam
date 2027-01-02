"""The targets of specs/evaluation.md, measured on one replay record against the simulator truth.

Every metric is a list of samples reduced to one value (a share of passing samples, a median, a
p90 or a maximum) and compared with its target. Samples of all episodes are pooled for the
overall value. A metric whose API group the service does not serve (``/api/health``
``capabilities``) is ``not_measurable`` and names the missing group.
"""

from __future__ import annotations

import base64
import itertools
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rpl_api import Log
from rpl_episode import Episode, Frame
from rpl_floorplan import (
    BORDER,
    DOOR,
    FLOOR,
    OUTSIDE,
    WALL,
    FloorPlan,
    Raster,
    TruthObject,
    lies_in,
    poly_distance,
    ray_cast,
    wall_between,
)
from rpl_geometry import Arr, Sim3, angle_deg, inv_T, mat4, optical_yaw_deg, umeyama, wrap_deg
from rpl_keyframes import held
from rpl_labels import LabelRule
from rpl_reads import one_entry_each
from rpl_replay import TERMINAL, JobObs, Record
from rpl_targets import Targets, judge, reduce


@dataclass(frozen=True)
class Def:
    """A metric of specs/evaluation.md (``kind`` metric: its threshold is the examples/targets.json
    entry under ``id``), a diagnostic (``diag``: information only) or a contract (zero
    violations: the share of compliant answers must be 1)."""

    id: str
    contract: str
    description: str
    reduce: str  # share | median | p90 | max | sum
    unit: str
    needs: tuple[str, ...] = ()
    floorplan: bool = False
    parts: tuple[tuple[str, str, str], ...] = ()  # (part, reduce, unit) of a compound metric
    kind: str = "metric"

    def sample_keys(self) -> list[str]:
        """The sample keys: ``id``, or ``id#part`` per part."""
        return [f"{self.id}#{p}" for p, _, _ in self.parts] if self.parts else [self.id]


def diag(id: str, contract: str, description: str, reduce: str, unit: str,
         needs: tuple[str, ...] = ()) -> Def:
    return Def(f"diag.{id}", contract, description, reduce, unit, needs, kind="diag")


DEFS: list[Def] = [
    Def("locate.recall", "C8", "Frames within 0.3 m and 15° of a keyframe that are located",
        "share", "share", ("O5",)),
    Def("locate.median_pos_error", "C8", "Median position error of located frames over "
        "max(abs_m, scene_depth_share x the scene depth) (targets.json parameters)", "median",
        "ratio", ("O5",)),
    Def("locate.ambiguity_flagged", "C8", "Located frames whose pose error exceeds 0.10 m or 5° "
        "that carry a non-null ambiguity", "share", "share", ("O5",)),
    Def("locate.sigma_right_median", "C8", "Median sigma_pos_m (world metres) of located frames "
        "within 0.05 m of the truth with rivals empty", "median", "m", ("O5",)),
    Def("locate.sigma_containment", "C8", "Located frames with position error <= 3 sigma_pos_m "
        "and rotation error <= 3 sigma_rot_deg", "share", "share", ("O5",)),
    Def("locate.sigma_tightness", "C8", "Median error / sigma of located frames, position and "
        "rotation", "median", "ratio", ("O5",),
        parts=(("pos", "median", "ratio"), ("rot", "median", "ratio"))),
    Def("locate.sigma_tightness_bound", "C8", "Median error / sigma of located frames, position "
        "and rotation separately, two-sided", "median", "ratio", ("O5",),
        parts=(("pos", "median", "ratio"), ("rot", "median", "ratio"))),
    Def("update.sigma_tightness", "C1, C4", "Median error / sigma of registered update frames, "
        "position and rotation", "median", "ratio",
        parts=(("pos", "median", "ratio"), ("rot", "median", "ratio"))),
    Def("update.sigma_tightness_bound", "C1, C4", "Median error / sigma of registered update "
        "frames, position and rotation separately, two-sided", "median", "ratio",
        parts=(("pos", "median", "ratio"), ("rot", "median", "ratio"))),
    Def("update.sigma_containment", "C1, C4", "Registered inputs whose committed pose is "
        "within 3 of its sigmas of the truth", "share", "share"),
    Def("update.error_by_camera", "C1, C2", "On the recordings of several cameras, the mean "
        "position and rotation error of one camera's frames over what is allowed for them "
        "(0.03 m or 5 deg, or 1.5 x their mean sigma where that is more); the largest over all "
        "cameras and recordings", "max", "ratio",
        parts=(("pos", "max", "ratio"), ("rot", "max", "ratio"))),
    Def("scale.error_by_direction", "C2", "Worst relative scale error over four horizontal "
        "directions (0, 45, 90, 135 deg) of the keyframes' truth positions (error), and its "
        "verification (within): that error over 3 x the stated scale_sigma_rel (<= 1 passes)",
        "max", "ratio", parts=(("error", "max", "ratio"), ("within", "max", "ratio"))),
    Def("frame.up", "C1", "On the up recordings, the largest angle between a map's +z and the "
        "true up (the median over the map's registered frames)", "max", "deg"),
    Def("frame.shift", "C1", "Pose change of the same image located before and after an "
        "update, beyond gauge_shift (medians)", "median", "", ("O5",),
        parts=(("pos_m", "median", "m"), ("rot_deg", "median", "deg"))),
    Def("fusion.time_per_frame", "C3", "Fusion time per new frame (p90 over jobs)", "p90", "s"),
    Def("reads.atomic", "C3", "Reads during an update answered from one state", "share",
        "share"),
    Def("jobs.eta_accuracy", "C3", "eta_s of a queued job, and predicted_s of a dry run, within "
        "time_tolerance_rel of the measured time", "share", "share", ("O3|O3-jobs",)),
    Def("fusion.intermediate_interval", "C3", "Longest gap between commits while fusion lasts "
        "longer than the interval", "max", "s", ("O3",)),
    Def("inputs.reason_agreement", "C4", "Rejected inputs whose reason agrees with the truth "
        "(bare wall, too close, no overlap)", "share", "share"),
    Def("gate.warping_rejected", "C6", "Warping updates (the poses their job answers slip >= "
        "0.3 m against the truth after their first frame) whose job ends rejected", "share",
        "share", ("O9",)),
    Def("gate.others_accepted", "C6", "Other updates of the passing episodes whose job does not "
        "end rejected", "share", "share", ("O9",)),
    Def("grid.floor_plan_agreement", "C9", "Observed grid cells agreeing with the floor plan "
        "(free in rooms, occupied at walls)", "share", "share", ("O6",), True),
    Def("passages.door_recall", "C9", "Observed doors of the floor plan found as passages within "
        "0.3 m", "share", "share", ("O6",), True),
    Def("passages.geometry", "C9", "Found doors with centre_m and width_m within the targets.json "
        "tolerances of the door gap", "share", "share", ("O6",), True),
    Def("grid.floor_observed", "C9", "Free cells with floor_observed where the floor plan has "
        "floor", "share", "share", ("O6",), True),
    Def("grid.camera_cells_free", "C9", "Keyframe camera cells and their near blind ring free, "
        "cells over a truth drop excluded", "share", "share", ("O6",)),
    Def("grid.floor_false_obstacles", "C9", "Occupied cells, and present objects lower than "
        "0.06 m, on observed open floor of the floor plan in a keyframe's horizontal field of "
        "view, away from every truth object (count)", "sum", "count", ("O6",), True),
    Def("grid.drops", "C9", "Cells over a truth drop (a surface below the floor band: the room "
        "floor past the top of a worktop the robot stands on) observed by some keyframe marked "
        "occupied with floor_observed 3 (marked), and the free-by-rule cells over any truth drop "
        "in the blind_disc footprint grid (free_by_rule)", "share", "", ("O6",),
        parts=(("marked", "share", "ratio"), ("free_by_rule", "sum", "cells"))),
    Def("grid.id_stability", "C9", "Regions and passages keeping their id over an update "
        "where their geometry did not change", "share", "share", ("O6",)),
    Def("features.region_set", "C9", "Frontiers bordering a region, and objects in or on one, "
        "with region set", "share", "share", ("O6",)),
    Def("grid.band_occupied", "C9", "Observed wall cells (obstacles across the band) marked "
        "occupied", "share", "share", ("O6",), True),
    Def("grid.floor_height", "C9", "Error of floor_z_m against the true height of the floor "
        "that map.md section 6 defines", "max", "m", ("O6",)),
    Def("reads.latency", "C9, C10", "GET grid (5 cm cells) and GET objects, each", "max", "s", ("O6|O8",)),
    Def("objects.support_height", "C10", "Support height error of objects on a surface (median)",
        "median", "m", ("O8",)),
    Def("objects.relations", "C10", "supported_by / inside_of agreeing with what the rules of "
        "map.md section 5 give for the truth's objects; the object that one names is told by its place",
        "share", "share", ("O8",)),
    Def("objects.centre_error", "C10", "Object centre error (median, same-label match within "
        "1 m; box centre, or centre xy and bottom z for base-origin truth)", "median", "m",
        ("O8",)),
    Def("objects.label_agreement", "C10", "Objects whose label agrees with the nearest truth "
        "object", "share", "share", ("O8",)),
    Def("objects.id_stability", "C10", "Truth objects keeping their id over an update", "share", "share", ("O8",)),
    Def("analysis.range_scan_error", "C11", "Range-scan error against the floor-plan walls, "
        "through T_level_cam and the frame's truth pose (median, relative)", "median", "ratio", ("O7",), True),
    Def("analysis.label_match", "C14", "Keyframes analysed with the truth labels of the objects "
        "in view as labels: labels whose matches entry names an object with centre_m, through "
        "T_level_cam and the frame's truth pose, and centre_cam_m, through that truth pose, "
        "each within 0.10 m of the centre of the same truth object of that label in view",
        "share", "share", ("O7",)),
    Def("analysis.label_candidates", "C14", "On the same analyses: labels with a candidate that is "
        "such an object", "share", "share", ("O7",)),
    Def("analysis.labels_latency", "C14", "Analysis latency with those labels over that of the same "
        "images and outputs without: ratio of the medians, while idle", "max", "ratio", ("O7",)),
    Def("interactive.latency_under_load", "C12", "Locate, analyse and one-frame dry runs (O10) "
        "while an update runs: ratio of medians to idle, and absolute p90", "max", "",
        ("O5|O7|O10",), parts=(("ratio", "max", "ratio"), ("abs_s", "p90", "s"))),
    Def("locate.latency_idle", "C12", "Locate while idle, per frame of the request (p90)", "p90",
        "s", ("O5",)),
    diag("locate_pos_error_m", "C8", "Median position error of located frames", "median", "m",
         ("O5",)),
    diag("ambiguity_null_on_right", "C8", "ambiguity null on located frames within 0.10 m and 5° "
         "of the truth", "share", "share", ("O5",)),
    diag("ambiguity_rule", "C8", "Non-null ambiguity is a rival farther than 0.10 m or 5°",
         "share", "share", ("O5",)),
    diag("locate_first_s", "C12", "The replay's first idle locate, per frame (warm-up)", "max",
         "s", ("O5",)),
    diag("sweep_yaw_error_deg", "C8", "Keyframe yaw error in look sweeps after the "
         "gravity-aligned fit (median)", "median", "deg"),
    diag("sweep_yaw_span_ratio", "C8", "Map over truth yaw span of each look sweep's keyframes "
         "(median; > 1 over-counts the turn)", "median", "ratio"),
    diag("camera_stand_free", "C9", "Keyframe camera cells alone free", "share", "share",
         ("O6",)),
    Def("contract.inputs", "contracts", "Jobs and locates with one entry per image, in request "
        "order, with a pose when and only when it is not rejected", "share", "share", kind="contract"),
    Def("contract.updated_at_increases", "contracts", "Commits whose updated_at is the map's and "
        "later than the one before", "share", "share", kind="contract"),
    Def("contract.unchanged_without_commit", "contracts", "Dry runs and jobs without a commit "
        "that leave the map's updated_at and objects read as they were", "share", "share",
        kind="contract"),
    Def("contract.band_as_asked", "contracts", "Grid z_band_m equal to the requested band",
        "share", "share", ("O6",), kind="contract"),
    Def("contract.schema_valid", "contracts", "Responses valid against api.schema.json", "share",
        "share", kind="contract"),
    Def("contract.server_timing", "contracts", "Responses carrying Server-Timing", "share",
        "share", kind="contract"),
]
CONTRACT_TARGET = {"op": ">=", "value": 1.0}  # zero violations (evaluation.md "Contracts")
WARPING_SLIP_M = 0.3  # evaluation.md "Gate parameters": a warping update's slip
DIRECTIONS_DEG = (0.0, 45.0, 90.0, 135.0)  # scale.error_by_direction: the directions measured
SCALE_SIGMAS = 3.0  # ... within this many stated scale sigmas
FLOOR_STEP_M = 1.6  # map.md §6: the floor lies at most this far below the nearest large plane
LARGE_SHARE = 0.02  # ... a large one makes up this share of what the images show
PIXEL_STEP = 4  # ... which is counted on every fourth pixel, both ways (``level_share``)
FLOOR_BAND_M = 0.06  # grid.drops: a worktop this far or less above the floor makes no drop
LABEL_MATCH_M = 0.10  # analysis.label_match: a match's centre within this of the truth's
LABEL_VIEW_M = 4.0  # ... whose labels are sent for the truth objects in view up to this depth
LABELS_MAX = 64  # api.md §7: at most this many labels, each 1-64 characters
HOUSE_KEYFRAMES = 500  # evaluation.md "Metrics": a house-sized map (fusion.time_per_frame's bound)


def fusion_per_frame(job: dict[str, Any], t_start: float, t_fusing: float | None, t_end: float,
                     keyframes: int | None) -> float | None:
    """fusion.time_per_frame of one committed job: its fusion seconds per kept input, on a map of
    up to HOUSE_KEYFRAMES keyframes after it (None beyond; an unknown size counts). The fusion
    seconds are the wall time from the first ``fusing`` state seen (O3), else the job's own
    ``timings_s.fusion`` stage (a job that commits once shows no ``fusing`` state), else the
    whole upload-to-commit time, an upper bound."""
    if keyframes is not None and keyframes > HOUSE_KEYFRAMES:
        return None
    n = max(1, sum(1 for i in job.get("inputs") or [] if i["status"] != "rejected"))
    stage = (job.get("timings_s") or {}).get("fusion")
    if t_fusing is not None:
        sec = t_end - t_fusing
    elif isinstance(stage, (int, float)) and not isinstance(stage, bool):
        sec = float(stage)
    else:
        sec = t_end - t_start
    return sec / n


@dataclass
class Params:
    """Thresholds of the truth-derived checks (README "Metrics")."""

    align_min_spread_m: float = 0.5
    align_full_rotation: bool = False  # a 3-D rotation instead of a yaw (see alignment)
    match_m: float = 1.0
    too_close_m: float = 0.35
    plain_m: float = 1.5
    overlap_m: float = 1.5
    door_m: float = 0.3
    door_centre_tol_m: float = 0.10  # targets.json passages.geometry parameters
    door_width_tol_m: float = 0.10
    locate_abs_m: float = 0.02  # targets.json locate.median_pos_error parameters
    locate_depth_share: float = 0.01
    eta_tolerance: float = 0.3  # targets.json jobs.eta_accuracy time_tolerance_rel
    low_object_m: float = 0.06  # grid.floor_false_obstacles: a floor-standing object lower
    probe_interval_s: float = 0.5
    intermediate_interval_s: float = 10.0  # targets.json fusion.intermediate_interval value
    passing: tuple[str, ...] | None = None  # None: from each episode's verdict.md
    worktop_kinds: tuple[str, ...] = ("arm",)  # stands on a worktop (grid.drops' truth drop)
    worktop_placements: tuple[str, ...] = ("worktop",)  # ... as for meta.placement "worktop"
    drop_view_m: float = 3.0  # grid.drops: a keyframe observes drop floor this near, horizontally
    labels: LabelRule = field(default_factory=LabelRule)
    sweep_prefixes: tuple[str, ...] = ("look",)  # a sweep: consecutive frames named so ...
    sweep_stand_m: float = 0.25  # ... whose truth positions stay this close to the first


@dataclass
class Samples:
    values: dict[str, list[float]] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)

    def add(self, mid: str, value: float | bool) -> None:
        self.values.setdefault(mid, []).append(float(value))


def wire(s: Samples, log: Log) -> None:
    """The contracts of every answer in ``log``: its schema and its ``Server-Timing``."""
    for c in log.calls:
        if c.schema is not None:
            s.add("contract.schema_valid", not c.schema_errors)
        s.add("contract.server_timing", c.server_timing)
    s.info["schema_errors"] = [f"{c.route}: {e}" for c in log.calls
                               for e in c.schema_errors][:50]


def target_of(d: Def, targets: Targets) -> dict[str, Any] | None:
    if d.kind == "contract":
        return CONTRACT_TARGET
    if d.kind == "diag":
        return {"info": True}
    return targets.get(d.id)


def verdict(d: Def, values: dict[str, list[float]] | None, missing: str | None,
            targets: Targets) -> dict[str, Any]:
    t = target_of(d, targets)
    out: dict[str, Any] = {"contract": d.contract, "description": d.description,
                           "unit": d.unit, "target": t}
    if missing is not None:
        return {**out, "value": None, "n": 0, "status": "not_measurable", "missing": missing}
    vals = values or {}
    value: float | dict[str, float | None] | None
    if d.parts:
        value = {p: reduce(vals.get(f"{d.id}#{p}", []), how) for p, how, _ in d.parts}
        n = sum(len(vals.get(k, [])) for k in d.sample_keys())
    else:
        value = reduce(vals.get(d.id, []), d.reduce)
        n = len(vals.get(d.id, []))
    out.update(value=value, n=n, status=judge(value, t))
    if not d.parts and n and d.reduce not in ("share", "sum"):
        a = np.asarray(vals[d.id])
        out["detail"] = {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                         "max": float(a.max())}
    return out


# ---------------------------------------------------------------------------------------------
def frame_pose(r: dict[str, Any]) -> Arr:
    return mat4(r["T_map_cam"])


def alignment(rec: Record, by_name: dict[str, Frame], min_spread: float,
              full_rotation: bool = False) -> tuple[Sim3, str, float] | None:
    """The map -> world similarity, fitted once: on the keyframes after the first commit whose
    truth camera positions span ``min_spread`` (evaluation.md "Replay of recorded episodes"; the
    map frame never changes, map.md §1). None when no commit reaches it, or its poses fix no
    similarity.

    Both frames are gravity-aligned with z up, so the rotation is a yaw (scale, yaw and
    translation: z' = s z + t_z). A full 3-D rotation (``full_rotation``) is ill-posed for camera
    positions at one height along a line: its roll about that line is free, which moves every
    point below the cameras, such as the floor, by up to twice their height."""
    for job in rec.jobs:
        at = job.job.get("updated_at")
        if at is None or at not in rec.frames:
            continue
        rows = [r for r in rec.frames[at]["frames"] if r["name"] in by_name
                and by_name[r["name"]].truth is not None]
        if len(rows) < 2:
            continue
        src = np.array([frame_pose(r)[:3, 3] for r in rows])
        dst = np.array([by_name[r["name"]].truth[:3, 3] for r in rows])  # type: ignore
        if np.linalg.norm(dst.max(axis=0) - dst.min(axis=0)) < min_spread:
            continue
        try:
            sim, rms = umeyama(src, dst, min_ratio=1e-3 if full_rotation else math.inf)
        except ValueError:
            return None
        return sim, at, rms
    return None


def natural_key(name: str) -> tuple[list[tuple[int, int, str]], str]:
    """The canonical name order (map.md §1, Name order): a run of digits compares as a number
    and comes before any other character; names alike so go by their characters."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p)
            for p in re.findall(r"[0-9]+|[^0-9]", name)], name


def hfov_deg(cam: dict[str, Any]) -> float:
    return math.degrees(2 * math.atan(cam["width"] / 2.0 / cam["fx"]))


def scene_depth(ep: Episode, plan: FloorPlan | None, frames: list[Frame]) -> float:
    """Median depth the cameras look across: the wall distance along their heading in a floor
    plan, else their height above the worktop or the floor; 1 m without either."""
    d: list[float] = []
    for f in frames:
        T = f.truth
        assert T is not None
        fwd = T[:3, 2]
        if plan is not None and plan.walls and math.hypot(fwd[0], fwd[1]) > 0.5:
            r = ray_cast(plan, T[:2, 3], optical_yaw_deg(T[:3, :3]))
            if r is not None:
                d.append(r)
        elif ep.worktop_z is not None or ep.floor_z is not None:
            base = ep.worktop_z if ep.worktop_z is not None else ep.floor_z
            d.append(float(T[2, 3]) - float(base))  # type: ignore[arg-type]
    return float(np.median(d)) if d else 1.0


def truth_reason(f: Frame, earlier: list[Frame], plan: FloorPlan | None, hfov: float,
                 p: Params) -> str | None:
    """too_close, plain or no_overlap from the floor plan and the truth poses, or None."""
    T = f.truth
    assert T is not None
    fwd = T[:3, 2]
    yaw = optical_yaw_deg(T[:3, :3])
    if plan is not None and plan.walls and math.hypot(fwd[0], fwd[1]) > 0.5:
        ahead = ray_cast(plan, T[:2, 3], yaw)
        if ahead is not None and ahead < p.too_close_m:
            return "too_close"
        bearings = np.linspace(yaw - hfov / 2, yaw + hfov / 2, 9)
        walls = [ray_cast(plan, T[:2, 3], float(b)) for b in bearings]
        if all(w is not None and w < p.plain_m for w in walls):
            seen = False
            for o in plan.objects:
                v = o.centre[:2] - T[:2, 3]
                b = math.degrees(math.atan2(v[1], v[0]))
                if abs(wrap_deg(b - yaw)) < hfov / 2:
                    wall = ray_cast(plan, T[:2, 3], b)
                    seen = seen or wall is None or float(np.linalg.norm(v)) < wall
            if not seen:
                return "plain"
    if earlier and not any(
            np.linalg.norm(e.truth[:3, 3] - T[:3, 3]) < p.overlap_m  # type: ignore[index]
            and math.degrees(math.acos(max(-1.0, min(1.0, float(e.truth[:3, 2] @ fwd)))))  # type: ignore[index]
            < hfov for e in earlier):
        return "no_overlap"
    return None


def rect_signed_distance(P: Arr, bounds: Arr) -> Arr:
    """Signed distance of each point of P (n, 2) to the edge of the axis-aligned rectangle
    ``bounds`` ([[x_min, y_min], [x_max, y_max]]): positive outside, negative inside."""
    lo, hi = bounds
    out = np.maximum(np.maximum(lo - P, P - hi), 0.0)
    depth = np.minimum(P - lo, hi - P).min(axis=1)
    return np.asarray(np.where(depth > 0, -depth, np.hypot(out[:, 0], out[:, 1])),
                      dtype=np.float64)


def objects_in_view(f: Frame, cam: dict[str, Any] | None, objects: list[TruthObject],
                    plan: FloorPlan | None = None) -> list[TruthObject]:
    """The truth objects whose centre is in frame ``f``'s image (truth pose and intrinsics), in
    front of it within LABEL_VIEW_M and, with a floor plan, before its first wall."""
    if f.truth is None or cam is None:
        return []
    c = f.truth[:3, 3]
    out: list[TruthObject] = []
    for t in objects:
        q = (np.asarray(t.centre, dtype=np.float64) - c) @ f.truth[:3, :3]
        if not 0.1 < q[2] <= LABEL_VIEW_M:
            continue
        u = cam["fx"] * q[0] / q[2] + cam["cx"]
        v = cam["fy"] * q[1] / q[2] + cam["cy"]
        if not (0 <= u < cam["width"] and 0 <= v < cam["height"]):
            continue
        if plan is not None and plan.walls:
            dx, dy = float(t.centre[0] - c[0]), float(t.centre[1] - c[1])
            wall = ray_cast(plan, c[:2], math.degrees(math.atan2(dy, dx)))
            if wall is not None and wall < math.hypot(dx, dy):
                continue
        out.append(t)
    return out


def level_share(T: Arr, cam: dict[str, Any], z: float | None, bounds: Arr | None = None,
                objects: list[TruthObject] | None = None, plan: FloorPlan | None = None,
                ignored: Any = None) -> float:
    """The share of all pixels of an image (pose ``T``, camera ``cam``) that show the level surface
    at height ``z``: on a ray that meets it (within ``bounds``), not in ``ignored`` (an image of
    booleans), hidden by no truth object of known size and by no wall. ``z`` None, a height that
    nobody knows: every pixel not ignored that looks below the horizon."""
    v, u = np.mgrid[PIXEL_STEP // 2:cam["height"]:PIXEL_STEP, PIXEL_STEP // 2:cam["width"]:PIXEL_STEP]
    rays = np.column_stack([(u.ravel() - cam["cx"]) / cam["fx"],
                            (v.ravel() - cam["cy"]) / cam["fy"], np.ones(u.size)]) @ T[:3, :3].T
    seen = rays[:, 2] < 0
    if ignored is not None:
        seen &= ~ignored[v.ravel(), u.ravel()]
    if z is None:
        return float(seen.mean())
    eye, rays = T[:3, 3], rays[seen]
    P = eye + (z - eye[2]) / rays[:, 2:] * rays
    shown = np.full(len(P), eye[2] > z)
    if bounds is not None:
        shown &= np.all((P[:, :2] >= bounds[0]) & (P[:, :2] <= bounds[1]), axis=1)
    if plan is not None:
        shown &= np.logical_not(wall_between(plan, eye, P[:, :2]))
    for t in objects or []:
        if t.size is not None:
            shown &= ~t.hides(eye, P)
    return float(shown.sum()) / u.size


def labels_in_view(f: Frame, cam: dict[str, Any] | None, objects: list[TruthObject],
                   rule: LabelRule, plan: FloorPlan | None = None) -> list[str]:
    """analysis.label_match: the labels (``rule``'s canonical form) of the truth objects in
    frame ``f``'s view (objects_in_view); sorted, at most LABELS_MAX."""
    out: set[str] = set()
    for t in objects_in_view(f, cam, objects, plan):
        label = rule.canon(t.label).strip()
        if 1 <= len(label) <= 64:
            out.add(label)
    return sorted(out)[:LABELS_MAX]


def layer(grid: dict[str, Any], name: str) -> Arr:
    b = grid["layers"][name]
    dt = np.dtype(b["dtype"]).newbyteorder("<")
    return np.frombuffer(base64.b64decode(b["data"]), dtype=dt).reshape(b["shape"])


def cell_centres(grid: dict[str, Any]) -> tuple[Arr, Arr]:
    """The map x and y of each cell's centre (rows x columns)."""
    rows, cols = layer(grid, "state").shape
    cell, (ox, oy) = float(grid["cell_m"]), grid["origin_m"]
    gx, gy = np.meshgrid(ox + (np.arange(cols) + 0.5) * cell, oy + (np.arange(rows) + 0.5) * cell)
    return gx, gy


def camera_disc(grid: dict[str, Any], centres: tuple[Arr, Arr], T: Arr,
                cam: dict[str, Any] | None, judged: Any = True
                ) -> tuple[tuple[int, int], Any] | None:
    """The cell of a camera at ``T`` and, with it, the ``judged`` cells of its near blind disc on
    the floor (from its height above floor_z_m and its lower field-of-view edge); None off the
    grid."""
    gx, gy = centres
    p, fz = T[:3, 3], float(grid["floor_z_m"])
    cell, (ox, oy) = float(grid["cell_m"]), grid["origin_m"]
    radius = 0.0
    if cam is not None:
        d = T[:3, :3] @ np.array([0.0, (cam["height"] - 1 - cam["cy"]) / cam["fy"], 1.0])
        if d[2] < -1e-6 and (fz - p[2]) / d[2] > 0:
            radius = float((fz - p[2]) / d[2] * math.hypot(d[0], d[1]))
    row, col = math.floor((p[1] - oy) / cell), math.floor((p[0] - ox) / cell)
    if not (0 <= row < gx.shape[0] and 0 <= col < gx.shape[1]):
        return None
    disc = (np.hypot(gx - p[0], gy - p[1]) <= max(0.0, radius - cell)) & judged
    disc[row, col] = True
    return (row, col), disc


def region_set(grid: dict[str, Any], objects: list[dict[str, Any]]) -> list[bool]:
    """features.region_set: whether each frontier bordering a region, and each of the ``objects`` in
    or on one, names its region."""
    cell = float(grid["cell_m"])
    polys = [np.asarray(r["polygon_m"], dtype=float) for r in grid["regions"]]

    def near(xy: list[float], reach: float) -> bool:
        at = np.asarray([xy[:2]], dtype=float)
        return any(float(poly_distance(at, poly)[0]) <= reach for poly in polys)

    return [f["region"] is not None for f in grid["frontiers"] if near(f["centre_m"], 2 * cell)] \
        + [o["region"] is not None for o in objects if near(o["centre_m"], cell)]


class Measure:
    def __init__(self, rec: Record, ep: Episode, plan: FloorPlan | None, raster: Raster | None,
                 truth_objects: list[TruthObject], log: Log, params: Params) -> None:
        self.rec, self.ep, self.plan, self.raster, self.log, self.p = rec, ep, plan, raster, \
            log, params
        self.s = Samples()
        self.by_name = {f.name: f for f in ep.all_frames()}
        self.caps = set(rec.capabilities)
        self.al = alignment(rec, self.by_name, params.align_min_spread_m,
                            params.align_full_rotation)
        # the map's keyframes at the end
        latest = rec.frames[max(rec.frames)] if rec.frames else {"frames": []}
        self.held = [self.by_name[n] for n in held(latest) if n in self.by_name]
        self.keyframes = [r for r in latest["frames"] if r["name"] in self.by_name]
        self.truth_objects = truth_objects

    @property
    def on_worktop(self) -> bool:
        """The robot is placed on a worktop (meta.placement) or is of a kind that works on one
        (the arm)."""
        return self.ep.placement in self.p.worktop_placements or \
            self.ep.kind in self.p.worktop_kinds

    def floor_reference(self) -> float | None:
        """The true height of the floor that map.md §6 defines, among the truth's level surfaces (the
        room floor, the worktop): of the large ones, on LARGE_SHARE of what the keyframes show,
        that lie below every keyframe camera, the lowest at most FLOOR_STEP_M below the nearest.
        None without one, or when the extent of a worktop below them is not known."""
        fz, wz, top = self.ep.floor_z, self.ep.worktop_z, self.ep.worktop
        views = [(f.truth, self.ep.cameras[f.camera_id]) for f in self.held if f.truth is not None]
        planes = []
        for z, bounds, hiding in ((wz, self.ep.worktop_bounds, []),
                                  (fz, None, [] if top is None else [top])):
            if z is None or not views or z >= min(float(T[2, 3]) for T, _ in views):
                continue
            if wz is not None and top is None:
                return None  # a top of unknown extent: nobody knows how much floor it hides
            shares = [level_share(T, cam, z, bounds, [*self.truth_objects, *hiding], self.plan)
                      for T, cam in views]
            if np.mean(shares) >= LARGE_SHARE:
                planes.append(z)
        return min((z for z in planes if z >= max(planes) - FLOOR_STEP_M), default=None)

    def drop_truth(self) -> tuple[Arr, float, float] | None:
        """The truth drop (map.md §6 Drops) of an episode whose robot stands on a worktop of
        known extent: the room floor past the top's edge, below the floor band. (bounds, floor
        z, worktop z), or None: no truth drop. A top high enough to make a drop whose bounds
        are absent, do not parse or fail the hello block's own checks (``Episode.worktop_issue``)
        leaves grid.drops not measured, with that reason, and so does a top that is not the floor
        (``floor_reference``)."""
        b, fz, wz = self.ep.worktop_bounds, self.ep.floor_z, self.ep.worktop_z
        if not self.on_worktop or fz is None or wz is None or wz - fz <= FLOOR_BAND_M:
            return None
        if b is None or self.ep.worktop_issue is not None:
            self.s.missing["grid.drops"] = self.ep.worktop_issue or "worktop.bounds absent"
            return None
        if self.floor_reference() != wz:
            self.s.missing["grid.drops"] = "the room floor is the floor there (map.md section 6)"
            return None
        return b, fz, wz

    def drop_cells(self, W: Arr, cell: float, cls: Arr | None,
                   bounds: Arr) -> tuple[Any, Any]:
        """(over, edge) of the world cell centres ``W``: over a truth drop, judged, when the centre
        lies past the top's edge by more than one cell (``cell``, world metres; on floor of the
        floor plan when there is one); at the edge, not judged either way, within one cell of
        it (the alignment and the cell's own extent leave its side open)."""
        d = rect_signed_distance(W, bounds)
        over = d > cell
        if cls is not None:
            over &= (cls == FLOOR) | (cls == DOOR)
        return over, np.abs(d) <= cell

    def drop_seen(self, P: Arr, frames: list[dict[str, Any]],
                  drop: tuple[Arr, float, float]) -> Arr:
        """The drop cells ``P`` (world x, y) whose floor some keyframe observes: their floor
        point projects into the keyframe's image (truth pose and intrinsics), within
        ``drop_view_m`` horizontally, and its line of sight passes the worktop's edge rather
        than through the top (the strip just past the edge is hidden from a camera on it) and,
        with a floor plan, crosses no wall (floor in the next room is not observed)."""
        bounds, fz, wz = drop
        seen = np.zeros(len(P), dtype=bool)
        Q = np.column_stack([P, np.full(len(P), fz)])
        for r in frames:
            f = self.by_name.get(r["name"])
            cam = self.ep.cameras.get(r["camera_id"])
            if f is None or f.truth is None or cam is None or f.truth[2, 3] <= wz:
                continue
            c = f.truth[:3, 3]
            q = (Q - c) @ f.truth[:3, :3]  # the optical frame: R^T (Q - c), row-wise
            z = np.where(q[:, 2] > 1e-6, q[:, 2], np.nan)
            with np.errstate(invalid="ignore"):
                u = cam["fx"] * q[:, 0] / z + cam["cx"]
                v = cam["fy"] * q[:, 1] / z + cam["cy"]
                image = (u >= 0) & (u < cam["width"]) & (v >= 0) & (v < cam["height"])
            cross = c[:2] + (c[2] - wz) / (c[2] - fz) * (P - c[:2])  # where it passes z = wz
            clear = rect_signed_distance(cross, bounds) > 0
            near = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) <= self.p.drop_view_m
            ok = image & clear & near
            if self.plan is not None and self.plan.walls and ok.any():
                ok[ok] = np.logical_not(wall_between(self.plan, c[:2], P[ok]))
            seen |= ok
        return seen

    def drops(self, drop: tuple[Arr, float, float], over: Arr, state: Arr, floor_obs: Arr,
              W: Arr, frames: list[dict[str, Any]]) -> None:
        """grid.drops (evaluation.md): the drop cells some keyframe observes marked occupied
        with floor_observed 3; and, on the blind_disc footprint grid of the same state, the
        number of free-by-rule cells (floor_observed 2) over the truth drop."""
        assert self.al is not None
        sim = self.al[0]
        seen = self.drop_seen(W[over], frames, drop)
        marked = ((state.ravel() == 2) & (floor_obs.ravel() == 3))[over]
        for ok in marked[seen]:
            self.s.add("grid.drops#marked", bool(ok))
        g = self.rec.grid_footprint
        if g is None:
            return
        rows, cols = (int(n) for n in g["shape"])
        cell, fz = float(g["cell_m"]), float(g["floor_z_m"])
        ox, oy = (float(v) for v in g["origin_m"])
        gx, gy = np.meshgrid(ox + (np.arange(cols) + 0.5) * cell, oy + (np.arange(rows) + 0.5) * cell)
        Wf = sim.points(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, fz)]))[:, :2]
        cls = self.raster.classify(Wf) if self.raster is not None and self.plan is not None \
            and self.plan.has_rooms else None
        over_f, _ = self.drop_cells(Wf, cell * sim.s, cls, drop[0])
        self.s.add("grid.drops#free_by_rule",
                   int(((layer(g, "floor_observed").ravel() == 2) & over_f).sum()))

    def passed(self) -> bool:
        """A passing episode: named in --passing, else by its verdict.md."""
        if self.p.passing is not None:
            return self.ep.id in self.p.passing
        return self.ep.passed is True

    def run(self) -> Samples:
        s = self.s
        if self.al is not None:
            sim, at, rms = self.al
            s.info["alignment"] = {"updated_at": at, "scale": sim.s, "yaw_deg": sim.yaw_deg,
                                   "translation": sim.t.tolist(), "rms_m": rms}
        else:
            s.info["alignment"] = None
        self.latency()
        self.sweeps()
        self.inputs()
        self.update_sigmas()
        self.scale()
        self.shift()
        if "O5" in self.caps:
            self.locate()
        if "O6" in self.caps and self.rec.grid is not None:
            self.grid()
        if "O6" in self.caps:
            self.grid_ids()
        if "O8" in self.caps and self.rec.objects:
            self.objects()
        if "O7" in self.caps:
            self.analyse()
        if "O10" in self.caps:
            self.dry_runs()
        if "O9" in self.caps:
            self.gate()
        for name, ok in self.rec.contracts:
            s.add(name, ok)
        wire(s, self.log)
        return s

    # ---- always -----------------------------------------------------------------------------
    def latency(self) -> None:
        s = self.s
        for j in self.rec.jobs:
            if j.job.get("state") != "committed" or j.t_end is None:
                continue
            after = self.rec.frames.get(str(j.job.get("updated_at")))
            per = fusion_per_frame(j.job, j.t_start, j.t_fusing, j.t_end,
                                   None if after is None else len(held(after)))
            if per is not None:
                s.add("fusion.time_per_frame", per)
            if has(self.caps, "O3|O3-jobs"):
                measured = j.t_end - j.t_posted
                if j.eta_queued is not None and measured > 0:
                    s.add("jobs.eta_accuracy",
                          abs(j.eta_queued - measured) <= self.p.eta_tolerance * measured)
                if j.dry is not None:
                    pred = j.dry["predicted_s"]
                    total = float(pred["registration"]) + float(pred["fusion"])
                    m = j.t_end - j.t_start
                    s.add("jobs.eta_accuracy", abs(total - m) <= self.p.eta_tolerance * m)
            if "O3" in self.caps and j.t_fusing is not None and j.t_end - j.t_fusing > self.p.intermediate_interval_s:
                seen_at = sorted(self.rec.probe_commits + j.commits_seen)
                seen = max([at for t, at in seen_at if t <= j.t_fusing], default="")
                times = []
                for t, at in seen_at:
                    if j.t_fusing < t <= j.t_end and at > seen:
                        times.append(t)
                        seen = at
                gaps = np.diff([j.t_fusing, *times, j.t_end])
                s.add("fusion.intermediate_interval",
                      max(0.0, float(gaps.max()) - self.p.probe_interval_s))
        for ok in self.rec.consistency:
            s.add("reads.atomic", ok)

    def sweeps(self) -> None:
        """Per sweep (consecutive look frames from one stand, in time order): each keyframe's
        map yaw, after the gravity-aligned fit, against truth; and the map yaw span (sum of the
        turns between consecutive keyframes) over the truth span."""
        if self.al is None or not self.keyframes:
            return
        sim = self.al[0]
        kf = {r["name"]: frame_pose(r) for r in self.keyframes}
        ordered = sorted(self.ep.all_frames(),
                         key=lambda f: (f.time if f.time is not None else math.inf, f.name))
        groups: list[list[Frame]] = []
        prev_in = False
        for f in ordered:
            look = Path(f.file).stem.startswith(self.p.sweep_prefixes)
            assert f.truth is not None
            if look and prev_in and np.linalg.norm(
                    f.truth[:3, 3] - groups[-1][0].truth[:3, 3]) <= self.p.sweep_stand_m:  # type: ignore[index]
                groups[-1].append(f)
            elif look:
                groups.append([f])
            prev_in = look
        report = []
        for g in groups:
            rows = [(optical_yaw_deg(sim.R @ kf[f.name][:3, :3]),
                     optical_yaw_deg(f.truth[:3, :3])) for f in g if f.name in kf]  # type: ignore[index]
            if len(rows) < 2:
                continue
            errs = [abs(wrap_deg(m - t)) for m, t in rows]
            span_m = sum(wrap_deg(b[0] - a[0]) for a, b in itertools.pairwise(rows))
            span_t = sum(wrap_deg(b[1] - a[1]) for a, b in itertools.pairwise(rows))
            ratio = span_m / span_t if abs(span_t) >= 1.0 else None
            for e in errs:
                self.s.add("diag.sweep_yaw_error_deg", e)
            if ratio is not None:
                self.s.add("diag.sweep_yaw_span_ratio", ratio)
            report.append({"first": g[0].name, "frames": len(g), "keyframes": len(rows),
                           "median_deg": float(np.median(errs)), "max_deg": float(max(errs)),
                           "span_map_deg": span_m, "span_truth_deg": span_t, "ratio": ratio})
        self.s.info["sweeps"] = report

    def inputs(self) -> None:
        s = self.s
        order = {n: i for i, n in enumerate(self.rec.sent)}
        for j in self.rec.jobs:
            inputs = j.job.get("inputs")
            if inputs is None:
                continue
            s.add("contract.inputs", one_entry_each(j.names, inputs))
            for i in inputs:
                if i["status"] != "rejected" or i["name"] not in order:
                    continue
                f = self.by_name[i["name"]]
                earlier = [self.by_name[n] for n in self.rec.sent[:order[i["name"]]]]
                truth = truth_reason(f, earlier, self.plan,
                                     hfov_deg(self.ep.cameras[f.camera_id]), self.p)
                reason = i["reason"]
                walls = self.plan is not None and bool(self.plan.walls)
                judged = {"no_overlap", "plain", "too_close"} if walls else {"no_overlap"}
                if reason in judged or truth in judged or (walls and reason == "few_features"):
                    s.add("inputs.reason_agreement", reason == truth or
                          (reason == "few_features" and truth == "plain"))

    def slip(self, j: JobObs) -> float | None:
        """How far a job's poses slip against the truth after its first frame (evaluation.md
        "Gate parameters"): the poses of its ``inputs[]`` in the world through the map's
        alignment, the first put on its truth pose, the largest position offset of the later
        ones. None without two poses with truth."""
        assert self.al is not None
        rows = []
        for i in j.job.get("inputs") or []:
            f = self.by_name.get(i["name"])
            if i["status"] != "rejected" and f is not None and f.truth is not None:
                rows.append((f.truth, self.al[0].pose(frame_pose(i))))
        if len(rows) < 2:
            return None
        D = rows[0][0] @ inv_T(rows[0][1])
        return max(float(np.linalg.norm((D @ W)[:3, 3] - T[:3, 3])) for T, W in rows[1:])

    def gate(self) -> None:
        """C6 (evaluation.md "Gate parameters"): the job of a warping update (``slip`` of
        WARPING_SLIP_M or more) must end rejected; that of any other update of a passing
        episode must not. Both need the alignment."""
        if self.al is None:
            return
        for j in self.rec.jobs:
            if j.job.get("state") not in TERMINAL:
                continue
            slip = self.slip(j)
            rejected = j.job["state"] == "rejected"
            if slip is not None and slip >= WARPING_SLIP_M:
                self.s.add("gate.warping_rejected", rejected)
            elif self.passed():
                self.s.add("gate.others_accepted", not rejected)

    def update_sigmas(self) -> None:
        """update.sigma_containment: each registered input's committed pose against its truth
        (after the map -> world alignment), within 3 of its sigmas (3-D RMS: the error's norm);
        and the tightness, the error over the sigma."""
        if self.al is None:
            return
        sim = self.al[0]
        for j in self.rec.jobs:
            if j.job.get("updated_at") is None:
                continue
            for i in j.job.get("inputs") or []:
                f = self.by_name.get(i["name"])
                if i["status"] == "rejected" or f is None or f.truth is None:
                    continue
                W = sim.pose(frame_pose(i))
                e_pos = float(np.linalg.norm(W[:3, 3] - f.truth[:3, 3]))
                e_rot = angle_deg(W[:3, :3], f.truth[:3, :3])
                sp_w, sr = sim.s * float(i["sigma_pos_m"]), float(i["sigma_rot_deg"])
                self.s.add("update.sigma_containment", e_pos <= 3 * sp_w and e_rot <= 3 * sr)
                for mid in ("update.sigma_tightness", "update.sigma_tightness_bound"):
                    if sp_w > 0:
                        self.s.add(f"{mid}#pos", e_pos / sp_w)
                    if sr > 0:
                        self.s.add(f"{mid}#rot", e_rot / sr)

    def scale(self) -> None:
        """scale.error_by_direction (map.md §1): the linear map from the keyframes'
        horizontal map positions to their truth positions (after the yaw of the alignment, no
        scale), its relative scale error along each of DIRECTIONS_DEG over SCALE_SIGMAS of the
        stated scale_sigma_rel (the map's metres are its stated scale; a stated 0 allows no
        error). Keyframes along a line cannot measure all four directions: no sample then, the
        reason in the info.
        Samples: the worst error (``error``) and the worst ratio (``within``, <= 1 passes)."""
        if self.al is None:
            return
        latest = self.rec.frames[max(self.rec.frames)]
        sigma = latest.get("scale_sigma_rel")
        rows = [r for r in self.keyframes if self.by_name[r["name"]].truth is not None]
        if sigma is None or len(rows) < 2:
            return
        M = np.array([frame_pose(r)[:2, 3] for r in rows])
        W = np.array([self.by_name[r["name"]].truth[:2, 3] for r in rows])  # type: ignore[index]
        Mc, Wc = M - M.mean(axis=0), W - W.mean(axis=0)
        sv = np.linalg.svd(Mc, compute_uv=False)
        if sv[-1] / math.sqrt(len(rows)) < self.p.align_min_spread_m / 4.0:
            self.s.info["scale_by_direction"] = "not measured: the keyframes lie along a line " \
                "or at one point, so the four directions cannot all be measured"
            return
        A, *_ = np.linalg.lstsq(Mc, Wc, rcond=None)
        errors = []
        for deg in DIRECTIONS_DEG:
            u = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
            errors.append(abs(float(np.linalg.norm(u @ A)) - 1.0))
        allowed = SCALE_SIGMAS * float(sigma)
        ratios = [e / allowed if allowed > 0 else (0.0 if e == 0 else math.inf)
                  for e in errors]
        self.s.info["scale_by_direction"] = ratios
        self.s.add("scale.error_by_direction#error", max(errors))
        self.s.add("scale.error_by_direction#within", max(ratios))

    def shift(self) -> None:
        """frame.shift (evaluation.md "Camera poses"): the images located before each
        update and after its commit; ``info``: per update, how many were tried and left out."""
        scale = self.al[0].s if self.al is not None else 1.0
        for shift in self.rec.shifts:
            for pos, rot in shift["samples"]:
                self.s.add("frame.shift#pos_m", pos * scale)
                self.s.add("frame.shift#rot_deg", rot)
        self.s.info["frame_shift"] = [{k: v for k, v in shift.items() if k != "samples"}
                                      for shift in self.rec.shifts]

    # ---- O5 ---------------------------------------------------------------------------------
    def locate(self) -> None:
        s, rec = self.s, self.rec
        for x in rec.idle_locate_s:
            s.add("locate.latency_idle", x)
        if rec.first_locate_s is not None:
            s.add("diag.locate_first_s", rec.first_locate_s)
        for x in rec.busy_locate_s:
            s.add("interactive.latency_under_load#abs_s", x)
        if rec.idle_locate_s and rec.busy_locate_s:
            s.add("interactive.latency_under_load#ratio",
                  float(np.median(rec.busy_locate_s)) / float(np.median(rec.idle_locate_s)))
        depth = scene_depth(self.ep, self.plan, self.held) if self.held else 0.0
        tol = max(self.p.locate_abs_m, self.p.locate_depth_share * depth)
        s.info["locate_tolerance_m"] = tol
        for lo in rec.locates:
            s.add("contract.inputs", one_entry_each(lo.names, lo.response["frames"]))
            kfs = [self.by_name[n] for n in
                   held(rec.frames.get(lo.response["updated_at"], {"frames": []}))
                   if n in self.by_name]
            for r in lo.response["frames"]:
                f = self.by_name[r["name"]]
                T = f.truth
                assert T is not None
                near = any(k.name != f.name and np.linalg.norm(k.truth[:3, 3] - T[:3, 3]) <= 0.3  # type: ignore[index]
                           and angle_deg(k.truth[:3, :3], T[:3, :3]) <= 15.0  # type: ignore[index]
                           for k in kfs)
                located = r["status"] == "located"
                if near:
                    s.add("locate.recall", located)
                amb = r.get("ambiguity")
                if amb is not None:
                    s.add("diag.ambiguity_rule", amb["pos_m"] > 0.10 or amb["rot_deg"] > 5.0)
                if located and self.al is not None:
                    W = self.al[0].pose(mat4(r["T_map_cam"]))
                    e_pos = float(np.linalg.norm(W[:3, 3] - T[:3, 3]))
                    e_rot = angle_deg(W[:3, :3], T[:3, :3])
                    s.add("diag.locate_pos_error_m", e_pos)
                    s.add("locate.median_pos_error", e_pos / tol)
                    if e_pos > 0.10 or e_rot > 5.0:
                        s.add("locate.ambiguity_flagged", amb is not None)
                    sp, sr = r.get("sigma_pos_m"), r.get("sigma_rot_deg")
                    if sp is not None and sr is not None:
                        sp_w = self.al[0].s * float(sp)
                        if e_pos <= 0.05 and not r.get("rivals"):
                            s.add("locate.sigma_right_median", sp_w)
                        s.add("locate.sigma_containment",
                              e_pos <= 3 * sp_w and e_rot <= 3 * float(sr))
                        for mid in ("locate.sigma_tightness", "locate.sigma_tightness_bound"):
                            if sp_w > 0:
                                s.add(f"{mid}#pos", e_pos / sp_w)
                            if float(sr) > 0:
                                s.add(f"{mid}#rot", e_rot / float(sr))
                    if e_pos <= 0.10 and e_rot <= 5.0:
                        s.add("diag.ambiguity_null_on_right", amb is None)

    # ---- O6 ---------------------------------------------------------------------------------
    def grid(self) -> None:
        s, g = self.s, self.rec.grid
        assert g is not None
        if self.rec.grid_s is not None:
            s.add("reads.latency", self.rec.grid_s)
        s.add("contract.band_as_asked", bool(np.allclose(g["z_band_m"], self.rec.grid_band,
                                                   atol=1e-6)))
        state = layer(g, "state")
        obs = layer(g, "observations")
        floor_obs = layer(g, "floor_observed")
        rows, cols = state.shape
        cell = float(g["cell_m"])
        fz = float(g["floor_z_m"])
        frames = self.rec.frames.get(g["updated_at"]) or self.rec.frames[max(self.rec.frames)]
        gx, gy = cell_centres(g)
        sim = self.al[0] if self.al is not None else None
        floor_plan = self.plan is not None and self.raster is not None and self.plan.has_rooms
        W = cls = None
        if sim is not None and floor_plan:
            assert self.raster is not None
            P = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, fz)])
            W = sim.points(P)[:, :2]
            cls = self.raster.classify(W)
        drop = self.drop_truth() if sim is not None else None
        Wd = over = None
        no_judge = np.zeros((rows, cols), dtype=bool)  # cells over or at a truth drop
        if drop is not None:
            assert sim is not None
            Wd = W if W is not None else sim.points(
                np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, fz)]))[:, :2]
            over, edge = self.drop_cells(Wd, cell * sim.s, cls, drop[0])
            no_judge = (over | edge).reshape(rows, cols)
        judged = ~no_judge  # not the cells over a truth drop, nor the floor plan's walls
        if cls is not None:
            judged &= ~np.isin(cls.reshape(rows, cols), (WALL, BORDER, OUTSIDE))
        for r in frames["frames"]:
            at = camera_disc(g, (gx, gy), frame_pose(r), self.ep.cameras.get(r["camera_id"]),
                             judged)
            s.add("diag.camera_stand_free", at is not None and bool(state[at[0]] == 1))
            s.add("grid.camera_cells_free", at is not None and bool((state[at[1]] == 1).all()))
        if drop is not None:
            assert Wd is not None and over is not None
            self.drops(drop, over, state, floor_obs, Wd, frames["frames"])
        objects = self.rec.objects[max(self.rec.objects)]["objects"] \
            if "O8" in self.caps and self.rec.objects else []
        for ok in region_set(g, [o for o in objects if o.get("state") != "struck"]):
            s.add("features.region_set", ok)
        if sim is None:
            return
        ref = self.floor_reference()
        if ref is not None and frames["frames"]:
            x, y = np.mean([frame_pose(r)[:2, 3] for r in frames["frames"]], axis=0)
            # floor_z_m is a map-frame z: through the same similarity as the cameras
            floor = float(sim.point([x, y, fz])[2])
            s.add("grid.floor_height", abs(floor - ref))
            s.info["floor_z_world_m"] = floor
            s.info["floor_reference_m"] = ref
        if W is None or cls is None or self.plan is None:
            return
        st, ob, fo = state.ravel(), obs.ravel(), floor_obs.ravel()
        floorish = (cls == FLOOR) | (cls == DOOR)
        seen = st != 0
        for ok in np.concatenate([st[seen & floorish] == 1, st[seen & (cls == WALL)] == 2]):
            s.add("grid.floor_plan_agreement", bool(ok))
        # every free floor cell counts: one free by rule (2) has no observed floor, a miss
        for ok in fo[(st == 1) & floorish] == 1:
            s.add("grid.floor_observed", bool(ok))
        for ok in st[(cls == WALL) & (ob > 0)] == 2:
            s.add("grid.band_occupied", bool(ok))
        s.add("grid.floor_false_obstacles",
              self.false_obstacles(W, cls, st == 2, ob > 0, frames["frames"], fz))
        passages = [(sim.point([*pg["centre_m"], fz])[:2], sim.s * float(pg["width_m"]))
                    for pg in g["passages"]]
        for door in self.plan.doors:
            near = np.linalg.norm(W - door.centre, axis=1) <= self.p.door_m
            if not (near & seen).any():
                continue
            found = [(float(np.linalg.norm(c - door.centre)), w) for c, w in passages
                     if np.linalg.norm(c - door.centre) <= self.p.door_m]
            s.add("passages.door_recall", bool(found))
            if found:
                dist, width = min(found)
                s.add("passages.geometry", dist <= self.p.door_centre_tol_m
                      and abs(width - door.width) <= self.p.door_width_tol_m)

    def false_obstacles(self, W: Arr, cls: Arr, occupied: Any, observed: Any,
                        frames: list[dict[str, Any]], fz: float) -> int:
        """Occupied cells, and present objects lower than ``low_object_m``, on open floor: floor
        of the floor plan, more than one cell from every truth object's footprint, observed, in
        some keyframe camera's horizontal field of view (the band's frustum, projected)."""
        assert self.al is not None
        sim = self.al[0]
        cell = float(self.rec.grid["cell_m"]) * sim.s  # type: ignore[index]
        open_floor = (cls == FLOOR) & observed
        for t in self.truth_objects:
            half = (np.asarray(t.size[:2], dtype=float) / 2.0) if t.size is not None \
                else np.zeros(2)
            near = np.all(np.abs(W - t.centre[:2]) <= half + cell, axis=1)
            open_floor &= ~near
        seen = np.zeros(len(W), dtype=bool)
        for r in frames:
            cam, T = self.ep.cameras.get(r["camera_id"]), sim.pose(frame_pose(r))
            if cam is None:
                continue
            v = W - T[:2, 3]
            b = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
            d = (b - optical_yaw_deg(T[:3, :3]) + 180.0) % 360.0 - 180.0
            seen |= np.abs(d) <= hfov_deg(cam) / 2.0
        count = int((occupied & open_floor & seen).sum())
        if "O8" in self.caps and self.rec.objects:
            final = self.rec.objects[max(self.rec.objects)]
            for o in final["objects"]:
                if o.get("state") == "struck" or float(o["size_m"][2]) >= self.p.low_object_m:
                    continue
                c = o["centre_m"]
                if abs(float(c[2]) - float(o["size_m"][2]) / 2.0 - fz) > self.p.low_object_m:
                    continue  # not floor-standing
                w = sim.point(c)[:2]
                i = int(np.argmin(np.linalg.norm(W - w, axis=1)))
                count += int(bool(open_floor[i] and seen[i]))
        return count

    def grid_ids(self) -> None:
        """grid.id_stability over the grids read after consecutive updates (``grid_id_matches``)."""
        for a, b in itertools.pairwise(sorted(self.rec.grids)):
            for ok in grid_id_matches(self.rec.grids[a], self.rec.grids[b]):
                self.s.add("grid.id_stability", ok)

    # ---- O8 ---------------------------------------------------------------------------------
    def compared(self, o: dict[str, Any], t: TruthObject) -> Arr:
        """The world point of map object ``o`` that truth ``t``'s position stands for: the box
        centre, or for a base-origin truth the centre xy at the box bottom."""
        assert self.al is not None
        c = [float(v) for v in o["centre_m"]]
        if t.origin == "base":
            c[2] -= float(o["size_m"][2]) / 2.0
        return self.al[0].point(c)

    def error(self, o: dict[str, Any], t: TruthObject) -> float:
        return float(np.linalg.norm(self.compared(o, t) - t.centre))

    def match(self, objs: list[dict[str, Any]], same: bool) -> dict[int, TruthObject]:
        """Map object id -> nearest truth object within match_m (with the same label if
        ``same``)."""
        out: dict[int, TruthObject] = {}
        for o in objs:
            cands = [(self.error(o, t), i, t)
                     for i, t in enumerate(self.truth_objects)
                     if not same or self.p.labels.same(o["label"], t.label)]
            cands = [c for c in cands if c[0] <= self.p.match_m]
            if cands:
                out[int(o["id"])] = min(cands, key=lambda c: (c[0], c[1]))[2]
        return out

    def objects(self) -> None:
        s = self.s
        if self.rec.objects_s is not None:
            s.add("reads.latency", self.rec.objects_s)
        if self.al is None or not self.truth_objects:
            return
        sim = self.al[0]
        final = self.rec.objects[max(self.rec.objects)]
        live = [o for o in final["objects"] if o.get("state") != "struck"]
        nearest = self.match(live, same=False)
        for o in live:
            if int(o["id"]) in nearest:
                s.add("objects.label_agreement",
                      self.p.labels.same(o["label"], nearest[int(o["id"])].label))
        matched = self.match(live, same=True)
        for o in live:
            t = matched.get(int(o["id"]))
            if t is not None:
                s.add("objects.centre_error", self.error(o, t))
        surfaces = {int(x["id"]): x for x in final.get("surfaces", [])}

        by_id = {int(o["id"]): o for o in live}

        def names(ref: dict[str, Any], t: TruthObject, wanted: str | None) -> bool:
            """Whether the object that a relation of ``t`` names is at the place of truth object
            ``wanted``: nearer to it than to any other but ``t``, within match_m."""
            o = by_id.get(int(ref["id"]))
            others = [q for q in self.truth_objects if q is not t]
            if o is None or not others:
                return False
            near = min(others, key=lambda q: self.error(o, q))
            return near.id == wanted and self.error(o, near) <= self.p.match_m

        for o in live:
            t = matched.get(int(o["id"]))
            if t is None:
                continue
            sup, ins = o.get("supported_by"), o.get("inside_of")
            if sup and sup["kind"] == "surface" and int(sup["id"]) in surfaces \
                    and t.support_z is not None:
                c = o["centre_m"]
                z = sim.point([c[0], c[1], surfaces[int(sup["id"])]["height_m"]])[2]
                s.add("objects.support_height", abs(float(z) - t.support_z))
            if t.parent is None and t.support_z is None:
                continue  # the truth does not say what it rests on
            s.add("objects.relations",
                  bool(sup) and (sup["kind"] == "surface" or names(sup, t, t.parent)))
            holder = lies_in(t, self.truth_objects)
            if holder is not None:
                s.add("objects.relations", names(ins, t, holder) if ins else holder == "")
        s.info["objects"] = self.object_report(live, nearest, matched, surfaces)
        for a, b in itertools.pairwise(sorted(self.rec.objects)):
            ma = {t.id: oid for oid, t in self.match(self.rec.objects[a]["objects"], True).items()}
            mb = {t.id: oid for oid, t in self.match(self.rec.objects[b]["objects"], True).items()}
            for tid in sorted(set(ma) & set(mb)):
                s.add("objects.id_stability", ma[tid] == mb[tid])

    def object_report(self, live: list[dict[str, Any]], nearest: dict[int, TruthObject],
                      matched: dict[int, TruthObject],
                      surfaces: dict[int, dict[str, Any]]) -> dict[str, Any]:
        """Per truth object: the map object matched to it (same label within match_m, else the
        nearest within match_m), the centre error, the label agreement and the support-height
        error; then the map objects matched to no truth object. No images, no paths."""
        assert self.al is not None
        sim, rule = self.al[0], self.p.labels
        by_id = {int(o["id"]): o for o in live}

        def world(o: dict[str, Any]) -> list[float]:
            return [round(float(v), 4) for v in sim.point(o["centre_m"])]

        def best(pairs: dict[int, TruthObject], t: TruthObject) -> int | None:
            ids = [oid for oid, tt in pairs.items() if tt is t]
            return min(ids, key=lambda i: self.error(by_id[i], t), default=None)

        truth_rows, used = [], set()
        for t in self.truth_objects:
            oid = best(matched, t)
            if oid is None:
                oid = best(nearest, t)
            row: dict[str, Any] = {
                "name": t.id, "label": t.label, "canonical": rule.canon(t.label),
                "centre_world": [round(float(v), 4) for v in t.centre],
                "size_world": None if t.size is None else [float(v) for v in t.size],
                "origin": t.origin, "matched": None, "centre_error_m": None,
                "xy_error_m": None, "bottom_z_error_m": None, "centre_z_error_m": None,
                "label_agreed": None,
                "support_height_error_m": None}
            if oid is not None:
                o = by_id[oid]
                used.add(oid)
                row["matched"] = {
                    "id": oid, "label": o["label"], "canonical": rule.canon(o["label"]),
                    "detected_as": o.get("detected_as"), "centre_world": world(o),
                    "size": o.get("size_m"), "mean_rgb": o.get("mean_rgb"),
                    "state": o.get("state"), "supported_by": o.get("supported_by"),
                    "inside_of": o.get("inside_of")}
                d = self.compared(o, t) - t.centre
                row["centre_error_m"] = float(np.linalg.norm(d))
                row["xy_error_m"] = float(np.linalg.norm(d[:2]))
                row["bottom_z_error_m" if t.origin == "base" else "centre_z_error_m"] = \
                    abs(float(d[2]))
                row["label_agreed"] = rule.same(o["label"], t.label)
                sup = o.get("supported_by")
                if sup and sup["kind"] == "surface" and int(sup["id"]) in surfaces \
                        and t.support_z is not None:
                    c = o["centre_m"]
                    z = sim.point([c[0], c[1], surfaces[int(sup["id"])]["height_m"]])[2]
                    row["support_height_error_m"] = abs(float(z) - t.support_z)
            truth_rows.append(row)
        unmatched = [{"id": int(o["id"]), "label": o["label"], "canonical": rule.canon(o["label"]),
                      "centre_world": world(o)} for o in live if int(o["id"]) not in used]
        return {"truth": truth_rows, "unmatched_map": unmatched}

    # ---- O10 --------------------------------------------------------------------------------
    def dry_runs(self) -> None:
        """The C12 latency target stays O10's test (high_level_spec.md §12): a dry run never
        waits behind fusion, so its one-frame latency while an update runs joins
        interactive.latency_under_load, as a ratio of medians to idle and in the absolute p90."""
        s, rec = self.s, self.rec
        for x in rec.busy_dry_s:
            s.add("interactive.latency_under_load#abs_s", x)
        if rec.idle_dry_s and rec.busy_dry_s:
            s.add("interactive.latency_under_load#ratio",
                  float(np.median(rec.busy_dry_s)) / float(np.median(rec.idle_dry_s)))

    # ---- O7 ---------------------------------------------------------------------------------
    def analyse(self) -> None:
        s, rec = self.s, self.rec
        for x in rec.busy_analyse_s:
            s.add("interactive.latency_under_load#abs_s", x)
        if rec.idle_analyse_s and rec.busy_analyse_s:
            s.add("interactive.latency_under_load#ratio",
                  float(np.median(rec.busy_analyse_s)) / float(np.median(rec.idle_analyse_s)))
        if rec.labelled_s:
            s.add("analysis.labels_latency", float(np.divide(*np.median(rec.labelled_s, axis=0))))
        self.label_match()
        self.range_scan()

    def range_scan(self) -> None:
        """analysis.range_scan_error (evaluation.md, C11): each obstacle beam's end, in the world
        through ``T_level_cam`` and the frame's truth pose, against the floor plan's wall along
        its direction, relative to the wall's range."""
        if self.plan is None or not self.plan.walls:
            return
        for name, body in self.rec.analyses:
            T = self.by_name[name].truth
            if T is None:
                continue
            R = T[:3, :3] @ mat4(body["T_level_cam"])[:3, :3].T  # level camera frame -> world
            for beam in body.get("range_scan") or []:
                if beam["kind"] != "obstacle" or beam["range_m"] is None:
                    continue
                b = math.radians(float(beam["bearing_deg"]))
                v = float(beam["range_m"]) * (R @ np.array([math.cos(b), math.sin(b), 0.0]))
                truth = ray_cast(self.plan, T[:2, 3], math.degrees(math.atan2(v[1], v[0])))
                if truth:
                    self.s.add("analysis.range_scan_error",
                               abs(math.hypot(v[0], v[1]) - truth) / truth)

    def label_match(self) -> None:
        """analysis.label_match and analysis.label_candidates (evaluation.md, C14): per client label of each keyframe analysed
        with the labels of the truth objects in view, whether its ``matches`` entry names a
        returned object whose ``centre_m``, through ``T_level_cam`` and the frame's truth pose,
        and whose ``centre_cam_m``, through that truth pose, each lie within LABEL_MATCH_M of
        the centre of the same truth object of that label in view (objects_in_view); a null
        entry is a miss; labels of no truth object in view are skipped. For label_candidates one of
        the entry's ``candidates`` is to name such an object."""
        rule = self.p.labels
        for name, body in self.rec.analyses:
            f = self.by_name[name]
            if f.truth is None:
                continue
            seen = objects_in_view(f, self.ep.cameras.get(f.camera_id), self.truth_objects,
                                   self.plan)
            objs = {int(o["id"]): o for o in body.get("objects") or []}
            level = f.truth @ inv_T(mat4(body["T_level_cam"]))
            for m in body.get("matches") or []:
                truths = [t for t in seen if rule.canon(t.label) == rule.canon(m["label"])]
                if not truths:
                    continue
                right = {i for i, o in objs.items() if any(
                    placed_error(level, o["centre_m"], o, t) <= LABEL_MATCH_M
                    and placed_error(f.truth, o["centre_cam_m"], o, t) <= LABEL_MATCH_M
                    for t in truths)}
                self.s.add("analysis.label_match", m["object_id"] in right)
                self.s.add("analysis.label_candidates",
                           any(c["object_id"] in right for c in m["candidates"]))


def placed_error(T: Arr, centre: list[float], o: dict[str, Any], t: TruthObject) -> float:
    """The distance of analysis object ``o``'s ``centre``, taken into the world by ``T``, from
    truth ``t``'s position: the box centre, or for a base-origin truth the box bottom."""
    c = T[:3, :3] @ np.asarray(centre, dtype=np.float64) + T[:3, 3]
    if t.origin == "base":
        c[2] -= float(o["size_m"][2]) / 2.0
    return float(np.linalg.norm(c - t.centre))


def grid_id_matches(ga: dict[str, Any], gb: dict[str, Any]) -> list[bool]:
    """Per region (and passage) of grid ``ga`` whose geometry grid ``gb`` keeps (a region of the
    same area within 2 % and centroid within one cell; a passage of the same centre and width
    within one cell): whether it kept its id."""
    out = []
    cell = float(ga["cell_m"])
    for ra in ga["regions"]:
        ca = np.mean(np.asarray(ra["polygon_m"], dtype=float), axis=0)
        same = [rb for rb in gb["regions"]
                if abs(float(rb["area_m2"]) - float(ra["area_m2"])) <= 0.02 * float(ra["area_m2"])
                and np.linalg.norm(np.mean(np.asarray(rb["polygon_m"], dtype=float), axis=0)
                                   - ca) <= cell]
        if same:
            out.append(any(rb["id"] == ra["id"] for rb in same))
    for pa in ga["passages"]:
        same = [pb for pb in gb["passages"]
                if np.linalg.norm(np.asarray(pb["centre_m"]) - np.asarray(pa["centre_m"])) <= cell
                and abs(float(pb["width_m"]) - float(pa["width_m"])) <= cell]
        if same:
            out.append(any(pb["id"] == pa["id"] for pb in same))
    return out


def has(caps: set[str], need: str) -> bool:
    """``need`` is one group or alternatives joined by ``|`` (e.g. ``O3|O3-jobs``)."""
    return any(c in caps for c in need.split("|"))


def missing_for(d: Def, caps: set[str], plan: FloorPlan | None) -> str | None:
    lack = [c for c in d.needs if not has(caps, c)]
    if lack:
        return "capability " + ", ".join(lack)
    if d.floorplan and (plan is None or not plan.has_rooms):
        return "floor plan (house JSON with rooms)"
    return None


def run_metrics(samples: Samples, caps: set[str], plan: FloorPlan | None,
                targets: Targets) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for d in DEFS:
        miss = missing_for(d, caps, plan) or samples.missing.get(d.id)
        out[d.id] = verdict(d, samples.values, miss, targets)
    return out


def overall(runs: list[tuple[Samples, dict[str, dict[str, Any]]]],
            targets: Targets) -> dict[str, dict[str, Any]]:
    """Each metric over the pooled samples of the runs where it was measurable."""
    out: dict[str, dict[str, Any]] = {}
    for d in DEFS:
        present = [(smp, m[d.id]) for smp, m in runs if d.id in m]
        if not present:
            continue
        measurable = [smp for smp, r in present if r["status"] != "not_measurable"]
        if not measurable:
            out[d.id] = verdict(d, None, present[0][1]["missing"], targets)
            continue
        pooled = {k: [v for smp in measurable for v in smp.values.get(k, [])]
                  for k in d.sample_keys()}
        out[d.id] = verdict(d, pooled, None, targets)
    return out
