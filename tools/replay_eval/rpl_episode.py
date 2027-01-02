"""Read one robot-guide episode folder: frame sets, the replay plan, cameras and the simulator truth
of every frame.

Replay plan: every set with a views.json, in time order (humanoid ``stamp``, else file-name time,
else set folder order), is one update, except every ``holdout_every``-th frame, which is located
right after it. Sets named ``loc*`` / ``look*`` are locate-only. ``oms/agent_requests.jsonl`` is a
log of shell commands, not of API requests, and is not used.

Truth pose of a frame (README "Assumptions"):
* start frame -> world: the truth base pose at the run's first frame (floor robots: its yaw and
  (x, y) at ``floor_z``; the arm: the full base pose, refined by a rigid fit of the views positions
  to the matched truth camera positions, since its kinematics are exact);
* time: the humanoid's ``stamp``; the base's time is where the truth base track, relative to the
  start pose, best matches the views ``base`` odometry [x, y, yaw] within the set's time window;
  the arm's is where the truth camera track is nearest the views position within that window;
* position: the truth camera optical centre ``cams[<camera>]`` at that time;
* orientation: the truth link ``rotation_body[<kind>]`` turned into the optical frame, else the
  views.json rotation composed with the start pose.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rpl_floorplan import TruthObject, find_house, resting
from rpl_geometry import (
    R_LINK_OPT,
    Arr,
    inv_T,
    make_T,
    mat4,
    mean_rotation,
    quat_to_R,
    rigid_fit,
    rot_z,
    umeyama,
    yaw_of_R,
)
from rpl_images import ImageError, exif_focal_px, image_size
from rpl_layout import LayoutError, need


@dataclass
class Frame:
    run: str
    set: str
    file: str
    path: Path
    name_time: float | None
    stamp: float | None
    # the recorded optical pose in the run's start frame (views.json, or a v2 sidecar's): never
    # sent, it only helps to find the truth pose
    pose: Arr
    width: int
    height: int
    odom: tuple[float, float, float] | None = None  # views "base": [x, y, yaw rad]
    truth_t: float | None = None  # time of the matched truth sample
    intrinsics: dict[str, float] = field(default_factory=dict)
    camera_id: str = ""
    truth: Arr | None = None  # T_world_cam
    truth_source: str = ""
    depth_path: Path | None = None  # v2 layout: the sidecar's depth image (sent with analyses only)

    @property
    def has_pose(self) -> bool:
        """A recorded pose is known (a v2 sidecar may have none)."""
        return bool(np.isfinite(self.pose).all())

    @property
    def name(self) -> str:
        """The frame's name in API requests: unique within the episode."""
        return f"{self.run}/{self.set}/{Path(self.file).stem}"

    @property
    def time(self) -> float | None:
        return self.stamp if self.stamp is not None else self.name_time


@dataclass
class FrameSet:
    run: str
    name: str
    variant: str
    frames: list[Frame]
    folder_index: int = 0

    @property
    def key(self) -> str:
        return f"{self.run}/{self.name}"

    @property
    def time(self) -> float | None:
        times = [f.time for f in self.frames if f.time is not None]
        return min(times) if times else None


@dataclass
class Event:
    op: str  # update | locate
    set_key: str
    files: list[str] | None  # a subset of the set's files, or None for all
    accept_if: dict[str, Any] | None = None  # v2: the job's own gate
    job_id: str | None = None  # v2: the recorded job
    measured_s: float | None = None  # v2: the recorded job's measured time


@dataclass
class Track:
    """The truth ``robot`` lines as arrays."""

    t: Arr
    base_pos: Arr
    base_R: Arr  # (n, 3, 3)
    cam: Arr  # (n, 3)
    bodies: list[dict[str, Any]]

    def index(self, t: float) -> int:
        i = int(np.searchsorted(self.t, t))
        if i == 0:
            return 0
        if i >= len(self.t):
            return len(self.t) - 1
        return i if self.t[i] - t < t - self.t[i - 1] else i - 1

    def window(self, lo: float, hi: float) -> Any:
        return np.nonzero((self.t >= lo) & (self.t <= hi))[0]

    def base_at(self, t: float) -> Arr:
        return np.array([np.interp(t, self.t, self.base_pos[:, k]) for k in range(3)])

    def cam_at(self, t: float) -> Arr:
        return np.array([np.interp(t, self.t, self.cam[:, k]) for k in range(3)])

    def match(self, p_hat: Arr, lo: float, hi: float) -> tuple[Arr, float]:
        """The truth camera sample within [lo, hi] nearest ``p_hat``, and its time (frames are
        taken while still, so a sample sits where the frame was taken)."""
        idx = self.window(lo, hi)
        if len(idx) == 0:
            mid = (lo + hi) / 2.0
            return self.cam_at(mid), mid
        k = int(idx[int(np.argmin(np.linalg.norm(self.cam[idx] - p_hat, axis=1)))])
        return self.cam[k].copy(), float(self.t[k])

    def match_odometry(self, T_ws: Arr, odom: tuple[float, float, float], lo: float, hi: float,
                       yaw_weight_m: float, yaw_ref: float | None = None) -> float:
        """The time in [lo, hi] whose base pose, in the start frame, best matches ``odom``.
        ``yaw_ref`` is the truth base yaw at odometry yaw 0 (default: the start pose's yaw)."""
        idx = self.window(lo, hi)
        if len(idx) == 0:
            return (lo + hi) / 2.0
        R0, t0 = T_ws[:3, :3], T_ws[:3, 3]
        rel = (self.base_pos[idx] - t0) @ R0  # R0^T (p - t0), row-wise
        yaw0 = yaw_of_R(R0) if yaw_ref is None else yaw_ref
        best, best_t = math.inf, float(self.t[idx[0]])
        for k, i in enumerate(idx):
            dyaw = (yaw_of_R(self.base_R[i]) - yaw0 - odom[2] + math.pi) % (2 * math.pi) - math.pi
            cost = math.hypot(math.hypot(rel[k, 0] - odom[0], rel[k, 1] - odom[1]),
                              yaw_weight_m * dyaw)
            if cost < best:
                best, best_t = cost, float(self.t[i])
        return best_t


@dataclass
class Episode:
    id: str
    root: Path
    robot: str
    kind: str
    camera_name: str
    scene: str
    floor_z: float | None
    worktop_z: float | None
    meta: dict[str, Any]
    sets: dict[str, FrameSet]
    events: list[Event]
    cameras: dict[str, dict[str, Any]]
    track: Track
    objects_lines: list[dict[str, Any]]
    start_poses: dict[str, Arr]
    warnings: list[str]
    passed: bool | None = None  # from meta.json or verdict.md; None when neither says
    placement: str = ""  # meta.placement, e.g. "worktop"
    odom_scale: dict[str, float] = field(default_factory=dict)  # run -> truth / odometry
    mount_rot_spread_deg: float | None = None  # median spread of the per-frame mount estimates
    version: int = 1  # episode layout: 1 (views.json sets) or 2 (frames/ sidecars, oms/jobs.json)
    # the worktop top's world extent [[x_min, y_min], [x_max, y_max]] (hello worktop.bounds)
    worktop_bounds: Arr | None = None
    # why those bounds cannot be used (absent, unparsed, or failing the hello block's own
    # centroid and area checks), or None: grid.drops is then not measured, with this reason
    worktop_issue: str | None = None

    def frames(self, event: Event) -> list[Frame]:
        fs = self.sets[event.set_key].frames
        if event.files is None:
            return list(fs)
        keep = set(event.files)
        return [f for f in fs if f.file in keep]

    def all_frames(self) -> list[Frame]:
        return [f for s in self.sets.values() for f in s.frames]

    def truth_objects(self, layout: dict[str, Any]) -> list[TruthObject]:
        """Objects of the last ``objects`` line (arm scenes, which have no floor plan)."""
        if not self.objects_lines:
            return []
        keys = layout["truth"]
        bodies = need(self.objects_lines[-1], keys["bodies"], "truth.jsonl objects line")
        out: list[TruthObject] = []
        for name, body in bodies.items():
            pos = np.asarray(need(body, keys["pos"], f"objects bodies.{name}"), dtype=float)
            support = None
            if self.worktop_z is not None and 0.0 <= pos[2] - self.worktop_z <= 0.3:
                support = self.worktop_z
            label = re.sub(r"[\d_\-.]+$", "", name) or name
            size, quat = body.get("size"), body.get(keys["quat"])
            out.append(TruthObject(name, label, pos, support_z=support,
                                   size=None if size is None else np.asarray(size, dtype=float),
                                   origin=str(layout["object_origin"]),
                                   R=None if quat is None
                                   else quat_to_R(quat, keys["quat_order"])))
        resting(out)
        return out

    @property
    def worktop(self) -> TruthObject | None:
        """The worktop's top as a thin thing that hides the floor below it, when the truth gives
        its extent."""
        if self.worktop_z is None or self.worktop_bounds is None:
            return None
        lo, hi = self.worktop_bounds
        return TruthObject("worktop", "worktop", np.array([*(lo + hi) / 2.0, self.worktop_z - 0.01]),
                           size=np.array([*(hi - lo), 0.01]), origin="base")


def worktop_bounds(worktop: Any, keys: dict[str, Any]) -> Arr | None:
    """The worktop top's world extent from the hello block's ``worktop.bounds``: two corners
    ``[[x_min, y_min], [x_max, y_max]]`` (a z beyond them is ignored), or ``{min, max}``; None
    when absent or not of that shape."""
    if not isinstance(worktop, dict):
        return None
    b = worktop.get(keys.get("worktop_bounds", "bounds"))
    if isinstance(b, dict):
        b = [b.get("min"), b.get("max")]
    try:
        corners = np.array([[float(v) for v in c[:2]] for c in b], dtype=np.float64)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        return None
    if corners.shape != (2, 2) or not np.all(corners[1] > corners[0]):
        return None
    return corners


WORKTOP_AREA_REL_TOL = 0.1  # worktop.area_m2 against the bounds' area, relative


def worktop_issue(worktop: Any, keys: dict[str, Any]) -> str | None:
    """Why the hello block's ``worktop.bounds`` cannot be used as the top's extent, or None.

    The bounds are checked against the same block: ``worktop.centroid`` must lie inside them, and
    their area must agree with ``worktop.area_m2`` within 10 % (the drop is modelled as the floor
    past a rectangular top; any other shape, or a mismatch, is not guessed at). A missing key is
    an issue too: the bounds are never used unchecked."""
    name = keys.get("worktop_bounds", "bounds")
    if not isinstance(worktop, dict) or name not in worktop:
        return f"worktop.{name} absent"
    b = worktop_bounds(worktop, keys)
    if b is None:
        return f"worktop.{name} does not parse as [[x_min, y_min], [x_max, y_max]] or {{min, max}}"
    cname, aname = keys.get("worktop_centroid", "centroid"), keys.get("worktop_area", "area_m2")
    try:
        c = np.array([float(v) for v in worktop[cname][:2]], dtype=np.float64)
        area = float(worktop[aname])
    except (KeyError, TypeError, ValueError, IndexError):
        return f"worktop.{cname} and worktop.{aname} are needed to check worktop.{name}"
    if c.shape != (2,) or not np.all((c >= b[0]) & (c <= b[1])):
        return f"worktop.{cname} {c.tolist()} lies outside worktop.{name} {b.tolist()}"
    box = float(np.prod(b[1] - b[0]))
    if abs(box - area) > WORKTOP_AREA_REL_TOL * max(box, area):
        return (f"worktop.{name} area {box:.3f} m² disagrees with worktop.{aname} {area:.3f} m² "
                f"(the top is not the rectangle of its bounds)")
    return None


def parse_name_time(file: str, layout: dict[str, Any]) -> float | None:
    """Epoch seconds of the first ``YYYYMMDD-HHMMSS`` (local time) in a file name, or None."""
    m = re.search(layout["frame_time"]["pattern"], file)
    if m is None:
        return None
    tz = timezone(timedelta(hours=float(layout["frame_time"]["utc_offset_h"])))
    try:
        when = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None
    return when.replace(tzinfo=tz).timestamp()


def read_jsonl(path: Path) -> list[Any]:
    out: list[Any] = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise LayoutError(f"{path}:{n}: not JSON ({e})") from e
    return out


def view_entry(value: Any, keys: dict[str, str],
               where: str) -> tuple[Arr, float | None, tuple[float, float, float] | None, str]:
    """(pose, stamp, odometry, variant) of one views.json value."""
    if isinstance(value, list):
        return mat4(value), None, None, "arm"
    pose = mat4(need(value, keys["pose"], where))
    stamp = value.get(keys["stamp"])
    base = value.get(keys["base"])
    odom = None if base is None else (float(base[0]), float(base[1]), float(base[2]))
    variant = "humanoid" if stamp is not None else "base" if odom is not None else "dict"
    return pose, None if stamp is None else float(stamp), odom, variant


def read_sets(root: Path, layout: dict[str, Any], warnings: list[str]) -> dict[str, FrameSet]:
    files = layout["files"]
    runs = root / files["runs"]
    if not runs.is_dir():
        raise LayoutError(f"{root}: no folder {files['runs']}")
    sets: dict[str, FrameSet] = {}
    for index, views_path in enumerate(sorted(runs.glob(f"*/*/{files['views']}"))):
        set_dir = views_path.parent
        run, name = set_dir.parent.name, set_dir.name
        views = json.loads(views_path.read_text())
        if not isinstance(views, dict):
            raise LayoutError(f"{views_path}: expected an object keyed by image file name")
        on_disk = {p.name for p in set_dir.iterdir()
                   if p.suffix.lower() in files["frame_suffixes"]}
        frames: list[Frame] = []
        variant = "empty"
        for file, value in views.items():
            if file not in on_disk:
                warnings.append(f"{views_path}: '{file}' has no image file; skipped")
                continue
            pose, stamp, odom, variant = view_entry(value, layout["views"],
                                                    f"{views_path}['{file}']")
            path = set_dir / file
            data = path.read_bytes()
            try:
                width, height = image_size(data)
            except ImageError as e:
                raise LayoutError(f"{path}: {e}") from e
            frame = Frame(run, name, file, path, parse_name_time(file, layout), stamp, pose,
                          width, height, odom)
            fxy = exif_focal_px(data, layout["exif_default_unit"])
            if fxy is not None:
                frame.intrinsics = {"exif_fx": fxy[0], "exif_fy": fxy[1]}
            frames.append(frame)
        for extra in sorted(on_disk - set(views)):
            warnings.append(f"{set_dir}: '{extra}' is not in views.json; skipped")
        frames.sort(key=lambda f: (f.stamp if f.stamp is not None else math.inf, f.file))
        sets[f"{run}/{name}"] = FrameSet(run, name, variant, frames, index)
    if not sets:
        raise LayoutError(f"{runs}: no <run>/<set>/{files['views']}")
    return sets


CAL_NUMBER = r"\s*[=:]?\s*(-?[0-9]+(?:\.[0-9]+)?)"


def calibration_md(text: str) -> dict[str, float] | None:
    """The intrinsics a ``robot_control/<robot>/calibration.md`` states in its prose: ``fx``,
    ``fy`` (``fx = fy = 270``), ``cx`` and ``cy`` each with one value (``=``, ``:`` or a space
    before it), and the image size ``W x H`` when it states one; None when any of the four is
    missing or stated twice with different values (a calibration of several cameras)."""
    def one(pattern: str) -> float | None:
        vals = {float(v) for v in re.findall(pattern, text, re.IGNORECASE)}
        return vals.pop() if len(vals) == 1 else None

    k = {"fx": one(r"\bfx\b(?:\s*=\s*fy\b)?" + CAL_NUMBER), "fy": one(r"\bfy\b" + CAL_NUMBER),
         "cx": one(r"\bcx\b" + CAL_NUMBER), "cy": one(r"\bcy\b" + CAL_NUMBER)}
    if any(v is None for v in k.values()):
        return None
    out: dict[str, float] = {n: float(v) for n, v in k.items()}  # type: ignore[arg-type]
    sizes = set(re.findall(r"\b([0-9]{2,5})\s*[x×]\s*([0-9]{2,5})\b", text))
    if len(sizes) == 1:
        w, h = sizes.pop()
        out.update(width=float(w), height=float(h))
    return out


def read_calibration(root: Path, layout: dict[str, Any]
                     ) -> tuple[dict[str, float], str] | None:
    """The episode's camera calibration (evaluation.md): the first
    ``robot_control/<robot>/calibration.md`` whose prose states intrinsics, with its path."""
    for path in sorted(root.glob(layout["files"]["calibration"])):
        cal = calibration_md(path.read_text(errors="replace"))
        if cal is not None:
            return cal, str(path)
    return None


def assign_cameras(sets: dict[str, FrameSet], spec: dict[str, Any],
                   warnings: list[str], calibration: dict[str, float] | None = None
                   ) -> dict[str, dict[str, Any]]:
    """The API camera of each frame: the episode's calibration (``calibration.md``) at its image
    size (or with no size stated), else the robot's intrinsics table at its image size, else the
    frame's EXIF (fx from FocalLength x FocalPlaneXResolution, c at the image centre), else the
    table scaled to the frame's size."""
    cameras: dict[str, dict[str, Any]] = {}
    ids: dict[tuple[float, ...], str] = {}
    table = spec.get("intrinsics")
    table = table if isinstance(table, dict) else None
    cal = calibration
    for fs in sets.values():
        for f in fs.frames:
            w, h = f.width, f.height
            exif = f.intrinsics
            if cal is not None and cal.get("width", w) == w and cal.get("height", h) == h:
                fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
            elif table is not None and (w, h) == (table["width"], table["height"]):
                fx, fy = float(table["fx"]), float(table["fy"])
                cx, cy = float(table["cx"]), float(table["cy"])
            elif "exif_fx" in exif:
                fx, fy = exif["exif_fx"], exif["exif_fy"]
                cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
            elif table is not None:
                sx, sy = w / float(table["width"]), h / float(table["height"])
                warnings.append(f"{f.path}: {w}x{h} differs from the intrinsics table "
                                f"{table['width']}x{table['height']}; scaled")
                fx, fy = float(table["fx"]) * sx, float(table["fy"]) * sy
                cx = (float(table["cx"]) + 0.5) * sx - 0.5
                cy = (float(table["cy"]) + 0.5) * sy - 0.5
            else:
                raise LayoutError(f"{f.path}: no intrinsics in the robots table and no EXIF "
                                  f"FocalLength/FocalPlaneXResolution")
            key = (float(w), float(h), round(fx, 3), round(fy, 3), round(cx, 3), round(cy, 3))
            if key not in ids:
                ids[key] = f"cam{len(ids)}"
                cameras[ids[key]] = {"fx": key[2], "fy": key[3], "cx": key[4], "cy": key[5],
                                     "width": w, "height": h}
            f.camera_id = ids[key]
            f.intrinsics = {"fx": fx, "fy": fy, "cx": cx, "cy": cy}
    return cameras


def ordered_sets(sets: dict[str, FrameSet]) -> list[FrameSet]:
    """Sets in time order; a set without a time keeps its folder-order place after the set
    before it."""
    folder = sorted(sets.values(), key=lambda s: s.folder_index)
    keyed: list[tuple[float, int, FrameSet]] = []
    last = -math.inf
    for s in folder:
        t = s.time
        last = t if t is not None else last
        keyed.append((last, s.folder_index, s))
    return [s for _, _, s in sorted(keyed, key=lambda k: (k[0], k[1]))]


def plan_events(sets: dict[str, FrameSet], layout: dict[str, Any]) -> list[Event]:
    """One update per set in time order, with every n-th frame held out and located after it;
    locate-only sets are located whole."""
    rp = layout["replay"]
    every = int(rp["holdout_every"])
    events: list[Event] = []
    for s in ordered_sets(sets):
        if not s.frames:
            continue
        if any(s.name.startswith(p) for p in rp["locate_prefixes"]):
            events.append(Event("locate", s.key, None))
            continue
        held = [f.file for i, f in enumerate(s.frames) if every > 0 and (i + 1) % every == 0]
        kept = [f.file for f in s.frames if f.file not in held]
        events.append(Event("update", s.key, kept if held else None))
        if held:
            events.append(Event("locate", s.key, held))
    return events


def read_track(lines: list[Any], camera: str, keys: dict[str, str]) -> Track:
    robot = [x for x in lines if x.get(keys["kind"]) == keys["kind_robot"]]
    if not robot:
        raise LayoutError(f"truth.jsonl: no line with {keys['kind']} = '{keys['kind_robot']}'")
    robot.sort(key=lambda x: float(need(x, keys["t"], "truth.jsonl robot line")))
    ts, pos, rot, cam, bodies = [], [], [], [], []
    for x in robot:
        where = f"truth.jsonl robot line t={x.get(keys['t'])}"
        ts.append(float(x[keys["t"]]))
        pos.append([float(v) for v in need(x, keys["pos"], where)])
        rot.append(quat_to_R(need(x, keys["quat"], where), keys["quat_order"]))
        cam.append([float(v) for v in need(need(x, keys["cams"], where), camera,
                                           f"{where} {keys['cams']}")])
        bodies.append(x.get(keys["bodies"]) or {})
    return Track(np.array(ts), np.array(pos), np.array(rot), np.array(cam), bodies)


def start_pose(track: Track, t: float | None, kind: str, layout: dict[str, Any],
               floor_z: float | None) -> Arr:
    i = 0 if t is None else track.index(t)
    p, R = track.base_pos[i], track.base_R[i]
    if kind in layout["floor_robots"]:
        z = 0.0 if floor_z is None else floor_z
        return make_T(rot_z(yaw_of_R(R)), np.array([p[0], p[1], z]))
    return make_T(R, p)


def set_windows(sets: dict[str, FrameSet]) -> dict[str, tuple[float, float]]:
    """The time window of each timed set: from the set before it to the set after it (2 s
    slack), or 300 s on an open side."""
    timed = sorted((t, s.key) for s in sets.values() if (t := s.time) is not None)
    out: dict[str, tuple[float, float]] = {}
    for k, (t, key) in enumerate(timed):
        lo = timed[k - 1][0] - 2.0 if k > 0 else t - 300.0
        hi = timed[k + 1][0] + 2.0 if k + 1 < len(timed) else t + 300.0
        out[key] = (lo, hi)
    return out


def frame_windows(ep: Episode, layout: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Frame name -> its matching window: +-frame_window_s around its own name time when its set
    names each frame with its own time, else its set's window (``set_windows``)."""
    sets = set_windows(ep.sets)
    slack = float(layout["frame_window_s"])
    out: dict[str, tuple[float, float]] = {}
    for s in ep.sets.values():
        own = len({f.name_time for f in s.frames}) == len(s.frames)
        for f in s.frames:
            if own and f.name_time is not None:
                out[f.name] = (f.name_time - slack, f.name_time + slack)
            elif s.key in sets:
                out[f.name] = sets[s.key]
    return out


def fit_odometry(ep: Episode, frames: list[Frame],
                 layout: dict[str, Any]) -> tuple[Arr, float, float] | None:
    """The run's start pose (yaw and (x, y) at floor_z), the truth / odometry scale, and the truth
    base yaw at odometry yaw 0 (the body's quaternion need not point along its heading), from a
    2-D similarity fit of the views odometry to the truth base track at the frames' name times;
    None when the frames span too little."""
    timed = [(f.odom, f.name_time) for f in frames
             if f.odom is not None and f.name_time is not None]
    if len(timed) < 2:
        return None
    src = np.array([[o[0], o[1], 0.0] for o, _ in timed])
    dst = np.array([[p[0], p[1], 0.0] for p in (ep.track.base_at(t) for _, t in timed)])
    if np.linalg.norm(dst.max(axis=0) - dst.min(axis=0)) < layout["odometry_fit_min_spread_m"]:
        return None
    try:
        sim, _ = umeyama(src, dst, min_ratio=math.inf)  # yaw-only: both frames are z-up
    except ValueError:  # the odometry never moved
        return None
    z = 0.0 if ep.floor_z is None else ep.floor_z
    d = [yaw_of_R(ep.track.base_R[ep.track.index(t)]) - o[2] for o, t in timed]
    yaw_ref = math.atan2(sum(math.sin(a) for a in d), sum(math.cos(a) for a in d))
    return make_T(sim.R, np.array([sim.t[0], sim.t[1], z])), sim.s, yaw_ref


def _match_run(ep: Episode, frames: list[Frame], T_ws: Arr, windows: dict[str, tuple[float, float]],
               layout: dict[str, Any], scale: float = 1.0,
               yaw_ref: float | None = None) -> list[tuple[Arr, float | None, str]]:
    out: list[tuple[Arr, float | None, str]] = []
    for f in frames:
        p_hat = (T_ws @ f.pose)[:3, 3]
        win = windows.get(f.name)
        if f.stamp is not None:
            out.append((ep.track.cam_at(f.stamp), f.stamp, "stamp"))
        elif win is not None and f.odom is not None:
            odom = (f.odom[0] * scale, f.odom[1] * scale, f.odom[2])
            t = ep.track.match_odometry(T_ws, odom, *win, layout["odometry_yaw_weight_m"],
                                        yaw_ref)
            out.append((ep.track.cam_at(t), t, "odometry"))
        elif win is not None:
            pos, t = ep.track.match(p_hat, *win)
            out.append((pos, t, "views position"))
        else:
            out.append((p_hat, None, "views"))
    return out


def _best_shift(ep: Episode, frames: list[Frame], T_ws: Arr,
                windows: dict[str, tuple[float, float]]) -> Arr:
    """``T_ws`` translated by the shift that best lays the views positions on the truth camera
    samples of their sets' windows: each (frame, sample) pair proposes a shift, scored by the
    median distance of every frame to its nearest sample."""
    timed = [f for f in frames if f.name in windows]

    def spread(items: list[Frame], n: int) -> list[Frame]:  # at most n, evenly spaced
        return [items[int(i)] for i in np.unique(np.linspace(0, len(items) - 1, n).round())]

    pairs = [((T_ws @ f.pose)[:3, 3], ep.track.cam[ep.track.window(*windows[f.name])])
             for f in spread(timed, 30)]
    pairs = [(x, s) for x, s in pairs if len(s)]
    best, best_shift = math.inf, np.zeros(3)
    for f in spread(timed, 5):
        p = (T_ws @ f.pose)[:3, 3]
        samples = ep.track.cam[ep.track.window(*windows[f.name])]
        for q in samples:
            shift = q - p
            score = float(np.median([np.min(np.linalg.norm(s - (x + shift), axis=1))
                                     for x, s in pairs]))
            if score < best:
                best, best_shift = score, shift
    return make_T(T_ws[:3, :3], T_ws[:3, 3] + best_shift)


def assign_truth(ep: Episode, layout: dict[str, Any]) -> None:
    """Truth pose of every frame (module docstring)."""
    windows = frame_windows(ep, layout)
    link = layout["rotation_body"].get(ep.kind)
    for run in sorted({s.run for s in ep.sets.values()}):
        frames = [f for s in ep.sets.values() if s.run == run for f in s.frames]
        times = [f.time for f in frames if f.time is not None]
        if not times:
            ep.warnings.append(f"run {run}: no frame time; its start pose is the first truth line")
        t0 = min(times) if times else None
        T_ws, scale, src0 = start_pose(ep.track, t0, ep.kind, layout, ep.floor_z), 1.0, "quat"
        yaw_ref: float | None = None
        body0 = layout["start_link"].get(ep.kind)
        first = ep.track.bodies[0 if t0 is None else ep.track.index(t0)]
        fitted = fit_odometry(ep, frames, layout) if ep.kind in layout["odometry_fit"] else None
        if body0 is not None and body0 in first:
            T_ws = make_T(np.eye(3), np.asarray(need(first[body0], layout["truth"]["pos"],
                                                     f"bodies.{body0}"), dtype=float))
            src0 = f"bodies.{body0}"
        elif fitted is not None:
            (T_ws, scale, yaw_ref), src0 = fitted, "odometry fit"
        ep.odom_scale[run] = scale
        matched = _match_run(ep, frames, T_ws, windows, layout, scale, yaw_ref)
        if src0 == "quat" and ep.kind in layout["refine_start"] and any(
                m[2] == "views position" for m in matched):
            T_ws = _best_shift(ep, frames, T_ws, windows)
            matched = _match_run(ep, frames, T_ws, windows, layout)
            for _ in range(int(layout["refine_iterations"])):  # ICP until the pose settles
                pairs = [(f.pose[:3, 3], m[0]) for f, m in zip(frames, matched, strict=True)
                         if m[2] == "views position"]
                T_new = rigid_fit(np.array([p for p, _ in pairs]),
                                  np.array([q for _, q in pairs]), T_ws[:3, :3])
                settled = bool(np.abs(T_new - T_ws).max() < 1e-10)
                T_ws = T_new
                matched = _match_run(ep, frames, T_ws, windows, layout)
                if settled:
                    break
        ep.start_poses[run] = T_ws
        for f, (pos, t, src) in zip(frames, matched, strict=True):
            f.truth = make_T((T_ws @ f.pose)[:3, :3], pos)
            f.truth_source = src
            f.truth_t = t
    if link:
        orient(ep, link, layout)


def orient(ep: Episode, link: str, layout: dict[str, Any]) -> None:
    """Truth orientations from the link's quaternion at each frame's matched sample: through the
    fixed link -> optical rotation, or, for ``mount_fit`` kinds, through the mount rotation
    estimated from the frames themselves."""
    keys = layout["truth"]
    rows: list[tuple[Frame, Arr]] = []
    for f in ep.all_frames():
        if f.truth_t is None:
            continue
        bodies = ep.track.bodies[ep.track.index(f.truth_t)]
        if link in bodies:
            rows.append((f, quat_to_R(need(bodies[link], keys["quat"], f"bodies.{link}"),
                                      keys["quat_order"])))
    mount = R_LINK_OPT
    if ep.kind in layout["mount_fit"] and rows:
        believed = [R_link.T @ f.truth[:3, :3] for f, R_link in rows  # type: ignore[index]
                    if np.isfinite(f.truth[:3, :3]).all()]  # type: ignore[index]
        if believed:
            mount, ep.mount_rot_spread_deg = mean_rotation(believed)
    for f, R_link in rows:
        assert f.truth is not None
        f.truth[:3, :3] = R_link @ mount


def words_verdict(text: str, v: dict[str, Any]) -> bool | None:
    low = text.lower()
    hits = [(low.find(w), ok) for ok, key in ((True, "pass_words"), (False, "fail_words"))
            for w in v[key] if w in low]
    return min(hits)[1] if hits else None


def read_verdict(root: Path, layout: dict[str, Any]) -> bool | None:
    """meta.json's verdict field when present, else the earliest pass or fail word of
    verdict.md; None when neither says."""
    v = layout["verdict"]
    meta = root / layout["files"]["meta"]
    if meta.is_file():
        data = json.loads(meta.read_text())
        if isinstance(data, dict) and v["meta_key"] in data:
            value = data[v["meta_key"]]
            return value if isinstance(value, bool) else words_verdict(str(value), v)
    path = root / v["file"]
    return words_verdict(path.read_text(), v) if path.is_file() else None


def hello_of(meta: dict[str, Any], keys: dict[str, Any]) -> dict[str, Any]:
    """The simulator's hello block: the first dotted path of ``meta_hello`` holding a dict in
    the meta line (``sim.hello``, then ``hello``), else the meta line itself."""
    paths = keys["meta_hello"]
    for path in [paths] if isinstance(paths, str) else paths:
        node: Any = meta
        for part in path.split("."):
            node = node.get(part) if isinstance(node, dict) else None
        if isinstance(node, dict):
            return node
    return meta


def is_v2(root: Path, layout: dict[str, Any]) -> bool:
    """The skill-v2 layout: runs/<run>/frames/<name>.json sidecars, no views.json."""
    runs = root / layout["files"]["runs"]
    return any(p.name[:1] != "_" for p in runs.glob("*/frames/*.json")) and \
        not any(runs.glob(f"*/*/{layout['files']['views']}"))


def truth_episode(root: Path, layout: dict[str, Any]) -> Episode:
    """The episode as its ``truth.jsonl`` tells it, without its images."""
    keys = layout["truth"]
    lines = read_jsonl(root / layout["files"]["truth"])
    metas = [x for x in lines if x.get(keys["kind"]) == keys["kind_meta"]]
    if not metas:
        raise LayoutError(f"{root}/truth.jsonl: no line with {keys['kind']} = "
                          f"'{keys['kind_meta']}'")
    meta = metas[0]
    robot = str(need(meta, keys["meta_robot"], "truth.jsonl meta line"))
    hello = hello_of(meta, keys)
    robots = layout["robots"]
    if robot not in robots:
        raise LayoutError(f"robot '{robot}' is not in the layout's robots table "
                          f"({', '.join(robots)}); add it with --layout")
    spec = robots[robot]
    worktop = hello.get(keys["worktop"])
    floor_z = hello.get(keys["floor_z"])
    return Episode(
        id=root.name, root=root, robot=robot, kind=str(spec["kind"]),
        camera_name=str(spec["camera"]), scene=str(hello.get(keys["scene"], "")),
        floor_z=None if floor_z is None else float(floor_z),
        worktop_z=float(worktop[keys["worktop_z"]])
        if isinstance(worktop, dict) and keys["worktop_z"] in worktop else None,
        meta=meta, sets={}, events=[], cameras={},
        track=read_track(lines, str(spec["camera"]), keys),
        objects_lines=[x for x in lines if x.get(keys["kind"]) == keys["kind_objects"]],
        start_poses={}, warnings=[], passed=read_verdict(root, layout),
        placement=str(meta.get(keys["meta_placement"]) or ""),
        worktop_bounds=worktop_bounds(worktop, keys), worktop_issue=worktop_issue(worktop, keys))


def load_episode(root: Path, layout: dict[str, Any]) -> Episode:
    if is_v2(root, layout):
        from rpl_episode_v2 import load_v2

        return load_v2(root, layout)
    ep = truth_episode(root, layout)
    ep.sets = read_sets(root, layout, ep.warnings)
    calibration = read_calibration(root, layout)
    if calibration is None:
        ep.warnings.append(f"no {layout['files']['calibration']} states intrinsics: the robots "
                           "table and EXIF give the camera")
    ep.cameras = assign_cameras(ep.sets, layout["robots"][ep.robot], ep.warnings,
                                None if calibration is None else calibration[0])
    ep.events = plan_events(ep.sets, layout)
    ep.meta = {**ep.meta, "calibration": None if calibration is None else calibration[1]}
    assign_truth(ep, layout)
    return ep


def log_summary(path: Path) -> dict[str, Any]:
    """Line count and keys of a JSONL log, never its values."""
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    parsed = []
    for x in lines:
        try:
            parsed.append(json.loads(x))
        except json.JSONDecodeError:
            continue
    return {"lines": len(lines), "json_lines": len(parsed), "keys": _keys(parsed), "used": False}


def _keys(lines: list[Any]) -> list[str]:
    return sorted({k for x in lines if isinstance(x, dict) for k in x})


def dump_layout(root: Path, layout: dict[str, Any]) -> dict[str, Any]:
    """What an episode folder holds, key by key (keys and counts only, never values that could
    carry local paths), without assuming the layout is right."""
    out: dict[str, Any] = {"episode": root.name,
                           "top": sorted(p.name for p in root.iterdir())}
    keys = layout["truth"]
    truth = root / layout["files"]["truth"]
    scene = ""
    if truth.is_file():
        lines = read_jsonl(truth)
        kinds: dict[str, int] = {}
        first: dict[str, Any] = {}
        for x in lines:
            k = str(x.get(keys["kind"]))
            kinds[k] = kinds.get(k, 0) + 1
            first.setdefault(k, x)
        out["truth"] = {"kinds": kinds}
        for k, x in first.items():
            info: dict[str, Any] = {"keys": sorted(x)}
            for sub in (keys["cams"], keys["bodies"]):
                if isinstance(x.get(sub), dict):
                    info[sub] = sorted(x[sub])[:40]
            if k == keys["kind_meta"]:
                info["hello"] = sorted(hello_of(x, keys))
                scene = str(hello_of(x, keys).get(keys["scene"], ""))
            out["truth"][k] = info
    else:
        out["truth"] = f"missing {layout['files']['truth']}"
    house = find_house(root, list(layout["files"]["house"]), scene)
    out["house"] = house.relative_to(root).as_posix() if house else None
    if is_v2(root, layout):
        from rpl_episode_v2 import dump_v2

        out["layout_version"] = 2
        out["runs_v2"] = dump_v2(root, layout)
    sets: list[dict[str, Any]] = []
    runs = root / layout["files"]["runs"]
    for views_path in sorted(runs.glob(f"*/*/{layout['files']['views']}")):
        views = json.loads(views_path.read_text())
        entry: dict[str, Any] = {"set": f"{views_path.parent.parent.name}/"
                                        f"{views_path.parent.name}",
                                 "views_type": type(views).__name__}
        if isinstance(views, dict) and views:
            file, value = next(iter(views.items()))
            entry.update(frames=len(views),
                         name_time_parsed=sum(parse_name_time(f, layout) is not None
                                              for f in views),
                         value=sorted(value) if isinstance(value, dict)
                         else f"{type(value).__name__} of {len(value)}")
            img = views_path.parent / file
            if img.is_file():
                data = img.read_bytes()
                try:
                    entry["size"] = image_size(data)
                    entry["exif_fx_fy"] = exif_focal_px(data, layout["exif_default_unit"])
                except ImageError as e:
                    entry["image_error"] = str(e)
        sets.append(entry)
    out["sets"] = sets
    req = root / layout["files"]["requests"]
    out["requests_log"] = log_summary(req) if req.is_file() else None
    meta = root / layout["files"]["meta"]
    out["meta_json_keys"] = _keys([json.loads(meta.read_text())]) if meta.is_file() else None
    out["verdict_passed"] = read_verdict(root, layout)
    rc = root / "robot_control"
    out["robot_control"] = sorted(str(p.relative_to(rc)) for p in rc.rglob("*")) \
        if rc.is_dir() else []
    try:
        ep = load_episode(root, layout)
    except (LayoutError, ValueError, KeyError, OSError) as e:
        out["load"] = {"error": str(e)}
    else:
        out["load"] = {
            "robot": ep.robot, "kind": ep.kind, "scene": ep.scene, "floor_z": ep.floor_z,
            "worktop_z": ep.worktop_z, "calibration": ep.meta.get("calibration"),
            "worktop_bounds": None if ep.worktop_bounds is None else ep.worktop_bounds.tolist(),
            "worktop_issue": ep.worktop_issue,
            "placement": ep.placement, "cameras": ep.cameras,
            "events": [f"{e.op} {e.set_key}" + ("" if e.files is None else f" ({len(e.files)})")
                       for e in ep.events],
            "frames": len(ep.all_frames()),
            "truth_sources": sorted({f.truth_source for f in ep.all_frames()}),
            "views_vs_truth_m": _views_vs_truth(ep), "odometry_scale": ep.odom_scale,
            "mount_rot_spread_deg": ep.mount_rot_spread_deg,
            "warnings": ep.warnings[:50]}
    return out


def _views_vs_truth(ep: Episode) -> dict[str, float | None]:
    """Median position and rotation difference between the views poses (via the start pose)
    and the truth poses: a check of the start-frame, time and orientation assumptions."""
    pos, rot = [], []
    for f in ep.all_frames():
        if f.truth is None or not f.has_pose:
            continue
        V = ep.start_poses[f.run] @ f.pose
        pos.append(float(np.linalg.norm(V[:3, 3] - f.truth[:3, 3])))
        D = inv_T(V)[:3, :3] @ f.truth[:3, :3]
        rot.append(math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(D)) - 1) / 2)))))
    if not pos:
        return {"pos_m": None, "rot_deg": None}
    return {"pos_m": float(np.median(pos)), "rot_deg": float(np.median(rot))}
