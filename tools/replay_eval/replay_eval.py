#!/usr/bin/env python3
"""Replay evaluator of oh-my-slam (specs/evaluation.md): replays recorded robot-guide episodes
against a running service's public HTTP API and measures the targets against the simulator truth.

Standalone: Python 3.11+ standard library, numpy and requests (jsonschema optional). It imports
nothing from the service. See README.md beside this file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import rpl_cameras
from rpl_api import Api, ApiError, Log
from rpl_episode import Episode, dump_layout, load_episode
from rpl_floorplan import FloorPlan, Raster, find_house, load_house, rasterise, scene_names
from rpl_labels import LabelRule
from rpl_layout import LayoutError, load_layout
from rpl_metrics import (
    Measure,
    Params,
    Samples,
    labels_in_view,
    overall,
    run_metrics,
)
from rpl_replay import GATE, Options, Record, Replayer
from rpl_targets import DEFAULT_TARGETS, Targets
from rpl_up import Recording, load_recording, measure, of_episode
from rpl_validate import DEFAULT_SCHEMA, Validator


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="replay_eval.py", description=__doc__.splitlines()[0])
    p.add_argument("--server", help="service URL, e.g. http://HOST:9091")
    p.add_argument("--machine", default="serving", help="the machine that serves --server: "
                   "'serving' (default) is the serving machine where targets are measured "
                   "(high_level_spec.md section 10); any other name (an M4 Max, a CUDA host) "
                   "labels a result reported separately")
    p.add_argument("--episodes", type=Path, help="folder of e<NNN>/ episodes")
    p.add_argument("--up-recordings", type=Path, help="folder of up recordings (evaluation.md)")
    p.add_argument("--camera-recordings", type=Path,
                   help="folder of recordings of several cameras (evaluation.md)")
    p.add_argument("--house", type=Path, help="ProcTHOR house JSON, or a folder of them named "
                   "after the episodes' scenes (default: the house JSON each episode holds, "
                   "layout files.house)")
    p.add_argument("--map-prefix", default="replay-", help="map name prefix")
    p.add_argument("--out", type=Path, help="result JSON file")
    p.add_argument("--episode", action="append", nargs="+", default=[],
                   help="only these episodes (e.g. e041)")
    p.add_argument("--keep", action="store_true", help="keep the episodes' maps (default: "
                   "delete)")
    p.add_argument("--dump-layout", action="store_true",
                   help="print what each episode folder holds and exit")
    p.add_argument("--layout", type=Path, help="JSON override of the layout table")
    p.add_argument("--targets", type=Path, default=DEFAULT_TARGETS,
                   help="targets file (default examples/targets.json)")
    p.add_argument("--record-requests", type=Path,
                   help="write every request as a request set for tools/evaluate --requests")
    p.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    p.add_argument("--no-jsonschema", action="store_true",
                   help="minimal required-keys validation even if jsonschema is installed")
    p.add_argument("--accept-if", default=json.dumps(GATE),
                   help="accept_if JSON sent with every update when O9 is served (default: the "
                   "gate parameters of evaluation.md; {} checks nothing)")
    p.add_argument("--passing", help="comma-separated passing episodes (C6); default: each "
                   "episode's verdict.md")
    p.add_argument("--wait-s", type=float, default=10.0)
    p.add_argument("--probe-interval-s", type=float, default=0.5)
    p.add_argument("--no-probes", action="store_true", help="no reads while a job runs")
    p.add_argument("--camera", help="intrinsics JSON {fx, fy, cx, cy, width, height} for v2 runs "
                   "with neither calibrate_camera.json nor camera_info_<id>.json")
    p.add_argument("--range-scans", type=int, default=5)
    p.add_argument("--job-timeout-s", type=float, default=1800.0)
    p.add_argument("--timeout-s", type=float, default=300.0, help="per HTTP request")
    p.add_argument("--retries", type=int, default=3, help="retries of a retryable error")
    p.add_argument("--retry-wait-s", type=float, default=2.0)
    p.add_argument("--align-min-spread-m", type=float, default=0.5)
    p.add_argument("--align-full-rotation", action="store_true",
                   help="fit a 3-D rotation from map to world instead of a yaw")
    return p.parse_args(argv)


def select_episodes(root: Path, wanted: list[str]) -> list[Path]:
    eps = sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r"e\d+", p.name))
    if wanted:
        missing = sorted(set(wanted) - {p.name for p in eps})
        if missing:
            raise SystemExit(f"replay_eval: no episode folder {', '.join(missing)} in {root}")
        eps = [p for p in eps if p.name in wanted]
    if not eps:
        raise SystemExit(f"replay_eval: no e<NNN>/ folder in {root}")
    return eps


def recording_folders(root: Path | None) -> list[Path]:
    """The recording subfolders of ``root`` (empty when ``root`` is None)."""
    if root is None:
        return []
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if not folders:
        raise SystemExit(f"replay_eval: no recording in {root}")
    return folders


def house_for(ep: Episode, house: Path | None, layout: dict[str, Any],
              warnings: list[str]) -> FloorPlan | None:
    """The episode's floor plan: from --house when given, else the house JSON the episode holds
    (evaluation.md: ProcTHOR episodes hold it)."""
    if any(ep.scene.startswith(px) for px in layout["no_floorplan_scene_prefixes"]):
        return None
    path: Path | None = None
    if house is None:
        path = find_house(ep.root, list(layout["files"]["house"]), ep.scene)
        if path is None:
            warnings.append("no --house and no house JSON in the episode: floor-plan metrics "
                            "are not measurable")
            return None
    elif house.is_dir():
        found = [house / f"{n}.json" for n in scene_names(ep.scene)
                 if (house / f"{n}.json").is_file()]
        if not found:
            warnings.append(f"no house JSON for scene '{ep.scene}' in {house}")
            return None
        path = found[0]
    else:
        path = house
    return load_house(json.loads(path.read_text()), ep.floor_z,
                      str(layout["house_object_origin"]))


def call_stats(log: Log) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for route in sorted({c.route for c in log.calls}):
        cs = [c for c in log.calls if c.route == route]
        s = np.array([c.seconds for c in cs])
        out[route] = {"n": len(cs), "median_s": float(np.median(s)),
                      "p90_s": float(np.percentile(s, 90)),
                      "errors": sum(1 for c in cs if c.status >= 400)}
    return out


def job_brief(rec: Record) -> list[dict[str, Any]]:
    out = []
    for j in rec.jobs:
        inputs = j.job.get("inputs") or []
        out.append({
            "set": j.set_key, "frames": len(j.names), "job_id": j.job_id,
            "state": j.job.get("state"), "updated_at": j.job.get("updated_at"),
            "readable_s": None if j.t_readable is None else j.t_readable - j.t_start,
            "total_s": None if j.t_end is None else j.t_end - j.t_start,
            "rejected": {i["name"]: i["reason"] for i in inputs if i["status"] == "rejected"},
            "quality": j.job.get("quality"), "error": j.error,
            "recorded_job_id": j.job_id_recorded, "recorded_s": j.recorded_s})
    return out


def fmt(v: Any) -> str:
    if v is None:
        return "-"
    return f"{v:.3g}" if isinstance(v, float) else str(v)


def _bound_text(t: dict[str, Any]) -> str:
    v = t["value"]
    if t["op"] == "between":
        return f"in [{fmt(float(v[0]))}, {fmt(float(v[1]))}]"
    return f"{t['op']} {fmt(float(v))}"


def target_text(t: dict[str, Any] | None) -> str:
    if not t or t.get("info"):
        return "-"
    if "parts" in t:
        return " & ".join(f"{k} {_bound_text(p)}" for k, p in t["parts"].items())
    return _bound_text(t)


def value_text(v: Any) -> str:
    if isinstance(v, dict):
        return " ".join(f"{k}={fmt(x)}" for k, x in v.items())
    return fmt(v)


def summary_table(result: dict[str, Any]) -> str:
    mach = result.get("machine") or {"label": "serving", "serving": True}
    lines = [f"machine: {mach['label']}" + ("" if mach["serving"] else
                                         " (not the serving machine: reported separately)"),
             f"{'metric':32} {'value':>10} {'target':>12} {'n':>7}  status"]
    for mid, m in result["overall"].items():
        t = m["target"]
        target = target_text(t)
        status = m["status"] + (f" ({m['missing']})" if m.get("missing") else "")
        lines.append(f"{mid:32} {value_text(m['value']):>10} {target:>12} {m['n']:>7}  {status}")
    lines.append("")
    for eid, e in result["episodes"].items():
        if "error" in e:
            lines.append(f"{eid}: error: {e['error']}")
            continue
        r = e["run"]
        if "error" in r:
            lines.append(f"{eid}: error: {r['error']}")
            continue
        counts: dict[str, int] = {}
        for m in r["metrics"].values():
            counts[m["status"]] = counts.get(m["status"], 0) + 1
        lines.append(f"{eid}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for name, r in result["up_recordings"].items():
        if "error" in r:
            lines.append(f"{name}: error: {r['error']}")
            continue
        lines += [f"{name}: {run}: " + (f"not judged: {m['not_judged']}" if "not_judged" in m else
                                        f"up {fmt(m['up_deg'])} deg off")
                  for run, m in r["maps"].items()]
    for name, r in result["camera_recordings"].items():
        if "error" in r:
            lines.append(f"{name}: error: {r['error']}")
        elif "not_judged" in r:
            lines.append(f"{name}: not judged: {r['not_judged']}")
        else:
            for cam, c in r["cameras"].items():
                if not c["frames"]:
                    lines.append(f"{name}: {cam}: 0 frames")
                else:
                    lines.append(
                        f"{name}: {cam}: {c['frames']} frames, "
                        f"pos {fmt(c['pos_error_m'])} m (sigma {fmt(c['sigma_pos_m'])} m), "
                        f"rot {fmt(c['rot_error_deg'])} deg (sigma {fmt(c['sigma_rot_deg'])} deg)")
    return "\n".join(lines)


def client(args: argparse.Namespace, validator: Validator, name: str) -> Api:
    """A client with a log of its own, for what is measured under ``name``."""
    return Api(args.server, validator,
               Log(record_dir=None if args.record_requests is None
                   else args.record_requests / name),
               timeout_s=args.timeout_s, retries=args.retries, retry_wait_s=args.retry_wait_s)


def replay_run(args: argparse.Namespace, validator: Validator, ep: Episode, caps: list[str],
               plan: FloorPlan | None, raster: Raster | None, layout: dict[str, Any],
               params: Params, options: Options, targets: Targets
               ) -> tuple[dict[str, Any], Samples | None, Recording | None]:
    """An episode's replay, its samples, and the episode as an up recording when it counts as
    one (evaluation.md)."""
    api = client(args, validator, ep.id)
    log = api.log
    name = f"{args.map_prefix}{ep.id}"
    truth_objects = plan.objects if plan is not None and plan.objects \
        else ep.truth_objects(layout)
    replayer = Replayer(api, ep, caps, name, options)
    replayer.labels_for = lambda f: labels_in_view(f, ep.cameras.get(f.camera_id), truth_objects,
                                                   params.labels, plan)
    recording = of_episode(replayer, truth_objects, plan)
    try:
        rec = replayer.run()
    except ApiError as e:
        return {"map": name, "error": str(e), "calls": call_stats(log),
                "trace": traceback.format_exc(limit=5)}, None, recording
    samples = Measure(rec, ep, plan, raster, truth_objects, log, params).run()
    metrics = run_metrics(samples, set(caps), plan, targets)
    return {"map": name, "metrics": metrics, "info": samples.info, "timings_s": rec.timings_s,
            "calls": call_stats(log), "jobs": job_brief(rec),
            "locates": len(rec.locates), "warnings": rec.warnings[:100]}, samples, recording


MeasureFn = Callable[[Api, set[str], Any, str, Options], tuple[dict[str, Any], Samples]]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    layout = load_layout(args.layout)
    if args.camera:
        layout["camera_override"] = json.loads(args.camera)
    if args.episodes is None and args.up_recordings is None and args.camera_recordings is None:
        raise SystemExit(
            "replay_eval: nothing to measure: give --episodes, --up-recordings or "
            "--camera-recordings")
    paths = [] if args.episodes is None else select_episodes(
        args.episodes, [e for group in args.episode for e in group])
    recordings = recording_folders(args.up_recordings)
    camera_folders = recording_folders(args.camera_recordings)
    if args.dump_layout:
        print(json.dumps([dump_layout(p, layout) for p in paths], indent=1, default=str))
        return 0
    if not args.server or not args.out:
        raise SystemExit("replay_eval: --server and --out are required (except --dump-layout)")
    t0 = time.monotonic()
    started = dt.datetime.now(dt.UTC).isoformat()
    validator = Validator(args.schema, use_jsonschema=not args.no_jsonschema)
    health_api = Api(args.server, validator, timeout_s=args.timeout_s)
    health, _ = health_api.call("GET", "/api/health", "GET health", "Health")
    caps = list(health["capabilities"])
    targets = Targets.load(args.targets)
    params = Params(align_min_spread_m=args.align_min_spread_m,
                    align_full_rotation=args.align_full_rotation,
                    worktop_placements=tuple(layout["worktop_placements"]),
                    labels=LabelRule.from_layout(layout["labels"]),
                    sweep_prefixes=tuple(layout["sweep"]["prefixes"]),
                    sweep_stand_m=float(layout["sweep"]["stand_m"]),
                    probe_interval_s=args.probe_interval_s,
                    door_centre_tol_m=targets.param("passages.geometry", "centre_tolerance_m",
                                                    0.10),
                    door_width_tol_m=targets.param("passages.geometry", "width_tolerance_m", 0.10),
                    locate_abs_m=targets.param("locate.median_pos_error", "abs_m", 0.02),
                    locate_depth_share=targets.param("locate.median_pos_error",
                                                     "scene_depth_share", 0.01),
                    eta_tolerance=targets.param("jobs.eta_accuracy", "time_tolerance_rel", 0.3),
                    intermediate_interval_s=targets.param("fusion.intermediate_interval",
                                                          "value", 10.0),
                    passing=None if args.passing is None
                    else tuple(e for e in args.passing.split(",") if e))
    options = Options(wait_s=args.wait_s, probe_interval_s=args.probe_interval_s,
                      probes=not args.no_probes, keep=args.keep,
                      accept_if=json.loads(args.accept_if), range_scans=args.range_scans,
                      job_timeout_s=args.job_timeout_s)
    episodes: dict[str, Any] = {}
    pooled: list[tuple[Samples, dict[str, dict[str, Any]]]] = []
    ups: dict[str, Any] = {}
    cameras: dict[str, Any] = {}

    def run_recording(item: Any, store: dict[str, Any], measure_fn: MeasureFn, metric_id: str,
                      loader: Callable[[Path], Any] | None = None) -> None:
        if loader is not None:
            try:
                item = loader(item)
            except (ValueError, KeyError, OSError) as e:
                store[item.name] = {"error": f"{type(e).__name__}: {e}"}
                return
        print(f"replay_eval: {item.name} ...", file=sys.stderr, flush=True)
        try:
            report, samples = measure_fn(client(args, validator, item.name), set(caps), item,
                                         args.map_prefix, options)
        except (ApiError, ValueError, KeyError) as e:
            store[item.name] = {"error": f"{type(e).__name__}: {e}"}
            return
        metrics = {k: m for k, m in run_metrics(samples, set(caps), None, targets).items()
                   if m["n"] or k == metric_id}
        store[item.name] = {**report, "metrics": metrics}
        pooled.append((samples, metrics))

    for path in paths:
        try:
            ep = load_episode(path, layout)
            warnings: list[str] = []
            plan = house_for(ep, args.house, layout, warnings)
        except (LayoutError, ValueError, KeyError, OSError) as e:
            episodes[path.name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        raster = rasterise(plan) if plan is not None and plan.has_rooms else None
        print(f"replay_eval: {ep.id} ...", file=sys.stderr, flush=True)
        run, samples, recording = replay_run(args, validator, ep, caps, plan, raster, layout,
                                             params, options, targets)
        if samples is not None:
            pooled.append((samples, run["metrics"]))
        episodes[ep.id] = {
            "robot": ep.robot, "kind": ep.kind, "scene": ep.scene, "passed": ep.passed,
            "floor_plan": plan is not None,
            "frames": len(ep.all_frames()), "events": len(ep.events),
            "warnings": (ep.warnings + warnings)[:100], "run": run}
        if recording is not None:
            run_recording(recording, ups, measure, "frame.up")
    for folder in recordings:
        run_recording(folder, ups, measure, "frame.up", load_recording)
    for folder in camera_folders:
        run_recording(folder, cameras, rpl_cameras.measure, "update.error_by_camera",
                      rpl_cameras.load_recording)
    health_end, _ = health_api.call("GET", "/api/health", "GET health", "Health")
    result = {
        "tool": "replay_eval", "format": 3, "targets": str(args.targets),
        "gate_parameters": json.loads(args.accept_if), "started_at": started,
        "finished_at": dt.datetime.now(dt.UTC).isoformat(), "server": args.server,
        "argv": sys.argv[1:] if argv is None else argv,
        "machine": {"label": args.machine, "serving": args.machine == "serving",
                    "device": (health.get("inference") or {}).get("device")},
        "health": {"start": health, "end": health_end},
        "client": {"host": platform.node(), "python": platform.python_version(),
                   "jsonschema": validator.full,
                   "timings_s": {"total_s": time.monotonic() - t0}},
        "label_rule": params.labels.describe(),
        "episodes": episodes, "up_recordings": ups, "camera_recordings": cameras,
        "overall": overall(pooled, targets),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str))
    print(summary_table(result))
    print(f"replay_eval: wrote {args.out}", file=sys.stderr)
    return 0 if pooled else 1


if __name__ == "__main__":
    sys.exit(main())
