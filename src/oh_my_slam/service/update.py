"""Update jobs and dry runs (O1, O4, O9, O10; map.md §1-§4, api.md §4).

1. **Checks** (``Updater._check``). A frame whose name the map or the request already holds is a
   ``duplicate``, one whose image does not decode or does not have its camera's size is
   ``unusable_image``. The others are measured (``mapping.checks``): one that is ``plain`` or
   ``blur`` is not placed, one that has ``few_features`` only by what it matches.
2. **Registration** (``Updater.place``): ``mapping.register`` places the other frames on the map,
   on their cameras' canonical pinholes (``cameras``). A dry run ends here (``Updater.dry_run``).
3. **Fusion** (``Updater._fuse``), on a clone of the map's mapper folder: the depth of the placed
   frames into the cloud, and their detections into the objects, in request order.
4. **Quality and commit**: the report, the gate, and the clone as the map's new state."""

from __future__ import annotations

import functools
import shutil
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from oh_my_slam.core.images import on_grid
from oh_my_slam.mapping import checks, quality
from oh_my_slam.mapping.fused_map import FusedMap, Keyframe
from oh_my_slam.mapping.map_objects import ObjectMap, fuse_objects
from oh_my_slam.mapping.register import (
    Photo,
    Placed,
    Registration,
    Single,
    height_ratios,
    register,
)
from oh_my_slam.reconstruction.multiview import Answer
from oh_my_slam.segmentation.detect import Detection, normalize_label, vocabulary
from oh_my_slam.service import focal_check
from oh_my_slam.service.backend import Backend, detection_grid
from oh_my_slam.service.cameras import Camera, decode_mask, decode_rgb, photo, same_camera
from oh_my_slam.service.errors import ApiError
from oh_my_slam.service.jobs import Job
from oh_my_slam.service.store import State, Store, clone_tree, cloud_box
from oh_my_slam.service.timings import Timings

CHECK_THREADS = 4  # frames measured at once (OpenCV releases the GIL)
CANCEL_S = 0.1  # how often a job that fuses looks for a cancel


@dataclass
class FrameWork:
    """One frame of a request, as the job runs it."""

    index: int
    name: str
    camera_id: str
    image: bytes
    height_m: float | None = None
    height_sigma_m: float | None = None
    mask: bytes | None = None  # the frame's own ignore mask (PNG), combined with the camera's
    # rejected before any check (api.md §4): ``duplicate`` (a name already in the request) or
    # ``unusable_image`` (an image that does not decode or is not its camera's size)
    reject: str | None = None


@dataclass
class UpdateWork:
    map: str
    frames: list[FrameWork]
    accept_if: dict[str, float] | None = None
    # the cameras the request adds to the map and their ignore masks (``camera_id -> (digest,
    # PNG bytes)``): recorded with the state the job commits, never before
    cameras: dict[str, dict[str, Any]] = field(default_factory=dict)
    masks: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    # the request's ``labels``, added to the map's label vocabulary (map.md §5)
    labels: list[str] = field(default_factory=list)
    # ``created_at`` of the map the update must find when it starts (locate's ``update_map``,
    # api.md §6): it never makes a map, nor adds to another one of that name. None: any or none
    map_created_at: str | None = None


def map_labels(prev: dict[str, Any] | None, labels: list[str]) -> list[str]:
    """A map's label vocabulary (map.md §5): the base state's, then the
    update's ``labels`` it does not hold yet, compared case-insensitively, each trimmed; never the
    defaults (``segmentation.detect.vocabulary`` merges them for detection)."""
    out = [] if prev is None else list(prev["labels"])
    seen = {normalize_label(lab) for lab in out}
    for lab in labels:
        key = normalize_label(lab)
        if key and key not in seen:
            seen.add(key)
            out.append(lab.strip())
    return out


class Models:
    """The models as ``mapping.register`` asks them, on a backend. ``checkpoint`` is called
    before each call and when one failed: it raises to end the job (its cancel)."""

    def __init__(self, backend: Backend, workdir: Path,
                 checkpoint: Callable[[], None] = lambda: None,
                 stop: Callable[[], bool] = lambda: False) -> None:
        self.backend, self.workdir = backend, workdir
        self.checkpoint, self.stop = checkpoint, stop

    def views(self, images: list[Path]) -> list[Answer]:
        self.checkpoint()
        out_dir = self.workdir / f"views-{uuid.uuid4().hex}"
        try:
            return self.backend.views(images, out_dir, self.stop)
        except ApiError:
            self.checkpoint()
            raise
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)

    def single(self, photo: Photo, up: bool = False) -> Single:
        self.checkpoint()
        got = self.backend.infer(photo.path, photo.K, up, photo.ignore)
        ignored = on_grid(photo.ignore, got.depth.shape)
        depth = got.depth if ignored is None else np.where(ignored, np.float32(0), got.depth)
        return Single(depth, got.K_grid, got.up_cam)


@dataclass
class _Frame:
    """A frame's state through the job."""

    work: FrameWork
    cam: Camera
    result: Placed
    photo: Photo | None = None  # None: rejected before it was decoded
    plain: bool = False


@dataclass
class _Placing:
    """The frames of an update, placed on the map it starts from (nothing is added to it)."""

    frames: list[_Frame]
    map: FusedMap
    reg: Registration
    base: State | None

    @property
    def kept(self) -> list[Keyframe]:
        """The registered frames, in request order."""
        return [fr.result.keyframe for fr in self.frames if fr.result.keyframe is not None]

    def report(self, ratios: list[float], accept_if: dict[str, float] | None) -> dict[str, Any]:
        return quality.report(self.kept, len(self.frames),
                              None if self.base is None else len(self.base.record["frames"]),
                              ratios, accept_if)


def reason_fields(r: Placed) -> dict[str, Any]:
    """What a rejected frame's reason adds to its ``InputStatus`` and its ``DryRunFrame``."""
    if r.reason == "too_close":
        return {"min_distance_m": checks.TOO_CLOSE_M, "scene_distance_m": round(r.scene_m or 0.0, 3)}
    if r.reason == "duplicate":
        return {"duplicate_of": r.duplicate_of}
    return {}


def _input(fr: _Frame) -> dict[str, Any]:
    """The ``InputStatus`` of a frame (api.md §4)."""
    k = fr.result.keyframe
    return {"name": fr.work.name, "camera_id": fr.work.camera_id,
            "status": "registered" if k is not None else "rejected", "reason": fr.result.reason,
            "T_map_cam": None if k is None else k.T.round(6).tolist(),
            "sigma_pos_m": None if k is None else k.sigma_pos_m,
            "sigma_rot_deg": None if k is None else k.sigma_rot_deg,
            "detail": "floor_not_judged" if k is not None and k.floor_unjudged else None,
            **reason_fields(fr.result)}


class Updater:
    """Runs update jobs (``jobs.Runner``)."""

    def __init__(self, store: Store, backend: Backend, timings: Timings | None = None) -> None:
        self.store = store
        self.backend = backend
        self.timings = timings or Timings()

    def __call__(self, job: Job, changed: Callable[[], None]) -> None:
        w: UpdateWork = job.work
        t0 = time.perf_counter()
        job.state = "registering"
        workdir = self.store.work / job.id
        tm = job.timings_s
        asking = ThreadPoolExecutor(1)  # the job's questions to the models beside its own work
        changed()
        try:
            # its base state, the current one as it starts, kept until it ends (map.md §2)
            with self.store.reading_if_any(w.map) as base:
                if w.map_created_at is not None:
                    self.store.require(w.map, w.map_created_at)
                self.backend.require_inference()
                state = self._run(job, w, base, workdir, changed, asking)
        except ApiError as exc:
            state, job.error = "failed", exc.body()
        finally:
            asking.shutdown(wait=False, cancel_futures=True)
            shutil.rmtree(workdir, ignore_errors=True)
            tm["total"] = round(time.perf_counter() - t0, 3)
        job.state = state  # the last: the job is complete by then
        if state != "failed":  # what a prediction adds up (``Timings.predict_phases``)
            self.timings.add("job_overhead", max(tm["total"] - sum(
                tm.get(k, 0.0) for k in ("checks", "register", "fusion", "commit")), 0.0))

    # -- the job -------------------------------------------------------------------------------

    def _run(self, job: Job, w: UpdateWork, base: State | None, workdir: Path,
             changed: Callable[[], None], asking: ThreadPoolExecutor) -> str:
        """The job's work; the state it ends in."""
        tm = job.timings_s
        mapper = workdir / "mapper"
        mapper.mkdir(parents=True)
        if base is not None:
            mapper.rmdir()
            clone_tree(base.mapper, mapper)
        job.progress = 0.05
        labels = map_labels(None if base is None else base.record, w.labels)
        found: dict[str, Future[list[Detection]]] = {}

        def look(p: Photo) -> None:  # the objects are looked for while the images are matched
            found[p.name] = asking.submit(self.backend.detect, p.path, detection_grid(p.K), labels)

        placing = self.place(w, base, mapper, workdir, self.backend, tm, changed, job.cancelling,
                             look)
        fm, reg, kept = placing.map, placing.reg, placing.kept
        job.progress = 0.5
        cameras = {**({} if base is None else base.cameras), **w.cameras}
        for call in reg.focal:
            job.focal_warnings = focal_check.merged(job.focal_warnings,
                                                    focal_check.of_call(call, cameras))
        if base is None:
            fm.scale_source, fm.scale_sigma_rel = reg.scale_source, reg.scale_sigma_rel
            fm.on_floor = reg.on_floor
        job.inputs = [_input(fr) for fr in placing.frames]
        om = None
        heights = functools.partial(height_ratios, reg,
                                    Models(self.backend, workdir, job.checkpoint))
        if kept:
            changed()  # the last checkpoint before a cancel ends the job with its report
            t = time.perf_counter()
            fm.stop = job.cancelling
            om, ratios = self._fuse(fm, placing, labels, found, heights, job, asking)
            if om is not None:
                fm.save()
                om.save()
                tm["fusion"] = round(time.perf_counter() - t, 3)
                self.timings.add("fusion_per_frame", tm["fusion"] / len(kept), len(kept))
        else:
            ratios = heights()
        job.progress = 0.95
        job.quality = placing.report(ratios, w.accept_if)
        job.scale_source, job.scale_sigma_rel = fm.scale_source, fm.scale_sigma_rel
        job.checkpoint(commit=True)  # a cancel requested from here on changes nothing
        if not job.quality["accepted"]:
            job.progress = 1.0
            return "rejected"
        assert om is not None
        t = time.perf_counter()
        records = om.records()
        rows = [] if base is None else list(base.record["frames"])
        rows += [{"name": k.name, "camera_id": k.camera_id, "internal": k.id,
                  "T_map_cam": k.T.tolist(), "sigma_pos_m": k.sigma_pos_m,
                  "sigma_rot_deg": k.sigma_rot_deg, "pose_state": "fused",
                  "contributes": k.contributes(), "height_above_floor_m": k.height_m}
                 for k in kept]
        record = {"job_id": job.id, "scale_source": fm.scale_source,
                  "scale_sigma_rel": fm.scale_sigma_rel, "frames": rows,
                  "objects": sum(o["state"] != "struck" for o in records["objects"]),
                  # the places cleared of what is gone (map.md §5), for the grid (``derived``)
                  "cleared": [c.to_json() for c in om.cleared],
                  "floor_z_m": None if om.floor_z is None else round(om.floor_z, 4),
                  "floor_sigma_m": round(om.floor_sigma, 4),
                  "bounds_m": cloud_box(fm.cloud.points()),
                  "points": len(fm.cloud.keys), "labels": labels}
        job.updated_at = self.store.commit(w.map, record, mapper, records, w.cameras, w.masks)
        job.progress = 1.0
        tm["commit"] = round(time.perf_counter() - t, 3)  # it grows with the map
        self.timings.add("commit_per_keyframe", tm["commit"] / len(rows))
        return "committed"

    def _fuse(self, fm: FusedMap, placing: _Placing, labels: list[str],
              found: dict[str, Future[list[Detection]]], heights: Callable[[], list[float]],
              job: Job, asking: ThreadPoolExecutor) -> tuple[ObjectMap | None, list[float]]:
        """The placed frames into the map ``fm``: their points, then their objects, ``found`` in
        each image by its name; with the answer of ``heights`` (``height_ratios``). A cancel ends
        it at once, without objects when all that ``quality`` needs is known, else with the job:
        what still runs is left to itself, on data nothing else reads."""
        photos = [(fr.result.keyframe, fr.photo) for fr in placing.frames
                  if fr.result.keyframe is not None and fr.photo is not None]
        seen = [(k, p.path, found[p.name]) for k, p in photos if k.contributes()]
        fusing = ThreadPoolExecutor(1)
        ratios = asking.submit(heights)  # while the points are fused

        def fuse() -> tuple[ObjectMap, float]:
            for k, _ in photos:
                if not fm.stop():
                    fm.add(k)
            t = time.perf_counter()
            om = fuse_objects(fm, seen, functools.partial(self.backend.look_closer,
                                                           labels=labels), asked=labels)
            return om, round(time.perf_counter() - t, 3)

        try:
            fused = fusing.submit(fuse)
            running: list[Future[Any]] = [fused, ratios]
            while wait(running, CANCEL_S).not_done:
                if job.cancelling():
                    if not ratios.done() or ratios.exception() is not None:
                        job.checkpoint()
                    return None, ratios.result()
            om, job.timings_s["objects"] = fused.result()
            return om, ratios.result()
        finally:
            fusing.shutdown(wait=False, cancel_futures=True)

    # -- where the frames are ------------------------------------------------------------------

    def place(self, w: UpdateWork, base: State | None, mapper: Path, workdir: Path,
              backend: Backend, tm: dict[str, float], changed: Callable[[], None] = lambda: None,
              stop: Callable[[], bool] = lambda: False,
              look: Callable[[Photo], None] = lambda p: None) -> _Placing:
        """The request's frames, checked and placed on the map of the mapper folder ``mapper``
        (without ``base``: a new one), of which nothing changes. ``look`` is told of each image
        that passed the checks before they are placed."""
        t = time.perf_counter()
        frames, masks = self._frames(w, base)
        (workdir / "in").mkdir(parents=True)
        self._check(frames, masks, None if base is None else base.record, workdir / "in", stop)
        tm["checks"] = round(time.perf_counter() - t, 3)
        changed()
        t = time.perf_counter()
        fm = FusedMap(mapper) if base is None else FusedMap.load(mapper)
        models = Models(backend, workdir, changed, stop)
        good = [fr.photo for fr in frames
                if fr.photo is not None and fr.result.reason in (None, "few_features")
                and fr.photo.can_match]
        for p in good:
            look(p)
        reg = register(fm, good, models)
        changed()  # a cancel stops it at once, whatever it found by then
        for fr in frames:
            if fr.photo is not None and fr.work.name in reg.placed:
                fr.result = reg.placed[fr.work.name]
                if fr.photo.few and fr.result.reason == "no_overlap":
                    fr.result.reason = "few_features"
            elif fr.photo is not None:  # an image that fails a check may be too near the scene
                scene = checks.median_depth(models.single(fr.photo).depth)
                if scene is not None and scene < checks.TOO_CLOSE_M:
                    fr.result = Placed(fr.work.name, "too_close", scene_m=scene)
        tm["register"] = round(time.perf_counter() - t, 3)
        self.timings.add("checks_per_frame", tm["checks"] / len(frames), len(frames))
        if good:
            self.timings.add("registration_per_frame", tm["register"] / len(good), len(good))
        return _Placing(frames, fm, reg, base)

    @staticmethod
    def _frames(w: UpdateWork, base: State | None
                ) -> tuple[list[_Frame], dict[str, NDArray[np.bool_] | None]]:
        """The request's frames and the cameras' ignore masks: the cameras of the map's state
        ``base`` and the request's own (``w.cameras``, ``w.masks``). A request camera that an
        update committed since the request was accepted defines otherwise is ``camera_conflict``;
        a frame whose camera came from an earlier job of the map that did not commit is
        ``invalid_request``."""
        known = {} if base is None else base.cameras
        for cid, cam in w.cameras.items():
            digest = w.masks[cid][0] if cid in w.masks else None
            if base is not None and cid in known and (not same_camera(known[cid], cam) or (
                    digest is not None and digest != base.mask_digest(cid))):
                raise ApiError("camera_conflict", f"camera {cid!r} of map {w.map!r} was defined "
                               "with other values by an update committed meanwhile: omit it, or "
                               "use a new camera id",
                               {"field": f"cameras.{cid}", "camera_id": cid,
                                "known": known[cid]})
        cams = {**known, **w.cameras}
        for i, f in enumerate(w.frames):
            if f.camera_id not in cams:
                raise ApiError("invalid_request", f"frames[{i}].camera_id {f.camera_id!r}: the "
                               "earlier update that defined this camera was not committed — "
                               "send the camera with the frames",
                               {"field": f"frames[{i}].camera_id"})
        masks: dict[str, NDArray[np.bool_] | None] = {}
        for cid in {f.camera_id for f in w.frames}:
            data = w.masks[cid][1] if cid in w.masks else None if base is None else base.mask(cid)
            masks[cid] = None if data is None else decode_mask(
                data, f"cameras.{cid}.ignore_mask")
        return [_Frame(f, Camera.from_json(cams[f.camera_id]), Placed(f.name))
                for f in w.frames], masks

    def _check(self, frames: list[_Frame], masks: dict[str, NDArray[np.bool_] | None],
               prev: dict[str, Any] | None, indir: Path, stop: Callable[[], bool]) -> None:
        """The per-frame checks: duplicates by name in request order, whatever the image (the pose
        duplicate is the registration's), then the measurements of the others,
        ``CHECK_THREADS`` frames at a time, none once ``stop`` says so."""
        names = {r["name"] for r in prev["frames"]} if prev else set()
        todo = []
        for fr in frames:
            if fr.work.reject == "duplicate" or fr.work.name in names:
                fr.result = Placed(fr.work.name, "duplicate", duplicate_of=fr.work.name)
                continue
            names.add(fr.work.name)
            if fr.work.reject is not None:
                fr.result.reason = fr.work.reject
            else:
                todo.append(fr)
        with ThreadPoolExecutor(CHECK_THREADS) as pool:
            list(pool.map(lambda fr: stop() or self._check_one(
                fr, masks[fr.work.camera_id], indir), todo))

    @staticmethod
    def _check_one(fr: _Frame, mask: NDArray[np.bool_] | None, indir: Path) -> None:
        f = fr.work
        if f.mask is not None:
            own = decode_mask(f.mask, f"frames[{f.index}].ignore_mask")
            mask = own if mask is None else (mask | own)
        rgb = decode_rgb(f.image, f"frames[{f.index}].image")
        fr.result.reason = checks.reason(checks.measure(rgb, mask))
        fr.plain = fr.result.reason == "plain"
        fr.photo = photo(f.name, f.camera_id, fr.cam, f.image, rgb, mask,
                         sent_height(fr.cam, f.height_m, f.height_sigma_m),
                         indir / f"{f.index:04d}.jpg")
        if fr.result.reason is None and fr.photo.few:
            fr.result.reason = "few_features"

    # -- a dry run -----------------------------------------------------------------------------

    def dry_run(self, w: UpdateWork, base: State | None) -> dict[str, Any]:
        """The ``DryRun`` body of an update request on the map's state ``base``, which its caller
        holds (None: a new map): the update's own checks and registration, whose results are
        discarded, so each status is the update's. Nothing is written; its inference requests go
        ahead of fusion (inference.md, Health: the lanes)."""
        workdir = self.store.work / f"dry-{uuid.uuid4().hex}"
        mapper = workdir / "none" if base is None else base.mapper
        try:
            backend = self.backend.interactive()
            got = self.place(w, base, mapper, workdir, backend, {})
            fm, reg = got.map, got.reg
            rows = [{"name": fr.work.name, "plain": fr.plain,
                     "too_close": fr.result.reason == "too_close",
                     "predicted_status": "rejected" if fr.result.keyframe is None
                     else "registered", "predicted_reason": fr.result.reason,
                     **reason_fields(fr.result)} for fr in got.frames]
            ratios = height_ratios(reg, Models(backend, workdir))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        asked = sum(fr.photo is not None for fr in got.frames)
        register_s, fusion_s = self.timings.predict_phases(len(rows), asked, len(got.kept),
                                                           len(fm.keyframes))
        return {"map": w.map, "updated_at": None if base is None else base.updated_at,
                "frames": rows, "quality": got.report(ratios, w.accept_if),
                "scale_source": reg.scale_source, "scale_sigma_rel": reg.scale_sigma_rel,
                "predicted_s": {"registration": round(register_s, 3), "fusion": round(fusion_s, 3)},
                # what detection would be asked for: the defaults, and the map's labels with the
                # request's (map.md §5)
                "labels": vocabulary(map_labels(None if base is None else base.record,
                                                w.labels))}


def sent_height(cam: Camera, height_m: float | None, sigma_m: float | None
                ) -> tuple[float | None, float | None]:
    """The camera height sent with a frame and its sigma: its own, else its camera's (api.md
    §3)."""
    if sigma_m is None and height_m is None:
        sigma_m = cam.height_sigma_m
    return cam.height_above_floor_m if height_m is None else height_m, sigma_m
