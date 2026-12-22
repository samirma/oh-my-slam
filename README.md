# oh-my-slam

The map service of the robot-guide skill: it builds and keeps an anchored, versioned map of a
scene from a robot's camera frames, with objects and uncertainties, and serves it over HTTP
(`server.sh`). `high_level_spec.md` and `specs/` hold the requirements (API schema
`specs/api.schema.json`, oms/2.x); this file records what the spec defers to it: defaults,
thresholds, encodings, limits, the reference captures' file names, and the measured decisions
behind the mapping pipeline.

## Install

```sh
brew install colmap            # COLMAP 4.2.x CLI (feature extraction and matching)
uv sync                        # Python 3.12 environment in .venv, dev tools included
./server.sh                    # 0.0.0.0:9091; starts the inference server (the first start downloads the weights)
```

On a Linux x86_64 CUDA host (high_level_spec.md §10: it must also run the service, its numbers
reported separately) the same `uv sync` installs from the same `uv.lock`, which resolves that
platform too: there the PyPI torch wheel brings its CUDA libraries (`THIRD_PARTY_LICENSES.md`,
*CUDA hosts only*), and the inference server picks CUDA (`select_device`). The `colmap` 4.2.x
CLI comes from the distribution or a source build of COLMAP 4.2 instead of Homebrew, on the
`PATH`. Other platforms are not in the lock (`[tool.uv] environments` in `pyproject.toml`).
"CUDA hosts" means Linux x86_64 with an NVIDIA GPU; no other CUDA platform is required, and the
M4 Max (darwin arm64) installs as the serving machine does. No CUDA host was at hand, so the
first install on one has these open verifications (not failures):

1. `uv sync` completes there, the git dependencies and compiled extensions included.
2. A `colmap` 4.2.x CLI is on the `PATH` (distribution or source build), the same 4.2.x as the
   `pycolmap` wheel.
3. The licences of cuda-toolkit, nvidia-cuda-runtime, nvidia-cudnn-cu13, nvidia-nccl-cu13 and
   nvidia-nvshmem-cu13 are read from the installed wheels' dist-info, and
   `THIRD_PARTY_LICENSES.md` (*CUDA hosts only*) is corrected where they differ.
4. The numbers measured there are reported separately from the serving machine's (the
   evaluators' `--machine`, *The evaluators*).

The `pycolmap` wheel in `.venv` is 4.2.x, and the `colmap` CLI must be 4.2.x too: the mapper
checks both before it maps. `server.sh` is a thin wrapper that runs
`.venv/bin/python -m oh_my_slam.service.main` and exits 2 if `.venv` is missing.

Model weights are downloaded on the first start of the inference server:

* MoGe-2 ViT-L normal (`Ruicheng/moge-2-vitl-normal`) and MapAnything
  (`facebook/map-anything-apache`, pinned to revision `00f9c245`) go to the Hugging Face cache.
  Once they are cached the server reads them without contacting the Hub.
* GeoCalib (pinhole weights from its GitHub release) goes to the torch hub cache.
* YOLOE-26x-seg and its MobileCLIP2-B text encoder go to `~/Library/Caches/oh-my-slam/weights`.

`THIRD_PARTY_LICENSES.md` lists every component and its licence.

## The service (`server.sh`, `oh_my_slam.service`)

The HTTP API of `specs/api.md` (schema oms/2.23) for the robot-guide skill. Implemented so far
(`/api/health → capabilities`): **O1** (anchored map frame and priors), **O2** (versions
list, revert and retention: *Versions and revert*, below), **O3-jobs**
(asynchronous jobs: 202, then poll, and cancel; no provisional phase or lanes), **O4** (per-input
status), **O5** (locate with uncertainty), **O6** (navigation grid, points near a place),
**O7** (frame analysis: *Frame analysis*, below),
**O8** (object records, support surfaces and relations), **O9** (quality report and `accept_if` gate), **O10** (dry run) and **O11** (the operator console at `/ui/` and its reads: *Operator console*, below), with the service plumbing
they need. New maps take the *prior-first registration* (below).

```sh
./server.sh                                    # 0.0.0.0:9091, data ~/oh-my-slam-data/
./server.sh --host 0.0.0.0 --port 9091 --data ~/maps-data
./server.sh --status                           # GET /api/health on stdout; exit 3 if not running
./server.sh --stop                             # and the inference server, if this service started it
```

* **Process.** Starlette under uvicorn. It binds `--host` on `--port` (0: a free port), starts
  the inference server in the background when it is not running (`server.sh --stop` stops it
  again only if it started it), and writes `server.sh: listening on http://<host>:<port>/` on
  stderr once it accepts connections. Its log is `<data>/oms/service.log` (*Service log*
  below); the inference server's
  log `~/Library/Caches/oh-my-slam/server.log` (`OH_MY_SLAM_RUNTIME_DIR` moves it). One service per data folder (`<data>/oms/service.lock`).
  `--keep-versions <n>` (at least 1, default **20**, `store.DEFAULT_KEEP_VERSIONS`) is the
  retention of *Versions and revert* (O2, below).
* **Service log** (oms/2.5). Every line an update job logs (its registration's
  `mapping.anchored` / `standpoint` lines) carries `[job <id>]`, and every locate line
  `[locate <map> v<version>]` (`core.log.log_context`, `ContextFilter`; lines logged on a job's
  helper threads, such as inference, carry none). An ended update job logs one line
  `job summary {json}` (`jobs.job_summary`): its id, map, state, base and result versions,
  `quality.drift_correction`, and per input its name, status, committed `sigma_pos_m` /
  `sigma_rot_deg`, its prior's kind and sigmas as used (the trust's defaults for a prior sent
  without; `sigma_tilt_deg` as sent) and `prior_residual_m` / `_deg`. Each locate answer logs
  `locate summary {json}` (`nav.locate_summary`): name, status, reason, sigmas, and the
  residual against the prior sent. A client joins these with its own truth on job id and input
  name (locate: map, version and frame name) to measure sigma containment; no image is logged.
* **Data.** Everything lives under `<data>/oms/`, beside what the older tools keep in the same
  folder: `maps/<name>/` (`map.json`: the cameras of its committed versions, mask digests, latest
  version, the first version the mapper map serves; `masks/`; `versions/<n>.json`, immutable,
  with the cameras known at that version; `mapper/`, the mapper's own map of the latest version;
  `derived/`, what the grid, points, objects, bird's-eye and locate reads use per version
  (below); `pose.json`, the recorded pose),
  `jobs/<id>.json` and the scratch folders `work/` and `trash/`.
* **Endpoints.** Base (every implementation, in no group): `GET /api/health` and
  `GET /api/openapi.json`. `POST /api/maps/{name}/updates` (O1, with O4 statuses in `inputs[]`;
  its job O3, served here by O3-jobs; `accept_if` O9; `?dry_run=1` O10, *Dry run*),
  `GET /api/jobs/{id}` (`?wait_s` ≤ 30) and `DELETE /api/jobs/{id}` (cancel) (O3, served in full
  by O3-jobs), `GET /api/maps/{name}` and `/frames` (`?version=`; O1),
  `/birdseye.png` and `/birdseye` (O1), `GET /api/maps/{name}/grid` and `/points` (O6),
  `/objects` (O8), `POST /api/maps/{name}/locate` and `GET /api/maps/{name}/pose` (O5),
  `DELETE /api/maps/{name}`, `GET /api/maps/{name}/versions` and
  `POST /api/maps/{name}/revert` (O2, *Versions and revert*),
  `POST /api/frames/analyse` (O7, *Frame analysis*), and the operator reads `GET /api/maps`,
  `GET /api/jobs` and `GET /api/maps/{name}/frames/image` (O11, *Operator console*): every
  endpoint of api.md §2, with the groups it names there.
  `routes.ENDPOINTS` defines them once, each with its groups (`Endpoint.groups`, empty for
  base): the router, `/api/openapi.json` (OpenAPI 3.1, its `components.schemas` the `$defs` of
  `specs/api.schema.json`, each operation's `tags` its groups or `base`) and SKILL.md's *Groups*
  column all derive from it; a test checks the groups against api.md §2's table.
* **Bodies.** Every request body is validated against `api.schema.json` (the package copy,
  `src/oh_my_slam/service/api.schema.json`, equals `specs/api.schema.json`, oms/2.23; a test checks
  it), and the tests validate every response body against it. Errors are `ErrorBody`
  (`{schema, error: {code, message, retryable, details}}`); `details.field` names the failing
  field. An unknown route or method is `invalid_request` with HTTP 404 or 405.
* **Schema versions** (high_level_spec.md §7). Every body names `schema.SCHEMA_VERSION`
  (oms/2.23), which `SchemaVersion` holds to the oms/2 line (`^oms/2\.[0-9]+$`; a test checks
  it). A minor only adds fields or enum values, or changes no schema shape, except the
  single-client in-step narrowings and meaning changes that §7's changelog records (oms/2.2,
  oms/2.5), each shipped with the robot-guide client's update in the same step. A change that
  removes or renames a field would raise the major version (oms/3); none has.
* **Uploads.** A request body is at most 512 MiB (`app.UPLOAD_CAP_BYTES`); the data disk must
  have 3 times the upload free. Larger: `payload_too_large`.
* **Map names**: 1-64 letters, digits, `.`, `_`, `-`, starting with a letter or digit.
* **Server-Timing** on every response: the request's stages (`upload`, `validate`) and `total`.
  A job's stages are in its body, `timings_s` (`checks`, `register`, `anchor`, `commit`, `total`,
  and on every job `stored_pairs`, oms/2.4: the seconds of `register` spent measuring
  stored-to-stored pairs for the cycle rule, 0 when none was measured or all were cached;
  *Cycle rule*).
* **Lanes.** No lanes until O3: one job worker, reported as the single lane `lanes.worker` (busy
  while a job runs, the queue, the age of the oldest job; inference.md). The inference server's
  device queue is a priority queue: requests sent with `x-oms-priority: interactive` (dry runs
  and frame analysis: `Backend.interactive`) run before every waiting fusion request
  (`server.gpu_worker`); locate needs no inference.

### Versions and revert (O2)

* **Versions.** `GET /api/maps/{name}/versions` lists the kept versions, ascending
  ([`VersionInfo`]: `version`, `created_at`, `kind`, `job_id`, `reverted_to`, `frames`,
  `objects`), from the index `map.json` keeps (`store.Store.versions`; a version committed before
  the index is read from its record). Until O3 every update's version is `kind` `update`; no
  version is `provisional` or `fusing`. It takes no `?version` (400 `invalid_request`,
  `details.field` `version`), like `GET …/pose`.
* **Revert.** `POST /api/maps/{name}/revert {to_version}` (a JSON body, [`RevertRequest`])
  commits version *latest + 1* whose content equals `to_version` (`store.Store.revert`): its
  record (frames and poses with their states and sigmas, the similarity from the mapper's frame,
  scale and its source, floor, bounds, object count, label vocabulary), its own files (the
  anchored map's objects; a kept frame's depth stays the version's that added it), and a clone
  of the mapper map it was committed with. The new version is `kind` `revert`, `job_id` null,
  `reverted_to` the target; each read names it in `map_version`. The map frame is never
  re-gauged: the next update starts from that mapper map and fits onto the reverted version's
  poses (map.md §1).
  * *Derived reads reused.* The revert's derived reads are its target's, never derived again
    (`derived.Derived._reuse`): `derived/<n>/` holds hard links to the target's `volume.npz`,
    `cloud.npz`, `locate.npz` (one inode each), its `meta.json` and objects answer renamed to
    the version, and the target's loaded parts, locate index and read answers (`map_version`
    renamed) serve it in memory. A target whose derived reads cannot be had (its mapper map
    gone and never derived, no hard links) is derived as any version.
  * *Revert latency* (`revert.latency` ≤ 2 s, measured 2026-11-12 on the M3 Pro): on the
    older mapper's 79-keyframe evaluation map `single` (62.7 MB cloud) wrapped as a service
    map, a revert takes 0.11 s with its target in memory and 1.27 s after a restart (target
    loaded from its files, its locate index and default grid built again); deriving that
    version again, as a revert did before, took 2.55 s (19.2 s for the first derivation,
    SIFT features included). The two identical versions of that run shared one blob per file.
  * *Camera registry.* It is not reverted (map.md §2): a camera id, once defined, stays known
    with its values and cannot be redefined (`camera_conflict`), and camera ids are never freed.
    A version's `cameras` (its summary's) are the registry at its commit, so a revert's list
    every camera defined so far, those defined after its target included.
  * *Object and surface ids.* Unique over the whole history and never reused (map.md §2, §5,
    P23): the revert raises the cloned mapper map's counters (the prior-first `objects.json`
    `next_id` and `next_surface_id`; the older mapper's `map.json` `next_object_id` and
    `objects.json` `next_id`, it numbers no surfaces) to the map's high-water marks
    (`service.object_ids`): the counts of the mapper map it replaces, of its target's, and the
    marks an earlier revert recorded (`map.json` `next_object_id`, `next_surface_id`). The
    surface registry (heights and outlines matched to ids) is the target's, so a surface found
    again keeps the target's id and a new one numbers past the mark. A revert's objects carry
    the target's `first_seen_version` / `last_seen_version`.
  * *Targets without a stored mapper map* (a version from before mapper maps were kept per
    version, 20e025b; `mapper_for` None): the revert has no clone to raise, so the marks stay
    recorded, and the next job builds a new mapper map seeded with them (`Store.seed_ids`: an
    empty prior-first object map with both counters, or the older mapper's new `map.json` with
    its object count). The limit: that new mapper map holds none of the earlier keyframes, so the
    job registers against nothing stored (the older mapper's quality gate may then reject it);
    only the ids are guaranteed not to repeat.
  * *Jobs.* A revert is refused with `map_busy` (409, retryable) while a job of the map is
    registering (no fusion phase before O3); while jobs are only queued it proceeds, holding the
    job worker off that map while it commits (`jobs.Jobs.holding`, a count: holds nest), so a
    queued job then starts from the reverted version, and its `base_version` (null while queued)
    names the version it ran on. Commits of one map, a job's or a revert's, are serialised
    (`store.Store._commit_lock`), so two concurrent reverts commit two versions in turn; reads
    never take that lock.
  * An unknown `to_version` is `invalid_request` (`details.field` `to_version`); one no longer
    kept, `version_gone`.
* **Delete.** `DELETE /api/maps/{name}` is refused with `map_busy` while a job of the map is
  queued or registering: it never cancels a job.
* **Mapper maps per version.** A commit that replaces the mapper map keeps the replaced one as
  `mappers/<k>/`, `k` the first version it served (it serves the versions up to the next one's
  first; `map.json` `mappers`). Updates clone the mapper map as APFS clones (`cp -c`), so kept
  maps share their unchanged files and a version costs only what changed. A map whose mapper
  maps were replaced before this was kept (`mappers_since`) answers `version_gone` for a revert
  to (or a first derivation of) those earlier versions.
* **Derived reads shared by content.** Each version's `volume.npz`, `cloud.npz` and
  `locate.npz` is a hard link to `derived/blobs/<sha256>.npz`, keyed by its arrays' names and
  data (not their zip encoding): versions whose derived reads
  did not change (a revert, an update whose frames were all kept at their priors, for the cloud
  and the locate index) share one file (`derived.Derived._share`). A blob no kept version links
  is deleted with the last version that linked it (`Derived.forget`). With the mapper maps'
  APFS clones, a version costs only what changed (map.md §2 Sharing).
* **Retention.** After each commit the versions older than the last `--keep-versions` are
  deleted (`store.Store.prune`): their record, their own files, their derived reads, and the
  mapper maps no kept version uses, except a held version (`store.Store.hold`, map.md §2
  Holds):
  * a job holds its base version, the latest when it starts, until it ends (`Updater.__call__`);
  * a read holds the version it answers from until it ends: every versioned `GET`, a locate
    (with or without `version`) from before it reads its frames, a dry run from its snapshot
    of the latest to the end of its checks (`Store.snapshot`), a revert its target;
  * the latest version is read and held in one step under the store lock
    (`Store.hold_latest`), so with `--keep-versions 1` no commit prunes it in between.
  A held version does not count toward the last *N*: one older than them is kept on top, and
  deleted at the first commit after its last hold ended. A version file a kept version still
  reads (the `kept_depth.json` of the version that added a kept frame) stays. A deleted version
  answers `version_gone`.

### Update jobs (minimal until O3)

`POST /api/maps/{name}/updates` validates the request synchronously (schema; every part present;
depth 16-bit PNGs of the camera's size; masks 8-bit PNGs; prior poses rigid; cameras not
redefined, `camera_conflict`). A frame whose image does not decode as an 8-bit JPEG/PNG of its
camera's size, or whose name is repeated, is no error: it is the input `rejected`
`unusable_image` or `duplicate` (`duplicate_of` the name). It refuses
with `inference_unavailable` when the inference server is not ready, and
answers `202` with the job (`queued`, `Location: /api/jobs/{id}`). One worker runs the jobs one at
a time, in arrival order: `queued` → `registering` → `committed`, or `rejected` (the gate or a
hard limit: nothing committed), `cancelled` or `failed` (`error`). A job commits one version;
`provisional_version` stays null until O3; a committed pose is `fused`, or `kept_at_prior` for a
frame its images did not confirm (`pose_state`; no frame is `provisional` before O3, and a
version written before oms/2.2 that named such frames `provisional` is read as `kept_at_prior`,
`store.POSE_STATES`). A stored `kept_at_prior` frame becomes `fused` in the version of a later
job whose images confirm it (*Re-registration*, below; the anchored engine only). A client
disconnect never touches a job; a job still running when the service stops is `failed` at the
next start. Jobs are kept 24 hours after they end (`jobs/<id>.json`, `jobs.JOB_KEEP_S`), and
longer while a version they committed is kept (its `job_id`, read from the map's index:
`Store.kept_job_ids`); an expired job is deleted at the next submit or start.

**Cancel** (`DELETE /api/jobs/{id}`, map.md §3) answers the job as it then is. A queued job ends
`cancelled` at once. A registering one is asked to stop: it ends `cancelled` at its next
checkpoint (each progress or state change, and just before its commit, `Job.checkpoint`),
committing nothing, so a cancel takes effect within one work step, not at once (the fusion looks
for it between two keyframes, `AnchoredMap.stop`, and leaves the rest out); no checkpoint is
skipped, and the older mapper has one before each further registration attempt. Once the job's
registration is complete (the prior-first engine: registration and fusion done; the older
mapper: its last attempt anchored) its next checkpoint is its last, once the quality report
exists: a cancel then ends the job there, with its `quality` (map.md §4). A cancel that
arrives once the job has passed its last checkpoint, or after it ended, changes nothing: the job
ends as it would have. With one phase (`O3-jobs`) there is no fusion phase to stop, so a
cancelled job never leaves a provisional version.

**Cameras** are known to a map once a version that brought them is committed: a job records its
new cameras (and their ignore masks) with the version it commits, so a rejected or failed job
leaves none, and sending that camera id again with other values is no `camera_conflict`. A
request may omit a camera that an earlier job of the map, still queued or running, sends; if
that job does not commit, the later one fails with `invalid_request`
(`details.field: frames[i].camera_id`). A camera a version committed meanwhile with other values
fails the job with `camera_conflict`. `GET /api/maps/{name}` lists the cameras of the version it
answers.

The mapper runs in a process of its own per job (`python -m oh_my_slam.service.mapper_proc`), on
an APFS clone (`cp -c`) of the map's mapper map; the commit moves the clone into place and writes
the version. A rejected or failed job leaves the map as it was.

### Anchored map frame (O1)

* **Cameras.** The mapper models one focal length with the principal point at the image centre.
  A frame whose camera is not that already is resampled once (OpenCV `initUndistortRectifyMap`,
  no rotation) to its *canonical pinhole*: same size, `f = sqrt(fx fy)`, principal point at the
  centre, no distortion. The optical frame does not change, so the mapper's poses are the
  camera's. The canonical intrinsics are given to the mapper (`mapping.api.update(intrinsics=)`)
  in place of EXIF and the monocular focal estimate; the mapper holds them as it holds an EXIF
  focal length (refined within 1.15, see *A focal length the keyframes carry*). A canonical JPEG
  reaches the mapper byte for byte, with or without a mask. EXIF orientation is not applied: intrinsics
  describe the stored pixels.
* **Ignore mask.** The camera's mask and the frame's own (`FrameInput.ignore_mask`) are combined,
  and a pixel in their union contributes nothing anywhere, on every engine (map.md §2 "Ignored
  pixels", oms/2.3 P18). Their pixels take no part in the per-frame checks. **The models see
  the image unaltered** (oms/2.13): every model input — monocular depth (analysis, an update's
  frames, the older mapper's keyframes, the `too_close` median, `Backend.median_depth` with the
  mask), MapAnything (new frames and anchors), detection — is the rectified image as sent, and
  the outputs drop the ignored pixels afterwards. Until oms/2.13 the image was filled from its
  surroundings (`cv2.inpaint`) before every model: a large filled region (the robot's body) is a
  smooth blob that a monocular depth model reads as a near surface, and its depth blended past
  the mask edge into the unmasked floor, beyond the beam margin: a range scan showed phantom
  returns at 0.3–0.5 m along the mask's edges in open space. Only keypoint extraction sees the
  ignored pixels filled (`core.images.filled`, `anchored.features`; the older mapper's COLMAP
  extraction reads filled copies, `Sfm._keypoint_inputs`), so that no keypoint lies on the body's
  outline or has a descriptor across it; the stored keyframe images stay unaltered. The anchor
  thumbnails (`register_ma._thumb`) average only the unignored pixels. Then, per sink:
  * **keypoints and matches**: the prior-first engine's SIFT (`anchored.features`, every job and
    dry-run frame) takes none there; the older mapper writes each keyframe's mask beside its
    frames (`frame_masks/<image>.png`, `sfm.ignore_mask_path`, kept with the map for a later
    re-extraction) and the Homebrew `colmap feature_extractor` gets them as
    `--ImageReader.mask_path` (`Sfm._keypoint_inputs`), so neither SIFT matching nor the LightGlue
    re-matching, both on those keypoints, has a match there; the locate index of every version
    extracts its keyframes' features without them (`InternalMap.ignore`, the mask in the feature
    cache key), as locate's own frames do;
  * **depth, cloud, occupancy, free space and floor**: a depth image is zero there
    (`cameras.mapper_depth`), so is the monocular depth (`prior_first._waiter`: no scale
    evidence or scene distance either; `prior_first.without_ignored`, the dry run's too) and
    MapAnything's depth of every view of a call, anchors included (`register_ma.
    _without_ignored`: no scale, agreement or fusion); a prior-first keyframe stores its depth
    grid with them zeroed and its mask as `kf/<id>.ignore.png` (`AnchoredMap.ignore_of`), so the
    cloud, the derived occupancy volume (no ray: neither occupied nor free evidence) and the
    floor estimates never see them; the older mapper zeroes its keyframe depth and validity
    there (`mapping.api._ignore_pixels`);
  * **detections and votes**: a detection with more than **`IGNORED_DETECTION_MAX_SHARE` = 0.5**
    of its mask (its box when the mask is empty) on the ignored pixels is dropped
    (`anchored_objects.unignored`, `mapping.api._ignore_pixels`); the others lose those pixels
    when lifted. Where an object's centre falls (on ignored pixels or not) does not decide
    whether a keyframe sees it: only the masked-view rule below does (`anchored_objects.in_view`
    is the image's whole frustum, `detection_votes`), and a re-registered stored keyframe's
    detections use its stored mask.
  * **frame quality checks** (`plain`, `blur`, `few_features`): `checks.measure` takes its
    keypoints, texture and sharpness on the unignored pixels only, the sharpness as the
    Laplacian's variance at both scales over the pixels whose 3 × 3 kernel reads no ignored
    one (a coarse pixel counts when its whole 4 × 4 block is unignored);
  * **masked views** (map.md §2, §5, oms/2.4 P21): on every engine a keyframe whose view holds
    an object mostly on its ignored pixels — its box's eight corners projected into that view,
    their bounding rectangle clipped to the image, more than `IGNORED_DETECTION_MAX_SHARE` on
    the mask (`core.images.masked_view`) — is no view of it: it enters no view count, no vote
    (numerator or denominator) and no extent evidence. Prior-first engine:
    `anchored_objects.masked_by` (`MapObject.masked`, on the box as fitted and again as it rests
    on its support; `detection_votes`, `extent_seen`). Older mapper:
    `objects.masked_frames` (each record's mask beside the map's frames, `record_ignore`;
    recorded as `masked_frames`; `MapObject.masked`) leaves those keyframes out of
    `objects.count_views`, of the views `derived` records for `extent_seen`, of the object's
    `observations` and `reliable_frames` (so of the confirmation, merge and removal tests that
    count them), of the sightings and points its box is fitted to (`MapObject.views`, all of them
    when every view is masked, `fit_points`), of its support level and of the verdicts on its
    place (`_Places.verdicts`).
* **The map frame.** The mapper keeps its own internal frame, which a rebuild may define again.
  The service frame is reached from it by one similarity `S` per version (`versions/<n>.json →
  sim3`), fitted to *anchors* (`mapping.anchor`):
  * first update with `metric` priors: the metric priors (their frame becomes the map frame);
    without metric but with `drifting` priors: the drifting ones; without priors: the first-camera
    rule (origin at the first registered frame in canonical name order — with a camera height, the
    floor that far straight below it, `anchor.yaw_frame(height_m=)`, so the floor is z 0 —, +x
    its viewing direction on the horizontal plane, +z up, from the mapper's gravity-aligned
    frame). With priors, when no frame
    with a prior registers, the mapper cannot tie the map to the priors' frame: the update is
    rejected `prior_frames_rejected` (the anchored engine, which new maps take, keeps such frames
    at their priors instead);
  * every later update: the previous version's poses of the frames both versions hold, together
    with every metric prior of the map. The frame therefore never moves; a rebuild is aligned back.
  The fit is robust: hypotheses from single anchors (rotation and translation) and from pairs
  (scale), scored by the anchors within 3 sigmas (`K_SIGMA`), then a weighted Procrustes of centres
  (weight `1/σ_pos²`) and orientations (`1/(2σ_rot²)`) together on the inliers, refined up to three
  times. Sigmas are floored at 1 cm and 0.5°; a prior without sigmas counts `metric` 5 cm / 2°,
  `drifting` 20 cm / 5° (`anchor.default_sigmas`, api.md §3).
  The scale is fitted only when the inliers' centres spread over 5 position sigmas (a camera
  turning in place cannot fix it); otherwise it is held (first update: the next scale source;
  later: the previous version's).
* **Scale source** (`scale_source`, `scale_sigma_rel` on the job, the summary and the frames):
  1. `priors`: metric priors that fix the scale (`σ_s = RMS residual / (spread √(n−1))`); drifting
     priors on a map's first update count here too (their relative motion is metric);
  2. `depth`: depth PNGs (camera `depth_scale_m`, default 1 mm) against the mapper's aligned depth
     of the same frames: the median of the per-frame median ratios (≥ 100 common pixels);
     `σ = 1.4826 MAD(log r)/√n`, at least 0.5 %;
  3. `camera_height`: per-frame heights (else the camera's) over the mapper's camera heights above
     its floor (`floor_z`, internal heights above 5 cm); `σ = sqrt(median(σ_h / h)² +
     (1.4826 MAD(log r))² / n)`, at least 0.5 %: the sent heights' relative sigma (default 2 cm)
     is common to the frames and never divided by √n (map.md §1; before, the whole root was
     divided by √n, so 17 frames sent 0.37 ± 0.03 m gave 0.02 where the sent sigma is 0.081);
  4. `monocular`: the mapper's MoGe-aligned metres, `σ = 0.65` (one sigma of ln scale, the
     measured constant of *Monocular scale sigma* below; before oms/2.12 a nominal 10 %).
  A later update keeps its map's source unless metric priors (two or more inliers) fix the scale.
* **Quality** (map.md §4): `gauge_shift` is the alignment applied to the update's result in the
  previous gauge, `A = S_new ∘ S_prev⁻¹`: `translation_m` the median displacement it gives the
  stored frames, `rotation_deg` its angle, `scale_ratio` its scale (≈ 1 for an extension; a rebuild
  shows its own gauge). `scale_ratio_vs_prev` is the spread of the stored frames' new map-frame
  centres over their previous spread; 1 on a later job that changed no scale (frames all kept at
  their priors, or none reaching the mapper), null on a map's first update only. `prior_residuals` (against every metric prior) and
  `previous_residuals` (stored frames against the previous version), `rebuilt` (the mapper rebuilt
  the map), `prior_gravity_deg` (first update with priors: the angle between the priors' +z and
  the mapper's gravity-aligned +z).
* **Pose priors in the mapper.** Priors enter after registration only, through `S` and the
  post-checks below: the mapper's pair selection is already exhaustive for up to 200 photos, and
  pycolmap 4.2's pose-prior bundle adjustment would need the priors in the mapper's internal
  gauge before the gauge exists. Measured below (*Live check*).

### Per-input status (O4)

`inputs[]` has one entry per frame, in request order: `registered` with `T_map_cam`,
`sigma_pos_m`, `sigma_rot_deg` and `inliers` (the mapper's observations of the frame, or its
multi-view refinement's matches), `kept_at_prior` with its reason (a frame with a prior its
images did not confirm: at its prior with the prior's own sigmas as sent — no 1 cm floor; a
drifting prior's grown by the drift estimate's uncertainty —, prior residual 0), or `rejected`
with a reason; `prior_residual_m/deg` whenever the frame has a prior and was placed; with
`too_close`, `min_distance_m` (0.30) and `scene_distance_m`. `detail` (oms/2.2 P10) says why
the images did not confirm a kept frame: `no_image_pose` (no edge of the match graph: fewer
than the registration minimum of 15 inliers, `MIN_INLIERS`, to every reference), `loose_image_pose`
(an image pose looser than 2° or than max(0.10 m, twice the prior's position sigma)) or
`conflict_unsupported` (beyond the conflict bound, its image-only pose short of the measurable-pair
threshold, oms/2.2 P16); those three are kept
with reason `no_overlap` whatever the frame's feature count (oms/2.2 P12: in updates
`few_features` is only the checks' verdict). A frame kept for a failed check or `too_close`
carries `conflict_unsupported` when its image pose conflicts with its prior, `loose_image_pose`
when its image pose is too loose (whatever else it fails, api.md §4; such a `too_close` frame is
not kept only for distance, so it has no too-close exception), else a null `detail`; its
`inliers` and `inlier_floor_share` are its image pose's. A kept frame with a `metric` prior
reports the prior's sigmas exactly as sent (no reporting floor). Null on every other status. The mapper's engine sets `no_image_pose` on a frame
it did not register.

| Reason | When (`mapping.checks`, `service.update`) |
| --- | --- |
| `unusable_image` | The image does not decode as an 8-bit JPEG/PNG, or is not its camera's size. |
| `duplicate` | A name the map or the request already holds (whatever the image; `duplicate_of` that name), or, after registration, a *pose duplicate*: a registered pose within 0.02 m and 2° of a stored image-confirmed keyframe (stored `kept_at_prior` ones do not count) or of another frame registered in the same job (one pass after the registration fixed point, in canonical name order: of a pair the later-named frame is the duplicate), of the same camera, whose image agrees with that frame's (`duplicate_of` that frame; `mapping.anchored.duplicate_among`, one test for every engine and the dry run). The image agrees when at least 90 % of its SIFT features re-match in that frame's (`DUPLICATE_REMATCH`, ratio test, `images_agree`); no detection is run for it. A view whose scene changed re-matches less (on the synthetic room a 0.2° turn already re-matches 64 %). A pose duplicate whose image does not agree is `registered`: the later observation wins (map.md §3). A frame that does not register is a duplicate by name only; a duplicate is always `rejected`. The limits are `OH_MY_SLAM_DUPLICATE_M` (default 0.02) and `OH_MY_SLAM_DUPLICATE_DEG` (default 2): each may be raised up to, not reaching, 0.05 m and 5° (a value outside (0, cap) fails the job's registration with a `ValueError`). |
| `too_close` | Median scene depth < 0.30 m (`checks.TOO_CLOSE_M`): from the depth PNG, the monocular depth model for a *suspicious* frame (< 150 SIFT features or texture < 0.05), or the mapper's aligned depth — unless the frame registers with ≥ 300 image feature inliers (`TOO_CLOSE_INLIERS`; depth-alignment correspondences never count, so depth never overrides `too_close`): decided after registration. A frame without a prior known to be that close that also fails a quality check is rejected `too_close` before mapping. A frame with a prior that is too close is `kept_at_prior`: its reason the first failing check in the order `plain`, `blur`, `few_features`, `too_close` (api.md §4), with the distance fields when it is `too_close`. |
| `plain` | Texture < 0.01: the share of pixels with an intensity gradient above 4 grey levels per pixel (Sobel/8) at 512 px, over the pixels whose 3 × 3 Sobel kernel reads no ignored pixel (map.md §2). Bare walls 0.0003-0.0024; the 128 reference frames ≥ 0.0395. |
| `blur` | Sharpness < 0.035: variance of the Laplacian at ≤ 1024 px over that at a quarter of the size. Reference frames ≥ 0.12; a Gaussian blur of σ ≥ 1.2 px < 0.035. |
| `few_features` | Fewer SIFT keypoints at ≤ 1024 px than the registration minimum, 15 (`core.constants.REGISTRATION_MIN`: one constant for the check, registration and locate): the checks' verdict only (api.md §4), never given after registration. |
| `no_overlap` | Not placed by the mapper or engine (no verified link to the map), whatever its feature count. |
| `rotation_inconsistent` | In an update without priors on the prior-first engine: the images contradict how the frame is turned, or no verified pair holds it once others are left out (*Repair*, below). |
| `prior_conflict` | Registered farther than 3 × sqrt(σ_prior² + σ_image²) from its metric prior, or from its drifting prior after the mapper's drift estimate, position and rotation separately (`mapping.sigmas.conflicts`; σ_prior floored at 1 cm and 0.5°, σ_image the frame's calibrated sigma proxy before the anchoring); the mapper gives one hypothesis, so none lies nearer the prior. A conflicting frame is rejected only when its image-only pose meets the measurable-pair threshold, the prior-first engine's per-reference rule (api.md §4, `update._measurable`): one single other registered image shares at least 100 of its mapper inliers, and those cover at least 10 % of its 8 × 8 cells (the mapper's `ref_measurable`, `sfm.SfmModel.image_stats`; a frame without it, as one placed by its pose matches, never meets it). Otherwise, 100 inliers spread over several references or covering under 10 % of the cells included, it is kept at its prior instead, `detail` `conflict_unsupported`, and the mapper runs again without it (oms/2.2 P16); this holds for the drift estimate's unsupported or left-out frames too, which reach the same test on the re-run. The drift support rule below (`update._can_support`) is a different rule and counts the inliers across references. A frame that is too close is kept at its prior first (a failed check wins, api.md §4). The mapper's drift estimate (map.md §1 "Every engine", oms/2.2 P12; `Updater._drifting_residuals`) is robust across versions: the similarity that best brings the job's aligned poses onto their drifting priors (`anchor.fit`, its inliers; each anchor's noise the root sum of squares of its prior's sigma and its image pose's calibrated sigma proxy, `pose_sigmas`, so a frame within 3 × sqrt(σ_prior² + σ_image²) stays in the fit, and one the new estimate in force leaves out is a prior conflict, `_Frame.drift_outlier`; the residuals, in map metres, against the prior as placed through the estimate), against the previous version's (`drift_sim` and `drift_sigma` of its record; none yet: the identity). A first estimate, or a change larger than 3 × the fit's own sigma (the RMS of its inliers' prior sigmas over √n), needs min(3, n) supporting inliers, n the drifting frames that can support it (`update._can_support`, map.md §1 "Drift estimate": ≥ 100 mapper inliers across their references and an 8 × 8 overlap of ≥ 10 % with one of them, `MEASURABLE_OVERLAP`: the mapper's `ref_overlap`, the best cell coverage of the frame's image by the observations it shares with one other registered image, `sfm.SfmModel.image_stats`; a frame without it supports nothing; a frame the post-checks keep too close is in neither the fit nor n), ≥ 50 % of those and never one alone. On the re-run, each drifting frame the first attempt set aside as a prior conflict (`prior_conflict`, or kept `conflict_unsupported`) that can support keeps its image-only pose aligned in the map frame and its calibrated sigma proxy from that attempt (`_Frame.drift_obs`) in the fit and in n, in canonical name order (map.md §1 "Across reruns, older mapper included"), never a bare count; its status stays as it is. Without support a change keeps the previous estimate and a refused first estimate leaves the drift at the identity (priors as sent, with their sigmas; no estimate recorded), the frames it does not predict are `prior_conflict`, and the mapper runs once more without them. A drifting frame kept at its prior is placed through that estimate, its sigmas drift-grown (oms/2.2 P13, `update.drift_grown`): the root sum of squares of the prior's and the estimate's own at its pose, which is the fit's sigma and its extrapolation away from the supporting frames (`drift_support` of the record: their prior centres), `DRIFT_POS_REL` × the distance from the frame's prior position to the nearest in position and `DRIFT_ROT_DEG_PER_M` per metre of it in rotation (oms/2.2 P16, the prior-first engine's rule too); a drifting prior's σ_prior in the conflict test is that drift-grown sigma. A frame kept only because it is too close, with a metric prior and a depth image, is the too-close exception on this engine too (row `content: true`; its depth image committed with the version as `kept_depth.json`, 16-bit PNG millimetres, read by `service.derived` for occupancy and heights, not for the cloud, which is this engine's own fused cloud: oms/2.2 P16). On this engine the exception covers depth only (map.md §2): its detections reach neither this engine's object records nor its `detection_votes`, which the mapper process builds from its own keyframes (map.md §5); a documented limit, not a gap. The older mapper stays exempt from static-content exclusion, standpoint grouping and the match graph. |

`plain`, `blur` and `few_features` reject a frame without a prior before mapping; a frame with a
metric or drifting prior is instead `kept_at_prior` with that reason (api.md §4), and so is one
the mapper does not register or that is too close. A frame left out after registration
(`prior_conflict`, `too_close`, `duplicate`) makes the job map once more without it, so it is not
in the committed map (if the second registration rejects more, they stay in the mapper's map but
not in the version). The hard limit on content (map.md §4) fails only an update that registers
nothing and keeps nothing (`failed_checks: ["hard_limit"]`): an update whose frames are all
`kept_at_prior` is accepted and stores them, on every engine (map.md §1 "Every engine", oms/2.2
P12): when the mapper registers nothing on a later update, the version takes the previous one's
record and mapper map unchanged plus the kept frames' rows (`Updater._kept_only`). On a first
update where no prior-carrying frame registers, the mapper's engine cannot tie kept frames to the
priors' frame: it rejects the update `prior_frames_rejected` (map.md §1 "With priors" allows it),
never the hard limit, since kept frames are content.
`low_confidence_share` counts registered frames with `sigma_pos_m` > 0.10 m or the mapper's
low-confidence flag, over the registered frames.

**Drift correction** (oms/2.5, map.md §4, `mapping.quality.drift_correction`). Every job's and
dry run's `quality.drift_correction` is null without a `drifting` prior, else the largest
translation and rotation between a drifting frame's prior as sent and as placed, over all the
job's drifting frames (rejected ones too), through the estimate the frames were placed with
(`AnchoredMap.drift_moves`: the job's last registration's, after any change it accepted; on
the older mapper the previous version's `drift_sim`), and its `odo_scale` (1 for the identity).
Each input's `prior_residual_*` is measured from the prior as placed, and on a job the gate
rejects `T_map_cam`, sigmas and prior residuals are those the job would have committed (the
input statuses are built before the gate; a `rejected` frame has none).

**Quality and gate** (map.md §4, `mapping.quality.gate`; the same for both engines and the dry run).
`accept_if` is applied to the registration's report before the commit, each field on its own and
only when given:

| Field | Fails when |
| --- | --- |
| `max_residual_m` | `previous_residuals.max_m` (the stored keyframes' movement) exceeds it. Prior residuals and new-frame displacement never fail it. |
| `max_gauge_shift_m` | `gauge_shift.translation_m` exceeds it. |
| `max_displacement_m`, `max_displacement_deg` | `quality.max_displacement_m` / `_deg` exceeds it (map.md §1 "New-frame displacement": a frame with a prior, its committed pose against the prior as placed (through the prior scale; a drifting prior through the drift estimate) — its prior residual —; a frame without one, against its image-only pose); null (no measurable frame) passes. |
| `max_prior_disagreement_deg` | `quality.prior_disagreement_deg` exceeds it. |
| `max_rejected_share` | `rejected_share` (rejected over sent; `kept_at_prior` is not rejected) exceeds it. |

`failed_checks` also lists `hard_limit` (nothing registered and nothing kept),
`prior_frames_rejected` (map.md §1: a map's first update whose every frame with a prior is
rejected; nothing is committed) and `rotation_inconsistent` (map.md §4, *Frames without priors*
below; every engine: on the mapper's engine its registered frames at their committed poses,
with their request images, against the version's other fused frames, `Updater._rotations_bad`,
`standpoint.views_inconsistent`; the mapper is exempt from standpoint grouping only). Pair
limits are measured on registered frames only; with no measurable pair every pair limit passes.
On the mapper's engine a registered frame's committed pose is its aligned image pose, so
`max_displacement_*` are its frames' prior residuals (0 for a frame without a prior, measured
without a parallax test: map.md §1 exempts this engine from the unconstrained-translation omission,
its prior-less residual being 0 by construction; null without a registered frame), and `prior_disagreement_deg` is the
largest angle, over pairs of registered frames with priors that overlap by ≥ 50 % (*Overlap*
below: the smaller of the two coverages of their request images), between the mapper's relative
rotation and the priors': the mapper's rotations are the images' own.

**Overlap** (map.md §1, `mapping.anchored.coverage`). The one overlap measure: the 8 × 8
inlier-cell coverage of a reference image, the share of its 64 cells holding at least one
epipolar inlier (SIFT ratio-test matches that fit an essential matrix, RANSAC, at least 30;
`anchored.epipolar`, `cell_share`). A check that names a reference takes that image's coverage
(re-registration: the kept frame's); a pair without one takes the smaller of the two
(priors against images ≥ 50 %, rotation-consistency neighbours ≥ 10 %). For priors against
images, a pair is not matched only when neither frame sees any point the other matched, at the
committed poses or at the priors, in its image widened by its own size on every side
(`OVERLAP_VIEW_PAD` = 1, `view_overlap`): a cost limit with a margin far beyond any rotation
error the check corrects, so it never skips a pair the check must test.

**Pose sigmas** of the mapper's engine are a documented proxy until the bundle adjustment's
covariance is read: the registration's angular noise per observation `a` (the mean reprojection
error over the focal length, or the multi-view refinement's median match residual) over `√n`
observations: `σ_rot = √3 a √(2/n)`, `σ_pos = √3 d a √(8/n)` with `d` the frame's median depth
(2 m without; the √3 makes the per-axis proxy 3-D RMS, *Sigma convention* below), times 3 for a
low-confidence keyframe, combined with the anchoring's RMS residual, then
calibrated (*Calibrated sigmas* below), floored at 1 cm and 0.1°. The version records the proxy
before calibration too (`anchor_sigmas`): the next version's fit weighs the stored poses by it
(the noise floors would leave a rebuild's scale unobservable). They carry no oms/2.18 Reference
sigma composition (map.md §1 "Every engine" exempts this engine: its frames are solved jointly in
COLMAP's bundle adjustment and stored frames re-estimated with them, so its references are neither
fixed nor independent of the new pose's error and there is no fixed-reference prior share); its
alignment term and noise floors stay in. Anchored maps (below) report their own sigmas,
calibrated the same way.

**Sigma convention** (api.md §6). Every `sigma_pos_m` / `sigma_rot_deg` is 3-D RMS, σ² the
trace of the position or rotation covariance, for update and locate and every engine: the
prior-first engine's solve (`Solve.sigmas`) and locate's fit take the trace; the mapper's proxy
is made 3-D (√3); MapAnything's (3 % of the median depth, 1.5° floor) and the noise floors below
are 3-D error norms; the evaluator compares each sigma with the error's norm.

**Calibrated sigmas** (api.md §4 "Pose sigmas", §6; `mapping.sigmas`). A registration's own
covariance is far tighter than its real error: the client measured, on replay truth, a reported
1.7 mm / 0.24° against an actual 7.2 mm / 1.06° with depth images, and a reported 0.031° against
an actual 2.1° without. Every image pose's sigma (update and locate, every engine) is therefore
`hypot(SIGMA_SCALE × covariance sigma, noise floor)`, the floor the image-registration noise of
its data kind:

| Data kind (`<depth>/<trust>`) | Floor |
| --- | --- |
| `depth/metric`, `depth/drifting` | 8 mm, 1.25° (fused with a 2° metric prior: the measured 1.06°) |
| `depth/none` | 12 mm, 1.25° |
| `nodepth/metric`, `nodepth/drifting`, `nodepth/none` | 0.15 m, 2.1° (oms/2.5, api.md §6: the measured 2.1°; 0.15 m, the median monocular image-only error measured with tight priors, 0.08–0.22 m) |

*Depth* is a depth image on the references the pose was measured against (most of its inliers on
depth keyframes; for locate, the version records each keyframe's `depth_kind`); *trust* the
frame's prior's for an update, and always `none` for locate (api.md §6 "Locate sigmas": a
located pose's sigma comes from the images alone, σ_rel = hypot(scale × covariance σ,
floor[depth kind / none]); the prior only ranks and gates, it never changes the sigma, so a
client fusing the answer with its prior does not count it twice). Combining σ_rel with the
reference keyframes' map sigmas (their inlier-weighted RMS) is a switch,
`OH_MY_SLAM_LOCATE_MAP_SIGMA`, a process-wide deployment switch (`1`/`true`/`yes`/`on`; unset,
`0`/`false`/`no`/`off`: off, the default; anything else a configuration error at the first
locate). On, σ_rel (after its reference-scale term) becomes hypot(σ_rel, that RMS) for position
and rotation; off, σ_rel alone. The operator turns it on only after a replay run with it on
passes `locate.sigma_containment` and `locate.sigma_tightness_bound` (`pos` and `rot`, thresholds
from `examples/targets.json`) for the deployment's maps, scale sources and sensors, and off again
(then re-verifies) after a failing replay; the service never reads a report, nor switches it
per frame, request or map. The floors are a documented model from that evidence, tunable without code:
`OH_MY_SLAM_SIGMA_FLOORS` (JSON `{"depth/metric": [m, deg], ...}`) and `OH_MY_SLAM_SIGMA_SCALE`
(default 1). They are calibrated against the client's measurements only: whether
`update.sigma_containment` / `locate.sigma_containment` ≥ 0.99 and the tightness bounds
(`*.sigma_tightness_bound`, median error / σ in [0.3, 1.5]) hold is measured by the replay
evaluator, not offline. The confirmation thresholds (an image pose looser than 2° confirms
nothing) use the covariance sigma, not the calibrated one.

**Conflict with the prior** (api.md §4, §6; `mapping.sigmas.conflicts`). A hypothesis conflicts
with a prior when its distance exceeds 3 × sqrt(σ_prior² + σ_hypothesis²), position and rotation
tested separately; σ_hypothesis is its image-only calibrated sigma (before fusion with the prior,
no rival inflation), σ_prior the prior's (for a `drifting` prior, grown by the drift). A
rotation-only hypothesis takes the standpoint's position sigma and is tested on its rotation
(its centre is the prior's or the standpoint's). Locate ranks the qualifying hypotheses by
hypot(dp / sqrt(σp² + σh,p²), dr / sqrt(σr² + σh,r²)).

### Prior-first registration: camera-only frames, odometry, map consistency (impl/reg2)

* **Camera-only frames** (prior `none`) take the engine `OH_MY_SLAM_NONE_ENGINE` names:
  `mapanything` (`mapping.register_ma`, ported from the MapAnything candidate
  `cand/mapanything-priors`), `geometric` (`mapping.anchored`, as frames with priors) or an
  external engine in MapAnything's place (*External multi-view engines*). Unset: LoopMap where it
  is installed, else MapAnything. What follows says MapAnything for either.
  *Engine order* (map.md §2 step 8, oms/2.4 P20): the frames with priors and every frame
  carrying a depth image are registered by the geometric engine first, as a dry run registers
  them; MapAnything takes the monocular frames without a prior and the frames without a prior
  that the geometric engine leaves `no_overlap` (`prior_first.run_anchored`), against the map's
  confirmed keyframes (a new camera-only map's origin is the geometric engine's: the first-camera
  rule). The client's wheeled turns (W1-W3, 803cc9a) showed why: MapAnything committed
  rotations 3-18° off where PnP on the depth-lifted points was within 0.3°, and rejected frames
  the geometric engine registered. *Single-anchor floor*: a MapAnything call with a single
  anchor (the origin of a first update) has no anchor residual to estimate its rotation noise
  from, so its frames report `sigma_rot_deg` no tighter than
  `register_ma.SigmaFloors.single_anchor_rot_deg` = 6°, whatever pass refines them (a standpoint's tree sigma included,
  `Placement.sigma_rot_floor`). Calibration for `update.sigma_containment` (error ≤ 3 σ): the
  largest committed rotation error the client measured on such calls was 17.7° (W2; 10.0° W1,
  7.0° W3, ≤ 1.9° on the walker), and 3 × 6° = 18° covers it; the former floor (1.5°, 1.25°
  calibrated) was 5-10× overconfident, which dropped `update.sigma_containment` from 0.77 to
  0.719. The noise floor of `mapping.sigmas` is added in quadrature on top. This internal order is free (map.md §3): the objects and the cloud are fused in request order after
  every frame is placed (`AnchoredMap.job_order`), so a later observation still wins. One MapAnything call per 4 new frames with up to 4 anchors (the most similar keyframes by
  thumbnail among the 60 most recent); anchors closer than 0.30 m leave a call without depth images
  unposed (a turn in place). Its output is aligned rigidly on the anchors and scaled by the frames'
  depth images, else by the anchors' stored depth: the map's own depth scale, whose camera-height
  vote (`ScaleState`, `floor_candidates`) each registered frame feeds as a monocular keyframe does
  — never MapAnything's metres. A frame is registered where its depth agrees with the anchors'
  (`mapping.anchored.agreement`: ≥ 10 % of its points seen, ≥ 75 % of those within 10 % for depth
  images, 15 % between MapAnything's own depths), else `no_overlap`; `too_close` under 0.30 m
  median scene depth whatever its depth agreement: MapAnything gives no image feature inliers, so
  none count toward the 300-inlier exemption (depth never overrides `too_close`, api.md §4). Out of memory halves the new frames per call,
  then keeps 2 anchors. Order-independent (map.md §2): the frames go to MapAnything in canonical
  order (natural order of their names), and the ones no reference confirmed (`no_overlap`) are
  tried again against what the others added, until a pass adds nothing
  (`prior_first._register_none`).
* **Match graph** (map.md §2, api.md §4 "Choosing a status"; `AnchoredMap._register_job`). A
  job's registration depends on its frames, not on their order in the request:
  * *Canonical order.* Wherever an order matters (the origin, the rounds, the pose-duplicate
    pass, the priors-against-images correction, the scale evidence) the frames go in the
    natural order of their names (`anchored.natural_key`: digit runs as numbers, so `f2` before
    `f10` and a capture's numbered frames in capture order), then camera. That includes the
    camera-only origin (map.md §1, oms/2.2 P11: the first *registered* frame; on the MapAnything
    path a rejected origin hands over to the next frame in canonical order), a component's
    seed, the pose-duplicate pass (step 6, `AnchoredMap._job_duplicates`: after the fixed point
    of both engines, every frame the job registered, and every stored kept keyframe it
    re-registered (a frame of the job for the pass, oms/2.2 P16), against the stored confirmed
    keyframes and the job's frames named before it, the later-named frame of a pair the
    duplicate, its keyframe dropped, a re-registered stored keyframe's re-registration undone;
    `begin_job` marks the stored ones) and the drift reference kept for later jobs
    (`_close_drift`). When a duplicate served the job — a reference of another placement or of a
    seeded component, a drifting frame the drift took (its reference or support), scale evidence
    (`_evidence_from`), or a re-registration (`_rereg_by`) — the job's registration runs once
    more from its start without the duplicates (`plan_rerun`: they are forced `duplicate`, a
    re-registered stored one is not re-registered), so none of its effects remain; the pass of
    that second registration is final (`reran`). On the MapAnything path both engines run again
    (`prior_first.run_anchored`, `job_start`/`job_restart`). The later-wins content rule and `inputs[]`
    stay in request order.
  * *Edges and rounds.* An edge is a placement with at least the registration minimum of 15
    image inliers (`MIN_INLIERS`) whose fitted pose passes the prior checks (the combined
    bound and the looseness tests): only then is the frame registered and a reference. Rounds
    place every frame not yet registered against the confirmed keyframes as they stand, in
    canonical order, each one that registers becoming a reference at once; a frame that fails
    is placed again in the next round against what registered since (only when its candidate
    keyframes changed), until a round registers nothing. A frame that ends the job kept is never
    a reference, nor is a kept frame of an earlier version.
  * *Components the map does not reach* are placed by their own priors: a frame with a prior
    and no image pose seeds its component at its prior (method `prior`, the prior's sigmas,
    residual 0) and stays registered only when another frame registers through it (else it is
    undone and the next candidate tried). Once frames registered through it, the seed is placed
    again against them and the map (`_unseed`): when its images now give it a pose, it takes
    that image pose (with its prior residual) instead of its prior. Every placement whose
    references (`Placement.refs`: its image pose's keyframes, MapAnything's anchors) all lie in
    a seeded component, whatever the engine or pass (rounds, MapAnything, `retry_kept`,
    re-registration), reports the seed prior's sigmas combined with its own (root sum of
    squares, `_seed_floor`: never tighter than the seed prior's, map.md §2 step 2, oms/2.2 P13),
    its keyframe too (`Keyframe.seed`, `seed_sigma`), and the height gate runs on that; a
    placement resting also on a confirmed keyframe outside the component links it to the map
    and ends its floor. The round-5 replay's chain break (capture A u0: one
    frame kept in a turn of 27° steps, the later frames `no_overlap`) is
    `tests/unit/test_match_graph.py`: the frames past a kept one register as their own
    component, a shuffled request gives the same statuses and poses within 1 cm / 0.3°, and its
    dry run predicts the update's statuses.
  * *Lone frames.* A frame with a prior and no edge is `kept_at_prior`, `no_overlap`,
    `detail: no_image_pose`. Depth no longer places a frame its images do not (the depth
    alignment `_depth_place` of earlier versions is removed: a lone frame cannot be placed,
    map.md §2 step 4).
  * *Re-registration in the same job* (step 5): after each round the stored kept keyframes the
    new ones overlap are placed again (*Re-registration* below); one its images confirm is a
    reference for the job's later rounds.
  * *Fusion at the end.* Keyframes are fused into the cloud once the job's statuses are final
    (a frame the drift fit leaves out was registered in an earlier pass).
  * *Both engines, one fixed point* (map.md §2, `prior_first._late`). The frames without a
    prior that MapAnything registers come after the prior-first engine; then the job's frames
    with a prior still kept for want of an image pose (`no_overlap`) are placed again against the
    keyframes MapAnything added (`AnchoredMap.retry_kept`: when one is among their candidates,
    repeated until a pass confirms nothing new, so a frame linked only through one confirmed
    later in the same pass registers too), and the frames MapAnything left `no_overlap` are
    tried again against those, until neither adds a frame. The job is held open over both
    engines (`update(hold=True)`): the pose-duplicate pass and the fusion run once at its end
    (`end_job`). A frame confirmed this way goes through the prior checks against the job's
    other frames with a prior (`_checked`: the priors-against-images correction) and records
    its scale evidence; one whose images now give a pose that fails the prior checks takes that
    verdict (rejected `prior_conflict`, or kept with `detail` `conflict_unsupported` /
    `loose_image_pose`, never a stale `no_image_pose`). When a retry gave a drifting frame an
    image pose, the robust drift fit runs over the job's frames as they ended
    (`plan_drift_rerun`); if it changes the estimate the job registered under, or leaves out a
    frame not already left out, the job registers once more from the fitted estimate with those
    frames forced to its verdict (once per job). MapAnything takes the keyframes `retry_kept`
    confirmed as anchors too (`Registration.add_anchors`): a frame still unconfirmed is inferred
    again once per growth of the anchor pool (`_MaRun.more`).
* **Drifting odometry.** Its sigmas are drift-grown (map.md §1, oms/2.2 P16; `Drift.predict`,
  `anchored.drift_grown`, the same function as the older mapper's `update.drift_grown`): the
  root sum of squares of the prior's sigma and the drift estimate's own at that pose, which is
  the accepted fit's sigma (`Drift.fit_sigma`) and its extrapolation, growing with the distance
  from the frame's prior position to the nearest supporting frame's prior position
  (`Drift.support`, map.md §1 "Supporting frames", oms/2.2 P17: the inliers of the fit that
  produced the estimate and every drifting frame the images confirmed under it since, each
  once and with no count bound; it resets to the new fit's inliers whenever a fit changes the
  estimate; on the older mapper `drift_support`, the estimate in force, kept or changed, taking
  the job's registered drifting frames, fit inliers or not, `Updater._confirmed_support`). A
  pose placed at its prior without an independent image-only pose (the origin or a component
  seed, `anchored.PRIOR_PLACED`, and a linked-only pose) is no observation of the fit
  (`_drift_evidence`), no confirmation, reference or supporting frame (`_close_drift`): the map
  gauge is fixed by the map frame and the committed poses, never by that pose put into the fit
  at minimum sigmas (map.md §1 "Drift estimate"). A confirmed frame joins the support only from
  the commit of the version that registered it, never within its own job (oms/2.3 P19, every
  engine, also when the job's drift change was refused): the prior-first engine marks the job's
  confirmations `Drift.fresh`, which `Drift.predict` leaves out (the cross-engine retry, the
  drift and duplicate reruns and `close_job` grow sigmas from the support as the job found it)
  until the next job starts (`AnchoredMap.begin_job`); the older mapper adds them when it writes
  the version's record. The fit's outliers never join. The supporting frames have no count
  bound; odometry-scale evidence (and every other evidence list) stays capped at
  **`MAX_EVIDENCE` = 500** entries, the most recent kept (`anchored.MAX_EVIDENCE`). The sigma grows at
  **`DRIFT_POS_REL` = 0.10** of that distance in position and **`DRIFT_ROT_DEG_PER_M` = 2° per
  metre** of it in rotation. Travel since the client's last fix is the client's part: drifting
  priors carry sigmas grown with it, and the engine no longer adds the odometry's path. A state
  written before the supporters were kept grows from its reference. Within a job the drift
  estimate is the one in force when the job starts (every frame predicted from it, whatever its
  place in the request); after the job its registered drifting frames, in canonical name order,
  become the new reference and supporters (`Drift.confirm`, with the odometry-scale evidence;
  the reference pose is then the weighted fit of *Robust drift estimate* below, oms/2.5):
  later jobs do not depend on the request order either. A monocular frame's odometry-scale
  evidence measures its image baseline on its main reference's own depth alone (its scale held,
  `FIXED_SCALE_SIGMA`; oms/2.5): with drifting priors weighed by their sigmas the references sit
  near their priors rather than where their depths' scale puts them, and a pose on several
  references mixed their scales (k came out 0.84 instead of 0.71 in
  `test_drifting_priors_scale_monocular_depth_without_heights`; 0.70 now). A job held open over both engines
  closes its drift once more after the cross-engine phase (`AnchoredMap.close_job`, before
  `end_job`): from the same estimate, over every frame's final placement in canonical order,
  so a drifting frame only `retry_kept` confirmed counts like the others and none counts
  twice.
* **Robust drift estimate** (map.md §1 "Drift estimate", `AnchoredMap._fit_drift`). After the
  job is registered, the drift is fitted over its drifting-prior frames whose images give a pose
  (registered, rejected `prior_conflict`, or kept `conflict_unsupported` when it can support
  an estimate): the estimate in force and one trial per frame
  (that frame as the reference) each count the frames whose image pose lies within 3 ×
  sqrt(σ_prior² + σ_hypothesis²) of their prediction (position and rotation; σ_prior
  drift-grown, σ_hypothesis the image-only calibrated sigma). The trial with the most, refined
  over its inliers, replaces the estimate only with more inliers. The refinement (oms/2.5 P29,
  `_refined_drift`) is the weighted mean of the reference poses its inliers' image-only poses
  imply, each at 1/σ_image² (its calibrated sigma; a rotation-only pose's centre not at all),
  and of those their priors as sent imply (the identity correction), each at 1/σ_prior² by the
  prior's own sigma (rotations by the weighted chordal mean): a correction the priors' sigmas
  do not allow is not made. After the job (`_close_drift`) the estimate's reference is that
  weighted fit over the job's registered drifting frames at the last one's prior, never its
  committed pose alone, so image errors no longer ratchet from job to job. A change larger than 3 × its own sigma (the RMS of its inliers'
  combined sigmas over √n), and a first estimate (the map has none yet: the identity, on a map
  its drifting priors created or after an epoch restart too), need robust support (oms/2.2 P12): min(3, n) supporting inliers, n the
  job's drifting-prior frames that *can* support an estimate, whatever their final status, at
  least 50 % of those n, and never one frame alone (`DRIFT_MIN_SUPPORT`, `DRIFT_SUPPORT_SHARE`,
  `DRIFT_NEVER_ALONE`). A frame can support one when its image-only pose has ≥ 100 inliers
  against confirmed keyframes counted across all its references and an 8 × 8 overlap of
  ≥ 10 % with at least one of them (`_can_support`, `ref_share`, `MEASURABLE_INLIERS`,
  `MEASURABLE_OVERLAP`, oms/2.2 P13), even when it conflicts under the estimate in force (a
  frame kept `conflict_unsupported` counts); an origin or a seed cannot. Without that support
  a change is refused (the previous estimate stays) and a first estimate leaves the drift at
  the identity (priors as sent, with their sigmas); the frames the estimate in force does not
  predict are left out, the others keep their status. A frame an estimate leaves out is
  rejected `prior_conflict` when its image-only pose meets the measurable-pair threshold
  (`Placement.measurable`), else kept at its prior through that estimate, `conflict_unsupported`
  (oms/2.2 P16); its residual is against the prior as sent through that estimate, and it keeps
  its image-only pose and overlap, so it still counts in n and can support the next fit. Whenever the fit changes the estimate or leaves out other frames, the
  whole job is registered again under its decision: every frame re-tested, the left-out ones
  those of the latest fit (one left out before may come back), until a fixed point; after 6
  fits (`DRIFT_PASSES`) one last pass applies the last fit's outliers without fitting again, so
  no frame the fit left out stays registered. The round-5 client finding — one
  drifting frame, 86.5° from its sent prior, registered with a 0.8° residual and every later
  locate `prior_conflict` — came from the earlier re-anchoring on two agreeing strong conflicts
  (`_same_drift`, removed): the frame was registered against a drift re-anchored on its own
  image pose, so its residual against that drift was small. Now one mismatched frame among good
  ones is rejected `prior_conflict`, its residual the 86° against the prior as sent, and no
  other frame moves (`tests/unit/test_match_graph_engine.py`).
* **Kept at prior.** A frame with a prior that its images do not confirm is `kept_at_prior`
  (`mapping.anchored.AnchoredMap.kept_at`): no image pose, an image pose looser than 2° or than
  max(0.10 m, twice the prior's position sigma), an image pose beyond the conflict bound short
  of the measurable-pair threshold (reason `no_overlap`, `detail` saying which), an image that failed a check
  (`plain`, `blur`, `few_features`: never confirmed by depth, api.md §4), or a frame too close.
  Its pose is the prior as placed — a metric prior as given, a drifting one through the drift
  estimate (`Drift.predict`) — with the prior's own sigmas as sent (or the trust's defaults; the
  1 cm / 0.1° floors are for the checks' arithmetic only), for a drifting prior grown by the
  drift; its prior residual is 0. It is stored (features, image,
  depth, reason: `Keyframe.reason`) but is never a registration reference for later frames
  (`Keyframe.usable`: image-confirmed keyframes only), never scale evidence (camera heights,
  depth alignment, prior spans: `AnchoredMap.confirmed`) and never a locate reference. It is
  not fused into the cloud and gives no occupancy, `height_m` or objects: only its camera stand
  and near blind disc count, as free-by-rule cells (map.md §2, §6). It is never
  `prior_conflict`: no image confirms another pose.
* **Kept at a contradicted prior** (map.md §2, §6, api.md §4, P30b, P30c). A kept frame whose
  image-only pose conflicts with its prior beyond the conflict bound has `detail`
  `conflict_unsupported` whatever its reason: `no_overlap` (short of the measurable-pair
  threshold), or a failed check that won the reason (`plain`, `blur`, `few_features`,
  `too_close`; `AnchoredMap._conflict_detail`, the conflict test on its image pose without the
  measurable-pair threshold, a loose image pose keeping precedence: no detail; `_too_close`
  keeps the conflict of the placement it demotes; the mapper's engine `Updater._conflicts` before
  its too-close demotion). Such a frame contributes nothing until a later job's images confirm
  it: no detections or depth (`Keyframe.conflict`: no too-close exception; the mapper's
  `_too_close_content`), and no camera stand or near blind disc (the version row's
  `no_stand: true`, which `service.derived` leaves out of its stands and grid extent; a
  re-registered row drops it). Every other kept frame, and every frame whose content is
  withheld but whose pose is trusted (floor check, height gate, `floor_not_judged`), keeps its
  free-by-rule cells.
* **A not-judged keyframe lifts nothing** (map.md §2 "A floor_not_judged keyframe as a
  reference", api.md §6, oms/2.6 P30d; `Keyframe.lifts`). A keyframe the floor check did not
  judge (`floor_not_judged`) stays a registration reference for image matching and pose, its
  features used without its depth: `AnchoredMap._correspondences` gives its matches no lifted
  point (rays only, as a reference without depth), so it gives a later frame no keypoint depth
  for PnP or for the depth alignment (the monocular residual), no camera-height evidence through
  that alignment and no part in k; the depth confirmation and MapAnything's depth evidence never
  take its grid (`depth_confirms`, `depth_residual`), and MapAnything's anchors take its image
  and pose without depth (`prior_first._anchor_depth`). A frame whose only depth references are
  such keyframes is placed from the images alone (the rotation-only fallback at the reference
  when no lifted point remains). This removes the scale skew of the half-scale sweep (s5, s6 at half
  depth): the frames lifted on their depth took it as their own (monocular residuals at log 0.5,
  a wider `scale_sigma_rel`); now its k and evidence equal those of the same sweep with s5 and
  s6 sent without depth. Locate takes
  the same rule: its version row carries `depth_unused: true` (both engines), and
  `service.derived` builds its locate keyframe without depth points (triangulated from the
  other keyframes' poses where it can be, never lifted by its depth); a frame located through
  such keyframes alone has the without-depth noise floor (0.15 m), never the 8 mm one.
* **Too-close exception** (api.md §4, `Keyframe.detects`, `Keyframe.contributes`). A frame kept
  only because it is `too_close` (its reason `too_close`, which every client sees), with a
  `metric` prior, still contributes at its prior pose: its detections to the object records and
  their `detection_votes` (it counts as a confirmed frame there; `detects`), and, with a depth
  image, its depth points to the cloud, the occupancy and heights (`contributes`: the version
  row's `content: true`, which `service.derived` reads). Depth points come only from a depth
  image, inside its **valid range, 0.05–6 m** (`DEPTH_VALID_RANGE_M`, `valid_depth`; finite):
  the same range every fused depth image is clipped to. Without a depth image (oms/2.2 P12) its
  detections and votes still count, placed on its monocular depth at the map's scale like any
  monocular detection; its depth never reaches the cloud. It is never scale evidence and never
  a reference. A `too_close` frame with a `drifting` prior and a frame kept for any other reason
  contribute nothing. Re-registered later, its depth is not fused a second time
  and its detections are not asked again. On the older mapper's engine the exception is depth
  only (occupancy and heights; *Per-input status*, row `prior_conflict`): its kept frames are not in its
  mapper map, so they reach neither its cloud nor its objects and votes.
* **Re-registration** (map.md §2, `AnchoredMap.reregister`). After each round of the match graph
  (*Match graph* above), each stored `kept_at_prior` keyframe that a newly registered keyframe
  makes eligible is placed again: the two match with at least the registration minimum of 15
  epipolar inliers (`MIN_INLIERS`; not the 30 of other overlap fits, oms/2.2 P12) covering ≥ 10 %
  of the kept frame's image's 8 × 8 cells (*Overlap* above with the kept frame as the reference,
  `REREGISTER_OVERLAP`). Every new frame is matched: no pose test chooses the pairs (the kept
  frame's pose is a prior, which re-registration exists to correct). It is placed against the
  confirmed map, from
  its kept pose with its stored features and image, as a frame with its prior (no scale
  evidence), with at least the registration minimum of inliers and its prior's checks on the
  fitted pose. A frame kept for a failed check is eligible too, but only its images can confirm
  it: it is placed without its depth image (`_place_again`), so depth never confirms it. Its
  registration is re-run whole, the distance limit included: a frame within 0.30 m (kept
  `too_close`, or its median depth there) with fewer than 300 image inliers stays kept. The
  height gate runs again at its confirmed pose and sigma (its sent height is stored with the
  keyframe), and a frame it fails is listed in `height_inconsistent` and gives no content. One
  confirmed is a reference for the job's later rounds (the same job confirms the frames it
  reaches). When its images do not confirm it, it stays `kept_at_prior` with its reason and is not
  listed. When its images confirm it, it takes the registered pose
  and sigmas, becomes `fused` in the version, is fused into the cloud and its stored image's
  detections into the objects; the job lists it in `quality.reregistered` (`{name,
  displacement_m, displacement_deg}`: its move from the prior-placed pose). That move is not in
  `gauge_shift` or `previous_residuals`. The dry run predicts it with the same test on its
  read-only copy, the predicted registered frames added at their predicted poses (with their
  depth images; without, they lend no lifted points, so the prediction is approximate, as
  map.md §2 allows). Re-registration never rejects or merges keyframes, even within the
  duplicate limits. The mapper's engine never re-registers: its `reregistered` is empty (map.md
  §2 allows it).
* **`prior_conflict`** (api.md §4). An image pose beyond the combined bound 3 ×
  sqrt(σ_prior² + σ_image²) (*Conflict with the prior* above) whose image-only pose meets the
  measurable-pair threshold (oms/2.2 P16, `measurable_pose`: on one confirmed or registered
  reference at least 100 inliers covering at least 10 % of the 8 × 8 cells) rejects the frame, unless a supported hypothesis lies near the prior (`_near_prior`): the lifted
  matches that reproject at the prior within 3 of its sigmas' reach, refined on their own, with
  at least 0.25 of the best hypothesis's inliers (`SUPPORT_MIN`) and its pose within the
  combined bound of its own calibrated sigma; the frame is then registered on it. A frame whose
  image failed a check, or that is too close, is kept at its prior with that reason before any
  of this (the check wins over the conflict).
* **`too_close`.** The scene distance is the depth image's median, or for a suspicious frame its
  monocular depth's at the map's scale; below 0.30 m, a frame is placed as any other and then,
  unless it has ≥ 300 image feature inliers (depth never overrides `too_close`), rejected
  `too_close` without a prior, or kept at its prior with one (reason the check its image failed,
  else `too_close`).
* **Origin** (map.md §1). While the map has no image-confirmed keyframe, the first frame with a
  prior in canonical order (*Match graph*) that passes the checks and is not too close is placed
  at its prior and registered (method `origin`); one before it that fails them is kept at its
  prior and still lies in the priors' frame (an origin frame failing a check defines the map
  frame, api.md §4).
  When no frame with a prior registers, the frames without a prior are `no_overlap`; a first
  update whose frames with a prior are all rejected is `prior_frames_rejected` (kept frames are
  not rejected, so a first update of kept frames only commits a map without cloud). Without any
  prior, the first frame is the origin (`first_camera`): with a camera height (`height_m`, else
  the camera's), the origin is the floor straight below it and the frame stands at that height.
* **Duplicates.** After the job's registration fixed point, one pass in canonical name order
  (`AnchoredMap._job_duplicates`): a registered frame within the duplicate limits
  (`duplicate_limits`, *Per-input status*) of an image-confirmed keyframe of its camera, stored
  or registered in the job and named before it (MapAnything's frames too), whose image agrees
  with it (90 % re-matched), is rejected `duplicate` with `duplicate_of`; its keyframe is
  dropped before fusion. One whose image does not agree is
  registered.
* **Frames without priors** (map.md §1, `mapping.standpoint`). *Two-view fit*: two frames'
  epipolar inliers (*Overlap* above) as rays; a rotation-only fit gives the relative rotation of
  a turn in place. The pair's *two-view parallax*, the one parallax measure, is the median over
  the epipolar inliers of the rotation-only residual in pixels of the images as sent (its angle
  times the pair's focal length, √(fx_a fx_b)) divided by max(sin of the ray's angle to the
  epipolar baseline, 0.3). Below 1 px (`PARALLAX_MAX_PX`, one constant) the pair is
  translation-unconstrained: one standpoint. On the test room (fx 160 px) pure turns read
  0.18–0.57 px and a 2 cm move 1.5 px. The pair's overlap is the smaller of the two coverages.
  The image-measured relative rotation is that of the relative pose refined on the pair's
  epipolar inliers (`standpoint.refined_rotation`: the Huber-robust Sampson error of [t]× R,
  from the essential matrix's pose and from the rotation-only fit with that translation and its
  opposite, the lowest cost kept; measurable pairs only, about 15 ms a pair). The round-6 replay rejected every real pure turn (about
  45° steps) as `rotation_inconsistent`: at the true rotations of the test room's 45° turn the
  RANSAC essential matrix's rotation was 0.8–3.9° off and the rotation-only fit 1.5–3.5° (it
  absorbs the translation of a camera 10 cm ahead of the robot's axis), 6.2° on one pair after
  the geometric engine; the refined pose is 0.1–0.6° off (2.7° on a 0.55 px pair), and every
  pair the check measures is logged (`standpoint.measured`, `tests/unit/test_round6.py`). A
  *measurable pair* (map.md §1, oms/2.2 P12; `TwoView.measurable`) has ≥ 100 epipolar inliers
  and an overlap ≥ 10 %: standpoint grouping and the rotation check use it. The pairs fitted are
  every pair of views that can share a view (`standpoint.close`: committed centres within 5 m and
  optical axes within 100°, the registration candidates' rule), the update's frames with each
  other and with the stored confirmed keyframes, with no count cap (each pair fitted once,
  `Pairs`) and in canonical name order: they do not depend on the request order. About 27 ms per
  pair of 4000 features on the M3 Pro. *Standpoints*: frames without priors whose pairwise
  parallax is below 1 px over measurable pairs form one group, registered as a pure rotation (method
  `rotation`) about a common centre: the overlapped stored confirmed keyframe with the most pair
  inliers with the group, ties to the lowest keyframe id (stored keyframes never move), else the
  mean of the group's image-only centres; position sigma their spread, rotations along
  the strongest pairs from that keyframe (else the group's first frame by name) giving
  the rotation sigma (the path's pair noise), both calibrated. Each frame keeps the engine's
  image-only rotation (MapAnything's multi-view one, or PnP on the map's lifted points): the
  round-5 replay of d5a3ee6 showed that two-view rotations chained along the group bent a robot's
  turn by up to 7° over 8 frames, which the rotation check then rejected
  (`tests/unit/test_turn_in_place.py`). MapAnything's frames are grouped before they are
  added (`standpoint.standpoints`); the geometric engine's are joined one by one to the
  confirmed keyframe they share a standpoint with (`standpoint.join_standpoint`). Either way the
  frame's displacement is the rotation between its committed and its image-only pose
  (`max_displacement_deg`, 0 while the rotation is kept; a position is unconstrained and not
  counted); every other MapAnything frame carries a displacement of 0.
  *Rotation consistency*: on an update whose
  frames carry no priors, over the pairs of overlapping neighbours among its registered frames
  and the confirmed keyframes they neighbour, the angle between committed and image-measured
  relative rotations; a median above 3° or a pair above 10° rejects the job
  (`rotation_inconsistent`); a pair is measurable with ≥ 100 epipolar inliers
  (`CHECK_MIN_INLIERS`: a weakly overlapping pair's two-view rotation is 4–8° off on 50 inliers),
  depth-confirmed where both frames carry depth and kept by the cycle rule (*Cycle rule*), and
  a pair both of whose frames have two or more pairs without a chain is outside the limits
  (P28b);
  no measurable pair passes (`standpoint.rotation_check`).
  *Repair* (map.md §4 "Repair", oms/2.22; `standpoint.rotation_plan`): after the depth
  resolution, a median above 3° rejects the update at once (the pose set as a whole is wrong);
  while a pair is above 10°, the frames that explain those pairs are left out (`rejected`,
  `rotation_inconsistent`; `contradicted`) and the job registers again from its start. With them
  go the frames that no chain of pairs within 10° then joins to the stored keyframes of the
  check, or without any to the largest group (`standpoint.loose`), in every later round and in
  the final check too. (Measured on the 57-frame rendered house without priors: leaving out the
  contradicted frames alone committed a group of 7 turned by 175°, which only they had joined to
  the rest.) A round beyond `ROTATION_RUNS` = 3 re-runs or `ROTATION_MAX_SHARE` = 0.5 of the
  registered frames is not applied and rejects the update (`AnchoredMap.rotation_whole`),
  whatever its poses then measure. It reads committed poses and two-view rotations only,
  whatever engine placed the frames.
  *Documented limit* (map.md §4): nothing here verifies translation, so without priors a
  multi-view placement can commit with a right rotation and a gross position error. Reprojecting
  the epipolar inliers with freely triangulated points at the fixed poses does not reveal it and
  was removed: the best pair's median error over the image width was 0.0137 for a frame 1.13 m
  off, and 0.0040 and 0.0064 for frames 3.4 and 1.5 m off, against up to 0.0155 for frames within
  0.3 m (a free point hides any error along the epipolar planes; no threshold separates them). The
  mapper's engine is checked the same way on its committed poses (*Quality and gate*); it is
  exempt from standpoint grouping only (map.md §1 "Every engine").
* **Depth consistency** (map.md §4, oms/2.6 P30, P30a; `standpoint.depth_consistency`). Every
  update of this engine with sensor depth, with or without priors (wide drifting priors do not
  exclude a 90° lattice pose), after the job's registration (`AnchoredMap.end_job`), on the job
  and on its dry run. *Pairs*: each registered keyframe of the update (image-confirmed: a frame
  kept at its prior is never paired) with every other one and with each stored image-confirmed
  keyframe, both `depth_kind` `sensor` (a monocular depth is estimated: not tested), that can
  share a view under their committed poses: `standpoint.close`, the registration candidates'
  test (centres within `CANDIDATE_MAX_DIST_M` = 5 m, optical axes within
  `CANDIDATE_MAX_ANGLE_DEG` = 100°). *Test*: each one's stored depth grid (`backproject`, 64 per
  side) at its committed pose, seen by the other (`anchored.depth_counts`): a point is a
  contradiction when it lies in front of the other's surface by more than `SENSOR_DEPTH_TOL` =
  10 % of that depth plus `K_SIGMA` = 3 × the two frames' combined committed position sigma
  (`hypot`, the margin `margin_m`: a standpoint join's by-design spread, 0.10 m on the turn of
  `test_a_job_measures_the_stored_pairs_its_chains_need`, never fires; the rotation sigma is not
  in it, since the 1.25° floor × 3 × 3 m swallows the near-exact lattice's contradictions). A
  pair fails when in either direction at least `MIN_AGREEING` = 40 points agree or contradict
  and fewer than `DEPTH_CONFIRM_AGREEMENT` = 0.90 of them agree; until oms/2.16 one failing
  pair rejected the update `depth_inconsistent` (since then: *Depth-consistency resolution*,
  below). Each pair is logged (`depth consistency a-b: a>b agree … through
  … (margin m): ok | fails`) and listed in `quality.depth_pairs` (`agree_ratio_ab`/`_ba` null
  in a direction under 40 counted points). *Evidence* (diag-lattice, the empty room with walls
  repeating every 2 or 2.5 m whose turn the registration locked 90° off): the lattice commits'
  pairs agree at 0.19-0.80 (f0 against f3/f4/f6/f7), every correct commit tested (furnished and
  textured rooms, a moving base, round 11's tiled turn, the service-test turns, with metric and
  drifting priors) at ≥ 0.98 with no fire, so 302 offline tests passed unchanged under the
  prototype. *Cost*: 13-18 ms for 28 pairs of 8 frames (numpy), reported as
  `timings_s.depth_consistency` (part of `register`). *Limit*: a scene symmetric as a whole for
  the narrow camera, where the committed depths agree everywhere (two frames locked by the
  lattice; the room's 2 m translational twins of a whole sub-sequence, every view of which sees
  one flat wall and the floor) still passes: the accepted degenerate case. The older mapper is
  exempt (its registrations are not depth-gated): `depth_pairs` empty.
* **Depth-consistency resolution** (map.md §4 "Resolution", "Whole-update rejection",
  "Suspect stored keyframes", oms/2.16; `standpoint.depth_resolve`, `standpoint.depth_plan`,
  `AnchoredMap.plan_depth_rerun`). *Why*: an RGB-D wheeled robot with lidar-corrected metric
  priors lost a 17-view look into its map to a few contradicting views, and a one-frame probe
  to one stored keyframe at 0.887 against 0.90 (*Replay*, below). *Where*: the pairs are
  evaluated at the job's registration fixed point (after both engines, before `end_job`'s
  fusion) as one more re-run planner beside the pose-duplicate and cross-engine drift ones
  (`update`'s loop; `prior_first`'s held loop), and again on the committed poses
  (`standpoint.depth_consistency`, the hard limit and `quality.depth_pairs`). *A round*: (1)
  the suspect test on every stored keyframe (`AnchoredMap.job_stored`: image-confirmed before
  the job, not re-registered by it); (2) failing pairs that involve no keyframe marked suspect
  in the job: a new frame's with a stored keyframe (a re-registered one counts as stored)
  rejects that frame; only in a round without any, a pair of two new frames rejects both;
  (3) a new frame of any depth kind (monocular ones too, `others` of `depth_resolve`: never
  paired) whose `Placement.refs` all belong to rejected frames goes with them (transitively); rejected frames become `_exclude` placements (`depth_inconsistent`,
  `Placement.depth_with`), and when anything changed the job registers again from its start.
  Monotone (rejections and withdrawn marks only grow; a withdrawn mark is never made again in
  the job, `depth_vetoed`), at most `DEPTH_RESOLVE_RUNS` = 3 re-runs; a failing pair left after
  them, or on the committed poses, rejects the update. *Whole update*: rejected when the frames
  rejected `depth_inconsistent` (step 2's contradictions and step 3's dependents, any depth
  kind, cumulative `depth_rejected`) exceed `DEPTH_REJECT_MAX_SHARE` = 0.5 of the job's frames
  registered in the first registration, any depth kind (`depth_first`: one population top and
  bottom), or when the run limit is reached with a decision pending. That round applies nothing (`depth_whole`) but is reported as decided: its
  `frame_rejected` / `keyframe_suspect` rows carry `applied: false`, its marks appear in
  `suspect_keyframes` with `applied: false` (`depth_pending`). Re-registered stored keyframes
  count as stored for step 2, are never marked nor witnesses, and a failing pair with one does
  not disqualify a suspect-test frame. A suspect keyframe is also left out of
  `standpoint.stored_views` (standpoint joins, rotation-check pairs): a lattice-registered sequence is most of its
  update, and a single failing frame is its whole update. The diag-lattice turn
  (`test_a_lattice_locked_turn_is_depth_inconsistent`): f0, f3 and f4 fail their pairs, f1, f2,
  f5 and f6 rested only on them: 7 of the 7 frames registered in its first registration (f7
  registers only in a re-run), rejected whole. Counting the
  contradictions alone over the paired frames (3 of 7, tried in the audit) committed f7 alone
  out of an 8-frame lattice look, a worse signal to a client than a clear rejection: the share
  is the lattice detector, so dependents count, over all registered frames. `rev8_wheeled`
  version 4: 1 of 4 registered frames (0007; 0008 keeps its prior after the re-run, no
  dependent), applied. *Suspect*: at least `SUSPECT_MIN_FRAMES` = 3 new frames,
  each failing its pair with the keyframe, anchored (a stored keyframe among its references,
  not suspect, agrees with it: `DepthPair.agrees`, not failing and at least `MIN_AGREEING`
  counted points one way), agreeing with a stored keyframe that is not among its references
  (the one test a lattice pose fails, by P30's premise), failing no pair with another sound
  stored keyframe, and no two of them failing their pair with each other (an unevaluated pair
  counts as agreement). Three, not two: on the client's
  look `ab8c78` two independent views contradicted keyframe 020449553_0014, which agrees with
  every other stored view (yaw scan, below): two would have marked a sound keyframe. *Mark*:
  `Keyframe.suspect` (`{contradicted_by}`, `state.json`) and the version record's frame row
  `depth_suspect {version, contradicted_by}` (copied forward by later versions; frames read
  `depth_suspect_version`); `Keyframe.reference()` leaves it out of `_candidates`, the
  pose-duplicate candidates, body-link `from` frames (`from_unconfirmed`), MapAnything's anchors
  and the locate index (`derived`), and the limit no longer pairs it. Its content stays (map.md
  §4 gives the reasons: fused while consistent, partial causes, the newer views fuse beside it).
  Per job only: votes do not accumulate across jobs, so a probe sent alone never marks a
  keyframe (a client sends a look). *Reports*: `inputs[].depth_inconsistent_with`,
  `quality.suspect_keyframes`, `quality.depth_pairs[].outcome` over every round (a pair as last
  evaluated; an earlier round's failing pair the commit no longer pairs is `frame_rejected`).
  *Cost*: one more registration of the job per round that changes something (none on a
  consistent update).
  *Replay* (rev8 RGB-D wheeled robot, metric lidar-corrected priors; archived maps
  `arch_rev8_wheeled2_depth`, `arch_rev8_wheeled_depth`, the client's job records). The
  rejected jobs' frames were never stored, so (a) their logged `depth_pairs` were resolved
  offline and (b) the stored keyframes were replayed one job per version through
  `AnchoredMap.update` (stored images, depth grids, sent priors), 7cc680c against this commit:
  * *The 0.887 pair*: stored k000014 (`20261117T020449553_0015`, frame 15 of the first look,
    at (1.56, −2.37) looking yaw −123°) against the probe `20261117T020921865_0000` (job
    `b70236`, 02:09:22, 1.89 m away at the second spot, yaw −88°, 35° apart): 11 % of
    k000014's points seen through by the probe (0.887 a→b, 0.956 b→a). The same view
    contradicted k000014 in five more jobs (`020529579_0003` 0.836, `020649255_0000` 0.845,
    `020847954_0000` 0.884, `021057257_0000` 0.887, `021146318_0000` 0.860), always the first
    view of a look from the second spot, so one view sent again, never independent votes.
    Against the stored keyframes the through points lie at the left edge of k000014's view
    (u 5-55 px, v 130-300 px) at 2.5-3.9 m where the others see 5.5-5.9 m: the desk, chair
    legs and glazed-door frames, thin structures. Turning k000014 by +0.5° about its centre
    takes its agreement with the second version's keyframes from 0.962/0.934/0.940 to
    1.000/1.000/0.991, while every other keyframe of that look is best within ±0.25° or flat
    (a yaw scan; ratios move non-monotonically over ±2° and ±10 cm): **a pose about 0.5° off,
    within its sigmas, on thin structures**. Not glass (the panes are transparent to this depth
    camera in every view) and not a scene change (the desk is in every view).
  * *What 2.16 does with the client's jobs* (offline on their logged pairs, first round only):
    `841022` (4 frames) rejects `0003` alone, commits 3; `cbcd66` rejects `0013`, commits 2;
    `e1a947` rejects `0009`, commits 7; `00c7a1` rejects `0006`, `0013`, `0014` (then `0015`'s
    only failure, with `0014`, is gone), commits 7; `a738c4` rejects 2, commits 3; `6f29ec`
    rejects 1, commits 1; `3c34b5` rejects 7 of 16, commits 9 (the client's own retries after
    dropping frames committed the same sets for `841022`, `00c7a1`, `a738c4`, `6f29ec`). Still
    rejected whole: the probe `b70236` (one frame), `3f4cb8` (12 of 17 contradict, across
    k000000-k000016 and the second version), `ab8c78` (9 of 17), and on `rev8_wheeled` the
    pre-heading-fix looks `12e6e9`, `fc947b` (12 of 16, ratios down to 0.0-0.3): must-still-
    reject, as wanted. No keyframe would be marked: in `3f4cb8` only one of k000014's four
    contradictors fails no other keyframe; in `ab8c78` two contradict k000013 alone (hence 3).
  * *Replays*: `rev8_wheeled2` replayed by version is identical (31 frames, statuses and poses
    to 1e-6; no failing pair). `rev8_wheeled` replayed: version 4's look (5 frames) failed
    whole at 7cc680c on `020026007_0007` against `015503954_0015` (0.816); now that frame is
    rejected alone, the re-run keeps `0008` at its prior (it had registered through `0007`),
    and 2 commit; version 5's (9 frames) stays rejected whole (most contradict). With
    k000014 turned −2.5° after the first look, the second version's 3 frames commit 2 and
    reject `020529579_0002` (0.802); turned ±5°, two of three contradict: rejected whole. All
    later 14 frames in one job against k000014 turned −5°: 2 rejected, the rest as before
    (7cc680c: the whole job). Only two later views see k000014's view, so no mark.
  * *Monocular replays* (one keyframe per job, through `AnchoredMap.update`): e305 11/22, e205
    2/21, j3 10/25, j5 33/40, j6 19/39, statuses, poses and k identical to 7cc680c (no sensor
    depth: nothing is paired).
  *A rotation-aware check: tried, refused.* The contradiction margin holds the committed
  position sigmas only, so a rotation within its sigma (k000014's 0.5°) moves a thin structure
  across a depth edge and reads as a see-through. Trial (uncommitted): a see-through point
  counted neither way (like occlusion) unless the other view's nearest valid surface within
  r = 3 × hypot(σ_rot,a, σ_rot,b) × focal (committed 3-D RMS sigmas; 47-58 px on rev8) lies
  behind it too. It cleared every thin-structure contradiction (k000014 against the second
  version 0.93-0.96 → 1.000; all 131 stored pairs ≥ 0.928 → 1.000; `rev8_wheeled` version 5
  rejects 3 frames instead of the whole look), but it also forgave turns beyond its own 3σ
  (k000014 turned ±5° passes) and it excused the lattice: in a rectilinear room turned 90° the
  walls agree by period and the contradictions sit at the corners, which are depth edges
  (`test_a_lattice_locked_turn_is_depth_inconsistent`: f0-f3 0.80 → 0.973, 474 of 534
  see-through points excused; that job was then refused by the rotation check only, which a job
  with priors does not run). A plain lateral term z × 3σ_rot in the margin was not measured: it is
  the same filter, weaker, on the same corners. *Future work*: excuse only points on a thin
  foreground structure of their own view (a narrow blob in front of a far background), or a
  per-pixel reach from the point's own depth geometry instead of a fixed window, so the planar
  corner contradictions of a lattice still count.
* **Two-view parallax on repeating textures** (map.md §1 "Two-view parallax";
  `standpoint.turn_parallax`). A turn in place satisfies every essential matrix, so on a
  repeating wall texture the largest epipolar consensus of an adjacent turn takes the walls'
  period-shifted matches with it (they lie on the horizontal epipolar lines of a baseline along
  the wall: a translational twin's geometry) and its median measured them: 365-591 px on the
  empty 2 m room's f1-f2 / f5-f6 where the true pose predicts 0.3-0.7 px. The epipolar inliers
  of the zero-baseline pose are then the rotation-only fit's own consensus (its residual within
  twice the epipolar threshold): when that consensus holds at least `CHECK_MIN_INLIERS` = 100
  matches and `TURN_MIN_SHARE` = 0.25 of the inliers (the supported-hypothesis share; 40-56 %
  there) and is itself one standpoint (its median below `PARALLAX_MAX_PX` = 1 px), its median is
  the pair's parallax (0.4-0.7 px there). It never fires on a moving base (0.25 m steps: the
  rotation-only consensus holds 3-20 % of the inliers at 6-15 px) nor on any pair whose whole
  consensus is already below 1 px.
* **Depth confirmation** (map.md §1 "Measurable pair", §2 step 2, oms/2.4 P20). Repetitive,
  square-symmetric texture (floor tiles, parquet) makes the largest epipolar consensus of two
  frames turned by about 90° a false geometry: the lattice looks the same after a quarter turn
  plus a shift, SIFT is rotation-invariant, and the consensus is a valid, floor-preserving
  essential matrix. Every bad pair of the client's wheeled turns read |true − 90°| (a 55° pair
  35°, an 84° pair 5°), with 135-395 inliers (measurable). When both frames carry depth images,
  `standpoint.two_view` runs up to 3 sequential RANSAC hypotheses (`EPIPOLAR_HYPOTHESES`,
  `anchored.epipolar_hypotheses`: the largest consensus, then the largest among the matches it
  left), in support order and only while a hypothesis keeps ≥ 100 inliers; each is refined as
  before, given a metric translation from its inliers' depths (median of P_a − R P_b), then
  refined by PnP (RANSAC at the registration threshold, seeded there) of a's depth-lifted inliers
  onto b's pixels (`standpoint.depth_pose`), and every one of them is tested (oms/2.4 P24: not
  only up to the first confirmed). The PnP stays on its hypothesis: on lattice-ambiguous lifted
  points its RANSAC can lock onto another consensus (the empty periodic room's 53° pair f1-f3:
  Sampson 52.0°, PnP RANSAC 133.7° and 4.7 m, rejected, so a true pair failed its confirmation).
  When the RANSAC's rotation lies more than `PNP_MAX_STEP_DEG` = 5° from the hypothesis's
  Sampson rotation, the seed (that rotation, the median translation) is refined locally instead
  (`cv2.solvePnPRefineLM` on the lifted inliers within the registration threshold of the seed),
  and when that still moves more than 5° the seed itself is judged; a refinement never replaces
  the hypothesis with another (spec-neutral: map.md fixes neither the PnP nor its RANSAC).
  *Logging* (logger `oh_my_slam.mapping.standpoint`, INFO, the service log): one line per
  depth-tested hypothesis (`two-view a-b hyp k/K: inliers, overlap, sampson, pnp (its inliers of
  the lifted, and `local`/`seed from` the RANSAC's angle when it was kept on the hypothesis), t
  and |t|, a>b and b>a agree / through / occluded / outside of points = ratio: confirmed |
  rejected agreement | rejected agreeing | rejected no pnp | skipped overlap`), one verdict per
  pair (`chose hyp k`, `none confirmed`, `ambiguous hyp k1 / hyp k2`, translational twins), one
  rotation check line per pair (measured and committed angles, inliers, overlap, parallax, the
  hypothesis, |t|, the agreement, the angle to its chain, and whether it is outside the pair
  limits), the cycle rule's removals, and on the geometric engine one line per registration gate
  test (`image pose against k (n inliers on it) |dt|: agreement a/t/o = r, a/t/o = r:
  confirmed | fails`, |dt| the distance to that keyframe: a turn in place with |dt| about 1 m is
  a translational twin) and per translation test (`translation test against k: parallax`). The first that the pair's depth images confirm is the pair's
  fit: its inliers and overlap make the pair measurable and its PnP rotation is the
  image-measured one (0.02-0.16° off on the tiled test room where the Sampson rotation was
  0.2-3.9° off). With no confirmed hypothesis the pair carries no measurement (`TwoView.confirmed`
  false: not measurable). *Symmetric scenes* (map.md §1, P24): when a second confirmed
  hypothesis lies at least `SYMMETRIC_MIN_DEG` = 10° (`anchored`) from the first, the scene
  itself is symmetric (its depths agree with both). Since P30 the pair takes the one whose
  predicted parallax matches the measured one (as for translational twins, below:
  `anchored.rotated_pick`), when those matching are one geometry and the measured parallax is
  plausible: not above `PARALLAX_PLAUSIBLE_MARGIN` = 2 × the largest parallax the hypotheses
  predict (`anchored.parallax_plausible`; a false consensus of the 2 m room measured 437 px
  where its lattice hypothesis predicted 130 px, the turn in place 0.5 px; the turn in place
  measures 0.7 px). Otherwise the pair is ambiguous (`TwoView.ambiguous`): not measurable. On
  the empty 2 m room this keeps the turn's true pose where P24 left f0-f1 ambiguous (0.7 px
  measured, 0.5 / 130 px predicted) and let the registration lock the whole turn 90° off. The
  registration gate applies it the same way (`AnchoredMap._ambiguous` collects every confirmed
  candidate ≥ 10° away, `AnchoredMap._separated`; MapAnything's `standpoint.places`), a prior
  sent for the frame deciding first, within 3 × its position sigma (`anchored.prior_geometry`:
  the candidates there one geometry). The bound is its own constant, not `CYCLE_MAX_DEG`: it
  separates two geometries (a lattice turn is about 90°) from one geometry measured twice
  (sequential RANSAC's leftovers of one geometry give a rotation within about a degree of it),
  and 10° is the pair limit beyond which a rotation counts as another. *The test*
  (`anchored.depth_confirmed`), computed after the PnP
  refinement: each frame's depth grid (`backproject`, 64 per side) at the relative pose is seen
  by the other (`anchored.seen_through`, map.md §1 "Depth agreement"); of its points the other's
  depth sees, those within
  10 % agree (`SENSOR_DEPTH_TOL`) and those in front of the other's surface by more than that
  contradict it (the other would see through them; a point behind the surface is occluded and
  tells nothing — frames around a table see each other's backs; a point outside the other's
  image, behind it, or where the other measures no depth inside `DEPTH_VALID_RANGE_M` =
  0.05-6 m counts neither way); at least
  `DEPTH_CONFIRM_AGREEMENT` = 0.90 of agreeing plus contradicting must agree (and at least 40
  agree), both ways. Calibration (`tests/synth/room.py` `Room(floor="tiles")`, 28° steps, 640 ×
  480): true poses agree at 0.999-1.000; the lattice poses (90° off) of the furnished tiled room
  at 0.52-0.86, every 84° and 112° pair rejected; the diagnosis's measure before PnP found true
  weak pairs at 0.80-0.88 (Sampson rotations 2-5° off), which PnP brings to 1.00. Counting
  occluded points as conflicts (`anchored.agreement`) failed true poses of the table scene's
  frames around a table, hence the seen-through count. The same test gates every engine's
  candidate poses of a frame carrying a depth image: the geometric engine's image pose against
  the depth reference that holds most of its inliers (≥ 15; ties to the lowest keyframe id;
  `AnchoredMap.depth_confirms`, also the near-prior hypothesis), MapAnything's against the
  reference carrying a depth image that sees most of its points agree (`register_ma.confirms`);
  a candidate failing it is no placement (`no_overlap`, or kept at its prior with
  `no_image_pose`). The gate applies the symmetric-scene rule the same way (map.md §2 step 2,
  P24): once a reference confirms a candidate pose, the engine's other candidate poses against
  that reference are tested too. On the geometric engine (`AnchoredMap._ambiguous`) they are
  sequential PnP hypotheses on the frame's lifted matches to that reference that the poses
  before leave unexplained (beyond twice the registration threshold), up to
  `EPIPOLAR_HYPOTHESES` poses in all, each on at least 15 inliers and refined as the candidate
  is (`refine_pose`); MapAnything gives one pose per call, so its gate takes the pair's two-view
  hypotheses (`standpoint.ambiguous` through the job's `Pairs`: `Registration.ambiguous`, which
  the service answers from the frames' and keyframes' features, `prior_first._MaRun._ambiguous`).
  When another candidate at least `SYMMETRIC_MIN_DEG` away passes the depth confirmation, that
  reference alone places the frame in neither pose, and the next reference in the same order
  must confirm it, else the pose is no placement. A pose a reference rejects stays no placement
  (the ambiguity only removes placements). The PnP hypotheses reuse the frame's matches, so the
  check costs a PnP RANSAC per confirmed pose (and a refinement and a depth test only when a
  far pose has a consensus), not a two-view fit. The older mapper's poses are COLMAP's (not gated, *Known limitations*);
  its rotation check gives the request's depth images to the new frames' pairs (stored frames'
  pairs take the cycle rule). A scene that is itself symmetric under the lattice's motion (an
  empty, nearly square room tiled throughout) agrees with the false pose too (0.97-0.98 on two
  pairs of the empty test room): the symmetric-scene rule then leaves the pair unmeasured when
  RANSAC offers both hypotheses (it offers at most `EPIPOLAR_HYPOTHESES`, each of at least 100
  inliers). *Cost* (M3 Pro, heavy lock, 640 × 480, 4000 features, the furnished tiled room's 22
  pairs): 62 ms a pair without depth (matching, one RANSAC, the fit); a pair whose first
  hypothesis the depth confirms adds 3.5 ms (PnP 2.9 ms, the two-way test 0.6 ms); one whose
  first hypothesis it rejects adds about 100 ms (the later RANSACs on the leftover matches, run
  only while at least 100 remain: a low inlier share runs RANSAC's full 1000 iterations), so 92
  ms a pair on that room, where 7 of 22 pairs are lattice pairs. Testing every hypothesis
  (P24: the symmetric-scene rule) runs the later RANSACs on confirmed pairs too: 136.7 ms a
  pair on the same room and run (2026-11-12; 91.6 ms before), the pairs' fits unchanged. Only
  updates without priors run the rotation check, and the fits are shared with the standpoints
  (`Pairs`); a job with priors fits no pair (0 two-view fits on the 59-frame job below), and its
  gate's PnP hypotheses cost nothing measurable there (register 148.7 s against 148.6 s).
  Round 15 (P27, P28, the PnP kept on its hypothesis, the logging; 2026-11-12, same machine,
  heavy lock, the same script on both trees): 138.1 ms a pair with depth on the furnished tiled
  room (136.7 ms before), 122.4 ms on the empty periodic room's 18 pairs (116.3 ms before: the
  local refinements, the twins' predicted parallax, the log lines); the 59-frame job with
  metric priors fits no pair and measures no stored pair (`stored_pairs` 0): 101.7 s
  (register 85.5 s; 101.9 s and 85.7 s on 756e141 in the same run).
* **Translational twins** (map.md §1, §2 step 2, P28). On a plain wall and floor a pose with the
  true rotation and a shifted position agrees with both depth images as well as the true one
  (the empty periodic room: true rotation, |t| 1-3 m, 0 contradicting points). Two
  depth-confirmed hypotheses of a pair (or candidate poses of a frame against one reference)
  whose rotations differ by less than `SYMMETRIC_MIN_DEG` = 10° but whose positions lie at least
  `TWIN_MIN_M` = 0.3 m apart (`anchored`) are twins: sequential RANSAC's leftovers of one
  geometry lie within centimetres of it (a turn in place with the camera 4 cm off its axis moves
  it 2 cm a step), the twins of the empty test room 1-3 m away. *The parallax test* (`anchored.twin_pick`): each
  twin's *predicted* two-view parallax (`anchored.predicted_parallax`: the pair's matches — a's
  pixels of its largest consensus — lifted by a's depth, moved by the twin's metric relative
  pose, and run through the measured parallax's formula, the rotation-only residual of the best
  rotation over max(sin, 0.3)) is compared with the pair's *measured* two-view parallax (that
  consensus's, map.md §1). *Noise model*: a prediction matches when it lies within
  `PARALLAX_K` × (`PARALLAX_NOISE_PX` + `PARALLAX_NOISE_REL` × measured) = 2 × (1 px + 0.25 ×
  measured) of it: the 1 px floor is the pixel noise of a turn in place (the empty room's
  adjacent turns measure 0.9-1.4 px, their depth poses predict 0.3-0.9 px), the 25 % the
  rotation-only fit's absorption of a translation, which differs between the measured rays
  (RANSAC) and the predicted ones (least squares). A sideways shift in front of a plane is
  mostly absorbed (a 1 m twin of the turn in place predicts 34 px there), still far outside
  the noise of a 1 px measurement. The first twin whose
  prediction matches is taken when those that match share one position; otherwise (none or
  twins match) the pair is ambiguous: no measurable pair, and no placement by that reference
  alone. In registration a prior sent for the frame decides first (`anchored.prior_pick`): the
  twin within `K_SIGMA` = 3 × its position sigma of its centre, when those within share one
  position. *Where*: `standpoint.two_view` (the pair's fit: the twin picked, else ambiguous);
  the geometric engine's gate (`AnchoredMap._ambiguous` also returns the confirmed sequential
  PnP poses within 10° but ≥ 0.3 m away, `AnchoredMap._twin` picks one, measured by the
  frame's two-view fit with that reference; a twin picked over the pose replaces it after a
  refinement on all the frame's correspondences that must stay within 0.3 m, 10°, 15 inliers
  and the depth confirmation, else no placement); MapAnything's gate (`standpoint.places`
  through `Registration.ambiguous`: its candidate pose against the pair's confirmed fit, a twin
  of it the parallax does not pick, or cannot separate, keeps that reference from placing it).
  The parallax cannot separate a twin whose matches dominate the pair (its own consensus is
  the measured one): with no other evidence its rotation is still right (the rotation check
  passes) and only its position is off, as before.
* **A second registration reuses the first** (map.md §2 step 6, P16). A pose duplicate that
  served the job makes it register once more from its start; that run used to measure
  everything again. It now keeps the job's caches (`AnchoredMap.begin_job` while `reran`): the
  frames as measured (`_preps`: features and static content, by the frames, the static pass
  and the depth scale), the epipolar fits by feature sets (`_epi`), and the placements
  (`_placed`, keyed by the frame, its prediction, the depth scale and all `place` reads of each
  candidate, `_kf_state`: identity, pose, state, depth kind and scale, and the content digests
  of its features, keypoint depths and depth grid). The scale evidence a placement carries
  takes its reference keyframe's centre, prior and depth kind at placement. So the second run
  redoes only what the removed duplicate touched, and its result is a full re-run's
  (`tests/unit/test_round13.py` compares them). Measured on a synthetic 59-frame job (640 ×
  480, depth images, metric priors, 5 pose duplicates; fake inference, in process, M3 Pro,
  heavy lock): 164.5 s a job before (register 148.6 s: 2161 epipolar fits, most of them
  `_against_priors`' overlap of every pair of the job's frames, half of them the second run's),
  101.3 s after (register 85.5 s), statuses identical.
* **Cycle rule** (map.md §1 "Cycle consistency", P20, P28: every pair). A pair whose two-view
  rotation disagrees by more than `CYCLE_MAX_DEG` = 10° with the chain of stronger measured pairs
  is not measurable (`standpoint.consistent`). Where both frames carry depth images it applies
  after the depth confirmation: an empty rectilinear room seen by a narrow camera (52°, the
  client's) makes a pose turned by 90° and shifted agree with both depth images exactly
  (`tests/synth/room.py` `Room(walls="periodic")`: 2189/0/0 and 2600/0/0 points agree / see
  through / occluded on the 53° pair), while the true pose of a pair turned by more than the field
  of view shares no view. Over the pairs evaluated together (each new view with every view it
  can share a view with, `standpoint.judged`, which the standpoints, the joins and the rotation
  check share), strongest first: a pair is judged against the pairs already kept that have
  strictly more inliers, composing their two-view rotations along the path of their maximum
  spanning forest (ties to the canonical names), so it depends on the pairs' inliers and names,
  never on the request order or any pose (no joint solve, no committed seed). A pair with no
  stronger chain passes, as does a lattice geometry consistent around a whole cycle: the
  accepted degenerate case. On the tiled test room without depth it leaves out every lattice pair
  (85-93° off their chains); on the empty room with depth, the 53° lattice pair (90° off its
  chain of adjacent pairs). Each kept pair records the angle to its chain (`Judged.chain_deg`,
  None without a chain), logged on its rotation check line.
  * *Stored-to-stored pairs* (P27). When a pair evaluated involves stored keyframes, the pairs
    among the stored keyframes that are ends of such pairs and can share a view (`close`) join
    the rule's candidates (`standpoint.stored_pairs`), so a chain may pass through them; a
    standpoint join (`join_standpoint`) goes through the same rule. Each is measured from the two
    keyframes' own features and depth grids (`two_view`, the depth confirmation where both carry
    depth, never their poses) and judged by the rule like any pair; it is not itself a pair of
    the rotation check. A chain through a stored keyframe that is not an end of an evaluated
    pair is not looked for (it would need every stored pair near the frames: 435 pairs for 30
    keyframes): such a pair is the degenerate case. The fits are cached with the map
    (`AnchoredMap.pair_cache`, `stored_pairs.json` in the mapper's folder, saved with each
    version: so per version, reused across jobs), keyed by keyframe id and a digest of each
    view's keypoints, descriptors, intrinsics and depth presence (`View.digest`), and pruned to
    the keyframes the map still holds; a dry run reads it and writes nothing. The seconds of the
    fits not found there are the job's `timings_s.stored_pairs`. The older mapper's stored
    frames have no keyframe store: its cache is a version file (`update.STORED_PAIRS`,
    `versions/<n>.stored_pairs.json`) keyed by frame name and the same digest, read from the
    previous version, pruned to the frames the version holds and committed with it.
  * *Outside the pair limits* (P28a, P28b, `standpoint.outside`). Each frame of a measurable
    pair gives it a verdict over its own measurable pairs of the check (after the rule; stored
    keyframes too, the stored-to-stored pairs a chain needed are no pair of the check): a frame
    with two or more, none of which has a chain, puts them outside; a frame whose only pair has
    no chain, or with some chained pairs, keeps its pairs. A pair is outside the pair limits only
    when both its frames put it outside, depth-confirmed or not: it is logged (`outside the pair
    limits`) but neither in `rotation_pairs` nor in the limits. So a sequence measured by its
    adjacent pairs only stays judged (its end frames keep their only pairs, and an interior
    pair is outside only when both its frames' pairs all lack a chain), a two-frame job's single
    pair is judged, and a false lattice pair kept this way can cause a rejection; a whole
    sequence locked on a lattice pose is left to the depth-consistency limit (P30).
* **Camera-height scale in every direction** (map.md §1). `scale_sigma_rel` is one sigma that
  must hold for a horizontal distance in any direction (3 σ). The camera heights measure the
  monocular depth's scale along each frame's view, so each height's frame records its viewing
  yaw (`ScaleState.height_yaws`); the per-frame log scales are binned in 4 yaw sectors and the
  standard deviation of the sectors' medians (`direction_spread`) is added in quadrature to the
  heights' sigma, never averaged over the frames. A map stored before this records no yaws and
  adds nothing. The sent heights' own relative sigma (the median of `height_sigma_m` / height)
  is not averaged either: a camera's height is one number sent with every frame, its error
  common to them all, so `scale_sigma_rel` = sqrt(that sigma² + the frames' robust spread² / n
  + `direction_spread`²) and never falls below the sent sigma (`ScaleState.estimate`). Before,
  the sent sigma was divided by √n with the spread: 17 frames sent 0.37 ± 0.03 m (0.081) gave
  0.039, where the height itself was 4 % off (true 0.355 m) and the client's ranges 12 %.
* **`scale_sigma_rel` from the source's residuals** (map.md §1). Metric priors: √2 × the larger
  of the RMS distance between the confirmed keyframes' committed centres and their priors and the
  priors' median sigma over √n, over the priors' span. Depth images: each registered depth
  keyframe's factor onto the map's lifted points (`depth_alignment`) is a residual
  (`ScaleState.depth_residuals`); a MapAnything keyframe with a depth image, registered without
  lifted points, records its depth's median ratio to the confirmed keyframes' depth near its
  committed pose (`AnchoredMap.depth_residual`); the sigma is the robust spread of their logs combined with a
  sensor scale error of 0.5 % (`DEPTH_SENSOR_SIGMA_REL`), the documented 1 % before 3 of them.
  Monocular (oms/2.12): `MONOCULAR_SIGMA_REL` = **0.65**, one sigma of the scale's natural
  logarithm measured against truth (*Monocular scale sigma*, below), a constant: never divided
  by √n nor combined with the keyframes' alignment spread, since a scene's frames share the
  model's error (before: the nominal 10 % with that spread). A map state or version written with
  the nominal value reads as the constant (`anchored.recorded_scale_sigma`). Camera heights: as
  above.
* **Priors against images** (map.md §1). A registered frame with a prior is compared with each
  earlier registered frame with a prior of the same update that overlaps it by ≥ 50 % (*Overlap*
  above, the smaller of the two coverages): the
  angle between the images' relative rotation and the priors' is `prior_disagreement_deg` (the
  largest, 0 when none); beyond 3 of the two priors' combined rotation sigmas
  (`hypot(σ_a, σ_b)`), the later frame's rotation is corrected from the images
  (`AnchoredMap._corrected`; its prior residual then shows the correction): the orientation all
  its overlapping pairs measure (inverse-variance mean; the frame's own image noise is common to
  them, so it never averages away) is combined with the committed rotation by their sigmas, per
  axis when the prior has a tilt sigma. Before, the last pair beyond the limit set the rotation
  alone, so one noisy pair replaced a good prior. When more than half of the pairs disagree with
  the priors by more than the priors' and the images' sigmas together explain, the prior is an
  outlier and has no weight. `sigma_rot_deg` is the combination's, never below the one before.
  The dry run predicts it on its placements.
* **The new frames' displacement** (`quality.max_displacement_m/deg`, map.md §1 "New-frame
  displacement", `mapping.quality.displacements`, oms/2.2 P10): how far the service moves a new
  frame from what was sent. A registered frame with a prior: its committed pose against the prior
  as sent (a drifting prior as placed through the drift estimate), i.e. its prior residual (the
  origin and a component's seed: 0). A registered frame without one: its committed pose against
  its image-only pose (PnP, a rotation fit, MapAnything), only its rotation when that pose is
  unconstrained in translation — two-view parallax below 1 px against *every* reference it
  registers to (each keyframe holding ≥ 15 of its inliers; a reference whose pair cannot be fitted
  constrains it: `AnchoredMap._unconstrained`, `Placement.unconstrained`) — or a rotation fit; it
  is committed at its image-only pose (0) unless a standpoint turns it. Frames kept at their prior
  or rejected count nowhere; null when no frame counts. A metric prior of 2 cm / 1° whose image
  pose lies 0.12 m / 5° off (monocular depth) registers and commits with the small committed
  against prior displacement (`tests/unit/test_match_graph.py`).
* **Gauge shift and residuals of the anchored engine.** Stored keyframes move only when a job
  re-registers them or (oms/2.18) re-places them under a changed prior scale, both reported apart
  (`reregistered`, `replaced`) and left out of the two fields below; otherwise they never move, so
  `gauge_shift` is the median movement of the previous version's frames between that version and
  the poses this one would commit (0 when none moved), and `previous_residuals` is over those
  frames only (`count` = the previous version's frames, kept-at-prior ones included, map.md §1): a
  stored keyframe that moves shows in its `max_m`, which `max_residual_m` checks. Before, both
  fields were computed from the new frames, so a sweep closing on itself from one standpoint,
  whose image-only translations are noise, failed a 0.05 m gauge gate (0.16 m) with nothing stored
  moved.
* **Keyframes without features or depth are no references.** A stored keyframe whose features or
  keypoint depths are missing (its `kf/<id>.npz` gone or partial) is skipped by registration,
  never an error. A dry run places its frames on several threads against one loaded map: a
  keyframe's features are loaded once under a lock and set after its depths, so no thread sees
  the features without the depths (before, a dry run could fail with `AssertionError` in
  `_correspondences`, HTTP 500, reproduced by `test_keyframes_load_once_across_threads...`).
* **Pose sigmas** of an anchored map's frames: the image pose's covariance (Gauss-Newton, inflated
  by its χ²) with the depth bias the covariance does not see (1 % of the references' median
  depth), combined with the prior as the estimate combines them — for a metric prior the weighted
  mean's own variance (`w² σ_img² + (1−w)² σ_prior²`, `w` from the weights the fusion used, which
  floor the image pose at 5 cm / 1°), for a drifting prior the inverse-variance combination; floored
  at 1 mm and 0.01° (no longer at 1 cm / 0.1°).
* **One fusion of image, prior and height** (oms/2.4 P26, oms/2.5 P29; `anchored.fuse_measures`).
  A frame with a prior is the information-weighted mean of its image pose, its prior and, when
  sent, its camera height (below), about its image pose: the image pose at its calibrated
  sigmas (at least the 5 cm / 1° image floors against a metric prior), isotropic on monocular
  references (the covariance's shape does not describe monocular error) and by the shape of its
  own covariance on depth-image references (the height-pitch trade of a camera turning in
  place), the prior per axis (`prior_measure`, its pitch and roll by its `sigma_tilt_deg` when
  given). `metric` and `drifting` priors take this one path (oms/2.5, the diagnosis's F1): a
  drifting prior as placed through the drift estimate, with its drift-grown sigmas. Before, a
  drifting prior was one term of the Gauss-Newton on the frame's raw matches, where hundreds of
  pixel residuals outweighed any prior of a few centimetres, so the committed pose was in effect
  the image-only pose (on monocular maps 0.1–0.5 m off with priors near truth). The reported
  sigmas are the real covariances of the inputs carried through the weights (the RMS over the
  axes: the formulas above when everything is isotropic).
* **Sent height in registration** (map.md §2, oms/2.4 P26, oms/2.5 P29; `AnchoredMap._height_z`,
  `map_floor`). With `height_above_floor_m` and `height_sigma_m` sent and a map floor (priors or
  a camera height), the camera's z is measured as the floor plus the height, weighted by
  hypot(`height_sigma_m`, the floor's own sigma). When priors fixed the map frame the floor is
  z 0 (their origin's height) with sigma 0, unless the base version's floor estimate is the
  observed plane beyond the floor band of z 0 (below); else it is the base version's
  `floor_z_m` with its `floor_sigma_m`, and when that is an observed plane (not the convention's
  z 0) measured on monocular depth (more contributing keyframes monocular than with depth
  images) also the map's `scale_sigma_rel` × the height (root sum of squares). On a first update
  the floor is the one the priors or camera height define, z 0, sigma 0 (nothing measured it
  yet). Before oms/2.5 the target was always the cloud's plane nearest z 0 at
  `height_sigma_m`: a monocular cloud's plane, biased by the depth's scale and bend (+0.06 m in
  the diagnosis's replay), lifted every frame and, through the covariance's z–xy correlation,
  moved it sideways. It joins the image pose and the prior (above) and, for a frame without a
  prior, its image pose alone (`with_height`, MapAnything's poses too); the committed pose and
  sigmas show it, and its displacement counts it. The height gate (below) then tests the frame's
  image-only pose with that pose's calibrated sigma, so it still measures a disagreement; a frame
  with no such term (the origin, a frame kept at its prior) is tested on its committed pose. On
  the mapper's engine the poses are the mapper's (no per-frame refinement): no height term, the
  gate on the committed pose.
* **Prior tilt sigma** (map.md §1, oms/2.4 P26; `mapping.sigmas`). A prior's `sigma_tilt_deg`
  weighs its pitch and roll, `sigma_rot_deg` its yaw: per axis in the fusion
  (`sigmas.rotation_axes`, the map-frame rotation vector's x, y by the tilt sigma, z by the
  rotation sigma); in every conflict bound as two tests, the yaw (the turn about +z bringing one
  orientation nearest the other) against `sigma_rot_deg` and the tilt (the angle between the two
  cameras' up directions) against `sigma_tilt_deg` (`sigmas.yaw_tilt`, `conflicts`, `distance`:
  update, the drift fit's inliers and outliers, the near-prior hypothesis, locate's
  `prior_conflict` and ranking); in the drift estimate, a drifting prior predicted through the
  drift correction keeps its own pitch and roll by the weights of its tilt sigma and its
  drift-grown rotation sigma (`anchored.level_toward`: the drift turns its yaw, not its gravity);
  in the rotation check (map.md §1 "Priors against images"), the disagreement's yaw and tilt
  each against the two priors' combined sigmas. A reported rotation sigma of such a prior (kept
  at its prior, the origin) is the RMS of the three axes' sigmas. The mapper's engine applies it
  to its anchors' χ (`anchor.chi`), its prior-conflict test, its anchoring Procrustes and its
  drift fit (`anchor._refine`); the prior-first engine's drift refinement (`_refined_drift`)
  likewise. Both weigh a rotation term tr(Rᵀ W Rᵢ) with W = diag(a, a, b) in the map frame
  (`sigmas.axis_weights`): a the yaw weight, b = 2 × the tilt weight − a (negative for a tilt
  sigma looser than √2 × the yaw's: the term still peaks at Rᵢ and the SVD solutions maximise
  it exactly), so a small yaw and a small tilt each cost their own weight, however loose the
  tilt.
* **Bare walls with depth.** A frame with a metric or drifting prior is not rejected `plain`,
  `blur` or `few_features` by the checks: it is kept at its prior, and its depth image never
  confirms it (api.md §4). Since oms/2.2 P10 a frame the images do not place is kept too, depth or
  not (a lone frame, map.md §2): the depth alignment that registered such frames (`method:
  depth`, `depth_icp`) is removed.
* **Height gate** (map.md §2, `AnchoredMap.height_consistent`; mapper: `Updater._height_off`).
  With `height_above_floor_m` and `height_sigma_m` sent (the frame's, else its camera's), a frame
  whose committed camera height — its centre's z over the map's floor, z 0 where priors or a
  camera height fixed the frame (map.md §1; the mapper's version floor) — disagrees with it by
  more than 3 × sqrt(height_sigma² + σ_z²) keeps its status (and stays a registration reference)
  but gives no content: not fused into the cloud, no occupancy or heights (its version row's
  `height_inconsistent: true`, which `service.derived` reads), no objects
  (`Keyframe.contributes`), and `quality.height_inconsistent` lists it. σ_z is its committed
  position sigma along z: the reported 3-D RMS sigma over √3. A camera-only map without a camera
  height has no floor convention and no gate. On the mapper's engine the objects are the mapper's
  own and are not gated. Since oms/2.4 the prior-first engine tests the image-only pose where the
  sent height was a z measurement (above), and measures the height above the map floor
  (`AnchoredMap.floor_z`) rather than above z 0.
* **Floor check** (map.md §2, oms/2.4 P26; `anchored.floor_verdict`, `AnchoredMap.floor_check`).
  A keyframe with a sent `height_above_floor_m` on a map with a floor has its own camera height
  h_f measured in its own depth (map metres, as it would be fused) at its committed pose: the
  large horizontal plane below the camera nearest the sent height H (`own_floor`:
  `floor_candidates` on its points levelled by its rotation). Without such a plane, a height or a
  floor, it is not checked; the height sigma defaults to 0.02 m (`DEFAULT_HEIGHT_SIGMA_M`). A
  plane is a large one only (P26, `horizontal_plane`): its inliers' second principal spread (the
  second singular value over √n) at least `FLOOR_EXTENT_REL` = 0.05 × its distance below the
  camera and `FLOOR_FLAT_RATIO` = 8 times their thickness (the third), and their own (SVD) normal
  within `FLOOR_TILT_DEG` of vertical. (A wall slice's second axis is its depth noise: 1.1–6.5 ×
  the third over the walls measured; a floor's is 40 × and more. The diagnosis's 0.25 × the
  distance rejected the narrow floor strips a 64 × 48 grid keeps after its depth-edge filter.) Before, a horizontal
  slice of a wall (singular values 0.645 / 0.009 / 0.004 m against 0.612 / 0.478 / 0.0015 m for a
  real floor) passed on depth noise, so a frame with no floor in view was judged on a wall
  ribbon (a depth image excluded, a monocular frame given an arbitrary own scale); now it is
  not checked.
  * *Which plane* (`anchored.own_floor_plane`; the client's AiNex maps and the worktop scene,
    2026-11-14). A plane's support is every point of the frame on it
    (`horizontal_plane`: within the fit's tolerance of the plane, wherever along it), never the
    inliers of the 5000-point sample it is fitted on (`FLOOR_SAMPLE`): on that count every
    plane larger than the sample held about 2000 points, so a sliver passed for a large plane.
    A frame's own floor is a plane holding at least `FLOOR_MIN_SHARE` = 2 % of its points (on
    the client's 97 monocular keyframes the widest plane held 3–56 % where the floor was level
    within `FLOOR_TILT_DEG` in the frame its rotation levels, and 0.4–0.7 % in the 7 frames
    where it was not; wall slabs that a plane crosses held up to 1.6 % in the table scene).
    Among those: the one nearest the sent height when one lies near it (`floor_band`: the
    floor check's bound, 3 × sqrt(height_sigma² + (σ_depth H)² + σ_z²); for a monocular depth
    at least the monocular scale bound, 0.30 × H), so a robot on a worktop that sees wider
    counters 0.2 m lower takes the worktop; when none is near, the widest whose height is
    plausible (the scale it implies within 0.2–5, `SCALE_RANGE`), because a monocular depth's
    metres are the model's (on the client's 0.355 m camera MoGe-2's floor lay at 1.1–3.2 × the
    true height) and say nothing about which plane lies at the sent height; the planes are
    tried widest first and the first plausible one is taken, so a widest plane whose implied
    scale lies outside `SCALE_RANGE` gives way to the next widest; without a height (frame
    analysis), the lowest. The band is always the caller's `floor_band` (there is no default
    band: before, frame analysis's own floor took a fixed 0.06 m, `OWN_FLOOR_BAND_M`, while its
    scale took `floor_band`, so a sensor frame sent with a 0.1 m height sigma could take one
    plane for its scale check and another for its floor). Before, the candidate nearest the sent height was taken among
    the planes with 25 % of the best one's sampled count: on 31 of the client's 97 keyframes
    (`dev_ainex_1/2/3/loop1/loop2/loop4`) another plane than the widest, holding a median 0.6 %
    of the frame against the widest's 30 %, whose height was about the sent one by
    construction, so `scale_check` read about 1 and the frame's content took that ratio for
    its own scale (`dev_ainex_loop4` `k000021`: 0.93 where its floor, 8.9 % of the frame, gives
    0.35). With the rule 90 of the 97 have a floor, in every one the widest plane (or, in 3, a
    second fit of the same peak within 2 % of it), and 7 none. Frame analysis (`analysis.height_factor`, `scale_check`,
    `own_floor_z`), `quality.scale_check` (`AnchoredMap.floor_ratios`) and the older mapper's
    check use the same function. The camera-height vote (`add_height_evidence`) is offered the
    planes with that share only.
  * A depth image whose |h_f − H| exceeds 3 × sqrt(height_sigma² + (σ_depth · H)² + σ_z²)
    (σ_depth `FLOOR_DEPTH_SIGMA_REL` = 0.01, the depth images' relative sigma; σ_z = the
    committed `sigma_pos_m` / √3) gives no content.
  * A monocular depth takes its own scale, k · H / h_f (its stored depth grid's factor H / h_f,
    fixed for good: `Keyframe.floor_factor`, so the map's later k does not move it), for its
    content only: its cloud points, grid evidence (`AnchoredMap.content_depth`) and objects
    (`content_grid`). Its stored grid and keypoint depths stay at k, and registration lifting,
    depth confirmation, `depth_of` (MapAnything's anchors) and scale evidence use k (P26-2,
    `_depth_factor(k, content=False)`): before, the own scale reached the references' lifted
    keypoints, spreading their scales by up to ±30 %. Its input status reports it as
    `depth_scale` (raw monocular depth to map metres). An own scale more than
    `MONO_FLOOR_BOUND_REL` = 0.30 (the monocular scale bound, its own constant since oms/2.12:
    no longer 3 × `MONOCULAR_SIGMA_REL`, which would now be 1.95) from k,
    relative, is not judged (oms/2.5): the frame keeps k, its registration and its pose, is
    never rejected for it and is not listed in `floor_inconsistent`, has no `depth_scale`, and
    its registered input status has `detail` `floor_not_judged` (`Keyframe.floor_unjudged`; the
    older mapper's too). Since P29b its content is excluded all the same, as an excluded frame's
    (`Keyframe.floor_withheld`: no cloud points, no occupancy, free space from its depth or
    `height_m`, no objects), because its depth has no scale it can be placed with: the client
    sees the detail and can retake the view. Its depth is no scale evidence either (the evidence
    it recorded is taken back: `AnchoredMap.refine_scale`, judged against the scale its own
    evidence refined, so a first frame defines it), which follows the content exclusion. It
    still counts for the free-by-rule cells (camera stand, near blind disc): its pose is
    trusted. On the 0.15-0.22 m raised-floor frames of the client's `task_map` (synthetic copy,
    `test_monocular_keyframes_with_a_raised_floor_lose_their_phantom_floor`) the occupied cells
    within 1 m of the cameras went from 158 (P29a: kept at k) to 0. Only depth images are
    excluded (listed).
  * A frame the check excludes keeps its status, pose, sigmas and reference role; it is not fused,
    its version row has `floor_inconsistent: true` (no occupancy, free space or heights from its
    depth, `service.derived`), it gives no objects (`Keyframe.detects`), and
    `quality.floor_inconsistent` lists it (a frame may also be in `height_inconsistent`). A
    stored kept keyframe a job re-registers is checked at its confirmed pose. The cloud holds
    the kept frames only, so the floor estimate and `floor_sigma_m` (below) come from them.
  * The mapper's engine (`Updater._floor_off`) checks its registered frames on the mapper's
    depth grid at their committed poses with the same rule; a frame it fails is left out of the
    grid's evidence and listed, but the mapper's own cloud and objects (built in its process)
    still hold it (a monocular frame it does not judge is left out of the grid's evidence in
    the same way, unlisted: `_Frame.floor_unjudged`). Its `floor_sigma_m` is taken from the
    depth of the fused frames the check kept, at their committed poses, under the robot
    (within `FLOOR_NEAR_M` of a fused camera: `update.kept_floor_sigma`), not from the mapper's
    cloud; and a monocular frame within the bound is not rescaled (the mapper fits each keyframe's
    depth scale itself). It has no scale evidence of its own to withhold (the mapper fits its
    scales in its process).
  * **`quality.scale_check`** (oms/2.8, api.md §4) reports what the check measures, for every
    job and dry run, as pure report fields (nothing in registration, content, objects or grid
    reads them). h_f is `anchored.own_floor` (the rule above), measured again at the end of the
    job (`AnchoredMap.floor_ratios`, before `save` forgets the job's keyframes: a keyframe
    re-registered or retried after `add` is read at its final pose, and a pose duplicate the job
    dropped is gone) on each keyframe the job added with a sent height H (per frame, else its
    camera's, as the floor check takes it) and a depth: its stored grid, which is the raw sensor
    depth, or, for a monocular keyframe, the grid over its `grid_scale`, the model's own metres
    before the map's k and before its own `depth_scale`. It counts whether the floor check judged
    the frame or not, and whether the map has a floor convention (the check itself does not run
    without one), and a frame kept at its prior counts at its prior pose; a frame rejected or
    given no keyframe does not. `median_ratio`, `spread` and `frames` are
    `mapping.quality.scale_check` (the median of H / h_f; 1.4826 × MAD over the median; their
    count; rounded to 5 decimals); null with no qualifying frame. The stored keyframes of earlier
    versions are not the job's frames, even those it re-registers.
    The dry run reports the engine's own: the same measure on the snapshot's prediction; a dry
    run of the older mapper (no prior-first engine, nothing measured per frame) reports null.
    The older mapper's job measures its registered frames only (`Updater._floor_ratio`, the
    check's rule at their committed rotation): a depth image's own sensor metres, else the
    mapper's monocular depth on its grid before the similarity to the map (which the mapper
    fits itself), in `_record`, so it also runs where the floor check does not.
  * On the client's stored map `task_map` version 10 (45 monocular keyframes, camera 0.339 m):
    look008/009/039–041, whose monocular depth is about half the map's in one sector, land
    their floor 0.15–0.22 m high; they are excluded, the frames whose floor is within the bound
    are rescaled; the grid rebuilt from its stored keyframes (half resolution) has 4 occupied
    cells within 1 m of the cameras on the empty floor instead of 244, and the SD of its flat
    floor points' heights within 0.25 m of the floor falls from 0.061 to 0.028 m (their robust SD
    stays 0.030 m: the sheets were outliers to it) (`tests/unit/test_round14.py`, measured on a
    copy, 2026-11-12).
* **Static image content** (map.md §1, `anchored.static_content`). Before registration, a feature
  whose image position stays within 2 px (`STATIC_PX`; its RootSIFT descriptor within 0.25,
  `STATIC_DESC`) across at least 3 frames of the job turned pairwise by more than 5°
  (`STATIC_FRAMES`, `STATIC_ROT_DEG`; the priors' relative rotation, else a rotation fit of the
  pair's matched rays) is left out of those frames' features: the robot's own shadow, a mark on
  the lens. A job without such rotation keeps all its features. Features at the rim of a fixed
  blob, whose descriptors see the scene move behind them, stay. The near keypoints of two frames
  are found by a spatial hash on a 2 px grid (`near_pairs`), so the rule holds on textured
  frames of thousands of keypoints (the earlier all-pairs bound skipped them). It runs once over
  the whole job (`job_features`), the frames MapAnything registers included: MapAnything matches
  its views inside the model (no feature of ours reaches it), so on its frames the rule applies
  to the features the service matches (standpoints, pose duplicates). The older mapper is exempt
  (map.md §1 "Every engine").
* **A look in two halves.** A dry run reads the latest committed version and its mapper map as one
  snapshot (`Store.snapshot`, under the commit lock), so it never mixes two versions and never
  waits for a running job; the jobs run one at a time and each reads the version committed when
  it starts (`test_a_look_in_two_halves_with_a_dry_run_between`).
* **Guided matching** is vectorised (one pass over all candidate pairs) and skipped for a keyframe
  that already has 300 ratio-test matches.
* **Dry run** (map.md §2 step 6). On a map the prior-first engine registers (an anchored map, or a
  new map), the dry run runs the job's own registration on the snapshot it reads
  (`dry_run._engine`: `AnchoredMap.update` over every frame the checks keep — the match graph,
  the drift fit, the distance limit, pose duplicates, re-registration, the height gate), then
  discards it, so its statuses are the update's; a frame's monocular depth is asked only when the
  engine needs it (interactive). A job registers the frames carrying depth images with the
  geometric engine as the dry run does (*Camera-only frames*, oms/2.4 P20), and the new map's
  origin is taken in canonical order by both, so for those frames the dry run's statuses,
  poses and `rotation_pairs` are the job's (`tests/unit/test_round11.py`). The monocular frames
  without a prior that the update gives MapAnything, and a frame with depth that the geometric
  engine leaves unplaced and MapAnything then places, are predicted by the geometric
  registration (running MapAnything would make a dry run as slow as a job): on such frames the
  prediction can differ — the documented limit of api.md §4 and map.md §2 step 7 — and each
  carries `prediction_uncertain` (oms/2.22): every monocular frame without a prior that the
  checks keep, but the ones a job offers as a new map's origin, which it places itself (the
  first in canonical order; when it is too close to be it, the next: those with depth first);
  with such a frame in the request also those with depth, which the job registers
  before it and so may leave to MapAnything; else a frame with depth the prediction leaves
  unplaced. The console marks them and warns beside the overall prediction. `map_inliers`
  is null on a new map (the
  schema). Its predicted `quality` is the registration phase's, without fusion:
  `scale_ratio_vs_prev` 1 (fusion refines the scale, map.md §3), `gauge_shift`, the residuals,
  `max_displacement_*`, `prior_disagreement_deg`, `height_inconsistent` and `reregistered` as the
  engine computed them, `rotation_inconsistent` on its committed poses. Dry-run frames carry no
  `detail`. On a map of the older mapper no registration is predicted: features and neighbour
  links run 6 frames at a time (`dry_run.DRY_THREADS`), the monocular depth of
  the suspicious frames is measured (as the job's checks do), and pose duplicates are predicted
  on a first or later update for the frames with a prior, a metric one as sent, a drifting one as
  placed through the previous version's drift estimate (as sent without one or when of another
  odometry epoch: `_predicted_pose`), against the stored image-confirmed keyframes and the earlier
  predictions in canonical order, image agreement included (`Updater._stored_views`). Its `scale_source` / `scale_sigma_rel`: the
  engine's (`AnchoredMap.scale_summary`), a mapper map's version's, else on a new mapper map
  metric priors spanning 0.3 m (σ √2 · median prior σ / span), else depth images (1 %), else
  camera heights (the median height σ over height, never divided by √n: map.md §1; before it
  was), else monocular (0.65, `MONOCULAR_SIGMA_REL`). On a new
  anchored map `prior_gravity_deg` is the engine's (the origin's gravity), null for a camera-only
  map.

### Texture-aliasing guards (oms/2.13)

Repeated texture (floor planks, tiles, carpet, a wood-grain panel) matches a frame to the wrong
place with hundreds of inliers. map.md §1-§2 and api.md §6 define three guards; their constants:

* **Depth consistency** (map.md §2, `anchored.depth_consistency`, `AnchoredMap._depth_guard`).
  Each inlier of a points fit: r = ln(own depth / depth the fitted pose predicts for its map
  point), bound 3 × sqrt(σ_own² + σ_ref² + σ_point²). σ_own, σ_ref: a depth image's
  `SENSOR_SCALE_SIGMA_REL` = 0.03; a monocular depth's: the map's `scale_sigma_rel` (at least
  0.03) once a source other than `monocular` measured it, else
  `MONOCULAR_REGISTRATION_SIGMA_REL` = 0.30. σ_point = `DEPTH_POINT_SIGMA_REL` = **0.10**
  (`core.constants`). With a depth image, |median r| beyond the median bound (over at least the
  registration minimum, 15) is no pose. A monocular frame's own scale is free (the floor check
  judges it; a `floor_not_judged` frame keeps its pose, oms/2.5), so its r is taken about the
  median: its depth's shape is tested, not its scale. Applies to new frames, their retries,
  candidate poses near the prior and re-registration (the stored depth, which never confirms);
  not to rotation-only fits, MapAnything or the older mapper.
* **Floor points** (map.md §2, `anchored.floor_points`, `AnchoredMap._on_floor`;
  `relocalize.floor_points`). Band max(`FLOOR_BAND_MIN_M` 0.06 m, `FLOOR_BAND_SIGMAS` 3 ×
  hypot(floor sigma, the point's height sigma)), the point's height sigma being its depth's
  relative sigma (the measured scale sigma, none for a `monocular` scale, and per-point noise:
  `DEPTH_POINT_SIGMA_REL` for monocular depth,
  `DEPTH_NOISE_REL` = 0.02 for a depth image in registration, `relocalize.DEPTH_SIGMA_REL` = 0.05
  in locate) times its reference camera's height above the floor. A monocular reference lifted
  at the map's k while the floor check gave it its own scale (`floor_factor`) has its floor at
  c_z + (floor − c_z) × (k / k_used) / floor_factor (`AnchoredMap._floor_ratio`). A fit with fewer
  than 15 off-floor inliers is fitted again on the off-floor correspondences; locate adds that
  fit as a hypothesis, also when the pooled solve on every correspondence finds no pose, and
  reports only hypotheses with 15 off-floor inliers. No map floor (a
  first update, a version record without `floor_z_m`): no floor points. Not the older mapper's
  poses, which are no points fits (map.md §1 "Every engine", *Known limitations*).
* **A floor fit may confirm a prior, never move it** (`AnchoredMap._confirms_prior`,
  `relocalize.confirms`): a fit with fewer than 15 off-floor inliers stands when its position
  lies within min(the prior's position sigma as placed, 3 × its calibrated image-only position
  sigma) of the prior as placed; its rotation is left to the conflict bound. Not the older
  mapper's (no floor points there).
* **One view never moves the drift** (map.md §1, `AnchoredMap._one_view_rule`): a frame's
  position move (its image-only position residual against the prior as placed times
  σ_placed² / (σ_placed² + σ_image²)) beyond its prior's position sigma as sent needs `DRIFT_AGREE_MIN` = **3** independent agreeing views:
  priors `DRIFT_INDEPENDENT_M` = **0.5 m** apart or optical axes `DRIFT_INDEPENDENT_DEG` =
  **10°** apart. Agreement: 3 × hypot(both image sigmas, `DRIFT_POS_REL` 0.10 × distance) in
  position, 3 × hypot(both, `DRIFT_ROT_DEG_PER_M` 2°/m × distance) in rotation. Held views are
  kept in `state.json` (`drift.pending`), the newest `DRIFT_PENDING_MAX` = **20**. One view
  suffices when it has at least `MEASURABLE_INLIERS` (100) off-floor inliers and no rival
  (`AnchoredMap._rival_fit`: the lifted matches it leaves unexplained hold no second PnP fit with
  at least `SUPPORT_MIN` 0.25 of its inliers farther than `RIVAL_POS_M` 0.10 m or `RIVAL_ROT_DEG`
  5°, locate's rival distances). The prior-first engine's only: the older mapper is exempt from
  the one-view rule (map.md §1 "Every engine"; its drift estimate keeps the robust fit and its
  support rule, *Per-input status*, row `prior_conflict`).

  Off-floor inliers of the known fits (current floor classification):

  | Fit | Truth | Inliers | Off-floor | Rival | Margin to 100 |
  | --- | --- | --- | --- | --- | --- |
  | j3 k000011 vs k000002 (start-spot planks) | false | 286 | 3 | - | 97 below |
  | j3 k000013 vs k000007 (reference lifted × 2.09) | false | 187 | 0 | - | 100 below |
  | j6 k000009/k000010/k000011 pooled lap fits on the start look | false | 128/129/61 | 0/0/0 | - | 100 below |
  | j5 k000001 vs k000000 | true | 90 | 4 | - | (floor fit confirming its prior) |
  | j6 k000009 vs k000008 | true | 119 | 100 | - | at the threshold |
  | e205 k000008 vs k000000, archived scale | one of two | 176 | 162 | yes | ambiguous |
  | e205 k000008 vs k000000, replayed scale | one of two | 137 | 101 | (0.0, 0.73) | ambiguous |

  The j3 aliases sit far below the count only because the floor guard classifies them (the
  per-reference floor ratio); e205 k000008 shows that off-floor counts alone do not separate a
  true view from an alias, two strong off-floor fits 1.2 m apart in one frame's matches, hence
  the rival condition. On the replays of j3, j5, j6 and e205 the exemption changes no outcome.
* **Details** (as implemented):
  * `_correction` tests the position only, against `sigma_pos_m` as sent (an earlier draft also
    tested the rotation against `sigmas.axes_rms(sigma_rot_deg, sigma_tilt_deg)`: see the j5
    regression below); a rotation-only view is never tested (its centre is the prior's).
  * `agreeing_frames` reports the views agreeing on the largest position move tested (metres);
    ties keep the first in name order. Agreement itself still compares rotations too.
  * `_depth_guard` leaves the contradicted inliers out of the inlier set without refitting the
    pose (the robust refinement already down-weighted them); the off-floor refit, by contrast,
    fits again.
  * A translational twin picked by the depth confirmation passes both guards itself (no
    refit); the candidate pose near the prior is refitted off the floor like any fit.
  * Locate needs no per-keyframe floor ratio: its index lifts each keyframe's content depth
    (`AnchoredMap.content_depth`: a monocular keyframe's own floor-check scale), so its floor is
    the map floor (`tests/unit/test_texture_aliasing.py`).

Evidence (map `dev_ainex_j3`, replayed offline through `AnchoredMap.place` with the mapper's own
lifting, kdepth × k / k_used; fixtures `tests/data/aliasing`): k000011 against k000002 had 286
inliers, all within 0.19 m below to 0.03 m above the floor (monocular floor points); with the guard
6 are off the floor, the refit on the off-floor matches gives a loose pose and the frame is kept
at its prior. k000013 against k000007 (187 inliers): k000007 was fused at k 0.48 and is lifted at
k 1.01 (× 2.09), so its floor lies at z −0.37…−0.43; the frame's own depth agrees with that
lifting (median ratio 0.97), so depth consistency does not reject it, the floor guard does (all
inliers are floor points of that reference). The 1.8-2.8 depth ratio reported for it came from
lifting kdepth × k_used, which is not the mapper's lifting.

Regression fixed on `dev_ainex_j5` (built on the first oms/2.13 commit, 4683227): 40 keyframes,
only the origin registered. Replayed one job per keyframe through `AnchoredMap.update`, two rules
of that commit refused every correct view of the start look (camera 0.34 m over a plank floor):
the floor guard refused k000001's fit (90 inliers, 96 % floor, 0.17 m from its prior of sigma
0.47 m), and the one-view rule held the same frame for its rotation (27° from its odometry yaw,
sigma 11°). With no second confirmed keyframe nothing else could register, and the frames were
reported `no_overlap` / `no_image_pose` (inliers 0), rotation fits included (k000000 was their only
reference). Now a floor fit that only confirms the prior stands, and the one-view rule tests
positions: the replayed start look registers 10 of 10 views on j5 (8 of 8 on j3), while j3's lap
frames k000009-k000014 (floor fits 1.3-2.4 m from priors of sigma 0.9-1.4 m) stay kept at their
priors (fixture `tests/data/aliasing/j5_*`).

`dev_ainex_e205` (cold start, one keyframe per job): replayed, the opening look registers 1 of 8.
k000001, k000002 and k000007 overlap k000000, the only confirmed keyframe, weakly (29/172, 49/158,
20/83 PnP inliers, loose poses; a rotation-only fit explains no more), k000003-k000005 look more
than 100° from it (no candidate) and k000006 has 12 matches: no 2.13 guard refuses them. The later
look's k000008 is ambiguous (above) and stays a prior conflict. The final locate's index held
only k000000, k000006 and k000007 (every other keyframe kept at its prior), hence no overlap 0.34 m
from the start. The replay also found an endless recursion: a fit below the registration minimum,
all off the floor, from a frame without depth of its own, was refitted on the same
correspondences; a fit below the minimum after refinement is now no pose.

`dev_ainex_e305` (round 3, cold start, live on c31e21d; replayed on 52f3fed, one keyframe per
job): the opening look registers 6 of its 11 archived views (k000000-k000002, k000004-k000006;
live it kept 4; 2 of the 12 views sent never reached the mapper). k000003, k000007, k000008 and
k000010 have strong fits (k000003: 286 inliers) that land 0.9-1.1 m from the look spot along the
camera's view, refused as loose (rotation sigma 2.1-3.5°): false fits, rightly refused, by no
2.13 guard. Their references k000002, k000003, k000007 and k000008 are monocular keyframes the
floor check did not judge (own scales 1.6-2 × k); lifted at k for the pose, a camera turning in
place on one of them slides along its view by the scale error. The ambiguous locates, reproduced
by locating the archived keyframe images on v22: k000005 located with a rival 1.23 m away at the
same rotation, k000019 with rivals 0.45-0.63 m away at 6-9°, k000010 with one at 82°: the same
view placed at two depths by reference groups whose monocular scales disagree, neither a texture
alias nor a true second place (the 82° one is a direction alias of a weak floor fit). Tried and
rejected by replay (keyframes registered, e305 / e205 / j3 / j5 / j6): lifting each monocular
reference at its own floor-check scale (9 / 8 / 10 / 33 / 17 against 11 / 2 / 10 / 32 / 19),
and freeing an unjudged reference's depth scale in the refinement with a rotation-only fallback
at the prior (11 / 2 / 11 / 21 / 17; one fallback; the centre sigma grows honestly, which is why
the j5 and j6 laps lose poses). The pre-52f3fed inpainting may itself have caused part of the
unjudged flags and the scale spread; round 4 (on 52f3fed) will tell.

*Design note (oms/2.14 implements the measurement and its floor-check use, not the lifting: below): a keyframe's own scale by motion stereo.* The common root of the
e205/e305 failures and the j-series fragility is a monocular keyframe depth scale spreading
0.5-2 × about the map's k, while the camera-height k and the per-frame floor-check scale are
least reliable on the frames that matter. Each keyframe could measure its own scale against its
registered neighbours with a known baseline (the drifting priors' relative translation through
the drift estimate, or better the image-registered relative pose to a keyframe whose scale is
established): triangulate the shared features over that baseline with the oms/2.11 machinery
(rotation refinement, triangulation, `baseline` scale source, per-pixel depth sigma) and fit the
keyframe's monocular depth to the triangulated points, a scale with a sigma. That scale, not k,
would lift the keyframe for later frames' pose fits, set its floor ratio and decide "floor not
judged" (a confidently measured scale beyond the bound is real, not a bad floor plane). A turning
look has almost no baseline and keeps k until the first translation: lift at the measured scale
when its sigma lies below the monocular bound, else at k, never at an unmeasured out-of-bound
scale. Cost: one triangulation per new keyframe against a few neighbours, no model call; the
scale is measured from poses it influences, so its update needs care. Validation: replays of j3,
j5, j6, e205 and e305, and ground-truth containment on j6 and e115-like truths.

Regression fixed on `dev_ainex_j6` (one keyframe per job, drifting priors, an arm ignore mask;
replayed the same way with the stored images, depths, masks and sent priors): the look
registered 6 of 8 views and the lap 1 of 31 (k000008). Causes:
* k000004/k000005 `few_features`: the image check counted SIFT keypoints at OpenCV's default
  contrast (3 and 10 outside the mask) while registration extracts at a quarter of it (105
  inliers k000005 against k000004). The check now counts at registration's contrast
  (`checks.SIFT_CONTRAST` 0.01; the `suspicious` too-close test keeps the default count,
  `Measures.strong`).
* the lap: k000008 and the lap frames are monocular keyframes the floor check did not judge
  (own depth scales 1.3-2.0 × k 0.51), and their depth lifted nothing (oms/2.6, P30d), so a lap
  frame's only lifted matches were the start look's floor: the pooled fit aliased onto the start
  spot and the floor guard refused it, leaving no pose. Their depth now lifts a later frame's
  points fit, at k, for its pose only (no alignment residual, scale evidence, depth confirmation
  or content; locate unchanged). A fit refused by the floor guard with no off-floor pose is also
  tried on the correspondences consistent with the prior as placed.
* per upload against a batch: the rules are the same; a batch lets the job's frames reference
  each other, but a reference the floor check did not judge lifted nothing either way.
* the odometry scale (0.54-0.69) is right: the client's ground truth has its dead reckoning
  1.33-1.65 × long, and the placed priors were within 0.05 m of truth (k000009, k000011).

After: look 8 of 8, lap 12 of 31 (k000008-k000014, k000016, k000018, k000020, k000035,
k000036); k000009 at (−0.07, 0.81) against truth (−0.07, 0.73). The far side of the lap (k000021
on) is placed over 1 m from truth by the odometry's heading drift (k000027: placed (1.27, 1.92),
truth (2.60, 0.42)), beyond its candidates. j5: look 8 of 8, lap 24 of 31; j3's lap frames are not
placed on the start spot (fixtures `tests/data/aliasing/j6_*`).

### Keyframe depth scale by motion stereo (oms/2.14)

*Content (oms/2.21).* Where the floor check is inapplicable (no floor plane, no sent height or no
map floor) and the height gate has not failed, a job keyframe's confident measured scale takes
k's place for its cloud points, grid evidence and objects (`Keyframe.content_factor` and
`content_sigma` in `state.json`, apart from `stereo_scale`, which later jobs measure again;
chosen in `AnchoredMap._measure_scales`). The floor check's own factor goes first
(`own_factor`); registration, locate and the scale votes keep k. Its sigma joins the depth noise
of the content (`content_rel`). *Known limit*: one factor cannot correct a depth whose error
changes with range. On a rendered table seen close up the depth model has the table right and the
walls behind it 2 × too near, so 6 of 24 views took a factor that put the table 1.9-2.4 × too far.
Over the rendered house the median pixel error falls from 0.16-0.37 to 0.035.

*What it covers.* The measured scale holds where the pairs' points are, and only there when it is
far from k: in the 10 views of that table that measured more than 1.35 × k, the pixels within 5 %
of the image's width of a triangulated point are 0.02-0.25 off (median |ln|) at the measured scale,
those farther away 0.43-0.89 (0.02-0.16 at k); in the house's 25 such views the latter are
0.04-0.32 off (0.22-0.92 at k). Neither scale is known to hold there, so when |ln(scale / k)| exceeds the monocular scale bound
(`MONO_FLOOR_BOUND_REL`) the cells of the image (`COVER_COLS` = 40 across) whose nearest point of
the agreeing pairs lies farther than `COVER_REL` = 0.05 of its width, or whose own
scale is not strictly nearer to the measured scale than to k (a point without a depth has none), give no content (`uncovered_cells`, `Keyframe.content_out`
in `state.json`): other views, or none, tell what stands there, and a detection lying mostly on
such cells is no sighting (`unignored`, as on ignored pixels), nor does the view judge an object
whose place lies mostly on them (`anchored_objects.judge`), nor does it count as having looked
there in vain (`detection_votes`). Of the table views' pixels that the
measured scale puts more than 20 % off this keeps 7 % (45 % by the distance alone), of the others
91 %; in the house 31 % and 81 %. On that table's map the surface error's 90th percentile falls
from 0.39 to 0.19 m, false obstacles from 2009 to 1451 and false objects from 13 to 2. *Not
solved*: views whose measured scale lies within the bound of k keep it everywhere, and still put
items on the table 0.1 m off. Registration, locate and the scale evidence keep the whole depth at k. The points' depth
range does not tell the two apart (it keeps 5 of the 8 harmful factors and drops half of the good
ones): the near table and the far wall have the same raw depth.

map.md §1 "Keyframe depth scale" and §2 Floor check; `AnchoredMap._measure_scales` (at
`end_job`, after the pose-duplicate pass, before the fusion), `_scale_neighbours`,
`_measure_scale`, `_odo_sigma_rel`, `_near`; `mapping.motion.pair_scale` and `keyframe_scale`;
`Keyframe.stereo_scale` / `stereo_sigma` / `stereo_pairs` / `stereo_judged` in `state.json`
(absent on older maps: none, as before); input status and dry run `stereo_scale`
(`service.prior_first.stereo_scale`). The keyframes measured are the image-confirmed monocular
ones; their neighbours are any image-confirmed keyframes of the camera with a prior of the same
trust and odometry epoch (or a body-link path), whatever their depth: a neighbour gives only its
features and its prior.

Decisions:

* **Baseline from the priors only.** The image-registered relative pose to a neighbour has the
  length the neighbour's lifted depth gave it (k for every monocular keyframe): triangulating
  over it re-measures that lifting, the alignment registration already applies. Only the
  priors' relative translation is independent of every keyframe's depth, so the measurement uses
  the two priors as sent (a drifting pair in map metres through `Drift.odo_scale`), never a
  committed pose: no feedback from the scale to its own measurement, and a job's outcome is
  order-independent. A first try with pairs chosen by distance alone (any two keyframes of a
  map) gave scales from 0.02 to 40 × k on e305 and j6: the relative error of two priors is the
  odometry's error over the travel between them, so pairs are limited to keyframes near in
  the order of addition.
* **Relative translation sigma** (drifting): hypot(hypot(`DRIFT_POS_REL` 0.10, σ_odo) × |t|,
  `KEYFRAME_BASELINE_SIGMA_MIN_M` **0.03 m**, sqrt(|σ_a² − σ_b²|)); metric: hypot(σ_a, σ_b).
  σ_odo: 0 without any drift estimate, 0.10 below 3 odometry-scale baselines, else their
  1.4826 MAD in ln ratio / √n (e305's final value: 0.21, which excludes its forward pairs).
  The sqrt(|σ_a² − σ_b²|) term rejects pairs across a client fix (e305's live sigmas jump
  0.14-0.5 between views).
* Constants: `KEYFRAME_PAIR_MAX_GAP` **4**, `KEYFRAME_PAIR_MAX_DEG` **60°**,
  `KEYFRAME_BASELINE_REL_MAX` **0.20**, `KEYFRAME_SCALE_PAIRS` **4**, `KEYFRAME_SCALE_RANGE`
  **⅓-3 × k**, `KEYFRAME_AGREE_K` **3**; per pair `BASELINE_MIN_POINTS` 30 and
  `BASELINE_POINT_SIGMA_MAX` 0.25 (oms/2.11). Confident: sigma below `MONO_FLOOR_BOUND_REL` 0.30.
* **Floor check only.** A confident scale judges a job keyframe the check did not judge about k
  when its floor-check scale lies within the bound of it; content at the floor-check scale
  (sigma: the sent height's). The keyframe keeps its unjudged registration role (lifted at k for
  pose only, no alignment, confirmation or scale evidence, no depth in locate). The measurement
  never un-judges a frame (that frame's camera-height evidence is already in k).
* **Lifting at the measured scale: tried, refused.** Replayed (keyframes registered, all):

  | Variant | e305 | e205 | j3 | j5 | j6 |
  | --- | --- | --- | --- | --- | --- |
  | eb51509 (baseline) | 11/22 | 2/21 | 10/25 | 33/40 | 19/39 |
  | lift at measured, any pair gap, half agreeing | 11 | 2 | 10 | 22 | 21 |
  | lift at measured, gap 4, σ_odo and fix terms, more than half agreeing | 11 | 2 | 10 | 18 | 17 |
  | **shipped: measure, report, judge the floor check** | **11** | **2** | **10** | **33** | **19** |

  The corridor keyframes of j5/j6 measure 1.2-1.7 × k (agreeing with their floor checks), and
  lifting them there broke the laps at k000018 (j5) and the corridor's end (j6): the map's poses
  and the odometry scale were built at k, and references at two scales disagree. The cause of
  e305's look failures (a camera turning in place on unjudged references) is untouched: a turning
  look has no baseline (prior steps of 4-16 cm across 17-109° turns, and the client fixes
  between them), so its keyframes carry no measurement.

Replay (one keyframe per job, stored images, depths, masks and sent priors, through
`AnchoredMap.update`; looks are k0-k7):

| Map | Registered before / after | Look before / after | Measured | Judged by stereo | Notes |
| --- | --- | --- | --- | --- | --- |
| e305 | 11/22 / 11/22 | 6 / 6 | 0 of 13 | 0 | look: no baseline; k11/k12, k20/k21 forward pairs refused by σ_odo 0.21 and a 0.30→0.50 sigma change |
| e205 | 2/21 / 2/21 | 2 / 2 | 0 of 3 | 0 | |
| j3 | 10/25 / 10/25 | 8 / 8 | 0 of 10 | 0 | start-spot aliases k11/k13 still kept at their priors |
| j5 | 33/40 / 33/40 | 8 / 8 | 26 of 39 | 4 | corridor 1.1-1.7 × k (σ 0.14-0.19); lap 0.4-0.9 × k, disagreeing with the floor checks: not judged |
| j6 | 19/39 / 19/39 | 8 / 8 | 12 of 21 | 5 | corridor 1.4-1.6 × k |

Statuses and poses are identical to eb51509 on all five maps. On j5's lap the measured scales
(0.4-0.9 × k, σ 0.15-0.23) disagree with the floor checks' 1.2-2 × k by more than their sigmas:
the odometry scale there (fitted on the registrations) is suspect, and the reported sigma may be
optimistic; the agreement rule makes such a measurement judge nothing. What remains: lifting at
a measured scale once the map's poses and odometry scale can be re-estimated with it, and a
baseline for turning looks (the camera's offset from the turn axis is a known baseline a client
could send as a metric relative prior).

Capture advice (from the rule and the replays):

* **Straight move for a usable baseline.** Drifting priors 0.2 m / 5° sent with the same sigma on
  both views: σ_t / |t| ≤ 0.20 needs |t| ≥ 0.17 m before any drift correction (σ_odo 0), 0.21 m
  with σ_odo 0.10, 0.35 m with σ_odo 0.15, never beyond σ_odo 0.17; the rotation sigma only
  bounds the image-refined rotation. Metric priors 0.05 m: |t| ≥ 0.35 m (σ_t 0.071 m). Each
  pair also needs 30 well-triangulated points (a forward move's image centre has no parallax),
  the views within 60° and 4 keyframes. Two keyframes along a move of 0.3-0.5 m each give every
  keyframe two agreeing pairs. A depth-image (RGB-D) robot is never measured: its scale is its
  sensor's.
* **Batch or one per job.** A job's frames register over its match graph: a job frame counts as
  an edge once registered, so a look sent as one batch chains through its own views (map.md §2,
  Match graph), and the scale measurement pairs job keyframes with each other and with stored
  ones alike (it reads priors, not poses). One keyframe per job adds nothing to either.
* **Turn step.** No step guarantees registration: it needs 15 PnP inliers and a fit that is not
  loose, and a view registers only against registered references, so one failed view doubles
  the next one's gap (e205: the first step of 67° failed, and every later look view was then
  ≥ 87° from the one reference). Replayed looks of 35-50° steps registered 8/8 (j3, j5, j6);
  e305's 17-38° steps failed on scale (sliding fits), not on overlap. Keep steps at or below
  ~40° (≥ 60 % overlap at a 100° hfov), and send the first one smaller.

### Body links: a metric relative prior from the camera mount (oms/2.15)

api.md §4 "Body links", map.md §1 "Body links" and "Keyframe depth scale" (body-link pairs), §1
"Scale" item 3, §2 "Match graph" (linked edge, linked pose); schema `FrameBody`, `BodyMount`,
`BodyMotion`, `MountSource`, `MotionSource`, `BodyLink`, `Camera.body_mount`,
`StereoScale.link_neighbours`. Code: `mapping.body` (records, floors, paths, the camera relative
pose and its sigmas), `AnchoredMap.set_bodies`, `link_report`, `_linked`, `_place_linked`,
`_finish_link`, `_link_kept` (every kept path at the end of a registration), `job_bodies`
(every request frame's record, those the checks reject included), `_scale_neighbours` (link pairs first), `ScaleState.link_votes`, `_links_allowed`;
validation `service.app.check_bodies` (after every other frame field, so earlier errors keep
their precedence: the request is first validated without its frames' bodies,
`app.without_bodies`, and the bodies' schema is checked only after every camera, image, depth and
mask part); reports `service.prior_first.body_link`. The older mapper accepts body links and
uses none (map.md §1 "Every engine", a documented limit): each frame with a motion record
reports `body_link` `{"state": "unused", "reason": "engine"}` (`service.update.Updater._input`).

Why. A monocular robot turning in place has no prior baseline (oms/2.14 replays: e305's look had
prior steps of 4-16 cm across 17-109° turns with client fixes between them, so 0 of 13 keyframes
were measured), and its look views registered against unjudged references slide along their
view by the reference's scale error (e305 k000003/k000007/k000008/k000010: strong fits 0.9-1.1 m
off, oms/2.13 notes). The client knows its camera's pose on its body to millimetres (robot model
plus mount joints) and its body yaw between frames from an IMU (1-3° per turn); the lever arm of a
few to over 10 cm then moves the camera by a known few centimetres over a turn. That is a metric
relative pose between two frames independent of every keyframe's depth, k and the drift
estimate: what oms/2.14 lacked for turning looks and what a cold map lacks for its scale.

Decisions:

* **Per frame, with a per-camera fixed mount.** A head on joints has a mount per exposure, read
  at a stamp; a fixed mount is a camera value (immutable, `camera_conflict`). A frame's mount
  overrides its camera's, as `height_above_floor_m` does.
* **Motion from a named frame, not a body pose in an odometry frame.** The client measures the
  relative motion's sigma directly; two absolute odometry poses share their error since the last
  fix, so their relative sigma cannot be recovered from their own sigmas (oms/2.14 bounded it
  with hypot(0.10 |t|, 0.03 m, sqrt(|σ_a² − σ_b²|)), which kills every 5 cm baseline). Naming
  the frame (not "the previous one in the request") keeps the outcome order-independent and lets
  a one-keyframe-per-job client link to a stored keyframe. Paths compose up to
  `LINK_PATH_MAX` links through frames of the job and stored frames, stale mounts included.
* **No double counting.** The drifting/metric prior and the link usually come from the same
  odometry: for a pair with a path, the path is the relative pose and the priors' difference is
  not used too. The priors keep their absolute uses. A linked pose is no image-only pose for the
  drift estimate (its position is its partner's plus the link).
* **Stale mounts are unused, not inflated.** Without the joints' rates no sigma inflation is
  honest. Fresh: |mount stamp − image stamp| ≤ `MOUNT_STAMP_TOL_S`, or ≤
  `MOUNT_STAMP_STANDING_MAX_S` when `standing` (nothing moved in between). `standing` decides only
  that tolerance.
* **Linked edge in registration.** The images measure the relative rotation and translation
  direction (the oms/2.11 refinement with the link as prior, its length kept); the link gives the
  metric offset; the edge holds only when the images' rotation agrees with the link's within
  3 sigma (a false match set must also fool the IMU). It needs no lifted depth, so a turning view
  is placed without the sliding points fit; a points fit beyond 3 sigma of the linked pose is no
  placement.
* **Only from a confirmed frame; kept frames at the linked pose.** A linked edge needs its
  `from` frame image-confirmed (`Keyframe.usable`: not kept), and the images' rotation agreeing
  with the link's (`inconsistent` otherwise). A frame that ends kept with a usable link to a
  confirmed frame is kept at the linked pose (refined when the images matched, else the link's
  raw pose) with the composed sigmas; a link is never chained from a kept frame, so errors do not
  compound.
* **Scale, cautiously.** A link path is a body-link pair of the keyframe depth scale (preferred
  over prior pairs, same 0.20 relative limit and pair rules). A measurement on link pairs only is
  one vote for k (`ScaleState.link_votes`: `LINK_SCALE_MIN` such keyframes, more than half
  agreeing), pooled with the camera heights by inverse variance, never an override, and never on
  a map whose scale comes from metric priors or depth images (`_links_allowed`, the first two
  branches of `scale_summary`). The source is `baseline` only when the link vote weighs more;
  a pooled sigma whose source stays `camera_height` is never below the median relative sigma of
  the heights that anchor the vote (map.md §1 "Scale").
  Lifting a keyframe at its own measured scale stays refused (oms/2.14).
* **The motion floors are the client's** (its answers, 2026-11-17): a stepping body slides about
  0.08 m per 90° turned on the spot and 0.02-0.04 m per 30-40° step, so dead reckoning's
  translation floor is max(0.010 m, 0.001 m/° × |Δψ|); wheel odometry over-reads straight
  distance by 8-13 %, so its floor is hypot(0.005 m, 0.10 |t|). With those floors a stepping
  body's turn gives |t| ≈ 0.055 m against σ ≈ 0.04 m: no scale baseline. A head pan or tilt with
  the body still has no slip: motion source `none` (both sources, identity within 0.001 m and
  0.1°, both frames standing; floors 0.001 m / 0.1°) gives the lever arm about the pan axis as a
  baseline with the two mounts as independent readings: a ±30° pan at 0.03 m with a measured
  mount gives |t| 0.030 m, σ 0.003 m (`tests/unit/test_body_links.py`).

Constants (`mapping.body`; the stamp tolerances confirmed by the client, the floors its own
figures; they may change with its measurements):

| Constant | Value | Meaning |
| --- | --- | --- |
| `MOUNT_STAMP_TOL_S` | 0.03 s | a joint reading this close to the exposure is fresh |
| `MOUNT_STAMP_STANDING_MAX_S` | 0.5 s | the same for a `standing` frame |
| mount default σ, `measured` / `commanded` | 0.002 m, 0.5° / 0.010 m, 3° | when the client sends none |
| mount floor σ, `measured` / `commanded` | 0.001 m, 0.2° / 0.005 m, 1.5° | sent sigmas are raised to it |
| yaw floor σ: `imu`, `lidar_match` / `odometry`, `dead_reckoning` / `none` | 0.5° / 1.0° / 0.1° | per relative motion |
| translation floor σ: `lidar_match` / `odometry` | 0.005 m / hypot(0.005 m, 0.10 \|t\|) | per relative motion |
| translation floor σ: `dead_reckoning` / `imu` / `none` | max(0.010 m, 0.001 m/° × \|Δψ\|) / 0.05 m / 0.001 m | per relative motion |
| tilt default σ | 1° (`none`: 0.1°) | per axis, when `sigma_tilt_deg` is absent |
| `none` motion | identity within 0.001 m and 0.1° | else `invalid_request` |
| same mount reading | 1 mm and 0.1°, same source | mount errors treated as common |
| `LINK_PATH_MAX` | 4 links | the oms/2.14 order gap |
| `LINK_SCALE_MIN` | 3 keyframes | link-measured scales that make scale evidence |

**Jacobians as implemented** (`mapping.body.compose`, `camera_link`; first order, angles in
radians, everything in body A, sigmas 3-D RMS for positions):

* `compose(steps)`: T starts at the identity. A link walked forward (from its `from` frame to its
  frame) takes T ← T · T_from_body and its pivot is the child body after it: p_i = T[:3, 3],
  R_i = T[:3, :3]; a link walked backward takes its pivot before it (the child is where the
  step starts) and T ← T · T_from_body⁻¹. Its rotation error is a rotation of the child body
  about its own axes at p_i: yaw about z_i = R_i[:, 2] with σ_yaw,i, tilt about x_i and y_i
  with σ_tilt,i each; its translation error moves everything past it alike (σ_pos,i). Summed:
  V_pos = Σ σ_pos,i², V_rot = Σ (σ_yaw,i² + 2 σ_tilt,i²).
* `camera_link(m_A, m_B, c)`: T_camA_camB = M_A⁻¹ · T · M_B; c_B = (T · M_B)[:3, 3], camera B's
  centre; with l_i = c_B − p_i,
  σ_t² = V_pos + Σ_i [σ_yaw,i² |z_i × l_i|² + σ_tilt,i² (|x_i × l_i|² + |y_i × l_i|²)]
  + σ_mount² + (|t| σ_rot,A)², and σ_R² = V_rot + σ_mrot², where ψ is T's rotation angle and
  σ_mount = 2 sin(ψ/2) max(σ_pos,A, σ_pos,B), σ_mrot = 2 sin(ψ/2) max(σ_rot,A, σ_rot,B) for the
  same reading (both fixed, or within 1 mm and 0.1° with one source), else hypot of the two.
  The tilt term is the two-axis lever sqrt(|x × l|² + |y × l|²) (map.md §1 states it the same
  way), slightly more than the |l| · σ_tilt of the first spec draft. A Monte Carlo of a
  three-link path agrees within 15 % (`tests/unit/test_body_links.py::test_paths`).

Validation: the composition and its sigmas against Monte Carlo draws and the client's two cases
(`tests/unit/test_body_links.py`); synthetic head pans through the linked edge, the linked pose,
the kept pose and the pair scale (`tests/unit/test_body_links_map.py`); the service's validation
and reports (`tests/unit/test_service_body.py`). No archived capture logged the mount or the IMU,
so the replays below check that nothing changes without `body`; live validation comes with the
client's first runs.

Replays without `body` (one keyframe per job, stored images, depths, masks and sent priors,
through `AnchoredMap.update`; db59f00 against this commit, M3 Pro, heavy lock):

| Map | Registered (db59f00 / oms/2.15) | Look | Status differences | Max pose difference | Max k difference |
| --- | --- | --- | --- | --- | --- |
| e305 | 11/22 / 11/22 | 6/8 | 0 of 22 | 0 | 0 |
| e205 | 2/21 / 2/21 | 2/8 | 0 of 21 | 0 | 0 |
| j3 | 10/25 / 10/25 | 8/8 | 0 of 25 | 0 | 0 |
| j5 | 33/40 / 33/40 | 8/8 | 0 of 40 | 0 | 0 |
| j6 | 19/39 / 19/39 | 8/8 | 0 of 39 | 0 | 0 |

Statuses, reasons, methods, poses (to 1e-6) and k are identical on all five maps.

Future work (out of scope in oms/2.15): links across cameras of one body (a rig: refused,
`invalid_request`), and locate with a body link to the last keyframe (relocalising right after a
turn: locate takes no `body`).

Client advice: link each frame `from` the frame captured just before (stored or in the request);
send a turn's translation sigma honestly (a stepping body slips: it is what limits a turn's
baseline); take turn-in-place views `standing`, after the step settles; read the dry run's
`body_link.sigma_m / baseline_m` (≤ 0.20 for a scale pair) before sending a look.

### Prior scale, re-placement and odometry epochs (oms/2.18)

map.md §1 "Prior scale", "Odometry epochs", §2 "Reference sigma"; `anchored.prior_scale_estimate`,
`PriorScale`, `AnchoredMap.estimate_prior_scale`, `_replace`, `_composed`, `_new_epoch`,
`_reanchor`.

* **Why.** A wheeled sim robot's odometry over-counted its travel by about 10 % and sent it as
  `metric` (σ 0.03 m) and as `drifting` priors. Since af919ea an unspecified `prior_bias` rescaled
  the `metric` priors only, from the job in which it switched on: the drifting priors (the drift
  estimate's own odometry scale never took it) and the keyframes fused before stayed where the
  unscaled priors put them, regions 0.1-0.9 m off with tight sigmas, correct registrations
  0.4-0.9 m "off" their sent priors, and residual reports that measured kept frames against the
  scaled prior and registered ones against the sent one.
* **One scale, both trusts.** `prior_bias` is gone. The baselines are now taken against every
  reference of a points fit that holds at least `MIN_INLIERS` of the fit's inliers (matches the
  pose does not explain count for nothing), carries a sensor depth image and a prior of the
  frame's trust and odometry epoch, the image baseline refitted on that reference's own inliers
  (`refine_pose` with the reference's scale fixed): a pose on several
  references mixes their placements, which priors pulled. On the synthetic 10 % over-count
  (`test_metric_priors_with_a_scale_bias`) the mixed baseline gave 0.934 against 0.909; the
  per-reference one 0.904. Monocular references give none (a keyframe's own scale spreads by up
  to 2 × about k, oms/2.14); `metric` priors on monocular-at-camera-height references gave
  `prior_bias` evidence before and give none now. Each baseline records the frame's prior
  position, so the estimate can count frames.
* **Constants.** `PRIOR_SCALE_MIN` 5 agreeing baselines, more than half, from at least
  `DRIFT_AGREE_MIN` 3 frames; `PRIOR_SCALE_SPAN_M` 0.5 m (the confirmed keyframes' priors of one
  trust; the former `BIAS_SPAN_M`); agreement 3 × max(1.4826 MAD, `PRIOR_SCALE_NOISE_REL` 0.02)
  in ln ratio; σ = max(MAD, 0.02) / √n; significant beyond 2 × hypot(σ,
  `SENSOR_SCALE_SIGMA_REL` 0.03); a change only beyond 2 σ; `REPLACE_MIN_M` 0.01 m;
  `SCALE_EVIDENCE_MIN_M` 0.1 m and `MAX_EVIDENCE` 500 as before. Decided at the job's end
  (`end_job`, after the pose-duplicate pass), never within a job: a job's frames are all placed
  with the scale in force at its start.
* **Placement.** `metric`: x, y scaled about `origin_c` (the origin's prior centre), z, rotation
  and sigmas as sent, only for priors of the origin's odometry epoch. `drifting`: through the
  drift estimate, whose `odo_scale` is the prior scale while one is applied (`Drift.confirm`'s
  `fixed`); the identity estimate places a drifting prior as a metric one. Keyframe-scale pairs
  (oms/2.14) multiply a metric pair's translation by the scale in force.
* **Re-placement, not a refit.** A joint refit of every keyframe would move keyframes for reasons
  other than the scale (the image chain's own inconsistencies) and could not be bounded. The
  re-placement is the first-order response of each committed fusion to its prior's change: every
  keyframe stores `placed` {lever, scale, share, ref, drift} when its pose is set (`add`,
  `set_pose`: re-registration, retries, seeds, linked kept frames); Δ = a λ (s − s₀) + (1 − a)
  Δ_ref in the order of the references (a cycle ends at the keyframe already on the path). A
  rotation-only fit's centre is its prior's (a = 1). The drift estimate's reference moves with
  the keyframe whose prior is its `ref_prior`; when a stored keyframe that gave content moves, the
  cloud is fused again from the stored grids (float16, as saved) and images (`_refuse`). Object
  records are not moved: later views move them (latest wins). Keyframes stored before oms/2.18 have
  no record and never move.
* **Residuals.** A registered frame's `prior_residual_*` were against the prior as sent for a
  metric prior (`ref = prior_T`) and against the scaled one for a kept frame; now every status is
  against the prior as placed (`ref = T0`), and `prior_residual_sent_*` against the prior as sent.
* **Reference sigma.** `_composed`: hypot(σ_fused, (1 − a) σ_refs), σ_refs the root of the
  inlier-weighted mean of the references' committed variances; skipped when every reference is in
  a seeded component (the seed floor already composes it). A linked pose composes its partner's
  sigma the same way: without a prior through `_Link.absolute` (a = 0), with one after its fusion
  with the prior (`_place_linked`, σ_refs the partner's committed sigma; skipped for a seeded
  partner), both through `_with_refs`. A MapAnything placement composes its call's anchors'
  sigmas (`AnchoredMap.composed_with_refs`, `service.prior_first`): the anchors weigh alike,
  since MapAnything gives no feature inliers, a = 0 (it has no prior), skipped without a known
  anchor or when every anchor is in a seeded component. A frame without a prior joined to a
  stored keyframe's standpoint (`standpoint.join_standpoint`) takes that keyframe's centre and,
  as its position sigma, the calibrated spread in place of the image pose's own, its references'
  term kept: hypot(the spread, the σ_refs `_composed` gave its image pose; none when they all lie
  in a seeded component). Its rotation sigma stays the image pose's, that term already in. (Its
  position sigma was the spread alone, which dropped the references: a frame on a 0.4 m
  reference reported centimetres. Composing the standpoint keyframe's own sigma instead
  compounded along a chain of joined frames, each joining the previous one, and moved the
  2 m room's lattice turn of `test_round17` onto other hypotheses.) `Placement.own_sigmas` keep the frame's
  own; the height gate, the floor check and `refine_scale` use them (also on re-registration:
  `Keyframe.own_sp`), so the monocular maps' gates are unchanged. The rev9_x3_b trace (
  k69 at σ 0.186 on 41 inliers at 4.8 m, its children 0.04-0.05) is this. Down-weighting far
  lifted depth was not done: the 0.186 was honest.
* **Odometry epochs.** `Prior.odometry_epoch` (default 0). A job whose drifting priors name a newer
  epoch restarts the drift estimate (`_new_epoch`); priors of another epoch than the estimate's are
  placed as sent, with their own sigmas when kept (`kept_at`), and report no drift move
  (`drift_moves`). The prior scale is pooled across epochs (each baseline is within one epoch; the
  error is the wheels'). Unsignalled re-anchor (`_reanchor`): at least `DRIFT_MIN_SUPPORT` 3 of the
  job's supporting-eligible frames, and more than half of all of them (rotation-only ones counted,
  though only a points fit can be a hit), within the conflict bound of their priors as sent and
  beyond it as placed (the tilt by its tilt sigma): the fit returns the identity as an accepted change (the job is registered
  again under it) and `drift_correction.restarted` is `detected`. The older mapper runs the same
  test (`anchored.reanchor_hit`, `reanchored`; `Updater._reanchored`) after each anchoring under
  the previous version's estimate, over its placed and set-aside frames that can support one: a
  detected re-anchor restarts the estimate at the identity and the mapper registers the whole job
  again, the frames set aside included (one more mapper run, at most once a job).
* **Follow-up of the spec audit.** A drifting prior of another epoch than the estimate's gives
  no drift evidence (not a fit observation, reference, supporter, one of the n, a view, nor a
  hit of the unsignalled test: `_drift_evidence`, `_close_drift`, `_fit_drift`). A detected
  restart takes the prior scale in force, else 1 (as `_new_epoch`). A prior scale that stops
  being applied returns the drift estimate's odometry scale to its own evidence's least squares
  (`Drift.evidence_scale`, 1 without evidence) and re-places the drifting keyframes back. A
  correction below `REPLACE_MIN_M` is zeroed before it propagates: a keyframe left in place
  passes Δ_ref = 0. A new map's estimate starts in its first job's newest epoch (no restart
  reported). Replayed again after it: the RGB-D maps, the monocular maps and the rev9_x3_c locate
  proxy are identical to the first 2.18 run; rev9_x3_a changes 4 statuses (the whole-job rejection
  moves from 06:24:27 to a one-frame job, 1 frame rejected `depth_inconsistent` as before; median
  errors against 0.92: drifting fused 0.050 m, drifting kept 0.164, metric fused 0.016); rev9_x3_b
  rejects two jobs whole (5 frames) and one frame: frames after the client's re-anchor (07:42:43,
  07:44:01, 07:44:33) against 07:33:32_0004/0005, agreements 0.84-0.89 below the 0.90 threshold
  with 15-87 see-through points: the false-rejection kind oms/2.19 takes up.
* **Not done.** The region-level suspect test (design item v): a region misplaced by a scale error
  is re-placed instead; the false depth rejections of rev9_x3_b's arc are oms/2.19's (range- and
  rotation-aware margins). Demoting metric priors to drifting (item iii): unnecessary with one
  scale.
* **Locate places its prior** (api.md §6 "Prior placement"; `nav.placer`, `AnchoredMap.priors_only`,
  `place_prior`). Locate took a drifting prior as sent with its sent sigma; on rev9_x3_c, whose
  drift estimate had absorbed about 0.5 m of the client's raw odometry, correct locates showed
  0.44-0.48 m prior residuals and one (σ 0.10 m sent) was rejected `prior_conflict`. The located
  version's mapper map (its `state.json`: drift estimate, prior scale, origin; read once per
  version, the newest `PLACERS_KEPT` 16 kept) now places it as an update does, with the
  drift-grown sigma; `prior_residual_placed_*` report the placed residual.
* **Locate log.** The `locate summary` line also says `depth` (whether the frame sent a depth
  part), `depth_check` when present, `rivals` and `rivals_outside_prior` (log only).

* **Replays** (stored keyframes through `AnchoredMap.update`, one job per committed version for
  the RGB-D maps, one keyframe per job for the monocular ones, each job judged by the depth
  limit as the service does; 777f678 against oms/2.18):

  | map | jobs | statuses changed | depth-rejected frames / whole jobs | prior scale | notes |
  | --- | --- | --- | --- | --- | --- |
  | rev9_x3_a | 33 | 15 | 0 / 1 → 1 / 1 | 0.920 from job 3 (7 → 21 baselines), 9 re-placed | below |
  | rev9_x3_b | 27 | 5 (kept → registered) | 0 / 0 → 0 / 0 | 0.913 job 3, 0.932 job 6, 0.924 job 7 | no re-anchor detected |
  | rev8_wheeled2_depth | 5 | 0 | 0 / 0 | 0.894 at job 5, 10 re-placed | poses of job 1-4 keyframes moved |
  | rev8_wheeled_depth | 5 | 4 | job 5 rejected whole (30 failing pairs) → 4 rejected, 5 committed (23) | 0.919 at job 4, 8 re-placed | |
  | smoke_9ca6a86_base | 1 | 0 | 0 / 0 | not applied (one job) | |
  | e305, e205, j3, j5, j6 | 22, 21, 25, 40, 39 | 0 | (monocular: none) | no evidence | 10/22, 2/21, 13/25, 33/40, 23/39 both; poses and k identical; sigmas grow (median 2.7 × on j5, 2.0 × on j6, the drifting chains' references) |

  rev9_x3_a, keyframe positions against "the priors scaled about the origin" (an analysis model
  only): the depth baselines say 0.92 on every RGB-D map of this robot; a model at 0.905 fits the
  trace's batch-time positions better at the end of the run. Against 0.92: the 06:11-06:13
  cluster (15 keyframes) 0.156 → 0.010 m median (max 0.212 → 0.031), metric fused after 06:14
  0.126 → 0.011, metric kept 0.083 → 0.002, drifting fused 0.661 → 0.092 (4 of 16 above 0.1);
  drifting kept 0.477 → 0.244 (20 above 0.1). The drifting kept frames are placed by a drift
  estimate fitted 3-4 m away on a few turn-in-place views with a few degrees of yaw error
  (drift-grown σ 0.2-0.4, honest); 2.18 does not change that fit. The job 2.17 rejected whole
  (06:20:48, two frames, 3 failing pairs) keeps its frames at their priors (loose image poses);
  the job 06:24:27 (two frames) committed in 2.17 and is rejected whole now: its frames
  contradict 06:19:33_0000/0001, a drifting region still about 0.1-0.3 m off (the drift fit
  above), against which the newcomers registered at their placed metric priors no longer agree.
  rev9_x3_b: about 23 kept frames still sit at a 0.41 m correction (σ 0.63): the archived priors
  carry no `odometry_epoch`, and those jobs' frames have no image pose, so the unsignalled test
  has nothing to judge; a client sending the epoch restarts the estimate there.
* **Locate on rev9_x3_c** (leave-one-out locates of its 51 drifting keyframes against version 19,
  each with its own sent prior at σ 0.10 m, `locate218.py`): the frames since the drift estimate's
  current reference (08:24:54-08:26:19, 12 of them) were 11 `prior_conflict` with the prior as
  sent and are all located with it placed (placed residuals 0.001-0.18 m, as-sent 0.45-0.53 m),
  the logged 08:26:36 rejection. Frames placed under the earlier estimates (08:17-08:20) now
  conflict: their sent priors are older odometry states that the current estimate does not
  describe, which a client never sends to a locate (a locate sends its current odometry).

### Depth consistency: the fewest frames (oms/2.21, ties oms/2.22)

map.md §4 "Depth consistency" and "Resolution" step 2; `anchored.depth_counts` (`silhouettes`),
`standpoint.depth_pairs`, `standpoint.depth_resolve`, `mapping.vertex_cover`.

* **Silhouettes.** Between two new frames with `metric` priors, a point seen through is left out
  of both counts when one of the eight pixels around holds a nearer surface that agrees with it:
  a rotation within its sigma moves a depth edge by a few pixels, and there the point meets the
  background. Pairs with a stored keyframe, or with a frame without a metric prior, count them.
* **The fewest frames.** The failing pairs of two new metric frames reject, per connected
  component, every frame that belongs to a minimum vertex cover: a star loses its centre, an
  isolated pair both frames, since nothing tells which one is wrong. The set is always exact.
  A search finds it; a component that takes it more than `vertex_cover.MAX_STEPS` = **2000**
  steps goes to integer programmes (SciPy's HiGHS: one for the size, then one for each cover
  that holds frames not seen yet, and a last one that finds none).
* **Its time** (synthetic graphs, M3 Pro, two a case, one above 30 s). 200 frames of which 10-20 %
  fail 40 % of their pairs, with or without 1 % of the other pairs failing, two groups that
  contradict each other, or each frame against its 2-3 next: at most 0.7 s. Failures spread at
  random are the hard case: at most 0.8 s at 60 frames and 12 s at 100; at 200 frames 0.3 s
  with 3 failing pairs a frame, 16 s with 4, 234 s with 6 and over 240 s with 10; among the
  next 20 frames only, 22 s when 20 % fail and 74 s when 50 % do. A cancel waits for the solve;
  other requests do not.
* **Measured** (one round on the poses of rendered captures and of the 2 m lattice room; no real
  capture on this machine has depth images). A correct close-up table capture of 24 frames, 16
  of 191 pairs failing: rejecting both frames of each loses 17 frames, so the job; with
  silhouettes left out 8 pairs fail and both-frames loses 10, one minimum cover 3, all of them 4. The
  lattice turn's failing pairs are the same with and without silhouettes (2, 3 and 8): with 2 or
  3 of 7 frames wrong and every prior metric, one cover chosen by name kept the wrong side; all
  of them leave no wrong frame, and the update is rejected.

### Contradiction support and thin rotation-only fits (oms/2.19)

* **Contradiction support** (map.md §4 "Depth consistency"; `standpoint.DepthPair.fails`,
  `CONTRADICTION_CLEAR` = 0.75, `CONTRADICTION_MIN_POINTS` = 100). A direction of a depth pair
  agreeing below `DEPTH_CONFIRM_AGREEMENT` (0.90, over at least `MIN_AGREEING` counted points)
  fails only when fewer than 0.75 of its counted points agree or at least 100 of them are seen
  through. The registration gate (`depth_confirmed`) and locate's depth check are unchanged.
  *Why*: correct views were rejected `depth_inconsistent` on a few scattered see-through points.
  `smoke_777f678_base` (a cold 17-view turn in place, the base fixed by the client's truth):
  `_0011`-`_0013`, both correct, failed at 0.876/0.917 on 22 and 13 points of ~2500 (two new
  frames: both rejected), the re-run turned `_0012` into a thin rotation-only fit 5° off (below)
  that `_0010` registered on, and its pairs with `_0008`/`_0009` (154 points) rejected all three:
  5 of 17 rejected, 4 of them false. `rev9_x3_b`: arc views placed within a few cm (client's truth)
  failed against 8 stored keyframes each at 0.79-0.91 on 9-78 points; in the 2.18 replay the
  post-re-anchor frames 07:42:43, 07:44:01, 07:44:33 failed at 0.84-0.89 on 15-87 points (two
  whole jobs and one frame). *Measured* (each pair's counts under each candidate, replay with a
  measuring hook; the client's truth used for diagnosis only):
  | pairs | see-through points | agreement | label |
  | --- | --- | --- | --- |
  | lattice turn f0-f3, f0-f4 (`test_a_lattice_locked_turn_is_depth_inconsistent`) | 534, 496 | 0.80, 0.58 | wrong (90°) |
  | smoke `_0008`-`_0010`, `_0009`-`_0010` (logged) | 154, 154 | 0.64, 0.90 | wrong (inherited) |
  | rev9_x3_b post-re-anchor (2.18 replay) | 15-87 | 0.84-0.89 | correct |
  | rev9_x3_b arc views (logged) | 9-78 | 0.79-0.91 | correct |
  | smoke `_0011`-`_0013` (logged) | 22, 13 | 0.88, 0.92 | correct |
  | rev8_wheeled v5 look (replay; rejected since 2.16) | 74-1677 | 0.38-0.90 | rejected, kept so |
  | rev8_wheeled pre-heading-fix `12e6e9`, `fc947b` (logged) | 11-251 | 0.10-0.90 | wrong |
  Every correct pair lies at or above 0.75 with at most 87 points (3 % of a view's 3071); the
  wrong views keep failing pairs below 0.75 or at 154 points or more (single pairs of the
  pre-heading-fix looks at 0.81-0.89 on 11-94 points no longer fail, their frames still fail
  others). A clear contradiction on few points still fails
  (rev9_x3_a `3f6ba6` at 0.00-0.01 on 68-141 points; rev8_wheeled2 `00c7a1` at 0.00 on 55).
  *Refused candidates*, each measured where the frames are stored:
  * a range- and rotation-aware tolerance, margin + 3 σ_rot × depth (committed rotation sigmas
    combined): it clears the 2.18 post-re-anchor pairs (0.84-0.89 → 0.94-0.98; σ_rot 4.0-4.3°
    combined) but also the lattice turn (0.80 → 1.000, 0.58 → 1.000 at σ_rot 1.7-2.1°): the
    lattice's contradictions lie within 10-20 % of depth, so any depth band of that size excuses
    them;
  * a rigid search for a relative pose within 3 σ (rotation and position) that makes the pair
    agree: the lattice pairs agree at 1.000 after 4.5° and 6.2° (inside 3 σ), so it excuses them
    too. With the 2.16 refused window (README "Depth-consistency resolution"), every
    sigma-scaled tolerance tried excuses the synthetic lattice: its evidence is the count;
  * excluding depth-edge and mixed pixels (`edge_free`) from the counts: 0-9 % fewer see-through
    points on the post-re-anchor pairs (87 → 79, 54 → 51, 26 → 25, 15 → 15), none passes;
    lattice unchanged (534). No benefit measured; not adopted;
  * support in both directions: the lattice pairs fail one way only (1.000 a→b), so it would
    commit the lattice;
  * blaming the new frame that fails more pairs instead of both: the lattice turn's first frame
    fails two pairs (f3, f4), each of those one, so it would reject the true first frame and
    commit the lattice frames (from the test's pairs; not run as a variant). Not adopted: the
    support rule removes the smoke case's need for it (no failing pair is left in its first
    round), and the thin rotation-only fit (below) its cause;
  * more support at far range: the post-re-anchor see-through points lie at 1.2-2.0 m (median),
    not far; the count rule covers both.
  *Offline on every logged job's first round* (dependents not modelled): the arc jobs 07:42:36 and
  07:43:54 reject 0 of 3 (2.18: 2), the smoke job 0 of 17 (2.18: 2), the 2.16 probe `b70236` 0
  of 1 (2.18: 1); rev8_wheeled `12e6e9` still 11 of 16 and `fc947b` 12 of 16 contradict (whole
  rejection kept); rev8_wheeled2 `3f4cb8` 5 of 17 (2.18: 9), `ab8c78` 8 of 17 (2.18: 12); the
  rev9_x3_a job at 06:24:27 (10 points at 0.87/0.88, against a misplaced stored region) now
  commits: 10 points cannot tell it from the arc views. *Cost*: no time (a count); a wrong view
  that overlaps the others little contradicts few points: in the test room
  (`test_depth_consistency_pairs_registered_sensor_frames_only`) a committed view turned 10-45°
  still fails (0.51-0.87), turned 60° it overlaps them on ~600 points with 72 seen through (0.88)
  and passes, where 2.18 failed it. The registration gate, which this rule leaves unchanged,
  is what keeps such a pose from being registered.
* **Thin rotation-only fits** (map.md §2; `AnchoredMap._image_conflict`, `Solve.confirmed`,
  `ROTATION_PRIOR_K` = 2, `ROTATION_CONFIRM_MIN` = 200). A rotation-only image pose more than
  2 × its `metric` prior's rotation sigma from it whose depth confirmation agreed on fewer than
  200 points one way is too loose to confirm the frame: `kept_at_prior`, `loose_image_pose`.
  *Why*: the smoke job's `_0012` (52 % valid depth, median 0.99 m, near clutter) registered
  rotation-only 5.3° off its metric prior (σ 2°, conflict bound 6.6°) on 41/113 agreeing points
  and `_0010` registered on it. Normal confirmations agree on 600-1900 points. *Replay* of the
  smoke map's 12 stored views as one job: `_0012` registers rotation-only at 5.23° off on 57/114
  points at 2.18; now it is kept at its prior (0.00°), the other 11 unchanged.
* *Replays* (archived maps, stored views replayed one job per version, 2.18 = 91675c2):
  | map | 2.18 | 2.19 |
  | --- | --- | --- |
  | smoke_777f678_base (12 stored views) | `_0012` rotation-only 5.23° off | kept at its prior |
  | rev9_x3_b | jobs 07:42:43 and 07:44:33 rejected whole, 07:44:01_0004 rejected | all commit |
  | rev9_x3_a | 061754197_0009 rejected, job 061809682 rejected whole | both commit (0.13, 0.09 m from the client's truth) |
  | rev8_wheeled_depth | v4 `0007` rejected, v5 4 rejected | v4 `0007` commits at 0.02 m / 0.05° from its prior, `0008` registered; v5 the same 4 rejected |
  | rev8_wheeled2_depth, smoke_9ca6a86_base, smoke_7cc680c_base | | identical |
  | e305, e205, j3, j5, j6 (monocular) | | identical (no sensor depth) |
  Downstream on rev9_x3_b, the committed post-re-anchor frames (2.18 places them 0.18 m from the
  live map, σ 0.6 m) move the drift estimate's reference: 4 frames of the last two looks
  (07:46:21, 07:46:48), registered within 4 cm of the live map at 2.18, are held at their priors
  (0.32 m away) by the one-view rule (2 of 3 views agree). On rev9_x3_a later frames move by
  0.2-0.4 m through the same estimate, the four looks with the client's truth unchanged or
  closer.
* *Not replayable*: frames rejected live were never stored (the smoke job's `_0008`-`_0011`,
  `_0013`, the arc views); their results above come from their logged pairs.

### Objects, surfaces and relations (O8)

* **Label vocabulary** (oms/2.3, map.md §5). An update's optional `labels` (at most 64, each
  1-64 characters after trimming; otherwise `invalid_request`, `details.field` `labels`) join
  the map's vocabulary, stored with the version (`versions/<n>.json` `labels`): the previous
  version's, then each new label it does not hold yet, equal when their Unicode case-folded
  forms are equal after trimming, `_` read as a space and whitespace runs collapsed
  (`segmentation.detect.normalize_label`), trimmed, first spelling kept
  (`update.map_labels`), never the defaults; a revert restores the target's. Every detection of
  a job (each frame's, a re-registered keyframe's, the closer looks and their label scores, the
  older mapper's in its own process) prompts with the defaults (`default_labels.txt`) followed
  by the vocabulary's labels the defaults do not hold, as label or prompt
  (`segmentation.detect.prompts`, `extra_labels`). A label gets no other treatment: its own text
  is its prompt, and a detection under it reports it normalised (lower case, single spaces). The
  inference server already takes the prompts with each request (`SegmentRequest.labels`, its
  text embeddings cached per prompt set), so it did not change. `GET /api/maps/{name}` reports
  the version's vocabulary in `labels` (without the defaults), a dry run in `labels` the merged
  one it would use (`segmentation.detect.vocabulary`: the default labels, then the others).
* **Label scores and the label choice** (oms/2.4, map.md §5, P25, P25a). The objects read
  (`service.objects.with_label_scores`, both engines, on the read, so an answer kept before
  oms/2.4 gets it too) takes each record's label by the label choice (`chosen_label`) from its
  `detection_votes` shares. `E` is the engine's own choice (its evidence rule: the prior-first
  engine takes the label of most *evidence*, the detection scores of the sightings detected as it
  plus the scores the detector gave the others under it, times `label_fit`, a specific label
  beating a generic one from `SPECIFIC_SHARE` of its evidence, `anchored_objects.MapObject.label`;
  the older mapper the highest summed detection score, `objects.MapObject.vote`), `L` the
  best-share label (the first of the highest share, as the votes list them). A label with no
  share (share 0 or no entry) is never chosen: when `E` has none, `E` becomes `L`, on every
  version. On a version whose stored vocabulary holds client labels (a client label is one
  equal, `normalize_label`, to a label of that stored vocabulary, also when it equals a default:
  `egg`, `bowl`): if `E` is a client label it is chosen; else the client label of the highest
  share within `CLIENT_LABEL_MARGIN` = 0.15 of `L`'s share (`L` itself when it is one); else
  `E`. 0.15 is about one view's vote of an object seen from seven views (a robot's pass): a
  client label wins when it trails by about one view, never against a default two views ahead.
  A record without votes keeps its label. `detected_as`, `score` and `detection_votes` are
  unchanged. On such a version every record then carries `label_scores`: its label first (so its
  score is above 0 whenever it has votes), the other labels with a share by share (ties by
  label, as the votes list them), at most 3, each its `detection_votes` share.

`GET /api/maps/{name}/objects` [`Objects`] on an anchored map (`mapping.anchored_objects`,
called by `service.prior_first` after the engine placed and fused the update's keyframes):

* **Detections.** Every new frame is segmented (YOLOE-26x + MobileCLIP2 in the inference
  server, `segmentation.api.detect_on_grid`) while it is registered, masks on its monocular
  depth grid (640 px on the long side), and only the frames kept as keyframes are used. Each
  detection is lifted on the keyframe's fused depth into the map frame (`lift_on_grid`, without
  the support its mask bled onto, without the floor named as an object: a floor-standing class
  with more than 75 % of its points within the floor band of the version's floor, max(0.06 m,
  3 × `floor_sigma_m`), the grid's (below; map.md §5). An object on any other support keeps its
  detection whatever its height, and no support surface becomes an object).
* **Association, incremental.** Only the new keyframes are folded in, in request order. A
  detection goes to the object it overlaps (points within the object's box grown by 5 cm, or the
  object's within its own; for compatible labels also the nearness of the centres; for other
  labels both ways at 0.7) and the box is refitted at once; else it starts an object whose id is
  never reused. `match` is what frame analysis (O7) reuses to give a detection a map id.
* **Merge** (`anchored_objects.one_thing`, `ObjectMap._merge`). A detector that names a thing
  differently from two sides starts two objects, each fitted to its own side. After the update's
  views, an object the update created joins the lower id when no keyframe detected both, one was
  detected at least twice, their longest sides are within a factor of 2 and their colours within
  60 sRGB, half of either one's points lie within max(5 cm, 2 % of the distance) of the other's
  and 0.3 of the other's on it: the older mapper's flicker rule, held both ways. A door joins
  a door only (another thing's front seen as one is no leaf, so it would go unlisted). A keyframe
  that judged one side of it judges the whole again. Only an id no version has given goes.
  *Measured* on stored maps: 2 merges of 48 objects in `office_sequence` and 3 of 99 in
  `ainex-captures`, all right against the photos, none on `camera` or `street2`; on the rendered
  house a box seen as a stool from one side and a tissue box from the other.
* **One thing at two distances** (`anchored_objects.one_sight`, after `one_thing` in the same
  merge). A camera that only turns gives no parallax, so nothing tells which of its views'
  monocular depth scales is right and each may put the same vase at another range on the same ray
  (`ainex-captures`: 3.1 to 5.9 m). The images still measure the rotation between two such views
  (`standpoint.turned`: a measurable pair whose rotation lies within `PAIR_MAX_DEG` of the
  committed one), and that rotation alone carries one view's mask into the other's image, without
  depth, scale or pose (its pixels are taken through the intrinsics of the depth grid its points
  were lifted on, `Turn.G_a`: grids stored before oms/2.23 have MapAnything's own focal length). Two objects no keyframe detected both, of colours within 60 sRGB and seen
  with monocular depth only, are one when their masks cover each other (each sample within
  `TURN_NEAR_PX` = 4 px or two sample spacings) in the median over the pairs of views that can
  tell: by `MERGE_SHARE` (0.5) for labels that go together, `MATCH_ANY` (0.7) for others. A pair
  whose parallax exceeds half of the smaller mask's side (`TURN_SHIFT`) cannot tell a thing from
  its neighbour and says nothing, so copies a few pixels wide stay apart. *Measured* on the stored
  `ainex-captures` map (fx 430): 72 objects → 56, no merge of two different things against the photos;
  the two vases standing side by side on the rack, twelve records before, are two objects.
* **Latest wins.** A keyframe that has an object in view and does not detect it judges it on its
  depth: samples seen through by more than max(4 cm, 4 % of the depth) against samples in place
  (hidden ones and the bottom quarter, the support, tell nothing). After the object's last
  sighting, more keyframes seeing it gone than in place strike it (one alone must see 70 %
  through, from a depth image; monocular views need two): `state: struck` for that version, removed by the next update, and the cloud voxels
  in its box that the witnesses see through are carved. A new object of a compatible label,
  similar size (×1.6) and colour (60 sRGB) appearing in the same update is that object moved:
  `moved`, `moved_from_m`. An object is listed from two detections, or one that no keyframe
  contradicted by seeing its place without detecting it.
* **Latest wins in the cloud** (map.md §3 "What a later observation does"; `AnchoredMap._carve`).
  Before a keyframe's depth is fused, the cloud's voxels it sees through are removed: those that
  project inside its view in front of the surface it measures along their ray (the smallest
  depth of the 3 × 3 pixels around, over its usable, unignored pixels, so an edge or a masked
  person carves nothing) by more than `CARVE_SIGMAS` (3) × (depth noise
  × that depth + its position sigma; the map's common scale cancels in a comparison at one scale,
  so `scale_sigma_rel` is not in it), never less than `CARVE_MIN_VOXELS` (3) voxels of 2 cm;
  the depth noise is 1 % on a depth image, 5 % on monocular depth, combined with the relative
  sigma of the frame's own measured scale where its content takes it (`Keyframe.content_rel`).
  Voxels at its surface are
  averaged with its samples, those behind it (occluded) or outside its view stay.
  "Later" is the order of addition (map.md §3), not the canonical registration order:
  `end_job` fuses a job's keyframes in request order (`AnchoredMap.job_order`, given by the
  service over both engines' frames), and each keyframe keeps its place (`Keyframe.order`), which
  a re-fusion of the whole map follows (`_refuse`; a map stored before it was kept: its list's
  order).
* **Latest wins in the grid** (map.md §3 "What a later observation does";
  `navgrid.Volume._change`, called by `Volume.integrate` before a frame's own evidence is added).
  Beyond `CHANGE_SIGMAS` (3) × (depth noise × depth + position sigma), never less than a voxel's
  diagonal: the hits a frame sees through (a surface in front of the one it measures along the
  ray, the smallest of the 3 × 3 pixels around, at its voxel's centre and all over its border)
  are removed, and a surface it measures where
  earlier rays passed on, with no earlier hit within the tolerance along its ray, clears that
  voxel's free evidence — but not where a camera stood (`navgrid.stood_places`: each stand's
  blind disc, its own cell at least, whatever `blind_disc` a request asks for; only the stands
  of the frames whose depth gives grid evidence). There one frame's
  surface only counts against the free rays (`OCC_RATIO`): a camera turning in place measures
  every view at another monocular scale, and one wrong view put a surface where the robot
  stands (rendered house, turning: 75 % of the camera cells free; 100 % with this rule).
  Before, hits and free rays only accumulated and a voxel stayed occupied
  until rays through it counted four times its hits, so a moved object could stay an obstacle.
  Evidence that agrees within the tolerance accumulates as before. Frames are integrated in the
  order of addition; the histogram of flat heights that proposes a floor is not reduced.
* **See-through objects.** Monocular depth looks past glass and foliage, and per detection it
  shows no sign of it (the depth inside a globe's or a window's mask matched its own points within
  1-7 % on `office_sequence`). So an object is treated as see-through by its history: a keyframe
  detected it after another keyframe's depth had seen it gone, or (with depth images) the depth
  inside its masks lies beyond its points in several views. It is then judged by its detection
  only (a keyframe that has its place in view, unhidden, at ≥ 200 px and does not detect it), and
  no keyframe judges any object on depth where one of its detections of a comparable size (≤ 4×)
  covers the object's place. On `office_sequence` (640 px in 4 + 4, 1280 px in 13 and 4 + 9) only
  the cup is struck; the glass globe, the tree behind the window and the window panes stay.
* **Fragments.** A detection cut by the image border that has half its points within an
  object's box grown by 5 cm is that object, whatever its label (an apple's edge seen as an
  orange), and votes for its label with a quarter of its score; one cut detection alone is not
  listed until another view confirms it. Round produce the detector confuses (apple, orange,
  tomato, peach, lemon, pear, onion, potato) is associated together.
* **Views from above** (`segmentation.regions`, `segmentation.api.look_closer`, called from
  `service.prior_first.fuse_objects`). A keyframe whose optical axis is within 45° of straight
  down and whose depth has a dominant support (30 % of its samples within ±1 cm of one height)
  is looked at closer, with two more detector calls:
  * **Raised areas.** Its depth finds what stands on the support: areas raised by more than
    max(8 mm, 2 × the depth's relative noise × the depth) and at most 0.4 m, holes filled (the
    inside of a plate's rim or of a mug), not on the robot (nearer than 15 cm, or a fifth of
    the outline touching that), of 300 px to 0.6 m. An area the frame's detections cover less
    than half of is shown to the detector as a crop around it (grown by a quarter of its
    size, 128 px at least, upsampled to the detector's 1024 px input). A crop detection is
    kept only when 60 % of its mask lies on the raised area, so the support's texture is never
    named, and only when the frame has no detection there yet.
  * **Label scores.** One class-wise pass (`SegmentRequest.per_label`: every label a
    candidate scores from 0.05, not only its best) gives each detection the other labels the
    detector scores it as (`Detection.alternatives`; an instance overlapping it by IoU 0.7 is
    the same candidate under another label).
* **Labels.** An object's label is the one with the most **evidence**: the scores of the
  sightings detected as it (`votes`; a cut view counts a quarter) plus the scores the detector
  gave its other sightings under it (`others`, from the label scores), summed over the views.
  Each label's evidence is weighted by how well the object fits the class
  (`segmentation.detect.label_fit`, `data/label_sizes.txt`):
  * the largest side of the box against the class's typical range (the lower bound halved
    while its sides were not all seen across), and the smallest side against a flat class's
    thickness (a mirror, an envelope, a mouse); a box that misses by a factor f counts 1/f²;
  * the relief its depth shows from above (`anchored_objects.relief`, objects up to 0.6 m
    seen by a ray within 45° of down). The top inside 40 % of the half-footprint against the
    rim from 60 %: lower by max(1 cm, a quarter of the height) is `open` (a bowl, a plate, a
    cup), higher by as much is `closed` (an apple, a mouse). A class of the other kind counts
    0.3.

  A class without a typical shape fits any box. Generic labels (`ball`, `food`, `fruit`,
  `vegetable`, `toy`, `container`) match any label and never outweigh a specific one that has a
  quarter of their evidence. `detected_as` lists the labels detected, most votes first, and the
  label chosen first when only the label scores gave it. The vocabulary has the simulated
  kitchens' items (lettuce, spatula, ladle, salt and pepper shakers, sponge, spray bottle,
  credit card, besides the produce and tableware it had).
* **Fields.** `mean_rgb`: the pixel-weighted mean of the robust mean colours (inner mask, 10-90 %
  luminance) of the 3 sightings that saw it best (uncut masks first, then largest). `color`: the
  id's display colour. `sigma_centre_m`: the sightings' pose sigma and depth noise (1 % sensor,
  5 % monocular, of the distance) over their number, plus the spread of their centres while an
  axis is only partly seen, or where the centres seen from one place (cameras within 15 cm of
  their mean) spread more than that noise (depths that disagree); a masked view's sighting counts in neither (map.md §5 "Ignored
  pixels"), unless every sighting is masked. `extent_seen`: an axis is `full` when an uncut sighting sees it across
  (|cos| ≤ 0.8 to the ray, `ACROSS_COS`) or sightings from both ends see it; `z` when one sees
  top and bottom uncut from the side (|ray z| ≤ 0.8), or (oms/2.4 P21) when a sighting that no
  border cuts sees the top from above — ray z below −`TOP_VIEW_COS` = −0.8, the same |ray z|
  threshold — and a support plane is measured under the footprint (`supported_by`, a surface or
  an object top, measurable from other views): the support bounds the bottom. The support
  search itself (below) judges the height on the side views alone (`extent_seen(o,
  support=False)`). Sightings of masked views are no evidence. `detection_votes` (map.md §5,
  `anchored_objects.detection_votes`): per label, the keyframes whose sightings gave it over the
  image-confirmed keyframes whose view frustum (in front of the camera by 5 cm and inside its
  image) holds the box centre, together with every keyframe that detected the object (so a
  sighting whose camera does not see the fitted centre still counts in its own denominator),
  highest share first. Objects come from image-confirmed keyframes only: a `kept_at_prior`
  frame's detections are never fused (until it is re-registered).
* **Surfaces.** Horizontal planes of the fused cloud's up-facing points (normals within 25° of
  up, turned to the cameras: no object sides, walls or ceiling): 5 cm cells whose points concentrate (50 %
  of ±10 cm) in a ±2 cm slab at a height many cells share; connected areas of at least 0.06 m²
  with a core (no lines of wall cells), up to the highest camera. `height_m` is the median of
  their points; ids are stable (same height within 4 cm and overlapping extent).
* **Surface sigmas** (oms/2.20, map.md §5; `anchored_objects.surface_sigmas`). The *observers*
  are the version's image-confirmed keyframes whose image holds the surface's outline or centre
  in front of the camera (all confirmed keyframes when none does). With σ_p² the mean of their
  committed `sigma_pos_m`² over 3 (per axis: a 3-D RMS over √3) and D² the mean of (depth noise ×
  distance to the surface's centre)² over the observers, divided by their number (depth noise 1 %
  for a depth image, 5 % monocular, `SENSOR_DEPTH_REL` / `MONO_DEPTH_REL`):
  * `sigma_height_m` = max(0.005 m, √(SE² + σ_p² + D² + (s × |height_m − floor_z_m|)²)): SE the
    plane points' median standard error, 1.2533 × 1.4826 × MAD / √n (`MEDIAN_SE`, `MAD_SIGMA`),
    and s the map's `scale_sigma_rel` (as the version's mapper map reports it when the objects are
    fused) over the height above the version's floor (above z = 0 without one). The pose and
    depth terms are common to every point of the plane, so many averaged points never bring the
    sigma to 0; the floor reference adds no term of its own (heights are map z, not measured
    from the floor, and the floor surface carries its own `sigma_height_m`; `floor_sigma_m` is a
    point-spread statistic, not used here). 0.005 m (`MIN_SIGMA_M`) is the floor.
  * `sigma_polygon_m` = √(2 σ_p² + D² + (s × r)² + 2 × 0.05² / 12), r the largest horizontal
    distance of a vertex from the scale origin (the map origin: with metric priors the robot's
    start pose, map.md §1), the last term the 5 cm contour cell's discretisation (`SURFACE_CELL_M`
    / √12 per axis): the largest vertex 2-D RMS. `area_m2` has no sigma of its own.
* **Relations.** `supported_by`: the surface or object top within 5 cm of the box's bottom under
  its centre — the surface when both fit unless the object's top is nearer by 1 cm and it is no
  table-like top; of surfaces as near, the largest; a support object is at least as large as the
  object and no floor covering (a rug or carpet is listed only on a room-sized surface). The box
  as fitted then rests on its support: an object seen only from above (its height `partial`)
  finds its support up to 30 cm below its top part and its height is completed down to it. `inside_of`: the centre within the box of a
  larger container (bowl, box, basket, drawer, cup...), which also supports it.
  `verified_version`: the latest version that observed the object or its support with the
  relation holding (surfaces are measured by every update).
* **Region** is the grid's (`nav.object_regions`, the default grid), set when the read's answer
  is computed. Door objects shaped as leaves feed the grid's passages of kind `door`; the points read
  carries each object's id in `object_id`.
* **Per version.** The records are committed with the version (`versions/<n>.objects.json`); the
  answer with regions is computed by the derivation worker after the commit and kept
  (`derived/<n>/objects.json`): a read loads it.
* **Objects of the older mapper.** A map of the older mapper (`service.objects`) lists its
  published objects from what that mapper records, never made-up values: `score` its score (the
  mean of its three best detection scores), `detected_as` its labels by vote,
  `detection_votes` each label's score-weighted votes over its observing frames (`label_votes /
  observations`, at most 1; a masked view, map.md §5 "Ignored pixels", leaves both: that mapper
  records each keyframe's votes, `frame_votes`, and `MapObject.view_votes` takes the masked
  keyframes' out of the numerator and the denominator; from the votes a map written before did
  not record, the masked keyframes' proportional part), `mean_rgb` the
  median colour of its points in the version's cloud, `sigma_centre_m`
  `√(σ_pose² + (spread / √n)²)` (σ_pose the version's median keyframe `sigma_pos_m`, spread the
  RMS distance of its points from their mean, n its observations but its masked views,
  `view_observations`, as map.md §5 "Ignored pixels" asks of every view count), and `first_seen_version` /
  `last_seen_version` its first and last mapper update ids translated into versions of the
  history: each version record keeps `update_versions` (each update id of its line and the
  version that committed it, `update.update_versions`), so a version whose frames were all kept
  at their priors (no mapper update) and a revert (its target's) shift nothing (clamped to the
  version read; a record from before this: the ids themselves). That
  mapper does record the views that bound a box (`mapping.objects.Sighting`: keyframe, its
  points' centroid, the share of its mask in the image-border band): `extent_seen` applies the
  prior-first engine's rule to them (`anchored_objects.extent_from` on the box's yaw axes; a
  view is uncut when none of its mask lies in the border band, `derived.MAPPER_UNCUT_BORDER`;
  `service.objects._mapper_extent`), with the support plane that mapper measured under the box
  (`objects.support_level`, its `support_z`, recorded as `supported`) completing a top view.
  Only a version derived before the views were read reports
  `partial` on every axis (its builder's views never reached it).
  That mapper drops the floor named as an object by the same floor band (map.md §5, every
  engine; `mapping.objects.map_floor_band`): a floor-standing class with more than 75 % of its
  points within max(0.06 m, 3 × the floor's height sigma) of the map's floor, above or below it,
  the sigma `floor_sigma_m`'s estimator (`anchored.floor_spread`) over the update's confidently
  placed keyframes' points in that mapper's frame (before, the floor peak's own half width, with no
  0.06 m minimum).
  `state` and `moved_from_m` come from that mapper's own tracking (map.md §5, "Movement and
  removal on every engine"; `service.objects._tracked`): each version record commits the ids its
  update's `_moves` moved and its `_absence` removed (`object_changes`, read from the mapper
  update's object summary, `InternalMap.object_changes`) and its base version
  (`objects_base`). An object of the base version that the update moved is `moved`, its
  `moved_from_m` the base record's `centre_m`; it stays `moved` until an update sees it again
  (its `last_seen_version` the version's), then `confirmed`. An object of the base version that
  the update removed is listed once, `struck`, as the base version's record (its
  `last_seen_version` not advanced, `moved_from_m` null), and omitted from later versions; a
  version whose frames were all kept at their priors moves and strikes nothing. No surfaces or
  relations. An object without those records, or without points in the cloud, is not listed
  (but a `struck` one, from its committed record).

Measured on the serving machine (M3 Pro), 2026-11-10, in-process service with the shared
inference server, `examples/office_sequence` downscaled to 1280 × 960, trust `none`:

* **Latest wins.** Split 4 + 9: version 1 lists the cup (`confirmed`, on the windowsill surface,
  `mean_rgb` (159, 155, 147) for a cream mug in shade); version 2 lists it `struck` (p04, p10,
  p11, p12 see its place 97-100 % through), and the laptop, keyboard, key, wallet and glass keep
  their ids 2, 4, 5, 6, 8. In one update of 13 the cup is `struck` in version 1 as well.
* **Surfaces.** Desk top at −0.53 m (0.35 m²; the keyboard, key, laptop and speaker on it) and
  windowsill at −0.41 m (0.22 m²; the cup, wallet and glass on it), ids stable across versions;
  a lower ledge at −0.71 m.
* **Speed.** Segmentation per keyframe 0.22 s at 640 × 480 and 0.18 s at 640 × 360 (median of
  11, one pass); about 1 s at 1280 × 960 (two passes). Objects fusion of 13 keyframes 7.8-14 s
  including the detections it waits for. The objects read: 1-2 ms once the version's answer is
  kept; 0.6-2.6 s when it arrives before the derivation worker has computed it (measured before
  versions were derived ahead of their publication).
* **Arm's view from above** (`e053_evidence`, a rendered kitchen worktop: an arm-mounted
  RGB-D camera at 640 × 360 looking straight down from 0.35 m, metric priors, 10 keyframes in
  3 updates). The objects were replayed offline from the map's stored keyframes (images, depth,
  poses) with the shared inference server, 2026-11-10. Label agreement counts a label the same
  as or compatible with the true one; the centre error is the horizontal distance to the true
  base position:

  | object | main build (served) | + O8 merge | + views from above, evidence, fit |
  |---|---|---|---|
  | apple | apple, 0.4 cm | apple, 0.4 cm | apple, 0.4 cm |
  | egg | egg, 0.7 cm | egg, 0.4 cm | egg, 0.4 cm |
  | plate | missed | plate, 0.5 cm | plate, 0.5 cm |
  | bowl | missed | mirror, 1.3 cm | **bowl**, 1.3 cm |
  | mug | satellite dish, 5.4 cm | computer mouse, 1.3 cm | **cup** (compatible), 1.3 cm |
  | tomato | apple, 0.6 cm | apple, 0.6 cm | apple, 0.6 cm |
  | not there | a 2 cm wire | — | — |
  | **agreement** | 2/6 = 0.33 | 3/6 = 0.50 | **5/6 = 0.83** (4/6 exact) |

  The bowl is a mirror on every frame (0.61, 0.52) and the detector's bowl score is 0.12 at
  best. The mirror does not fit an 8 cm-thick box with an open top (0.08 of evidence against the
  bowl's 0.12). The mug is a cup at 0.48 in its one uncut view; as a satellite dish (0.65) it
  is a third of a dish's least size, and as a mouse (0.68, cut by the border) it is twice a
  mouse's height and open. The tomato stays an apple: the detector scores it as an apple in
  all three views (0.85, 0.68, 0.56) and as a tomato at 0.33, 0.07 and 0.29. Its size (8.6 cm)
  and relief fit both classes, so neither prior can tell them apart. The closer looks at raised
  areas added nothing on this map: the plate's crop is a mirror off its rim (26 % on the raised
  area). The serving inference server predates `per_label`, so the label scores were emulated
  with removal rounds (6 rounds, each without the labels that won a candidate in the round
  before). That is a lower bound of the class-wise pass: a label that won another candidate is
  missing.
* **Synthetic worktop** (an arm's view from above at 640 × 360, depth noise 1 % + 3 mm): the
  worktop within 1 cm, the apple, egg, plate and mug bottoms on it within 1 cm, the tomato
  `supported_by` the plate.
* **Synthetic table** (`tests/unit/test_anchored_objects.py`, exact depth and masks): floor and
  table top within 5 mm, `supported_by`, `inside_of` (apple in basket, egg in bowl), box resting
  on the top, `mean_rgb` exact, struck and moved with ids kept.
### Locate (O5)

`POST /api/maps/{name}/locate` (multipart, as an update: a `request` part with the
`LocateRequest`, one part per image or mask) places each frame in one version without changing the
map (`mapping.relocalize`, from the version's derived keyframes, below). It needs no inference
server.

* **Checks.** A frame is first measured as in an update (`mapping.checks`): `plain` or `blur`
  before matching (`too_close` is no locate reason). `few_features` is locate's own count: fewer
  SIFT keypoints for matching than a pose needs inliers (**15**, `relocalize.MIN_INLIERS`); the
  update checks' feature count plays no part. A frame with enough keypoints that gets no pose is
  `no_overlap` (with `nearest_view`, below).
  The camera's ignore mask and the frame's own are combined, rectified with the image to the
  camera's canonical pinhole (lens handling as in an update), and no feature is taken there.
* **Matching.** SIFT (OpenCV, ≤ 2000 keypoints at ≤ 1024 px, contrast threshold 0.01: a quarter
  of OpenCV's default, for low-contrast simulated and indoor frames; in a house of repeated rooms
  it gives more wrong-room poses than the default, 13 against 7 of 30, which the rules below
  flag as rivals, and on other scenes fewer false ambiguities, 1 against 4 of 25) against every keyframe up to 24,
  else the 12 with most nearest-neighbour votes (FLANN, L2 < 230) plus up to 6 keyframes within
  max(1 m, 3 σ + 0.5 m) of the frame's prior; Lowe ratio 0.8, ≥ 8 matches per keyframe.
* **Map points.** Each keyframe keypoint's map point is triangulated with the stored keyframe
  poses where a neighbour keyframe (4 nearest with a baseline ≥ 5 % of the scene depth, optical
  axes within 60°) sees it (reprojection ≤ 2 px at 640 px, rays ≥ 2° apart); the others come from
  the keyframe's depth, rescaled to the triangulated ones (median over ≥ 20). Only confirmed
  keyframes take part: a `kept_at_prior` frame is never a reference. The derived `locate.npz`
  marks, per keypoint, the points still *lifted* from the stored depth as it is (no
  triangulation measured that keyframe's scale: `relocalize.triangulated`, `l<i>` beside
  `p<i>`; an index written before oms/2.12 has no marks and counts every point lifted), and each
  keyframe carries the scale sigma of its depth (`Keyframe.scale_sigma_rel`): the version's
  `scale_sigma_rel` (`monocular` read as 0.65), or a monocular keyframe's own when the floor check
  gave it its own depth scale (`depth_scale`): the sent height's relative sigma, `height_sigma_m`
  (default 0.02 m) over the height, at least 0.2 % (`anchored.Keyframe.own_scale_sigma`, version
  row key `depth_scale_sigma_rel`).
* **Pose.** RANSAC PnP (AP3P, 2000 iterations, 4 px at 640 px) on every 2-D/3-D correspondence;
  besides that pooled hypothesis, a second fit without its inliers, a fit on each of the 6
  keyframes with most correspondences alone, a fit on each of the 4 *places* the matched keyframes
  were taken from (each keyframe, best-matched first, joins the first place whose first keyframe
  lies within 1.5 m: a twin room's keyframes give their own hypothesis), a fit on each of up to
  4 *reference groups* (oms/2.12, `relocalize.reference_groups`: each matched keyframe,
  best-matched first, joins the first group whose first keyframe was taken within 0.5 m
  (`GROUP_M`) and looks within 30° (`GROUP_DEG`) of it; groups with ≥ 30 correspondences
  (`GROUP_MIN_POINTS`, twice `MIN_INLIERS`), most first (`RIVAL_GROUPS` = 4), and only when two or
  more qualify), each on its own correspondences, so that one group whose depth is scaled wrong
  meets the others as a rival even for a robot turning on one spot (one *place*) and, with a
  prior, a fit on the keyframes near it (those `candidates` adds). A solve far from every keyframe, outside
  their bounds or held by one keyframe's few inliers (`plausible`) is no hypothesis. A
  hypothesis's **support** is its inliers (query keypoints it explains) over the best
  hypothesis's, at most 1; it is *supported* at **0.25** (`SUPPORT_MIN`). The reported pose is
  chosen among the supported hypotheses (`relocalize.choose`):
  * with a `metric` or `drifting` prior, the one nearest the prior by hypot(dp / sqrt(σp² +
    σh,p²), dr / sqrt(σr² + σh,r²)) among those within the conflict bound 3 × sqrt(σ_prior² +
    σ_hypothesis²) on each component, σ_hypothesis each hypothesis's own calibrated sigma
    (*Calibrated sigmas*, `mapping.sigmas`); a turn fit's position sigma is its standpoint's.
    When none qualifies, the frame is `rejected` with **`prior_conflict`**. A prior
    without sigmas takes the defaults of its trust (`anchor.default_sigmas`): `metric`
    **0.05 m / 2°**, `drifting` **0.20 m / 5°**;
  * without a prior, the best-supported, preferring those whose height agrees with the floor
    plus the frame's `height_above_floor_m` (else the camera's), within 3 σ + 5 cm.
  * **Camera-height scale** (api.md §6, oms/2.2 P10; `relocalize.height_consistent`,
    `height_sigma`). When the version's `scale_source` is `camera_height` and the frame (else its
    camera) carries `height_above_floor_m`, z_expected is the floor plus that height, and a
    hypothesis is height-consistent when |z − z_expected| ≤ 3 × sqrt(height_sigma² + σ_z²) (σ_z
    = σ_rel / √3). height_sigma is, in order (oms/2.2 P15, `relocalize.z_sigma`): the locate
    frame's own `height_sigma_m`; else the median `height_sigma_m` that the answer's reference
    keyframes carried when they were sent (the version rows record the sigma each frame used:
    its own, else its camera's); else the median `sigma_pos_m` / √3 of those keyframes whose
    images confirmed their pose (registered; a kept-at-prior reference is skipped, oms/2.2 P17,
    `relocalize.Keyframe.registered`, carried by the index from the row's `pose_state`); else,
    none of them left, the default **`DEFAULT_HEIGHT_SIGMA_M` = 0.02 m**. The locate camera's registered
    `height_sigma_m` is not used. A height-inconsistent hypothesis ranks below every
    height-consistent supported one, with a prior or without. The located `sigma_pos_m` is
    hypot(σ_rel, |z_located − z_expected|), and `height_consistent` reports the test (null on any
    other scale or without a height). `consistent_with_prior` is unchanged.

  It is refined (Levenberg-Marquardt) on its inliers, then refined against every
  matched keyframe at once (`relocalize.refine_keyframes`): each inlier correspondence of each
  keyframe is one residual, whitened by its own uncertainty — 1 px (at 640 px) across the image
  of the keyframe's ray (the epipolar line), and along it the pixel plus the keyframe depth's
  5 % (`DEPTH_SIGMA_REL`) — Gauss-Newton with a Huber weight at 2 σ, 8 steps. A keyframe's depth
  error thus moves the pose only where the geometry cannot tell, and several keyframes average
  out. Without enough correspondences
  (< 15 inliers), a frame whose matched keyframes were taken from one spot (centres within
  max(5 cm, 2 % of the depth)) is placed at their centre with the rotation that turns its rays onto
  theirs (the turn fit of `mapping.locate`, ≥ 15 inliers that are ≥ 25 % of the matches), its
  height included: the frame's `height_above_floor_m` does not move it (api.md §6), it only
  tests it (`height_consistent`).
* **Sigmas.** The chosen hypothesis's own only (api.md §6), never the spread of its rivals or
  the distance to the prior: `√(fit² + keyframes²)`, calibrated (*Calibrated sigmas*); *fit* is the covariance of
  that refinement (scaled by its RMS whitened residual when above 1), as the 3-D RMS of the
  centre (m) and of the rotation (deg); *keyframes* the matched keyframes' own sigmas from the
  version (RMS weighted by the inliers on each: a pose is no better placed than the keyframes it
  is measured against). With an `inlier_ratio` below 0.4, at least 5 cm and 1° (the chosen
  hypothesis explains few of its matches), for a point fit and a turn fit alike (a turn's rays
  can stand at 25-40 %); a turn's rivals keep their own sigmas. These weak-consensus minimums are
  defaults (`sigmas.WEAK_CONSENSUS_SIGMA`), tunable without code:
  `OH_MY_SLAM_WEAK_CONSENSUS_SIGMA` (JSON `[m, deg]`, both ≥ 0; read at each locate, set in the
  service's environment; a malformed value raises `ValueError`, as `OH_MY_SLAM_SIGMA_FLOORS` does).
  * **Reference scale** (api.md §6, oms/2.12; `relocalize.reference_scale`). The position sigma
    of every hypothesis (the reported one's and those the prior's conflict bound tests) is
    hypot(σ_rel, s × d): s the mean over its inlier correspondences of their keyframe's depth
    scale sigma (*Map points*; 0 for a triangulated or rescaled point, so a pose on triangulated
    points only has no such term), d the median distance from the located camera to its inlier
    points. Before, a monocular map's pose had only the 0.15 m floor without depth, whatever its
    references' depth scale: the client saw two locates of a standing robot 0.9 m apart, both
    0.15 m and without ambiguity, on a camera-height map of monocular keyframes. The camera-height
    scale's term (above) is added after it.
* **Outside the prior** (oms/2.17, `relocalize.outside_prior`). For a frame sent with a prior
  every `rivals` entry, and `ambiguity`, carries `outside_prior`: whether that rival lies outside
  the prior's conflict bound, `within_prior` (`sigmas.conflicts`), the bound that gates the
  reported pose and an update frame's prior conflict: 3 × sqrt(σ_prior² + σ_rival²), position
  and rotation each (pitch and roll by `sigma_tilt_deg` when given), the prior's sigmas or its
  trust's defaults, the rival's own calibrated sigmas (a turn fit's: the standpoint's position
  sigma, its own rotation sigma). Rivals are still all listed (api.md §6); on the smoke maps a
  drifting 1 cm prior marks the ~1 m tile twins `outside_prior: true`. Absent without a prior.
* **Rivals and ambiguity.** A rival is any other plausible hypothesis farther than **0.10 m** or
  **5°** from the reported pose (`RIVAL_POS_M`, `RIVAL_ROT_DEG`) with support ≥ 0.25, whatever
  else its inliers explain (`relocalize.rivals_of`). `rivals` lists them strongest first with
  `pos_m`, `rot_deg` (their distance to the reported pose) and `support`; a hypothesis within
  0.10 m and 5° of a stronger rival is that rival solved again from other keyframes and is
  listed once. `ambiguity` repeats `rivals[0]`, or is null when there is none. Turn fits have
  two hypotheses: the turn and a second turn fit without its inliers (≥ 15 of them), chosen and
  ranked by the same rules.
* **`consistent_with_prior`**: null without a prior; always true for a located frame with one
  (a frame that no supported hypothesis matches within the combined conflict bound is
  `prior_conflict`).
* **`inlier_ratio`**: query keypoints the pose explains over those with a correspondence (turn
  fits: inlier rays over matched rays).
* **`nearest_view`** (no_overlap only, confirmed keyframes only): the keyframe with most
  nearest-neighbour votes (the retrieval of this service: SIFT votes, no inference); for a frame
  with a prior and no vote at all, the keyframe whose centre is nearest the prior's position, so
  a frame with a prior always carries one. `turn_deg` from the frame's prior heading toward where
  the keyframe looks (the mean of its keypoints' map points) seen from the prior's position,
  counter-clockwise positive, in (−180, 180]; null without a prior. Without a prior,
  `nearest_view` is null when no keyframe has a vote. From oms/2.20 it carries that keyframe's
  committed `sigma_pos_m` and `sigma_rot_deg` (its version record's, 3-D RMS) as they are.
* **Query depth** (api.md §6, oms/2.17; `relocalize.depth_verdicts`). A locate frame may send
  `depth` as an update frame does: a 16-bit PNG of the image's size, registered to it, read with
  the camera's `depth_scale_m` (default 1 mm), 0 no value, rectified with the image (nearest) and
  emptied on the ignored pixels of both masks (`cameras.mapper_depth`); another size or a part
  that is not a 16-bit PNG is `invalid_request` with `details.field` `frames[i].depth`, as in an
  update. Decisions:
  * **What is tested.** Every plausible hypothesis, against the references carrying a sensor
    depth image (`depth_kind` `sensor`, not `depth_unused`) that hold ≥ 15 (`MIN_INLIERS`) of
    its inlier correspondences, most first, as the registration gate takes them
    (`AnchoredMap.depth_confirms`). Each pair maps the query's depth points (`anchored.backproject`,
    ≤ 64 per side) at the hypothesis into the reference's view and back (`anchored.depth_counts`:
    `SENSOR_DEPTH_TOL` = 0.10 relative, a point behind the other surface occluded, outside the
    image or the 0.05–`FUSE_MAX_DEPTH_M` range uncounted). The first pair failing either way
    (≥ `MIN_AGREEING` = 40 agree or contradict, < `DEPTH_CONFIRM_AGREEMENT` = 0.90 agree: the
    failing pair of map.md §4) refuses; the first passing both ways (`DepthCounts.passes`)
    confirms; one measuring fewer than 40 either way hands over to the next; none left: untested.
    A contradiction refuses, a pair too thin to measure does not (unlike the registration gate,
    where a candidate pose without a confirmation is no placement): a locate answer is read-only,
    and "untested" is reported.
  * **Twins.** Between the confirmed hypotheses, each is measured again against every reference
    that confirmed one of them (only references that decided a *confirmed* hypothesis; an
    untested or refused one contributes none), `agreement_over`: the lowest ratio over the
    pairs' ways measuring ≥ 40 points (agree + contradict). A way measuring fewer is left out, so
    a reference that measures neither way of a hypothesis is out of that hypothesis's score,
    which is over the references that do measure it; a hypothesis that no reference measures has
    no score and is kept. One more than **`DEPTH_AGREEMENT_MARGIN` = 0.05** below the best score
    is refused. Measured on `smoke_9ca6a86_base` (below): a twin shifted one wall tile (1 m) agrees
    at 0.90–0.93 with the reference that sees the doorway beside the wall, the true pose at 1.00
    with every reference; the registration threshold alone (0.90) left those twins standing.
    The rule relies on the map's references agreeing with each other's depth (map.md §4, the
    depth-consistency limit and suspect keyframes).
  * **Refused** hypotheses are dropped before the floor rule and the choice: not reported, not
    rivals, not the support's base. All refused: `depth_inconsistent`. `depth_check.refused`
    counts them as distinct poses at the rival tolerance (`relocalize.distinct`: within 0.10 m
    and 5° of an earlier counted one, the same pose again). A turn fit (reached only when no
    points fit was made, so nothing was refused) carries the count over as well
    (`_with_votes`).
  * **Not done in oms/2.17.** Monocular references are not tested and the query depth measures
    no reference's scale (locate never writes the map; a monocular depth's scale is estimated,
    and the depth-consistency limit tests sensor pairs only for that reason). The located pose,
    its sigmas (still the `none` column, calibrated by `locate.sigma_containment` without query
    depth), the floor-points rule (no per-inlier depth guard: it would change inlier counts and
    the sigmas' calibration) and turn fits (`untested`) are unchanged. Each would need its own
    calibration on real RGB-D locates.
  * **Index.** `locate.npz` keeps each sensor keyframe's depth on a grid of ≤ 160 per side
    (`relocalize.SENSOR_SIDE`, every s-th pixel; float16 metres, `s<i>`, with the marker
    `sensor`); an index written before oms/2.17 takes it from the version's mapper map while
    that map is kept (`Derived._sensor_grids`), else its references test nothing. The sampled
    pixel lies up to half a full-resolution pixel off its block's centre, at most 0.1 reduced
    pixel at a stride of 4 to 5, against `K` resized to the grid: negligible next to the 10 %
    depth tolerance.
  * `depth_check` `{pose, refused}` is answered only for a frame that sent depth, so a frame
    without one gets the same fields and values as before, `schema` aside (checked on `arch_e305` and `arch_e205`).
* **Index.** The derivation worker builds each version's locate index, its nearest-neighbour
  index of every keyframe descriptor included (`Index.prepare`), right after deriving it; the
  first locate does not wait for it. Concurrent locates share it under a lock (built once).
* **Recording.** `record: true` stores the last located frame of the request as
  `maps/<name>/pose.json` (outside the versions), with its version's `scale_source` and
  `scale_sigma_rel`; `GET /api/maps/{name}/pose` answers it, or `no_pose`. It takes no
  `?version`: one answers 400 `invalid_request` with `details.field: "version"`.

### Navigation grid and points (O6)

`GET /api/maps/{name}/grid?cell_m=&z_min=&z_max=&footprint_radius_m=&blind_disc=&height_cap_m=&version=`
(defaults 0.05 m, 0.05 m, 1.8 m; `height_cap_m` `z_max` when given, else 2.0 m, > 0; `cell_m` 0.01–1 m) and `GET /api/maps/{name}/points?min=x,y,z&max=x,y,z&voxel_m=
&max_points=` (defaults 0.01 m, 200 000; at most 2 000 000), from the version's derived data
(`mapping.navgrid`, `service.nav`).

* **Free space.** The fusion's TSDF keeps only voxels near surfaces, so the grid keeps its own
  occupancy volume: 5 cm voxels (5 cm high), per voxel the frames whose rays passed through it
  (`free`), ended in it (`hit`), and ended in it on a horizontal surface (`flat`, normal within
  25° of vertical); per column the frames that observed it. A keyframe adds its aligned depth:
  surface points from (almost) every pixel (≤ 400 000), free-space rays every few pixels (one
  voxel apart at 4 m, ≤ 40 000), each ray free up to 5 cm + 2 % short of its hit, depth edges
  skipped, ranges ≤ 6 m.
* **Weights.** Each frame's evidence in a voxel counts `round(4 m / range)`, 1 to 4 (its most
  precise ray there): near views outvote far ones on where a surface ends. Normals of the flat
  test come from points 3 cm apart at 4 m (a wider stencil than adjacent pixels); a flat point
  seen from above at a grazing angle also stands for the floor of its footprint along the ray
  (≤ 0.3 m), so the far floor between pixel rows counts as seen.
* **A band.** A voxel is a surface when `hit ≥ 0.2 (hit + free)` — a thin panel (an open door
  leaf) hit from any view stays a surface unless rays saw through it four times as often —
  unless it is floor-like: its surface height within the floor band of the floor, max(0.06 m, 3 ×
  `floor_sigma_m`) (`core.constants.floor_band_m`: `FLOOR_BAND_MIN_M`, `FLOOR_BAND_SIGMAS`),
  whatever its normals (oms/2.4: before, inside the height band at least half its hits had to be
  flat, and the stencil's normals break at grazing angles and image borders). The band counts on both
  sides of `floor_z_m`, as "within" in map.md §5–§6 reads: the floor's own points lie on both
  sides of its estimate; a surface lower than the band (a step down) is no floor. The surface
  height is the mean height of the voxel's hits (oms/2.4 P26, map.md §6: by surface height, not
  voxel centre; `Volume.hit_dz`, each frame's mean per voxel weighted as its hit count;
  `Volume.surface_z`), so the band does not depend on where the floor falls on the 5 cm lattice
  (before, a floor at +0.055 m lay in the voxel centred at 0.075 m, outside a 0.06 m band, and
  became an obstacle); a volume derived before it (no `hit_dz`) keeps its voxel centres for its
  own version's reads, and the next version derived does not extend it but rebuilds its volume
  from all its frames (`Derived._base_volume`). Walls — occupied structures ≥ 1.5 m long — grow by one cell
  where they are less than 4 cells thick (`navgrid.inflate_walls`): a wall's face lies anywhere
  in its cell, and a thin wall seen from both sides sits on a cell boundary. Passages and regions
  use the grid before that growth. A cell is `occupied` when a surface voxel's surface height
  (its hits' mean, as the floor band reads it) lies in `[floor + z_min, floor + z_max]`, `free` when not occupied and a ray passed through it in
  the band (or its floor was seen), else `unknown`; an overhang above `z_max` never makes a cell
  occupied. `height_m` is the highest surface or floor voxel's surface height at or below the
  height cap, relative to the floor: the request's `height_cap_m`, else its `z_max` when it gives one,
  else 2.0 m (`navgrid.HEIGHT_CAP_M`), echoed as `height_cap_m`; a ceiling above it is left out.
  `floor_observed` 1 for a floor-like voxel in the column, 2 for a cell free by rule (below) whose
  floor was not seen, 3 for a drop (next), else 0.
* **Drops** (oms/2.9, map.md §6; `navgrid.layers`, `navgrid._drops`). A column is a drop
  candidate when it holds no floor-like voxel and a surface voxel — the evidence of an occupied
  cell, `hit ≥ 0.2 (hit + free)` — whose surface height (its hits' mean, as the floor band
  classifies) lies below `floor_z_m − max(0.06 m, 3 × floor_sigma_m)`. A drop is `occupied`
  whatever the band, `floor_observed` 3, and `height_m` is the surface height of its highest
  voxel below the band, relative to the floor (negative; of several surfaces below the band the highest, as
  the layer's rule is). A candidate where an obstacle of the requested band stands above the
  floor is no drop: it reads as that obstacle, as before oms/2.9 (occupied, `floor_observed`
  0, `height_m` the obstacle's) — a wall that rises from the lower floor, and a wall's foot
  under a floor estimated too high (`dev_rosmaster` v1 and v2 on 2026-11-14: 22 and 41 such
  cells pass the two tests below, every one occupied in the band before, `height_m` 1.42 m
  and 1.63 m, which as drops would have lost that height and their part in walls and jambs).
  Two tests
  keep the floor's own noise out, the constants this README owes the spec ("the evidence an
  occupied cell needs" alone does not: nothing sees through a voxel below the floor, so one hit
  is a surface there):
  * **A step.** A candidate is no drop when its surface continues the seen floor without a
    step: it is reached from a floor-like surface through neighbouring columns (8-connected)
    whose heights differ by at most `navgrid.drop_step_m` = max(0.06 m, half the floor band)
    (`DROP_STEP_MIN_M`, `DROP_STEP_BANDS`), along the surfaces below the band alone (per column
    the highest; those lying under a seen floor carry it on), never down a column (the room
    floor seen under the top's last cell continues nothing). That is the floor's own sheet,
    below the band where far monocular depth or a tilted pose put it, or a ramp; a drop has a
    step (a top's edge, a stair, a hole) or lies beyond the strip its edge hides.
  * **A size.** Drop cells in a connected piece (8-connected) smaller than `DROP_MIN_M2` =
    0.05 m² (20 cells) are no drop: flying pixels.
  Measured on the maps the service held on 2026-11-14 (83 stored versions of 11 maps, by
  `navgrid.layers` on their stored volumes; cameras 0.33–0.70 m up, `floor_sigma_m`
  0.012–0.080 m): 34 versions have candidates, from 8 cells to 3646, the largest sets on
  plain room floors (the keyframes of `dev_ainex_1`, `dev_ainex_loop1` and `dev_ainex_loop4`
  show a simulated room's wooden floor, nothing below it) — 871–2653 cells a version in
  `dev_ainex_loop1`, down to 0.68 m below the floor, 2667–3646 in `dev_ainex_loop4`, down to
  1.19 m (5.6 floor bands), a band 0.7–2.5 m wide along a wall — the floor's own far sheets
  as monocular depth and a walking robot's poses place them. As drops they
  would be occupied cells on open floor, what `grid.floor_false_obstacles` counts; no depth
  below the floor tells them from a real drop (a rule "more than 3 bands down is a drop",
  tried for a drop joined to the floor by a wall, made 2100–3070 of them in
  `dev_ainex_loop4`). With the step, 0–11 cells a version are left, in pieces of at most 7 (a
  fixed step of 0.075 m left pieces of 60 cells); with both tests, none on any of the 83
  versions, whose grids (layers, camera stands, a 0.2 m resampling, features) are the same as
  before oms/2.9, while the test scenes' visible lower floor (99.9 % of its cells), stairs and
  kerb are drops. No stored map holds a real drop whose lower floor was reconstructed
  (`dev_edge_probe` and `dev_rosmaster` stand on a worktop: no candidate, and 8–10 that
  continue the floor), so what the tests cost on one is not measured: the step is by
  connection, and a lower floor that a slope or a leaning face joins to the floor's height
  reads as its continuation. A candidate
  that is no drop reads as before oms/2.9: free where seen through in the band, else unknown,
  `floor_observed` 0.
  **What is no drop: the strip an edge hides.** A drop needs a surface below the band (map.md
  §6). From a camera `h` above a top whose edge is `d` away, the floor `D` below is seen only
  from `d · D / h` past the edge (0.5 m up, 1.1 m down: 2.2 `d`); the cells between hold no
  surface, so they stay free (seen through in the band) with `floor_observed` 0 and `height_m`
  NaN, as before. `dev_edge_probe` v1 (one level frame 0.5 m above a top) has no candidate and
  no drop cell: of its 2869 free cells with unseen floor, 1955 are crossed by rays below the
  floor band and hold no surface, up to a vertical surface 2.5 m away, nearly all that its
  volume holds below the top (the image shows the lower floor from the top's edge to the
  horizon: the depth did not make a floor of it). A planner must not take a free cell with
  `floor_observed` 0 for floor.
  **Not a wall.** `inflate_walls` neither grows a drop nor grows a wall into one; in the
  features a drop bounds regions as an obstacle does and makes no frontier (it is not unknown),
  but it is never a jamb or a leaf: a chord "walled" by drops at both ends cut a free top
  1.1 m wide in two regions with a passage between. **Resampling.** A coarser cell that covers
  a drop cell is a drop (its worst state is occupied; `floor_observed` 3 over 1 over 2 over 0),
  `height_m` the highest of its drop cells' surfaces.
* **The floor: one estimate per version** (map.md §5). `floor_z_m` and `floor_sigma_m` are the
  version record's, estimated once at commit, before the objects are fused, which use the same
  two (`AnchoredMap.floor`, `_floor_estimate`): the surface the robot stands on, among the large
  horizontal planes of the fused cloud (image-confirmed frames only) below every confirmed
  camera.
  * **When priors fixed the frame**: z 0, unless the plane nearest it lies beyond
    max(0.06 m, 3 × its own spread) of it (oms/2.5: the origin is then not on it, as an arm's
    on a worktop): then that plane. The planes are looked for **under the robot**, among the
    cloud's points within `FLOOR_NEAR_M` = 1.0 m (horizontally) of an image-confirmed camera
    (`_floor_points`), every plane there holding `FLOOR_MIN_SHARE` (2 %) of those points, the
    frames' own rule, and not only those with half the best one's points; each is taken at its
    own level, the mean height of the points it was fitted on (`horizontal_plane`,
    `floor_candidates(level=True)`), never its distance to the map's origin. Without such a
    plane, the lowest dense layer of those points; without that (no point at all included),
    z 0. `floor_sigma_m` is the spread of those points too. Before (the client's maps and the worktop scene, 2026-11-14):
    * the planes were those of the whole cloud holding half the best one's sampled points, and
      a plane's height its distance to the map's origin. On `dev_ainex_loop2`, cameras 2.6 m
      from the origin of the priors' frame and the first frame's floor tilted by 2.5°, that read
      −0.08 to −0.11 m for a floor at 0: the sent heights were then measured from it, every
      later camera sagged 0.03–0.06 m toward it, and frame analysis on the map scaled a view by
      its height above that floor, 1.26–1.36 × (*Frame analysis*, below);
    * a robot on a worktop 1.1 m up whose level base camera sees only the counters 0.2 m lower
      (the worktop below its view) got the counters, −0.2 m, as its floor; the wrist frames it
      then sent from the worktop were 0.2 m off their sent height above it (height gate, some
      rejected as prior conflicts), gave no content, and nothing on the worktop reached the
      map; on one update with the wrist frames, the worktop, under half the counters' points,
      was no candidate. Planes seen only past the edge are support surfaces (map.md §6);
    * `floor_sigma_m` was the spread of every point within 0.12 m of the floor's height, the
      walls' included: 0.09 m on that scene, so the counters 0.2 m lower lay inside the floor
      band and the grid marked them as observed floor.
  * **A camera-only map whose first frame had a camera height**: z 0 (the floor that height
    defines, map.md §1), refined to the observed plane nearest it when that lies within 3 × its
    own points' spread of z 0 (`FLOOR_BAND_SIGMAS`; `floor_sigma_m` that spread), else 0 (the
    mapper's engine: its floor when within 3 × its spread of 0, else 0).
  * **Otherwise** the lowest; without one, the lowest dense layer.

  On a camera-only map the planes are those of the whole cloud holding ≥ 50 % of the best
  one's points counted on the 5000-point sample they are fitted on (`MAP_FLOOR_SHARE`,
  `floor_candidates(sampled=True)`), at their distance below the lowest camera, as before: its
  cameras start above its origin and its frame is levelled by that plane (map.md §1). Each
  must also hold `FLOOR_MIN_SHARE` (2 %) of all the cloud's points, counted on all the points
  on it (map.md §2: one minimum share defines a large plane everywhere, the map level too),
  for the floor estimate and the levelling (`_floor_estimate`, `_level_by_floor`). Before, a
  sliver far below the floor whose sample inliers reached half the floor's (both capped near
  the 5000-point sample) was the lowest candidate and became `floor_z_m`.
  **Across versions** (oms/2.5, map.md §6, on every map and both engines): a version keeps
  the previous version's `floor_z_m` while the new estimate lies within max(0.06 m, 3 × the new
  `floor_sigma_m`) of it (`AnchoredMap.floor`, the previous one in `state.json` `floor_z_m`;
  `anchored.version_floor`; the older mapper's from the previous record), so frames on a
  monocular map no longer flip the floor from version to version.
  `floor_sigma_m` is a robust standard deviation of the floor's own points' heights
  (`anchored.floor_spread`, oms/2.4 P26: 1.4826 × their median absolute deviation, over the
  points within `FLOOR_SPREAD_M` = 0.12 m of the floor's level, the tolerance map.md §6 "Floor
  sigma" leaves to this README, under the robot on every map (within `FLOOR_NEAR_M` of a
  confirmed camera: walls and counters away from it at the floor's level do not count, on a
  camera-only map too, whose floor level is still chosen on the whole cloud), above; before, the half width at half maximum of
  their peak as a normal sigma, which a floor made of a few bad frames' sheets underestimated),
  over the kept frames' points after the floor check (above), so the floor band holds the floor's
  noise and drift; 0.02 m
  (`FLOOR_SIGMA_DEFAULT_M`) with fewer than 200 such points. The older mapper's records take the
  same spread of its kept frames' depth points under the robot (`update.kept_floor_sigma`). A version recorded before oms/2.2 (no `floor_sigma_m`) keeps the
  earlier rule: of the peaks of the volume's flat points (1 cm bins, smoothed over 3) below the
  lowest camera (by 5 cm) holding ≥ 50 % of the highest, the one within 0.10 m of the version's
  floor, else the lowest, its height the mean of the points within 3 cm; else the version's
  floor, else the cameras' heights, else 1 m below the lowest camera; and `floor_sigma_m` 0.02 m.
* **Camera stands.** The cell under every keyframe camera (and the disc of `footprint_radius_m`)
  is free whatever was seen; so is its blind disc: radius `h / tan(depression)` of the bottom
  row's centre ray at camera height `h` — its pose above the floor, or the frame's (camera's)
  `height_above_floor_m` when larger — (0 when that ray looks < 2° below the horizon; at most
  2 m). A disc cell stays occupied only when its highest surface in the band lies more than
  0.10 m above the camera's lowest line of sight there (`h (1 − d / radius)`: a wall, a jamb, a
  table leg the camera could see), and only the cells the camera cell reaches without crossing
  those are freed. Every other cell of the disc is free, cells that rays already made free
  included, and those whose floor nobody saw get `floor_observed` 2. (A straight-sight test
  added once on top of that clipped almost the whole disc on a one-standpoint sweep — 9 cells of
  1248 within 1 m by rule — and the cells already free never got `floor_observed` 2; both are
  gone.)
  This is done at 5 cm for the features and again on the cells asked.
  **`blind_disc`** (oms/2.9; `nav.blind_disc`, `navgrid.mark_stands`): `full` (default) as
  above; `footprint` frees the footprint's disc alone (the blind disc limited to
  `footprint_radius_m` is that disc; without the radius 400 `invalid_request` with
  `details.field` `footprint_radius_m`; a radius of 0 is the camera's own cell); `none` frees
  the camera's own cell alone, not the footprint either, which still decides `narrow`. Another
  word is `invalid_request` (`details.field` `blind_disc`). It is echoed in the header, is part
  of the answer's cache key, and the features are computed on the cells it frees.
  **Never over or past a drop** (`navgrid._past_drop`): a cell is not freed when it is a drop
  cell or the straight segment from the camera to its centre crosses the square of a drop cell,
  tested exactly against every drop cell in the disc's bounding box (a segment that only
  touches a square's edge or corner does not cross it; before, binned rays half a cell apart
  could miss a short corner crossing). This
  holds for the camera's own cell and its footprint too: a camera over a drop cell (an arm's,
  past the worktop's edge) frees no cell. Unlike the straight-sight test removed above, it is
  against drop cells only. A disc cell before the first drop cell is still free by rule: with
  `full`, the strip an edge hides (Drops) inside a blind disc is free by rule, which
  `footprint` and `none` avoid.
* **Resolution.** Passages, regions and frontiers are computed at the volume's 5 cm whatever
  `cell_m` is asked (the layers are then resampled), so they do not change with the cell size.
* **Passages.** Through every free cell on the medial axis of the free space with a clearance
  below 1 m, the chord toward its nearest obstacle and on to the opposite one, refined to the
  shortest within ±10°; kept when it lies in a wall — beyond both ends the obstacle goes on along
  the chord for 0.4 m, no free cell on the line, ≥ 50 % occupied (beside the line included) — and
  ≤ 2 m long; the shortest one per gap (2.5 m let furniture gaps through: 11 → 18 passages on
  the house bench, doors unchanged).
* **A chord must cut the free space** (`navgrid._separates`; bug fix, no API change). Each
  chord (plain, after narrowing, or a door's) is cut together with the chords kept before it and
  judged within 3 m of its midpoint (`SEPARATE_M`), its sides voted as `features` votes (the
  commonest region 1–3 cells off its midpoint each side). *no*: its sides still connect, or one
  side has no part of 0.25 m² (`MIN_REGION_M2`) beside its midpoint: not kept, suppresses no
  other chord of the gap; *beside*: they were apart
  already (a chord beside a kept one): dropped; *pocket*: it cuts off less than 1 m²
  (`POCKET_M2`) on a side: suppresses the chords beside it as before and goes to the global test;
  *cuts*: kept. 3 m holds the detour around an obstacle beside a gap (within a door's width,
  2 m, of it) and is less than a room, so a doorway is not judged through the room's other
  doorways before they are cut; chords that cut only together (two doorways nearer than 3 m)
  still go to the global test unless they cross a kept chord or lie beside one (`_together`). A
  door object takes the best-ranked chord that cuts, else the shortest of a door's width or
  walled that cuts, else its old pick for the global test, unless its midpoint lies within
  0.3 m of a cut chord's; no door object gets a chord when one already found (cut, a pocket's,
  or an earlier door's fallback) passes within 0.6 m of it. **Specks** (`navgrid._specks`):
  8-connected occupied pieces under 0.05 m² (as `DROP_MIN_M2`) with only free cells around them
  count as free in the chord search — no chord ends on one, none is wall evidence — and stay
  obstacles for the regions and for `width_m`: the longest free run along the chord
  (`navgrid._blocked`, sampled every quarter cell), so a chair leg in a doorway still narrows it.
* **Pockets** (`navgrid._pockets`). A region under 1 m² (`POCKET_M2`) that a chord bounds is
  merged, smallest first, into its smallest neighbour across one of its chords, that chord
  dropped, until none is left: a niche, a corner or a slice of a corridor is no place of its own
  (1 m² is about the smallest room a robot is sent to, a WC; 0.25 m², `MIN_REGION_M2`, only
  drops slivers). A closed pit 1.1 × 2 m therefore has no passage (no narrowing; its halves are
  pockets), a 3 m one a single passage; a corridor is cut in parts of 1 m² at least. Passages
  to such pockets, which the old code reported (e305 14, x3_a 19, ax 71 over 20 versions), are
  gone. Region and passage counts over 20 archived versions, before → after: e305 44 → 32
  regions, 23 → 11 passages; rev8_wheeled_depth 12 → 11, 6 → 5; rev9_x3_a 122 → 122,
  113 → 66; rev9_ax_a 137 → 147, 190 → 143. On rev9_ax_a the 1.5 m opening at (0.6, −2.9)
  that vanished at v54 (a blob grown on its west jamb plus specks: the 0.47–0.52 m chords left
  free channels beside them) stays a passage: v54 0.91 m between 25.9 and 20.8 m² instead of one
  53.9 m² region; v55–v58 0.30 m, where the grid shows the blob across most of the opening (its
  free width). Passages that flickered for the same reason now persist (rev9_ax_a (−0.42, −7.2)
  from v41, rev9_x3_a (−3.65, −7.67) v17–v23, (−6.54, −6.77) from v22).
* **Door objects' passages.** For each door-labelled object of the version that no chord passes
  within 0.6 m of: through the free cells within 1 m of it, every 10°, the free chords 0.55–2.5 m
  wide (a 2 m double door) across the gap (their midpoint at least 0.4 of their length from any obstacle) that lie in
  the door's wall line (`navgrid._door_walled`): beyond each end, along the chord for up to 1 m,
  no free cell before 0.4 m of wall is seen (on the line or beside it, perhaps after a stretch
  hidden behind an open leaf), or nothing free at all (a wall wholly hidden), with the wall seen
  beyond one end at least; each end on an occupied cell, or on a jamb hidden behind a leaf
  (unknown, the wall going on beyond it). Of those, the one with most wall seen beyond its ends
  (the wall line, not a chord between two open leaves or across a room's corner), then the
  shortest; failing any, the shortest ending on occupied cells of a door's width (≤ 1.3 m).
* **Narrowest.** Each passage's chord is then replaced by the narrowest free chord beside it
  (from free cells, shifted along its normal by up to ±0.5 m, turned by up to ±20°, both ends on
  obstacles, its midpoint between the walled chord's jambs), of equal ones (within a tenth of a
  cell: leaves open at 90°) the nearest to the walled chord, so that an open leaf or a deep frame
  counts as an obstacle and the jambs stay on the wall line. Its ends, moved half a cell outward (a jamb's face lies inside the cell the chord ends on), are `jambs_m`, their distance `width_m`, its midpoint
  `centre_m`, `normal_deg` perpendicular to it from `regions[0]` to `regions[1]`. `kind`:
  `door` when a door object shaped as a leaf (below) lies within 0.6 m of its jamb segment,
  so `leaves` is not empty; else `opening` (`narrow` is no longer a kind). `narrow`: true when
  `width_m < 2 × footprint_radius_m`, false when not, null without `footprint_radius_m`.
  `leaves[]` (largest first), one per such door object, with its `object_id`: the open leaf the
  grid shows nearest the object's centre (within 0.5 m, `LEAF_MATCH_M`) — the occupied cells
  within the gap's width of the jamb line (off it by > 0.15 m), along it within 0.15 m of the
  gap, in a connected piece spanning ≥ 0.3 m — as its rectangle, else the object's box
  footprint; `intrudes` when it reaches between the jambs. An open leaf the grid shows that no
  door object names is no leaf. `leaf` (deprecated) is `leaves[0]` or null.
* **Passage sigmas** (oms/2.20, map.md §6; `navgrid.passage_sigmas`). Each jamb's covariance is
  an own part, independent between the jambs, plus two correlated parts. *Own*, per axis: c² / 12
  (c the answer's `cell_m`, at least the 5 cm the features are computed on) + D² / (2 n) +, when
  no occupied cell within one cell of the jamb was observed (n = 0), one more c² (`JAMB_UNSUPPORTED_CELLS`);
  D² the mean of (depth noise × horizontal distance to the jamb)² over the *observers* within
  6 m of it (`MAX_RANGE_M`; every observer when none is that near), n the largest
  `observations` count of the occupied cells within one cell of it. *Common* (both jambs, fully
  correlated): σ_p², the mean of the observers' committed `sigma_pos_m`² over 3. *Scale*: s² a aᵀ,
  s the version's `scale_sigma_rel` and a the jamb's offset from the map origin (rank one,
  correlated between the jambs). The observers are the version's frames with depth (no
  `depth_kind` recorded, the older mapper: counted, as monocular), every frame when none has;
  depth noise 1 % for `sensor`, 5 % otherwise. `sigma_jambs_m` is the larger jamb √trace;
  `sigma_centre_m` √trace of (Σ₁₁ + Σ₂₂ + Σ₁₂ + Σ₂₁) / 4; `sigma_width_m` √(uᵀ(Σ₁₁ + Σ₂₂ − Σ₁₂ −
  Σ₂₁)u), u along the gap from jamb to jamb: the common part cancels, the scale's gives
  s × the jamb distance.
* **To a never-observed side.** A chord with a region on one side only — beyond it a sliver
  smaller than a region, then unknown — is a passage `regions [a, null]` when a frontier has a
  cell within 1 m of its centre (`PASSAGE_FRONTIER_M`), not more than 0.1 m behind the jamb line;
  `frontier` names it (null otherwise), and `normal_deg` points toward the unobserved side.
  Without such a frontier (the far side seen and closed) it is no passage. The narrowest-chord
  search never ends a chord on an unknown cell: where nothing was seen there is no jamb.
* **Door objects** (map.md §5). A door object is a leaf: an upright box thinner than 0.20 m
  across (`detect.DOOR_LEAF_MAX_M`; an open leaf seen at an angle measured 0.17 m), so standing
  vertical, and at least 0.6 m tall (`DOOR_LEAF_MIN_M`); a door-labelled box of another shape is
  not listed. Detections naming an opening (`detect.PASSAGE_LABELS`: doorway, gate, opening,
  archway, entrance, door frame) are never objects, nor merged with doors; every door-labelled
  object of a version still hints where to look for a passage (above).
* **Regions.** The chords are cut out of the free cells; each connected part of ≥ 0.25 m² is a
  region (a chord whose two sides stay connected is dropped). `polygon_m` its outer boundary,
  `coverage_share` its cells with `floor_observed` 1 over its free cells plus the unknown cells its
  boundary encloses (holes filled).
* **Frontiers.** Free cells next to an unknown cell (or the grid's edge), in 8-connected runs of
  more than 0.3 m; `region` the region most of its cells belong to (cells on a cut: the nearest region).
* **Ids.** `derived/ids.json` registers every region, passage and frontier answered; a new one
  takes the id of the registered one of its kind whose centre lies within 0.75 m (regions, area
  within a factor 2), 0.3 m (passages) or 0.5 m (frontiers), else the next id.
* **Objects.** `nav.object_regions` is the hook the objects read (O8) calls: the region an
  object's footprint overlaps most; one overlapping none but on a region's boundary, the region
  its footprint plus one cell overlaps most; else the region of the cameras that saw it, else
  null.
* **Points.** The fused cloud in the map frame (with its object ids and colours) inside the box,
  one point per `voxel_m` voxel (`core.geometry.voxel_downsample_indices`), then, above
  `max_points`, the budget grid of `core.geometry.budget_voxel_indices` (`truncated: true`).

**Encodings.** Every `Binary` is little-endian, row-major, base64: `state` uint8 (0 unknown,
1 free, 2 occupied), `observations` uint16, `height_m` float32 (NaN: none), `floor_observed` uint8 (0 not seen, 1 seen, 2 free by rule, 3 a drop: occupied, `height_m` negative),
shape `[rows (y), cols (x)]`; cell `[r, c]` covers x `origin_m[0] + c·cell_m` to `+cell_m`, y
likewise with `r`. Points: `xyz` float32 `[n, 3]`, `object_id` uint32 `[n]` (0: none), `rgb`
uint8 `[n, 3]`.

### Frame analysis (O7)

`POST /api/frames/analyse` (api.md §7; `service.analyse`, `mapping.analysis`) analyses one frame
and changes nothing: no map, camera, version, job or id registry is written, and its one scratch
file (the frame as the models read it, `<data>/oms/work/analyse-*/`) is removed with the answer.
It is an update's own code on one frame, kept nowhere.

* **The frame.** Taken as an update takes one: rectified to its camera's canonical pinhole, its
  ignored pixels (the camera's mask, sent inline or kept with the map's camera, and the frame's
  own) filled for the detector and giving nothing anywhere: no detection (one with more than half
  its mask on them is dropped, `IGNORED_DETECTION_MAX_SHARE`), no point, no beam, no depth, no
  mask pixel. For a camera that is not its canonical pinhole, the pixels of that pinhole the
  image does not reach are ignored too, and the pixels of the image that pinhole does not cover
  give nothing (as in a map). A canonical JPEG without ignored pixels reaches the models as sent,
  so its detections are an update's of the same frame. An image, depth image or mask that is not
  the camera's size is `invalid_request`: there is no input status here.
* **Depth.** The depth image, read with the camera's `depth_scale_m`, when it holds a value;
  else the monocular model's on its 640 px grid (`MONO_GRID_SIDE`).
* **Frame of the outputs.** `map` with `map` and `T_map_cam`; `client` with `T_map_cam` alone
  (the pose's own frame, taken as gravity-aligned with z up); else `gravity_camera`: the camera
  at the origin, z up along the gravity the model sees (GeoCalib, refined by the floor plane),
  x the viewing direction (`anchored.first_camera`, the first-camera rule). A request with `map`
  answers from the map's latest version, held until the answer ends (map.md §2 Holds); the
  `Analysis` body has no `map_version` field.
* **Scale.** In the map frame the version's `scale_source` and `scale_sigma_rel`. A depth image
  is taken as it is (an anchored map fuses depth images as they are: their correction to the map
  is 1). A monocular depth is brought onto the map: on a map whose `scale_source` is
  `camera_height`, when the camera gives `height_above_floor_m` and the frame shows a measurable
  floor plane, by that height over the camera's height above its own floor plane
  (`analysis.height_factor`, the floor check's scale of map.md §2: the scale an update gives the
  same frame's content, so the analysis of a view on the map and without it agree: on
  `dev_ainex_loop2` replayed, its 17 keyframes analysed at their odometry poses, this factor put
  the ranges at 1.04 × the truth, the sent 0.37 m over the true 0.355 m, in the 16 with a floor
  plane, where the cloud's factor gave 0.83–1.31 × and, before the floor fix, the height above
  the version's floor 1.26–2.30 ×), while that factor lies within the monocular scale bound,
  `MONO_FLOOR_BOUND_REL` = 0.30, of the map's monocular depth scale k (as the floor check judges
  an update's frame, api.md §7): k is recorded with each anchored version
  (`mono_depth_scale`, the engine's `ScaleState.k`); beyond the bound, and on a version
  recorded before it (or by the older mapper) without k, the cloud's factor below; else by the median ratio of
  the map's cloud, as
  the pose sees it, to the frame's depth at the same pixels (`analysis.map_factor`: a cloud
  point is seen when it is the nearest of its cell of a 64-cell grid, within 5 %; at least 200
  such points, a factor within 0.5–2); when the pose sees too little of the cloud, by the
  camera's height above the version's floor at that pose over its height above its own floor
  plane (`analysis.height_factor`); else it stays the model's
  metres. Without a map frame: `depth` (σ 0.01, `DEPTH_SIGMA_REL`) with a depth image; else
  `camera_height` when the camera gives `height_above_floor_m` and the frame shows a measurable
  floor plane (the same factor; σ = `height_sigma_m`, default 0.02 m, over the height); else
  `monocular` (σ 0.65, `MONOCULAR_SIGMA_REL`, oms/2.12). A camera height with no floor plane
  in view cannot scale the frame: it
  is `monocular`. With `frames` (oms/2.11) a monocular depth may take `baseline` instead
  (*Motion stereo* below).
* **Floor.** The version's `floor_z_m` and `floor_sigma_m` in the map frame. Elsewhere the
  frame's own floor: the plane the floor check takes (`anchored.own_floor`, *Which plane*
  above: with real support, the one near the camera's height within the same `floor_band` as
  the scale and the scale check, of the depth's kind and `height_sigma_m`, else the widest
  plausible), the lowest one without a height; without such a plane, the camera's
  height below it; else unknown: no object is grounded on it or dropped as the floor, and the
  range scan takes it 1.0 m below the camera (`analyse.DEFAULT_CAMERA_HEIGHT_M`).
* **Scale check** (oms/2.8, api.md §7). Outside the map frame, with the camera's
  `height_above_floor_m`, the response's `scale_check` is measured on the frame's raw depth: the
  depth image's, else the monocular model's own metres, taken before `height_factor` rescales it
  (`analysis.scale_check`). The floor plane is the floor check's rule, `anchored.own_floor_plane`
  (`own_floor`'s plane and its unit normal: the plane nearest the sent height among the large
  horizontal planes below the camera), so the check and the scale agree on which plane is the
  floor. `floor_inlier_share` is the share of the frame's valid depth pixels (finite and above 0:
  depth edges included, ignored pixels already out) whose distance to that plane (its fitted
  normal, not exactly level) is within `FLOOR_PLANE_TOL_REL` = 2 % of the plane's height, the
  tolerance the plane was fitted with (`anchored.floor_share`). The values are rounded to 4
  decimals. A depth image with no value is none: the source is then `monocular`. It is not
  produced in the map frame (the map's floor is the version's, and the depth is aligned onto the
  map), nor when the sent height is not above the floor (<= 0, ignored as for the scale).
  `floor_tilt_deg` (oms/2.10) is the angle between that plane's normal, in the raw depth, and
  the up axis used (the pose's; the estimated gravity in `gravity_camera`), rounded to 3
  decimals, null without the plane: the tilt measured before any turn (below). Only a plane
  within `FLOOR_TILT_DEG` = 10° of the up axis is a floor plane at all, so a depth tilted
  further shows none and is used as measured.
* **Horizontal from the pose** (oms/2.10, api.md §7; `analysis.horizontal`). With `T_map_cam`
  (frame `map` or `client`) and a monocular depth, the frame's floor plane is found in the raw
  depth levelled by the pose's rotation (the floor check's choice, `own_floor_plane`, near the
  sent height within its `floor_band`; the lowest plane without a sent height). When its normal
  lies more than `TILT_K_SIGMA` × `sigma_tilt_deg` (3 × 2° by default,
  `SIGMA_TILT_DEFAULT_DEG`) from the pose's up axis, the depth is lifted with the pose's
  rotation preceded by the smallest rotation taking that normal onto +z (`onto_up`, about a
  horizontal axis): a turn about the camera centre, so every range and the plane's distance
  stay, and the scale is still the sent height over that distance (only the floor's height is
  fitted, now along the up axis). The turned rotation replaces the pose's for everything the
  depth gives: the scale on the floor (`height_factor`), the floor (`own_floor_z`), objects,
  points, the range scan, and `centre_cam_m` (taken back through the same rotation, so it is
  the box centre in the frame the depth's pixels were lifted from). It does not replace it for
  `map_factor`, where the map's cloud is projected into the image: that compares ranges, which
  the turn keeps, at the pixels the image really sees them. The depth output is the depth per
  pixel, unchanged by the turn. A sensor depth, a depth without a measurable floor plane and
  the `gravity_camera` frame (whose up axis is the gravity the model estimates, already refined
  by the floor plane) are used as measured. The update path (map.md §2) is unchanged: this is
  frame analysis only.
  *Measured* (2026-11-15, M3 Pro, a scratch service on the resident inference server, the 15
  keyframes of `dev_ainex_loop9` — the humanoid's head camera, 0.37 m high, 18.7° down — at
  their robot poses, with their per-frame ignore masks, `range_scan` alone): the floor of
  MoGe's depth tilted 2.9–8.1° from the robot's up axis (median 5.2°). The four beyond 6° were
  turned: their median obstacle range went from 0.50–0.62 m as measured (the floor rising into
  the obstacle band, 27–48 beams under 0.5 m in two of them) to 1.02–1.85 m, the as-measured
  ranges 0.32–0.44 × the turned ones per beam, and the turned medians within 0.02–0.30 m of
  those of the same frames analysed without a pose (GeoCalib's gravity refined by the floor)
  but one (1.02 against 1.71 m). With `sigma_tilt_deg` 1 (3° bound) 13 of the 15 frames were
  turned, and the medians of the 4.4–5.7° frames went from 0.62–0.79 m to 1.07–1.68 m, nearer
  their gravity-frame ones (1.05–2.72 m): a client whose pose's tilt is good to 1° should send
  it. A range scan with a pose took 0.87–0.99 s per frame (0.74 s before, *Measured* below:
  the floor plane is now looked for once more, before the scale).
* **Objects.** The detections are lifted and filtered as a keyframe's
  (`anchored_objects.observe`: exclusive masks, no support fringe, no floor named as an object,
  no opening, nothing nearer than 12 cm, no mask over 40 % of the image), boxed as a sighting is
  (`fit_object_obb`, floor-standing classes grounded on the floor); a box under 3 cm
  (`MIN_OBJECT_M`) and a door that is no leaf are no objects. The detector is asked from
  `request_floor(min_score)` (0.5 from the default threshold up, 0.05 below it), overlaps are
  resolved among everything it returns, and only then are the objects below `min_score`
  dropped: an object never depends on the threshold. The closer look and the label scores of a
  map update (`look_closer`) are not run: one detector call per frame. `sigma_centre_m` and
  `extent_seen` are a map object's with this one sighting (the pose's sigma taken as 0: the
  request carries none; no support plane is looked for, so `z` is `full` only when seen from
  the side). `detected_as` is the one label. `bbox_px` is the bounding box of the object's
  pixels (its `mask`: its exclusive mask, without ignored pixels), in the pixels of the image as
  sent, as `[x_min, y_min, x_max, y_max]` with the maxima exclusive; an object without a pixel
  there is not returned.
* **Ids.** In the map frame a detection takes the id of the map object it matches
  (`anchored_objects.match`, the update's association, against the objects read's records that
  are not `struck`, each with its box and the version's cloud points that carry its id); the
  others, and every detection elsewhere, take local ids from 1 000 000 in the detections' order
  (score first). A local id's `color` is the palette colour of its rank (1 000 000 takes id 1's:
  the palette is built id by id), so it stays a pure function of the id.
* **Labels.** Prompts are the default vocabulary, the map's (`map` given, with or without a
  pose) and `labels`, equal ones once (`detect.prompts`); with `labels_only` the labels alone,
  equal ones once, a label equal to a default one in the wording the detector knows for it
  (`detect.own_prompts`: `computer mouse` is shown as `mouse`). The background prompts (`wall`,
  `floor`, …) are then not shown, and a detection named as one is never reported. A detection's
  `label` is the first client label equal to its label or to the prompt it was detected as
  (`analyse.client_form`), in the client's form (trimmed), else the label as the map reports it.
  `matches` compares by map.md §5 equality on those labels; `labels` (an empty list too) adds
  `objects` and `matches` to the answer. `labels_only` without labels, or with an empty list, is
  `invalid_request` (`details.field: "labels_only"`).
* **Points.** Every pixel with a valid depth that is no flying pixel (the cloud's edge rule) and
  not ignored, with the id of the object whose points it was lifted into (the pixels a mask
  loses in lifting stay 0) and its colour; one point per `voxel_m` voxel (the first), all of
  them with 0. There is no cap.
* **Range scan.** One beam per bearing k × `bearing_step_deg` in (−180, 180], the whole circle
  (a beam the frame does not see is `unseen`), each holding the points nearest its bearing; when
  the step does not divide 360 the two end beams share what is left at ±180. At least 0.1°
  (3600 beams; smaller: `invalid_request`). `obstacle`: the nearest point within `z_band_m`
  above the floor and above the floor band (max(0.06 m, 3 × the floor's sigma), which is floor,
  map.md §6); else `floor_end`: the farthest point within the floor band; nearest and farthest
  are the beam's third point, so one or two flying pixels are no surface. Ranges are horizontal,
  from the camera, with no cap. `z_band_m` needs its top above its bottom.
  **Unsupported beams** (oms/2.10; `reconstruction.pointcloud.supported_pixels`,
  `analysis.range_scan`). Only the points of supported pixels hold a return: a valid depth more
  than `BEAM_MARGIN_PX` = 3 px (Chebyshev) from every pixel without depth (the model's
  low-confidence pixels, which MoGe's validity mask leaves at 0 — its mask is binary, so this
  is the confidence there is; a sensor's holes; ignored pixels, whose edge is the model's blend
  with what they hide — the robot's body, a real near surface the model saw unaltered: their
  border is a depth edge, its first unignored pixel flagged by the flying-pixel rule (the jump
  to 0) and the margin added, 4 px in all as around any other occlusion; no wider margin, since
  the model now blends across the body's outline as across any occlusion, and the mask's
  nearest resampling onto the depth grid moves its edge by under one cell) and from every depth
  edge (the flying-pixel rule, a 4 % jump in a 3 × 3
  window), and outside the image's outer `BEAM_BORDER_REL` = 2 % of its larger side (13 px on
  the 640 px grid). A model's depth blends across an occlusion over a few pixels, wider than
  the 3 × 3 window, and its depth bends at the border (`reconstruction.borders`: up to 6 % in
  the outer 15 %, which is a scale error, not a phantom; the band here only drops the outer
  rows and columns where the bend and the resampling are largest, keeping the beams of the
  whole field of view). An obstacle return is the nearest point whose window — itself and the
  points up to max(`RETURN_TOL_M` = 0.05 m, `RETURN_TOL_REL` = 5 % of its range) beyond it —
  holds at least `MIN_BEAM_SUPPORT` = 12 supported points, its range that window's third point
  and its `support` their number; a floor end needs as many supported floor points in the
  beam, all of which hold it (`support`). A beam whose returns are all unsupported is
  `unseen`, `support` 0, never a short-range `obstacle`; one with no supported obstacle return
  but a supported floor is a `floor_end`. 12 pixels: a 1° beam is 4–5 px wide at the image
  centre on the 640 px grid at fx 270 (0.5 px at the 0.1° minimum step), so a wall or a chair
  leg at a few metres holds tens to hundreds of pixels, while a phantom of a few pixels along
  an edge does not; the table scene's and the humanoid's walls hold 30–900 (the smoke test
  above: median support 24–879 a frame).
* **Depth output.** The schema's `Binary` (`uint16`, the image's rows × columns, 0 = no value)
  in millimetres (metres = value × 0.001, fixed, whatever the camera's `depth_scale_m`, with
  which the input is read; a non-finite value is 0, beyond 65.535 m it saturates), at the outputs' scale, on the pixels of the image
  as sent (nearest); a monocular depth is resampled from its grid.
* **Motion stereo** (oms/2.11, api.md §7; `mapping.motion`, `reconstruction.stereo`). The
  method is the one the evaluation chose (`reports/motion_stereo_eval.md`, method `b2`, §9),
  without its optional plane sweep. `frames[]` are other images of the request's camera, each
  with `T_ref_frame` (its optical frame's pose in the reference's, metres) and its sigmas; at
  most `MAX_MOTION_FRAMES` = 4 (the schema's `maxItems`), each the camera's size (else
  `invalid_request`, `details.field` `frames[i].image`; a missing part too; a `T_ref_frame`
  that is no rigid transform is `frames[i].T_ref_frame`). Each is rectified to the canonical
  pinhole as the reference is and loses the **camera's** ignored pixels (its inline or stored
  `ignore_mask`, and what the canonical pinhole does not reach) combined with its own optional
  `ignore_mask` (oms/2.11: a part name, 8-bit PNG, non-zero = ignore, the camera's size, else
  `invalid_request` with `details.field` `frames[i].ignore_mask`; a missing part too), as the
  request's own `ignore_mask` is for the reference (the request's is the reference's alone).
  No model runs on the other frames: MoGe-2 runs once, on the reference, as before.
  1. **Matches.** Registration's SIFT (`anchored.features`: RootSIFT, 4000 features, contrast
     0.01, none on ignored pixels) and ratio-test matches (`anchored.match`, ratio 0.8, one per
     reference keypoint); fewer than `motion.MIN_MATCHES` = 12 is `no_overlap`.
  2. **Pose.** The relative pose minimising the matches' Sampson distances (pixels over
     `MATCH_SIGMA_PX` = 0.7; Cauchy at 3, then Huber at 1.5 on the inliers within `INLIER_PX` =
     3 px), with the sent pose as a Gaussian prior (`sigma_rot_deg` on the rotation,
     `sigma_pos_m` on the translation). It starts from the sent pose and from the matches' own
     essential matrix (RANSAC, `cv2.recoverPose`), the start with more inliers winning: a
     rotation sent 10° off is found 10° off (the evaluation's prototype started from the sent
     pose only, which a 10° error pulls into a wrong minimum). |t| is not observable: the
     refined translation keeps the sent length, its direction refined. `sigma_rot_deg_post` is
     the largest rotation sigma of the Gauss–Newton posterior (prior included);
     `rotation_change_deg` the angle between the refined and the sent rotation. A sent
     translation under 0.1 mm (`MIN_BASELINE_M`) has no epipolar geometry: `baseline_short`,
     nothing refined (null fields).
  3. **Status**, in this order: `no_overlap` (fewer than 12 matches or inliers);
     `pose_inconsistent` (`rotation_change_deg` > `POSE_K_SIGMA` = 3 × `sigma_rot_deg`: its
     points are not used); `baseline_short` (`sigma_pos_m` / |t| > `BASELINE_SIGMA_REL_MAX` =
     0.10, the client's `sigma_pos_m` being its sigma along every axis); `too_few_points`
     (fewer than `BASELINE_MIN_POINTS` = 30 triangulated inliers with σ(ln z) below
     `BASELINE_POINT_SIGMA_MAX` = 0.25); else `used`. `points` counts those triangulated
     points for every status that triangulated (0 otherwise).
  4. **Triangulation** (`stereo.triangulate`): the midpoint of the two rays; σ(ln z) =
     hypot(0.7 px, σ_rot · f) over the pixels the point moves in the other image per unit ln z.
  5. **Depth.** The points of every `used` pair, pooled into one fit (the evaluation measured
     pairs only; pooling is its inferred recommendation), fit the model's depth in ln z: a scale
     and a slope (`fit_scale`, inverse-variance σ² + spread² weights, Huber 1.5, |slope| ≤ 0.6),
     then the bilateral sparse-to-dense correction (`sparse_dense`: per pixel the weighted
     residual of the 16 nearest points within 75 px, Gaussian `S2D_RADIUS_PX` = 25 px in the
     image and `S2D_LNZ` = 0.15 in ln z, shrunk to 0 with weight 1 / `S2D_PRIOR`² = 1 / 0.10²).
     That depth replaces the model's for every output (`depth`, `points`, `objects`,
     `range_scan`) and for the horizontal (oms/2.10: its floor plane is found and turned in the
     stereo depth, whose floor the correction has already straightened; the scale check stays
     on the model's own metres, as api.md §7 defines it).
  6. **Scale.** With a `used` pair: `baseline`, `scale_sigma_rel` = hypot(σ_t/|t|, the fit's
     standard error, the robust spread of the points about the fitted depth); with several used
     pairs σ_t/|t| is theirs combined by their share of the points (sqrt Σ (n_i/N)² s_i²).
     Without one, `baseline_short` pairs holding 30 good points give the shape alone, which then
     takes the camera height's scale (`camera_height`); without a sent height, or without a
     floor plane in that shape to take it on, the frame is analysed exactly as one frame
     (`monocular` or `camera_height` on the model's depth).
  * *Constants* (`mapping/motion.py`, `reconstruction/stereo.py`): `GATE_PX` = 4 (first inliers:
    within 3 prior rotation sigmas as pixels + this), `MAX_EVALUATIONS` = 60 per least-squares
    pass, `MIN_PRIOR_SIGMA_ROT_DEG` = 0.05, `MIN_PRIOR_SIGMA_POS_M` = 0.0005,
    `RANSAC_CONFIDENCE` = 0.999 (the essential matrix), `CAUCHY_SCALE` = 3, `HUBER_SCALE` = 1.5;
    `MIN_TRIANGULATED_Z_M` = 0.05, `PARALLAX_STEP` = 0.01, `FIT_MIN_POINTS` = 6,
    `FIT_ITERATIONS` = 8, `FIT_HUBER` = 1.5, `FIT_SLOPE_MAX` = 0.6, `SPREAD_MIN` = 0.02,
    `S2D_NEIGHBOURS` = 16, `S2D_POINT_FLOOR` = 0.03 (a point's σ(ln z) in the correction's
    weights is at least this), `S2D_RADIUS_PX` = 25, `S2D_LNZ` = 0.15, `S2D_PRIOR` = 0.10.
  7. **Baseline check** (outside the map frame, with `frames` and `height_above_floor_m`):
     `baseline_scale_ratio` is `height_factor` of the baseline depth (the sent height over the
     camera's height above its floor plane: the camera-height scale over the baseline one) and
     `sigma` = hypot(`scale_sigma_rel`, max((`height_sigma_m` or `DEFAULT_HEIGHT_SIGMA_M`) /
     height, `MIN_SCALE_SIGMA_REL`)) — both the sigma of ln of the ratio (that second term is the
     `scale_sigma_rel` the outputs take with the camera height); when |ln ratio| > `BASELINE_CHECK_K_SIGMA` = 3 × sigma the outputs take the
     ratio (`camera_height`, σ the height's, `used: camera_height`). Without a floor plane (or a
     ratio outside 0.2–5) the ratio and sigma are null and the baseline stays. Without a used
     pair the check is `{null, null, used}` with `used` what the outputs use: `camera_height`,
     or `monocular` when no floor lets the height scale the frame (`scale_source` the same).
  * **Beside a depth image** the depth is the sensor's: the frames are matched, refined and
    reported, the depth is not changed, `scale_source` stays `depth` and there is no
    `baseline_check` (api.md §7 "Beside other depth"). **In the map frame** the stereo
    depth (or shape) is brought onto the map as a monocular depth is (by the map's own rules
    above; its camera-height factor is then compared with the map's monocular scale k, which
    a near-metric stereo depth may fall outside of, leaving the cloud's factor): the scale
    stays the map's and there is no `baseline_check` (api.md §7 "Beside other depth").
  * *Evaluation* (synthetic AiNex scenes with exact truth, `reports/motion_stereo_eval.md`
    §4–§8): obstacles 1.0 / 3.0 / 4.9 % median error at 0.2–0.5 / 0.5–1.0 / 1.0–1.5 m on side
    steps with an exact pose, 2.6 / 9.0 / 16.3 % on head pans of the 5.7 cm neck, against 5.2 /
    10.0 / 23.3 % for MoGe-2 at the true camera height; rotation after refinement 0.02–0.05°;
    the scale as good as |t| (`scale_sigma_rel` rule covering 79–82 % within 1σ); missed near
    obstacles in the range scan 35 → 5 % with the sent floor; 0.26 s of CPU after MoGe per
    frame (median), each further frame about +0.25 s. *Tests* (`tests/unit/test_motion_stereo.py`,
    the same kind of scene rendered analytically, a fake model depth 0.8 × z^0.9 bent ±6 %):
    obstacles 0.2 / 0.4 / 1.4 % on the 10 cm side step with its exact pose (the model alone
    12.8 / 19.6 / 19.0 % in its metres, 5.9 / 2.5 / 2.3 % at the true scale), 1.7 / 6.3 /
    7.5 % on the 30° pan sent 1° off (rotation refined to within 0.1°, 0.03° measured);
    `pose_inconsistent` at 10° off with σ 1°, refined to the truth and used with σ 5°; the step
    sent 1.4 × too long: `baseline_check` ratio 0.71, beyond 3 σ, outputs on the camera height
    within 4 %.
  * *Measured* (2026-11-15, M3 Pro, heavy lock held): motion stereo's CPU work after the model
    (`motion_stereo`, warm, the test scene) 0.35 s for one frame and 0.49 s for four (the
    evaluation's prototype: 0.26 s); through a scratch service on the resident inference server
    (MoGe-2), the test scene's step pair: 0.95 s for the frame alone, 1.15–1.44 s with the
    other frame (analysis stage), obstacles 12.1 / 5.9 / 9.7 % alone with the camera height
    and 0.5 / 0.6 / 2.0 % with the step (`baseline`, `baseline_check` ratio 1.01, σ 0.09).
* **Depth sigma** (oms/2.11, output `depth_sigma`). σ(ln z) per pixel of `depth`, `uint16`,
  value × 0.001 (`SIGMA_OUTPUT_UNIT`), 0 where `depth` is 0, on the image as sent. With motion
  stereo: hypot(`scale_sigma_rel`, the correction's local sigma), the local sigma being
  sqrt(1 / (Σ the correction's weights + 1 / spread²)): the fit's spread far from every point,
  less near them (the evaluation's rule: the interpolation's variance at corrected pixels,
  hypot(scale sigma, spread) elsewhere). Otherwise, also for one frame: hypot(`scale_sigma_rel`,
  the depth's own relative noise: `MONO_DEPTH_REL` = 0.05, `SENSOR_DEPTH_REL` = 0.01).
* **Concurrency.** The request runs in the service's thread pool beside the job worker; its
  inference requests are interactive ones, served before a job's waiting fusion requests
  (inference.md, single worker). A depth image with a pose needs no model for `points`,
  `range_scan` and `depth`; without a pose the gravity comes with the monocular depth
  (`Backend.infer`), also beside a depth image.
* **Timings.** `timings.analyse_per_frame` is the analysis stage of each request (the
  `Server-Timing` stage `analyse`), upload and validation aside.
* **Measured** (2026-11-13, M3 Pro, heavy lock held, a scratch service on the resident
  inference server, `examples/ainex-captures` at 640×480 with the camera inline, no pose, no
  depth image: monocular depth, gravity and detection): 1.33–1.70 s per frame with objects,
  masks, points, range scan and depth (median 1.4 s; upload and validation 1–2 ms); 0.74 s for
  a range scan alone with a pose (monocular depth, no detector). The first request with a new
  prompt list took 3.4 s (labels alone) to 6.5 s (the service's first request, the defaults
  with three labels): the detector embeds a prompt list once and keeps the embeddings of 16
  lists (`server/models/seg_yoloe.py`), so a client that changes its `labels` on every request
  pays that each time. The C12 target is 3 s under load.

### O5 and O6 measured (2026-11-10, M3 Pro, served from the working tree, heavy lock held)

* **Wheeled-base bench** (in process; a 12 × 8 m house of six 4 × 4 m rooms joined by five
  0.9–1.0 m doors, furniture with legs; a base tour at 0.25 m camera height, f 655.8 at 640×480,
  sweeps every 30° and drives every 0.4 m, 81 frames; depth on a 320×240 grid with a per-frame
  scale error σ 2 %, a smooth ±3 % field and 0.3 % pixel noise; poses off by σ 2 cm / 0.5°; the
  map 4 cm off the floor plan; walls 2 cm and 10 cm thick). The replay's C9 shares, before → now:
  floor error 25 → 0.6 mm; camera cells and blind ring free 0 → 0.73–0.74 (the rest hold table
  and chair legs the camera saw inside its disc); doors found 1/5 → 5/5, geometry 0.8;
  band_occupied 0.84 → 0.92 (2 cm walls), 0.92 → 0.97 (10 cm); floor_observed 0.53 → 0.60;
  grid agreement 0.85 → 0.86–0.87. With heavier depth noise (scale σ 3 %, field ±4 %, 1 % pixel
  noise, poses 3 cm / 1°) doors 5/5, geometry 0.4–0.6, band 0.97–0.99, agreement 0.78–0.79.
  `GET grid` layers + stands + features 0.26–0.5 s.
* **Locate bench** (the same house, textured renders, keyframes every frame but every fifth,
  held-out frames located): keyframes off by 2 cm / 0.5°, monocular-like depth: median 3.7 cm,
  0.55°, error/σ median 0.63 (p90 1.25), ambiguity null on every right frame; keyframes off by
  5 cm / 1.5° with low texture: 20/20 located (6/20 at OpenCV's default SIFT contrast), median
  9.7 cm, error/σ 0.85 (p90 1.1), ambiguity null on 10 of 11 right frames. An in-place sweep is
  unbiased (median 0.5°) when its keyframes are; keyframes whose yaws are over-counted by 10 %
  give a 10° error that locate inherits: its sigma is then only as honest as the keyframes'.

* **Locate, `examples/ainex-captures`** (640×480, camera height 0.34 m; measured with the fx 270
  sent then, which the photos contradict: *Reference captures' cameras*, 430): a map of the 64
  frames other than every fifth registered 21 of them (this base's registration); of the 15
  held-out frames 8 were located, 6 `no_overlap` (their headings, left 90°–210° and right
  90°–120°, have no keyframe in that map) and 1 `few_features`. Latency per frame over HTTP
  (upload included) median 0.3 s, max 0.55 s. The map's keyframes disagree with each other by
  10–30° about the same view (single-keyframe fits of one frame range over 40°): the located
  frames report `sigma_rot_deg` 3.8–24° and `sigma_pos_m` 1.1–4 cm from that spread, and one
  (`065_right_060_down`) a rival 34° away with 0.6 of its support (`ambiguity`). Against a map of
  all 79 frames (aligned on 17 shared keyframes, 1.3 cm rms) only one held-out frame has a
  reference: 0.8 cm, 5.5° (σ 3.5 cm, 14.7°).
* **Locate, `examples/office_sequence`** (12 MP): a map of 11 photos, the 2 held out located,
  0.5 s each; against the map of all 13 (aligned 5.5 cm rms) 4.8 cm / 0.26° and 13 cm / 1.9°,
  with σ 9.5 cm / 2.2° and 10.4 cm / 1.6° (median error/σ 0.8 in position, 0.6 in rotation; the
  reference itself is uncertain by its 5.5 cm alignment). No ambiguity.
* **Synthetic room** (`tests/synth/scene.py`, exact depth): 8 frames between 12 keyframes located
  within 0.1–0.5 cm and 0.02–0.1°, 50–90 ms each; a symmetric twin view gives `ambiguity` at 180°,
  and a prior or the camera height picks the right one (`tests/unit/test_relocalize.py`).
* **Grid.** Derivation of a version (volume, features, triangulation): 1.8–2.7 s for 11–23
  keyframes. `GET grid` 9–25 ms on these maps; on a synthetic 15 × 15 m house of nine rooms
  (108 frames at 640×480, a 340 × 340 grid at 5 cm) 0.20 s in process for layers, stands and
  features, with 11 of its 12 doors found (0.89–0.90 m; one narrowed to 0.5 m by a box beside it;
  the missed one has a box 5 cm in front of it) and two spurious passages beside boxes. Camera cells free: 23/23 (ainex) and 13/13 (office). `GET points` of a
  10 m box 35–330 ms. The two-room scene of `tests/synth/rooms.py` gives the door exactly: width
  0.90 m, jambs at y 1.50 and 2.40, normal 0°/180°, kind `door` (then a door-shaped gap; since
  oms/2.2 `opening` unless a door object names a leaf); with an open leaf 0.85 m, leaf reported
  (since oms/2.2 with the leaf's door object).

### Locate outliers and wide doorways measured (2026-11-10, M3 Pro, in process)

* **Repeated rooms** (the wheeled-base house with every room alike — texture and furniture —, a
  123-frame tour, keyframes off by σ 3 cm / 1° and one in ten by a further 0.25 m / 6° their
  sigmas do not state, monocular-like depth; 30 held-out frames, without and with a prior off by
  σ 5 cm / 2°). Before (the merged locate line): 30/30 located, p90 position error 8.0 m, 7 poses
  outside 3 σ with a 3 cm sigma (a twin room 4–8 m away; with a prior, `consistent_with_prior`
  false but the sigma tight). The causes, by ablation: the right room's hypothesis was often
  missing (only the 6 best keyframes were fitted alone) or had a third of the wrong room's support
  (the prior needed 0.6 to pick it), and sigmas covered only a rival of ≥ 0.6 support, never the
  prior; AP3P, the joint refinement and the sigma floors change nothing measurable (13 wrong rooms
  of 30 with each removed), contrast 0.01 against 0.04 gives 13 against 7 wrong rooms without a
  prior, the prebuilt index only latency. After (place fits, a prior fit, the prior picking at
  0.25, sigmas covering rivals ≥ 0.25 and a disagreeing prior): without a prior 30/30 located, 13 in a twin room (no
  image can tell the rooms apart) but every pose within 3 σ of the truth (10 of the 13 with
  `ambiguity`, the others with sigmas covering a weaker rival); with a prior every frame in the
  right room, median 4.5 cm, p90 9.8 cm, max 0.23 m, none outside 3 σ (the sigmas then cover the
  twin room: `ambiguity` set on most frames, as the spec asks of a rival with comparable
  support).
* **The same house without repetition**: unchanged positions (median 4.3–4.4 cm, p90 11.6 cm, none
  outside 3 σ), `ambiguity` null on 24 of the 25 frames within 0.10 m / 5° as before, error/σ
  median 0.33–0.42 (0.41–0.44 before).
* **Low texture** (the earlier locate bench, keyframes off by 5 cm / 1.5°): 20/20 (16/20 at the lowest texture) as before, median 9.3 cm,
  error/σ median 0.87 (p90 1.0); default texture 20/20, median 3.7 cm, error/σ 0.59 (p90 1.02),
  ambiguity null on all 18 right frames; latency p90 0.14–0.58 s per frame.
* **Wide doorways** (two rooms, doorways 0.8–2.0 m with one leaf (< 1.2 m) or two, open 90° into
  the observer's room or the far room, cameras 1–2 m from the door at 1.0 m and 0.25 m height,
  door objects on the leaves or at the gap; 24 cases per direction): leaves into the observer's
  room, passages within 0.3 m, centre within 0.10 m and width within 0.10 m of the clear width:
  4/24 → 23/24 (door objects on the leaves or at the gap); leaves into the far room 8/24 (13/24
  with the object at the gap) → 24/24. Without door objects 0–1/24 (into the observer's room):
  the wall beside the jambs hides behind the leaves, and the plain rule needs it seen beyond both
  ends. The 2 m double door: width 1.95 m (clear 1.92 m), centre 7 cm off the gap's along the
  normal (the jamb line lies inside the cell), jambs at y 1.03 and 2.98, both leaves. With a
  depth range of 2.5 m (3 m) only 12/24 (15/24): from 2 m the doorway itself and the far side
  stay unknown, so no far region exists (measured before oms/2.2: such a doorway is now a passage
  `regions [a, null]` when its far side's frontier lies within 1 m). House bench (five 0.9 m
  doors, 2 cm and 10 cm walls): doors 5/5 and their geometry unchanged, camera rings unchanged
  (0.74), passages 11 → 12 and 13 → 14 (one more beside furniture), `GET grid` layers and
  features 0.26–0.30 s → 0.27–0.42 s (measured while the test suite ran).

### Locate reference scale and groups measured (oms/2.12, 2026-11-15, M3 Pro, in process)

Leave-one-out on a read-only copy of a client map (`dev_ainex_loop4` v25: 25 monocular keyframes
of a humanoid turning near one spot, `camera_height` scale σ 0.061, 15 keyframes with their own
depth scale): each of the 24 confirmed keyframes' image located against the other 23 (points
triangulated without it), against the map's own pose of it (no external truth), with the
keyframe's sent height. Before (no reference-scale term, no reference groups) → after:
located 22/24 → 22/24, position within 3 σ 22/22 → 22/22 (position and rotation 21/22 both),
median `sigma_pos_m` 0.173 → 0.180 m, median error 0.070 m (p90 0.169) unchanged, error/σ median
0.42 → 0.41, `ambiguity` on 18/22 → 18/22 frames, locate latency median 0.21 → 0.25 s (max 0.25 →
0.34 s; `locate.latency_idle` ≤ 2 s). Read as a `monocular` map (s 0.65, no own scales): median
`sigma_pos_m` 0.49 m, error/σ median 0.19: most of these inliers are triangulated or rescaled, so
the term stays well below 0.65 × d. On the synthetic scenes of `tests/unit/test_reference_scale.py`
(a 1.4 × depth error in one group of keyframes from one spot) the reference groups add the rival
the subsets of one group missed, and the term covers the biased pose's 0.2 m error within 3 σ.

### Locate query depth measured (oms/2.17, 2026-11-17, M3 Pro, in process)

**The ~1 m same-rotation rivals** of the RGB-D smoke maps (`smoke_7cc680c_base`,
`smoke_9ca6a86_base`: a 17-view turn in place, metric priors, every reference with sensor depth;
four live locates from the start spot each reported a rival at 0.995–1.010 m, 0.07–0.19°, support
0.57–0.82) are not a lifting bug. Every reference point of those maps is lifted from its sensor
depth as stored (all keypoints `lifted`, distances 1.5–4 m; nothing is triangulated on a turn in
place, so no monocular k or grid rescale enters). The rivals are wall-texture aliases: the
simulated bathroom's walls carry one marble tile texture repeated every 1 m, so the keypoints of
a wall seen at 2.2 m also match the next tile, and the hypotheses solved on one keyframe's
correspondences or on the pooled fit's leftovers (the second fit) land one tile to the side, at
the same rotation, moved along the wall (not along the optical axis), on both sides (±0.99 m);
the 90° rivals at 0.9–1.4 m are the same lattice turned. The constant 1.0 m is the tile period.
`PRIOR_RADIUS_M` plays no part (no keyframe lies near the rival) and `PLAUSIBLE_BOUNDS_M` = 1.0
lets them through only because the period is just under it (the keyframes' centres span 8 cm; a
2 m alias would be cut). A leave-one-out locate of the start keyframe reproduces the live rival
exactly (0.996 m, 0.11°, support 0.86). With a drifting prior of 1 cm / 1° the answer is the same:
api.md §6 lists every supported rival whatever the prior (the prior only ranks and gates the
reported pose), so a mm-sigma prior does not exclude a 1 m rival under the spec.

**Replay.** Leave-one-out on read-only copies: each confirmed keyframe's stored image (and its
stored sensor depth, as a mm PNG) located against the version's locate index without it, through
the service's query path, no prior; error against the map's own pose of the keyframe.

| Map (keyframes) | Located without / with depth | Ambiguous frames without → with | Rivals without → with | Same-rotation ~1 m rivals | Hypotheses refused |
| --- | --- | --- | --- | --- | --- |
| `smoke_9ca6a86_base` (17) | 17 / 17 | 13 → 4 | 21 → 4 | 12 → 2 | 28 |
| same, drifting prior 1 cm / 1° | 17 / 17 | 13 → 4 | 21 → 4 | 12 → 2 | 29 |
| `smoke_7cc680c_base` (17) | 15 / 15 | 13 → 4 | 30 → 5 | 13 → 2 | 31 |
| `rev8_wheeled_depth` v5 (39) | 39 / 39 | 29 → 13 | 76 → 17 | 14 → 2 | 93 |
| `rev8_wheeled2_depth` v5 (31) | 27 / 27 | 12 → 10 | 29 → 12 | 1 → 0 | 33 |

No reported pose was refused (every located frame `confirmed`, none `depth_inconsistent`); the
reported pose changed on 3 of 104 frames (errors 0.032 → 0.030 m, 0.145 → 0.186 m, 0.398 →
0.274 m). The registration test alone (no twin comparison) took `smoke_9ca6a86_base` from 13 to
11 ambiguous frames; with the comparison, 4. The rivals left are twins that agree with every
reference's depth (a tile shift along a plain wall whose references never see its end; 90° turns
of the square room): the accepted degenerate case. Monocular maps without depth, against the
oms/2.16 code: `arch_e305` (6 queries) and `arch_e205` (3 queries) answered identically (poses,
sigmas, rivals, reasons).

### Monocular scale sigma (oms/2.12, measured 2026-11-13, M3 Pro)

`MONOCULAR_SIGMA_REL` = **0.65**: one sigma of the natural logarithm of the monocular depth's
scale (MoGe-2 ViT-L as the service runs it, given field of view), measured against truth
(`reports/mono_scale_eval.md`, scripts and outputs in `~/oh-my-slam-data/experiments/mono-scale/`):

* **Data.** 93 frames with a known camera height: 55 keyframes of the client's maps
  (`dev_ainex_1/2/3/loop1`, a 640 × 480 camera 0.355–0.37 m above a kitchen floor, pitched 10–35°
  down) and 38 frames of `examples/ainex-captures` (the robot on the worktop, 0.34 m above it).
  The widest horizontal plane below the camera in the model's depth over the true height is the
  frame's scale error.
* **Result.** Floor frames read 1.86 × (median; p10–p90 1.10–3.23, worst 3.55), worktop frames
  0.71 × (0.57–1.15): no fixed sign, a bias (+0.62 in ln on the floor, −0.34 on the worktop)
  with a frame-to-frame spread of 0.2–0.4 inside each set. The pooled RMS of ln(ratio) is 0.62.
* **Coverage.** σ(ln) = 0.65 covers, pooled, 70 % of the frames within 1 σ and 100 % within 3 σ
  (100 % already within 2 σ). The nominal 0.10 it replaces, never measured, covered 6 % within
  1 σ and 22 % within 3 σ; 0.50 covers 100 % within 3 σ but fewer within 1 σ, 0.80 more than the
  1 σ share calls for.
* **Why constant.** No truth-free cue (crop or model disagreement, the model's own field of view,
  pitch, floor share) predicts the error with the same sign on both sets, and the error is shared
  by a scene's frames, so averaging them does not reduce it: the sigma never shrinks with the
  number of frames (map.md §1).
* **Limits.** One rendered kitchen, one camera, one height: nothing measured at eye level or on
  a real camera. A client that needs metric distances on such views sends the camera's
  `height_above_floor_m` (scale `camera_height`, about 8 % for 0.03 m at 0.355 m).
* **Floor bound.** The floor check's monocular scale bound `MONO_FLOOR_BOUND_REL` stays 0.30,
  now its own constant (map.md §1, oms/2.12): 3 × 0.65 would admit a frame's own scale of
  almost three times the map's.

### Derived versions

What the grid, points and locate read is derived from each version once, in the job, before the
store publishes it (`Store.preparing` → `Derived.prepare`, from the record, the job's mapper map,
the map's cameras and the version's JSON files): the files below, the locate index (built once,
`Derived.index`: no locate builds it) and the answers of the default grid (5 cm, the default
band) and of the objects read. A read never waits for a derivation (high_level_spec.md §8):
derivations hold only their own version's lock, never one a read of another version takes. Each
map's latest version stays in memory (with its index and answers) beside the 3 most recent
others (`CACHE_VERSIONS`); a version keeps its read answers per parameters (`ANSWERS`: 16 keys;
the first read computes, concurrent ones wait for it). A version that preparation could not
derive (an error, or a version committed before this) is derived by its first read, and its
index by the worker. Under `maps/<name>/derived/<n>/`: `volume.npz` (the previous
version's volume plus the new or moved image-confirmed frames' rays — a `kept_at_prior` frame
gives none, map.md §6, and a volume holding one is rebuilt; all of them again when a stored frame
moved), `cloud.npz`
(map frame), `locate.npz` (keyframe points) and `meta.json` (floor, objects, door positions);
`objects.json` (the objects read's answer) and `birdseye.png` with `birdseye.json` are added on
first use; `derived/features/<image sha>.npz` holds each keyframe image's SIFT once for all
versions.

The volume in memory: one `Volume` of a long street is 145 M voxels, 1.4 GB (2.4 % of them seen).
Reading its layers takes slabs of rows (`navgrid.LAYER_VOXELS`), not arrays of the whole volume;
growing it uses memory mapped apart, given back at once (`navgrid._grown`: the allocator kept the
freed copies of every step); and only the latest version keeps its volume (`drop_volume`).
The service's peak on 151 frames of a street went from 14.6 to 5.1 GB.

A version's depth, cloud, images and objects come from the mapper map it was committed with,
never a later one: the store records the first version the current mapper map serves
(`map.json → mapper_version`), and before a commit replaces that mapper map every version it
serves that is not derived yet is derived from it (`Store.replacing`). A version whose mapper map
is gone and that was never derived (its derivation failed) answers `version_gone`.
It uses two interfaces only: the version record (`frames[]` with `name`, `camera_id`, `internal`,
`T_map_cam`, sigmas, `sha256`; `sim3`; `floor_z_m`) and the backend's `InternalMap`
(`depth`, `image`, `cloud`, `objects` by internal frame name).

### Bird's-eye image

`GET /api/maps/{name}/birdseye.png?version=` draws a version from above (`service.birdseye`,
`mapping.birdseye.render`): an orthographic view along +z, image right map +x, image up map +y,
1 cm per pixel or the smallest 1-2-5 step that keeps the drawn extent within 2000 px, with a
24 px margin; the version's fused cloud (each pixel the highest point, the ceiling or roof above
the keyframe cameras left out), every confirmed or moved object of its objects read (not the
struck ones) as its footprint outlined in its display `color` with its id, and the keyframe
cameras as discs with a tick where they look.
`GET /api/maps/{name}/birdseye` [`Birdseye`] gives `width`, `height` and `pixel_to_map`, which
maps a pixel's centre, by its column and row indices `(u, v)`, to map `(x, y) = A (u, v, 1)`. The
PNG's text metadata records the same `map`, `map_version`, `pixel_to_map` and its inverse
`map_to_pixel`, the version's `scale_source` and `scale_sigma_rel` (a JSON number or `null`; C2:
every metric output carries its scale), plus `Description`, `metres_per_pixel`, `ceiling_cut_z`
and a `legend`. Both are drawn once per version and kept (`derived/<n>/birdseye.png`, `birdseye.json`).

### Operator console (O11, oms/2.20)

Specified in `specs/ui.md` and `specs/api.md` §10, and served: `capabilities` lists `O11`;
`/ui/` answers the console's files (`service/ui/`, served by `service/console.py`; `GET /` and
`GET /ui` redirect there with 307), and `GET /api/maps`, `GET /api/jobs` and
`GET …/frames/image` are served. The console is plain ES modules (`service/ui/js/*.mjs`, served
as `text/javascript`), its texts in `service/ui/texts.json`; its logic is tested by Node's
runner (`tests/ui/*.test.mjs`, started by `tests/unit/test_service_console.py`, skipped without
`node`). What the spec defers to this file, decided for the implementation:

* **Stored keyframe image** (api.md §10). Both engines keep one JPEG per keyframe in the mapper
  map of its version (`mapping.anchored`: `<keyframe id>.jpg`, its canonical image; the older
  mapper: `frames/fNNNNNN.jpg`, an upright copy). The frame image read answers that file, so
  its type is `image/jpeg` (`image/png` when the stored bytes are a PNG); a version whose mapper
  map is gone, or no longer holds the file, answers `version_gone`, as a first derivation of it
  does (*Versions and revert*). A prior-first map's image is found by its keyframe id without
  reading the map (`backend.stored_image`). The older mapper's keyframes kept at their priors
  are in no mapper map: their canonical JPEG is stored beside the version that added them,
  `versions/<n>.images/<sha256 of the sent image>` (`Store.kept_image`), kept while a kept
  version lists such a keyframe. The `ETag` is a hash of the bytes; a matching
  `If-None-Match` answers 304.
* **Keyframe image in the page** (ui.md §9). Read when a keyframe's panel opens, at the version
  shown then, and kept per keyframe (`main.mjs` `App.frameImage`), never per version: a new
  version shown, followed or pinned, does not read it again. The page keeps the last 20 images
  (the oldest dropped first); a failed read is tried again when the panel opens again; a read
  dropped before it was sent, or answered `version_gone`, is asked at the version shown next.
* **Palette** (ui.md §10), on the page background `#1d2027`. Contrast is WCAG's.

  | Use | Colour | Told apart also by |
  |---|---|---|
  | Page text; secondary text | `#e6e8ec` (13.3:1); `#a9b0bb` (7.5:1) | |
  | Grid: unknown | `#2b2f3a` | |
  | Grid: free, floor observed | `#f1f3f6` (12.0:1 against unknown) | plain |
  | Grid: free by rule (`floor_observed` 2) | `#f1f3f6` | dots |
  | Grid: free, floor not observed (0) | `#f1f3f6` | diagonal hatch |
  | Grid: occupied | `#e5484d` (3.5:1 against free, 3.4:1 against unknown) | |
  | Grid: drop (`floor_observed` 3) | `#845ef7` (3.8:1 against free, 3.1:1 against unknown) | cross hatch |
  | Keyframe: `fused` | `#ffffff` | filled |
  | Keyframe: `provisional` | `#ffcf5c` | filled, smaller |
  | Keyframe: `kept_at_prior` | `#ff9d6b` | hollow |
  | Keyframe: depth suspect | its state's colour | a cross over the mark |
  | Last recorded pose | `#5ad1ff` | a ring with a tick |
  | Weak scale in the status bar | `#ffb020` (8.9:1) | the word "weak" |
  | Control borders, legend mark edges | `#6b7382` (3.4:1; 3.0:1 on panels `#252932`) | |

  Every mark over a base layer has a 1 px `#1d2027` edge. The two colour scales (`height_m`,
  `observations`) interpolate in sRGB between `#440154`, `#3b528b`, `#21918c`, `#5ec962` and
  `#fde725`, low to high; a drop cell in the height layer is the drop colour with the state
  layer's cross hatch (`geom.mjs` `dropTexel`), so it is told apart from the scale's violet low
  end by more than hue.
* **Polls** (ui.md §9). Every poll goes through one `PollSet` (`load.mjs`), which keeps each
  read's last start and period by name across a stop: a part closed and opened again (the jobs
  view left and entered, the last-pose overlay off and on) still sends its read at most once
  every 2 s. A watched job (ui.md §7 *Active jobs*) stops being polled only when its last body
  holds a terminal state or a read answers `job_not_found`; any other failed read keeps it
  polled with the back-off, and its panel shows the error above the last answer
  (`fields.mjs` `jobEnded`).
* **Feedback** (ui.md §10). A read's in-progress state is set in the task that sends it and
  drawn at the next animation frame; a failed read shows its code and message in its part: the
  map list beside the map picker, health in the status bar and the service view, the job list
  above the list last read, the last pose in the plan view's notes.
* **Constants the spec fixes** (ui.md), listed here for reference: poll period 2 s, back-off
  to 30 s, heavy reads again at most every 5 s and points every 30 s, 4 requests in flight, the
  overview `voxel_m` L / 250 within 0.01–0.10 m, the closer look a 1 m cube at 0.01 m, the clip
  at the highest camera + 0.3 m, the weak-scale bound 0.10, and the file budget 2 MiB.
* **3-D drawing.** Hand-written WebGL 2 (`service/ui/js/view3d.mjs`, `mat.mjs`): nothing is
  vendored, so `service/ui/vendor/` does not exist and `THIRD_PARTY_LICENSES.md` lists nothing
  for the console. Points are drawn 3 px wide (1-8 px, a control of the view), cameras as 0.25 m frustums: a provisional
  keyframe's 0.15 m, a `kept_at_prior` one open (its image rectangle and one ray), a
  depth-suspect one with its rectangle crossed. Objects are boxes in their display colour: a
  struck one's edges dotted (0.02 m every 0.07 m), a moved one with a dashed arrow (0.10 m every
  0.15 m, a 0.1 m head) from `moved_from_m` to `centre_m`, their labels ending "(struck)" or
  "(moved)", each in the 3-D legend (`geom.mjs` `dashes3d`, `movedArrow3d`). Both points reads,
  the overview and the closer look, move to a new version at most every 30 s while following
  (`load.mjs` `VersionHold`); until then they show the earlier version's points, marked stale.
  The overview's box is the summary's `bounds_m`, so after the views move to a new version its
  read waits for that version's summary (`view3d.mjs` `boxReady`): the previous version's
  bounds are never read for it, and a new version with new bounds makes one read, not two.
* **Grid layers.** A grid layer is drawn unsmoothed as a texture of K × K pixels per cell, K 4
  up to 250 000 cells, 3 up to 1.5 million, else 2 (`geom.mjs` `layerScale`), so the state
  layer's dots, hatch and cross show at every grid size (`stateTexel`).
* **Raw body and later minors** (ui.md §3). Every panel has a *Raw body*: the JSON it was drawn
  from, `schema` included (a detail panel: its record, then the whole body), written only when
  opened; only the base64 `data` of a binary array (api.schema.json `Binary`) over 400
  characters is shortened, to its first 64 and its full length (`fields.mjs` `rawText`); no
  other value (a message, a name, a label) is ever shortened. The plan and 3-D views list their other bodies (map summary, last pose, grid header,
  bird's-eye metadata, points reads), each with every field, its `map_version` in its title and,
  while it is a previous version's body (the summary until the version shown's answers, a
  grid, image or points read until the new one's), "(stale)" there and a stale note inside; the
  camera panel, drawn from the summary, likewise. Fields the console does not know are rows or
  table columns of their own, by name, in italics, with their raw value (a string as it is,
  anything else as its JSON: never rounded or given a unit by the name's suffix,
  `fields.mjs` `rawValue`). A body's own top-level fields are kept likewise in the panel drawn
  from its lists: the keyframes (frames body), the objects (objects body), the versions view,
  the jobs view, the service view for the map list, and each map's line of the map picker for
  its entry (`panels.mjs` `unknownFields`, `main.mjs` `entryExtra`). A field removed from a body
  removes its row or column, and a part that still cannot be drawn says so in that part while
  the rest of the page works. In the two views a removed list (a grid's `passages`, `frontiers`
  or `regions`, `surfaces`, a versions body's `versions`) is read as empty, and a record that
  lacks a field it needs is left out of the drawing and of the picks, the rest drawn and
  pickable; a summary without `bounds_m` fits the plan view to a 10 m square, has no 3-D floor
  squares and no overview points read; an object without `color` is drawn in the fused-keyframe
  white (`fields.mjs` `listOf`, `boundsOf`, `colourOf`; `view3d.mjs` `lineArrays`).
* **Keyboard** (ui.md §10). Every control is a button, link, select, input or summary, reached
  by Tab with a 2 px `#ffcf5c` focus ring (3:1 or more on every background). The two views'
  canvases take the focus too: in the plan view the arrows pan by 50 px, + and - zoom about the
  centre, 0 fits the map, and Enter or Space acts at the centre as a click there (a selection,
  or, while measuring, a point, the centre then marked by a cross); in the 3-D view the arrows
  orbit by 5°, Shift with an arrow pans by a tenth of the distance, + and - zoom
  (`geom.mjs` `planKey`, `mat.mjs` `orbitKey`). Items of the views are also chosen from the side
  lists.
* **Service not answering.** When the health poll gets no answer, a banner gives the time since
  when, the status bar says so, and the views keep what they show, marked by a dashed `#ffb020`
  outline, until the next answer. Nothing is dimmed (no opacity): a stale part keeps the
  contrasts of ui.md §10, and a stale version in the status bar is italic and dash-underlined.
  A disabled control keeps its `#6b7382` border, dashed.
* **Job list.** Reading it deletes no job: a job past its keep time is left out of the list
  until the next submit removes it.
* **Uncertainty beside its estimate** (ui.md §3-§6). A panel writes `centre_m ± sigma_centre_m`,
  `floor_z_m ± floor_sigma_m`, `height_above_floor_m ± height_sigma_m` and
  `scale_source ± scale_sigma_rel` (`fields.mjs` `SIGMA_OF`); a keyframe's position and height
  carry `± sigma_pos_m` and its heading, pitch and roll `± sigma_rot_deg`. The status bar's floor
  height carries the default grid's `floor_sigma_m` once that grid is read (the summary has none).
* **Changing maps** (ui.md §12). `images.mjs` (headers, cameras) and `compose.mjs` (checks, request,
  split, following) hold the logic, `update_form.mjs` and `dialogs.mjs` the dialogs, native
  `<dialog>` elements; `api.mjs` `send` refuses any request that is not one of `paths.mjs`
  `WRITES`. It uses XMLHttpRequest, the only browser interface that reports upload progress.
  * The service's one limit on an update's size is `app.UPLOAD_CAP_BYTES` (512 MiB a request) and
    the free disk (3 times the upload); it limits no frame count. The console splits at the cap
    less 1 MiB, and counts 2 KiB an image for its JSON and headers. Polls stop while the page is hidden, so a split set waits
    until the page shows.
  * EXIF focal length: `fx = f35 / 36 × the longer side`, as the evaluator; a guess starts at 60°.
    The camera id is `console-<W>x<H>-<hash of its values>`: the same lens gets the same id, another
    one another id, and `camera_conflict` cannot arise from the form.
  * A height is sent on each frame, never on the camera: the registry keeps a camera for good, and
    the height belongs to these photos.
  * Upright copies are JPEGs of quality 0.95 made by the browser, without EXIF.
* **Browser tests** (ui.md §11): `tests/browser/test_console_browser.py` (marker `browser`),
  through Playwright with Edge, else Chrome, else Playwright's Chromium, against the service with
  its offline mapper double on an ephemeral loopback port; skipped when Playwright or a browser
  is missing. Playwright is not a dependency of the package nor of the default `dev` group: it is
  the opt-in dependency group `browser` (the Python package only; never `playwright install`,
  the test launches the Edge or Chrome already in `/Applications` by channel), run as
  `uv run --group browser pytest -m browser`. The offline gate does not run it. Until that run
  has happened, the rows of ui.md §11 that only a browser can show are checked by hand (in a
  browser pane against the service), not tested. ui.md §10 "Time to first view" is its test on a
  synthetic house-sized map (module fixture `big_house`): 540 frames on a 12 m square, 0.5 m
  apart and turning, committed in one update through the mapper double (at least 500 kept), with
  24 objects; from the navigation's start (the page's `performance.now()`) to the plan view
  drawn with all keyframes and objects takes at most 3 s. The older mapper's rotation-consistency
  check is off while that map is built: it pairs every two close frames (about 5 minutes for
  500), and these random textures share no feature, so it would reject none of them. Run on
  2026-12-20 on the serving machine through `uv run --with playwright pytest -m browser` (the
  package in an ephemeral overlay, the project's venv untouched): all its tests pass, the first
  view of that map drawn about 0.1 s after the navigation's start on the loopback.
* **Why the console is specified as it is.** The reasons behind the requirements of ui.md and
  api.md §10 (the requirements themselves are stated there; this table only records why):

  | # | Decision | Reason |
  | --- | --- | --- |
  | D1 | The operator is a second audience, not a second client. The console is one more consumer of the public API. | The operator then checks exactly what the skill's scripts read, and the scope test stays one question: which contract row needs it. |
  | D2 | The console creates, updates and deletes maps and cancels jobs, on an explicit action only; no revert and no locate. | The operator has to tend maps without a command line (the console was read-only in oms/2.20's first form). The skill stores positions and version numbers, so a write behind its back can break what it holds: hence the confirmations and the warning of active jobs. The service has no authentication, so the console opens nothing the API did not. Revert is the skill's own decision (C5), with its gate. |
  | D3 | The map list is back, as a read (`GET /api/maps`). | A page cannot choose a map it cannot list. It was removed because the skill never called it; the skill still does not need it. |
  | D4 | A job list, and jobs kept as long as the versions they committed. | A rejected job commits no version, so no other read names it; it is the first thing an operator looks for. A kept version must be explainable by its per-frame statuses. |
  | D5 | A frame image read, of the stored bytes. | A pose or a rejection is judged by looking at the picture. Serving the stored file costs no image processing. |
  | D6 | Same service, same port, under `/ui/`; the API stays under `/api/`. | One entry point and one address to give a person. No second process to start, and no cross-origin rule to open. |
  | D7 | Static files, no build step, nothing fetched from outside, vendored code only. | The robot's LAN may be offline, and the repository has no JavaScript toolchain to maintain. |
  | D8 | No new bird's-eye option. The overlays lie on what the image already draws. | The removed layers option stays removed; the coincidence is itself a check of `pixel_to_map`. |
  | D9 | The 3-D view uses the existing points read with a coarse voxel, and a 1 m box for a closer look. | There is no whole-map cloud read and none is added: the cap bounds the service's work and the page's memory. |
  | D10 | Polling at 2 s, heavy reads one at a time and kept per version, no `wait_s`, no model work by viewing. | The robot's client comes first (C12). A held request occupies the service for up to 30 s per page; reads of immutable versions need asking once. |
  | D11 | The scripts are tested by Node's built-in runner with no package, plus optional browser tests; no coverage threshold for them. | The coordinate arithmetic is where such a page goes wrong, and it is testable without a browser. Node 20, on the serving machine, has no coverage threshold flag, and a package manager is excluded by D7. |
  | D12 | The console shows unknown fields raw and tolerates missing ones; pruning follows the skill alone. | The console must not freeze the API: a field no skill script reads can still be removed. |
  | D13 | A rejected frame's image is not kept, so it cannot be shown. | Keeping every upload is a storage decision of its own; statuses with their numbers explain a rejection in most cases. A candidate for a later minor. |

### Live check

Run on the serving machine (M3 Pro, 18 GB), 2026-11-10, service and inference server started by
`server.sh` on 0.0.0.0:9091, the 13 photos of `examples/office_sequence` (12 MP, the EXIF
intrinsics given as the camera), one job each (scripts in the session's scratchpad):

| Run | Result |
| --- | --- |
| 1. trust `none`, new map | 13/13 registered, `scale_source: monocular` (σ 10 % then; 0.65 since oms/2.12); 58 s wall (checks 1.5 s, mapper 56 s). |
| 2. metric priors = run 1's poses after a known similarity (s 1.3, yaw 40°, t (2, −1, 0.5)) plus noise (σ 2 cm per axis, 0.5°), sent with σ 3 cm / 1°; plus a bare-wall frame (the right part of `examples/camera/img_012`) | 13/13 registered, the wall `plain` (texture 0.0003, 0 features), `scale_source: priors`, `scale_sigma_rel` 0.029. Against the known similarity of run 1: median 1.1 cm, max 1.5 cm, 0.31° — within the noise; scale 1.319 for 1.3 (1.5 %). Prior residuals median 2.1 cm, max 3.7 cm, 0.74°. `prior_gravity_deg` 0.22. 58 s. |
| 3. main path: the first 7 photos with metric priors (as run 2, new noise), then the other 6 with `drifting` priors in an odometry frame rotated −30° and moved (5, 5, 0) | Update 1: 5/7 registered within 0.9–3.6 cm of the truth; 2 `prior_conflict` (17 and 20 cm, 3–5°: the 7 photos alone are the weakly posed window set, see *Rebuilding a weakly posed map*), mapped again without them. Update 2: the mapper rebuilt the map (`rebuilt`, `gauge_shift` 1.59 m / 1.56° / scale 0.117 for its new internal gauge), aligned back: stored frames within 0.8 cm median, 1.5 cm max of version 1; the new frames 0.3–2.1 cm from the truth, in the priors' frame; 2 drifting frames `prior_conflict` at 8–9° (their default σ of 2°). 69 s and 76 s. |

Measured per frame (`/api/health → timings`, 26 frames): registration 3.7 s, fusion 0.54 s. A job's
`eta_s` uses them; a 7-frame job took 69-76 s against 30 s predicted (the mapper's fixed costs).
The pose sigma proxy stayed at its floors (1 cm, 0.1°) on these SfM poses, which is optimistic
against the 1-3 cm the priors measured.

### Expected durations

`/api/health → timings` defaults before any measurement (`service.timings.DEFAULTS`, seconds,
measured 2026-11-10 on the M3 Pro with the prior-first path at 640x480: task_map frames with
priors and monocular depth, objects fused; ainex camera-only frames by MapAnything): registration
0.6 and fusion 1.3 per frame, MapAnything's registration 1.9, checks 0.02 per frame, job overhead
0.4; fusion per frame by class 1.0 (prior, depth image), 1.6 (prior, monocular), 6.0 (no prior,
depth image), 8.5 (no prior, monocular: the client measured 5.8–11.2 s camera-only and 0.7–2.0 s
with priors); commit and derivation 0.01 per keyframe of the committed version; locate 2.0 per
frame and grid read 0.5 (the
targets: measured values replace them as soon as the service has run them); frame analysis 1.5
per frame (measured 1.3–1.7 s, *Frame analysis*); objects read 0.1 is a placeholder until its
group measures it. Each kind
keeps its last 50 measurements in `<data>/oms/timings.json`; a job records its frames' mean.
A prediction adds up a job's phases, each measured as run (`Timings.predict_phases`):
`job_overhead` (per job: clone, save, commit) + `checks_per_frame` × frames sent +
`registration_per_frame` × frames the geometric engine gets +
`registration_multiview_per_frame` × camera-only frames the multi-view engine gets +
`fusion_per_frame_<class>` × frames kept of each class (`timings.fusion_class`: `prior` or `none`,
`depth` or `mono`; each measured as the engine's fusion over its kept frames plus the objects and
the save over every kept frame) + `commit_per_keyframe` × keyframes of the committed version (the
commit and its derivation grow with the map). `job_overhead` is what a job costs beyond those.
`eta_s` = the remaining predicted time of the jobs ahead + the job's own (every frame counted as
kept, the map's keyframes when it was queued); a dry run's `predicted_s` uses its own predicted
checks and statuses (`registration` = overhead + checks + registration, `fusion` = fusion,
commit and derivation). The reads' timings (`grid_read`, `objects_read`) are the whole read as
the client waits for it, its body serialised, a first read of a version included.


## Maps

### Folder layout

| Path | Contents |
|---|---|
| `map.json` | Format version, map frame, scale, next frame and object ids, `floor_z`, and the update history. Each update records its inputs, frames added and rejected, SfM method, notes, object summary and per-stage timings. Written last. |
| `frames/fNNNNNN.jpg` | Keyframe images (upright JPEG copies). |
| `frames.json` | Per keyframe: source, camera id, intrinsics, `T_map_cam`, depth grid, pose source, update id, depth scale, `low_confidence`, gravity (`up_cam`, which a rebuild reuses), and registration and depth stats. |
| `per_frame/fNNNNNN/` | `depth.npy` (float16 aligned metric depth), `valid.png` (validity after latest wins), `instances.json` (RLE masks, labels, scores, object ids) and `descriptor.npy` (retrieval descriptor). |
| `sfm/database.db`, `sfm/model/` | The COLMAP database, and the COLMAP model in map coordinates. |
| `cloud.ply`, `cloud_objects.npy` | The map cloud, and the object id of each of its points. |
| `objects.json`, `objects/points_NNNNNN.npy`, `objects/sources_NNNNNN.npy` | Object state (evidence, strikes, merges), each object's canonical points, and the kinds of detection each point came from (which detections shape its box). |
| `.lock`, `.staging/` | The update lock, and the staging area of an update in progress. |

An update writes everything into `.staging/`, then records the list of staged files (the commit
point), moves them into place, and writes `map.json` last. An update killed before the commit
point leaves the map untouched. One killed after it is completed by the next update. Readers
(the service reads versions, not this folder; locate) never lock or write. Do not edit files in `.staging/`. A reader
that starts while an update applies its commit can read a mix of old and new files: it reads a
file that vanishes in between once more, but it has no snapshot of the whole map, and a rebuild,
which replaces most files, widens that window.

### Update semantics

* **The order of addition is "latest".** A later update wins over an earlier one, and within one
  update a later keyframe wins over an earlier one, in input order (the order of the images). A sequence mapped in one update or split across several in the same
  order gives the same objects, labels and boxes, within the evaluator's stability targets (spec
  §2.3 and §5; not to the centimetre: the threaded global mapper is not deterministic, and two
  runs of one update differ too); only ids may differ, where an earlier update had already
  published one, since a published id persists; and the split map may keep an object that an
  earlier update published and that no later image contradicts, since published objects stay
  published (see *Every object of the map is a confirmed one*), even where the one-update map,
  judging all the evidence at once, never confirms it. An object is judged by the keyframes added
  after its last detection wherever the updates are cut, and a map of photos with a keyframe SfM
  did not pose is rebuilt with the next update's photos (see *Rebuilding a weakly posed map*
  under Mapping, step 4): `office_sequence` split 6 + 7 and 4 + 4 + 5 photos has the one-update
  map's 8 objects with their labels, box centres 1.5-1.8 cm apart (median box IoU 0.59-0.65
  against the one-update map), 7 of the 8 ids, and no cup, its place drawn from the photos that
  see it empty (2026-10-05). It also keeps what an earlier update published that the one-update
  map does not confirm: 6 + 7 a comb (30) its first update published; 4 + 4 + 5 a tree behind the
  glass (24) the four window photos published and a car (20) the second update's rebuild
  published; no later photo sees through their places. All 8 of the one-update map's objects
  pair with the split map's; of the split map's 9 and 10 objects, these 1 and 2 do not (the
  evaluator's `map.stability.matched_fraction`, over the larger count, was 0.89 and 0.80).
  `ainex-captures` split 40 + 39 has the one-update map's 33 objects, ids and labels (median IoU
  0.85, centres 1 cm apart). Where nothing changed, the keyframes of an update agree and their order does not matter:
  * Object association groups all of the update's instances at once, strongest agreement first.
  * A cloud point's object id is a vote of the keyframes that see it, whatever their order. Its
    colour is that of the finest view among the keyframes whose local colour (the mean of 5 x 5
    pixels) agrees with the latest keyframe's, within 64 of 255 per channel: where the keyframes
    agree, the finest view of all.
  * Order affects keyframe names, the numbering of new objects (by their earliest keyframe), and
    every place that changed (see *Later wins*): there a later keyframe wins over an earlier one.
* **Later wins.** "Latest" is the order of addition. A later update invalidates, per pixel, the
  parts of older keyframes that it contradicts: free space seen behind an old point, or a new
  surface in front of an old ray, by more than max(15 cm, 10 % of the depth) once the two
  keyframes' global depth factor (the median ratio of the samples within 25 % of 1: not those
  one of them sees occluded or changed) is divided out — on the old keyframe's far field (beyond
  1.6 times its median depth), by more than the two keyframes disagree there on most of it (the
  90th percentile of their far samples' depth ratios), since monocular depth of the far field
  disagrees by far more than 10 % in a static scene (see Known limitations). It also removes, or
  gives a strike to,
  objects that it sees through. Within an update a later keyframe wins over an earlier one, in
  input order: after the objects are judged (below) and before the cloud is fused, each keyframe,
  from the latest back, loses the pixels that the update's later keyframes contradict by the
  same test, the later keyframes that are well registered and not low confidence judging
  with what they still hold; the cloud is then drawn from the later keyframes there, so no hole
  is left. The judging keyframes are taken in request order (update, then input order) and the
  latest observation of a cell wins, never a majority (`validity.contradicted_cells`): a cell is
  contradicted by the keyframes that contradict it after the last one that re-observed it
  within the margin — two of them, or one beyond 1.5 times the margin (the fixed agreement margin
  and strong-vote multiple: one plain vote is noise) — and an earlier keyframe that re-observed
  the cell never keeps it against such a later contradiction, nor raises the margin the later
  ones must exceed. A static scene's occlusion edges can give pairs of plain votes after a
  re-observation; there the latest wins too, so on the clean mapping room about 0.4 % of the
  cloud follows the keyframes' order (`test_keyframe_order_within_an_update_does_not_matter`). The fusion's consensus (`geometry.consensus_depths`) follows the same order:
  of the later updates' keyframes that see a pixel or see through it by more than the same
  margin max(15 cm, 10 %), the latest decides; one that sees through it by less gives no verdict
  (monocular depth of a removed cup's empty place disagrees by up to 12 % between the latest
  views, `test_mapping_latest_wins.py`). A later keyframe's colour wins where its local colour
  contradicts an earlier one's (above). Capture timestamps are never read.
  * **Which keyframes judge an object.** Every object of the map (every confirmed one: a
    candidate that later keyframes see through is one whose depth nothing confirmed, and it stays
    a candidate) is judged by the update's keyframes added after its last detection — within the
    update as across updates, whether the camera looked away or not, from any viewpoint and
    distance. A keyframe judges when its pose error, seen from the object's distance, is at most
    15 % of the object's extent (2° is 2.5 cm at 0.7 m): an SfM pose with 100 points whose
    reprojection error (as an angle: pixels over the focal length) is below that, or a pose
    refined with feature matches whose residual is; it is not low confidence, has at least 80 % of the object's
    samples in its image (the image border counts), at least half of them unoccluded, on at
    least 20 distinct depth pixels, and agrees with the object's detections about its
    surroundings. Monocular depth of two keyframes disagrees by a smooth factor (tens of percent
    between viewpoints metres apart) and a video's loop can be misaligned by decimetres, so the
    surface in a band around the object's mask in the detecting keyframe nearest by viewpoint
    (half the mask's size wide: its support, the wall behind it) is lifted into the map and
    compared with the judging keyframe's depth: where it sees the same surface (within a factor
    1.3), their median ratio must lie within 25 % of 1 and half of the band within the depth
    noise, max(5 cm, 8 % of the depth), of it once divided out. The keyframe's depth is divided
    by that ratio. A keyframe that detected something at the object's place does not judge it:
    another object, at most twice its size (not its support), whose mask holds half the
    object's samples, or 20 of them when a keyframe detected that object at the object's own
    place (the object under another label, which a keyframe across the room places a little
    apart: a bag seen as a handbag), unless a keyframe detected it beside the object.
    Only places within the fused depth are judged (the depth to which the map's fusion draws a
    keyframe, 2.5 times the map's median depth, at most 30 m, see Integration): an object is
    judged only when a keyframe that detected it has it within its fused depth, and only by
    keyframes that have most of its samples within theirs. Beyond it the map draws no surface,
    and monocular depth places a car 40-100 m down a street metres off: on `street.mp4` such
    distant cars were "removed" or "moved" by later keyframes whose depth looked past the box
    beside them.
  * **Removing an object.** A sample is seen through when the keyframe sees farther than it by a
    margin: max(0.25 m, 15 % of the depth), but for a small object at most 15 % of its own
    extent (at least the depth noise): a cup on a windowsill is seen through by 5-20 cm. The
    keyframe's verdict is the share of the samples it sees through beyond what it would see
    through anyway: the share the object's own detecting keyframes see through (its 3 largest
    detections: monocular depth sees between a ladder's rungs and a plant's leaves, and places a
    small object differently from one keyframe to the next), or the share of the object's
    surroundings the judging keyframe sees through, where nothing changed, whichever is larger.
    A sample where the keyframe sees the object's support at its foot (the surface within the
    margin lies in the object's bottom quarter, at most the margin above its base) tells
    nothing: the keyframe sees the table or the windowsill there whether the object stands on
    it or not. The share leaves such samples out; they count as seen in place only for whether
    the keyframe sees the object in place. In `office_sequence` mapped in two updates the cup's
    four detections are placed 5-15 cm apart (the first update's four photos have their
    matches mostly on the trees behind the window, see Known limitations), so its detecting
    keyframes see through half of its samples themselves, and the sill at its foot held 15 % of
    them within the margin in the two photos that see its place empty: both saw it gone by
    0.63-0.70, and it only got a strike.
    The latest keyframe wins: a keyframe that sees the object in place (at most 40 % through)
    outweighs every earlier one, so only the keyframes added after the last such one count. The
    update removes the object when most of those see through at least 60 % of it: three
    keyframes remove it; two remove an object detected in at least 4 keyframes when both see at
    least 70 % through from well-supported poses (absence, like presence, is confirmed by two
    keyframes); else the object gets a strike, and a second strike from a later update removes
    it. An update that sees it in place clears its strikes; an update counts once, however many
    of its keyframes judge.
  * **The removed object's pixels go too.** Its detection masks (grown by 2 px) are invalidated
    in the keyframes that detected it (`valid.png`), so the fused map cloud loses the object's
    points together with its record.
  * **Its place shows the latest observation.** The keyframes that saw through the object (its
    witnesses) are then the only ones that see the surface it stood on or hid, often fewer than
    the 3 keyframes a surface usually needs (the cup is removed by 2 photos). The map records
    the place (`objects.json → vacated`: the retired masks, the object's box and the witnesses)
    and, in it, draws what the witnesses see however few keyframes see it, takes colour and object
    id from the witnesses (not the cup's shadow in the older photos), and drops points that the
    witnesses see through and no later update sees (what is left of the object). The witnesses
    are one observation of the place. A witness that sees a nearer surface by more than twice the
    depth noise (another object in front) says nothing about a point; per point, the median over
    the others of how far beyond it they see decides whether they see it (within the visibility
    tolerance, drawn) or through it (dropped, unless one of them sees it). Their monocular depth
    of the empty place disagrees by a few percent: in `office_sequence` mapped in three updates
    (4 + 4 + 5 photos) the two photos that see the cup gone placed the sill 3.5 cm in front of
    and 3.2 cm behind the surface the other photos agree on, and when either witness alone could
    carve that surface, the one that saw farther left a hole of about 8 × 10 cm where the cup
    stood. A place hidden from a witness by more than half (a vase in front of the cup) is not
    judged by it: when only one keyframe judges, the object gets a strike and stays. The
    place is its detecting keyframes' retired pixels at or behind the object (up to the depth
    noise, max(5 cm, 8 % of the depth), in front), and its box grown by max(5 cm, 3 % of its
    viewing distance). A later update that sees the place again is fused like any other.
  * **A place that changed within one update.** The order of addition is the only sign of
    "latest", so an update whose last keyframes contradict its first ones ends with the latter:
    mapping `examples/office_sequence` in one update leaves the map without the cup, as mapping
    it in two does. An object the update detected is judged, by the rules above, by the
    update's keyframes added after its last detection. An object the update first detected where
    its earlier keyframes saw free space (judged by the same rules, with three keyframes at
    least) arrived: the pixels with which those keyframes saw through it are retired, so that its own
    keyframes draw it however few they are. The ids of the update's detections stay counted, so
    the other objects keep theirs.
  * **An object that moved.** Objects are re-identified by label, size and colour: an object
    detected only by keyframes added after every detection of another of a compatible label, of
    comparable size (scales within a factor 1.5) and colour (median CIELab of its detections'
    pixels: chroma within 10, lightness within 25), standing apart from it, is that object moved
    there when the places were judged empty in their turn: the old place by at least one
    keyframe added after its last detection, the new place by at least one keyframe added before
    the first detection there (keyframes that judge as above, from at most 1.5 times the
    farthest distance the object was detected from — their silence counts only where the
    detector would have seen it at 2/3 of its smallest detected size — and without a detection
    of something of its size there that its own keyframes did not detect beside it), and at one
    of the two places the verdicts show the change as they show a removal (three keyframes, or
    two for an established object at its old place). Monocular depth cannot tell a thin object from the
    wall right behind it (a paper-towel roll on a shelf at 2.5 m), so the detector's silence at
    one place counts, but only with the depth's evidence at the other. The object keeps its id at
    its new place, with the box and points of its latest detections; its old place is vacated
    like a removed object's (its old detections name no object any more, and the keyframes that
    saw it empty draw it), and the pixels with which earlier keyframes saw through its new place
    are retired, so its latest keyframes draw it there however few they are. In 10 photos of a
    living room mapped in one update, a paper-towel roll stands on a shelf in photos 6–7 and on
    the dining table in photos 8–9: the map shows it once, on the table, with the id it got on
    the shelf. A cup of another colour that
    appears elsewhere is another object, and a second cup beside one that stays is a second one.
* **Persistent identity.** Each object keeps one id and one colour for the life of the map, and
  its OBB is refitted from all accumulated evidence:
  * New ids come from a counter and are never reused.
  * Duplicates are merged, and a merge keeps the lower id. Objects of compatible labels merge
    when their points or boxes overlap. Objects of different labels merge when the detector's
    label flickered between keyframes: no keyframe detected both, one of them was detected in at
    least 2 keyframes, their sizes are comparable (not a part of the other or an item resting on
    it), and at least half of either one's points lie on the other's surface. Two single
    sightings are not enough, since the size of one sighting of a few centimetres is noise: on
    `examples/camera`'s desk a speaker and a stapler 2 cm apart measured 0.43–0.50 of each
    other's size, on either side of the comparison, and merged — two keyframes, so confirmed
    and published — in the 9 + 9 + 9 map of the earlier 27-frame capture only; a pair of headphones and a lamp measured 0.39 in
    the one-update map and 0.92–0.95 in the split ones. The cost: a wall lamp that another
    keyframe saw as a thermostat stays a candidate (the one-update map has 19 objects instead of
    20). The merged object takes the label with the most evidence and lists the others in
    `detected_as`.
  * **A part named on its own** joins its object. The detector can name an object in some
    keyframes and only a part of it in others: in `office_sequence` a solar figurine is a
    "figurine" in two photos and its top alone a "bottle opener" in two others. The smaller of two
    objects of different labels (less than half the other's size, but at least a quarter: a
    handle on a door or a faucet in front of a window is an item of its own) that no keyframe
    detected together merges into the larger when each is detected reliably in at least 2 keyframes, at
    least 90 % of its points lie inside the larger's box (grown by 2 cm) and 80 % on the larger's
    own surface (within max(1 cm, 2 % of the viewing distance) of its points), every keyframe that
    detected either had at least 80 % of the other in its image and mostly unoccluded, the
    larger's keyframes saw the part from at most 1.5 times the distance it was detected from, and
    in each of them that sees at least 10 of the part's points (at least 2 must) 80 % of those lie
    on its detection of the larger object or in free space where it sees past a thin part, more
    of them on it than free. An item resting on or in a larger object (a cup on a
    table, a book in a bookcase) is usually detected together with it by some keyframe, lies
    beside the larger object's masks in most of its keyframes, or is out of view in the other's
    keyframes, and stays separate. The part's label votes count in proportion to its size, so the
    object keeps the whole's label.
  * **Copies placed by inconsistent depth** are merged too. Keyframes whose monocular depth
    disagrees (locally, even after the global depth adjustment of Refinement) can place an
    object twice along the same viewing rays. Objects of compatible labels that no keyframe
    detected together merge when, for most of the 3 pairs of their keyframes nearest by
    viewpoint, the two keyframes' depths disagree by at least 5 % (measured on the surfaces both
    see) and the detections coincide once that ratio is removed.
  * **Objects seen twice** are merged. Keyframes that see an object from different sides of a
    room place it at depths a few percent apart, and each set puts its copy on its own viewing
    rays: in the `livingroom.mp4` map a lamp seen along x from one side and along y from another
    was two objects 0.2 m apart, and a door handle seen from 1.7 m and from 4.5 m two objects
    0.12 m apart. The detector's label can also differ between the sides (a robot-vacuum dock
    seen as a toilet from one side and as a dryer from the other). Two objects that no keyframe
    detected together, each detected reliably in at least 2 keyframes, of compatible labels or of
    comparable size, merge when both of these hold:
    * The keyframes of each saw the other's place as the object they detected. The other's points
      that such a keyframe sees (unoccluded, in view) lie on its detection, grown by the depth
      noise at the object's distance (max(5 cm, 3 % of the distance)), or in free space, where
      the keyframe sees farther. At most a fifth of them may lie beside its detection on another
      surface, where the keyframe saw something else (two lamps side by side, each detected from
      one side only, stay two).
    * Each object, moved along its own viewing rays by a depth factor within ±15 %, lies on the
      other's detections for at least 40 % of the points those keyframes see, and the two moved
      copies stand in one place: along both horizontal axes, the middle of each lies within the
      other's extent grown by the depth noise (a metal rack seen in front of a sideboard, but
      standing beside its end, stays apart).
  * **Horizontal surfaces** (tables, desks, counters, beds, rugs) are often split by the
    detector around the items that rest on them: a counter top around a book becomes a left and
    a right "desk". Two detections of one keyframe with compatible surface labels whose masks
    touch with continuous depth (at least 50 contact pixels, depth within 3 %) are one
    detection. Pieces of one surface seen from different keyframes (a desk from one side, a bed
    or a rug from another) merge whatever surface labels they carry, when no keyframe detected
    both and either they share surface — at least 100 of their 1 cm points within 5 cm
    horizontally and 10 cm vertically, at median heights within 10 cm — or the map's fused
    surface joins them: one connected, horizontal patch of it (local normal within ~30° of
    vertical) reaches at least half of each piece's points, at median heights within 15 cm and
    at most 0.3 m apart. The second test catches pieces that monocular depth of a close surface
    placed apart (the kitchen island's corner, 0.5 m below the camera, placed 10 cm lower by the
    keyframes that close the loop). At floor height it is not used: the floor joins anything.
  * **Every object of the map is a confirmed one.** A detection is only a candidate until it is
    confirmed, and a candidate is not an object of the map: `-t full` lists
    every object, that is every confirmed candidate (`-t single` those that the new frames
    observe), and the scene JSON carries no confirmed flag, since every object in it is. A
    candidate is confirmed once it is detected with a reliable mask (not mostly in the
    image-border band, where the object is cut off and monocular depth is unreliable) in at
    least 2 keyframes, or in 1 when no other keyframe of the map had it in view (occlusion is
    ignored, so a detection whose depth puts it inside another surface cannot confirm itself),
    or with any masks in at least 4 keyframes that place it alike (their bounds overlap within
    the depth noise): a detection in the band counts half. A tomato at the foot of a robot's
    downward views (the kitchen sequence `b16`), cut off in all 4 keyframes that detected it,
    is confirmed this way; one-off phantoms in the band are not.
    It must also be visibly drawn in the map cloud, so that it appears in every `color=segment`
    cloud in its colour: it needs at least 5 % of the cells of its box's
    largest face at the map's sampling at its nearest detection, and at least 10. A cell is a
    cloud voxel, or the footprint of one depth-grid pixel where that is coarser: a car seen from
    40 m at the nearest in a 1080p video (grid focal 660 px) has one depth pixel per 6 cm, 9
    voxels of 2 cm, and its detections cannot give it more points than its masks have pixels. A
    keyframe's vote for an object counts only for cloud points inside the object's attribution
    gate, its box grown by the depth noise at its viewing distance (max(5 cm, 3 % of the
    distance)): detection masks are drawn generously (a "carpet" mask over a counter top and the
    floor beyond it), and the object's coloured points must coincide with its box. The vote
    needs a third of the keyframes that see a point, so an object detected in fewer of them wins
    only part of its surface (a refrigerator detected in 7 of the ~15 keyframes that see its
    front) or none of it (a light switch on a wall, a dishwasher detected in 2 of ~13). Each
    confirmed object therefore also takes the unlabelled cloud points nearest its own lifted
    points (the 4 nearest to each, within max(3 cm, 2 % of its viewing distance), inside its
    gate; a point two objects pick goes to the nearer), provided a keyframe that detected it
    fused it: an object detected only beyond the fused depth (a car 40–100 m down a street) has
    no surface of its own in the cloud, and the points near its far-placed lifted points are
    other surfaces. An object stays short when its surface did not survive the fusion (other
    keyframes look at it without seeing it, see *Geometry*) or when its detections are all beyond the
    fused depth and do not meet the cloud; it is then still a candidate.
  * Unconfirmed candidates are kept in the map's state, so that a later update can still confirm
    them; they are never emitted, in any format or scope.
  * **Published objects stay published.** An object the map has exported (`objects.json →
    published`) stays confirmed and exported, with its id, label and colour, whatever later
    evidence says of its confirmation: keyframes that have it in view without detecting it (two
    detections are then needed where one sufficed), a cloud that draws fewer of its points, a
    floor a rebuild places higher, or a rebuild's own evidence (*Rebuilding a weakly posed map*).
    Its box is refitted as evidence accumulates. Only latest wins removes it (evidence of
    absence: *Later wins*), and a merge may join it with another object (the lower or published
    id stays; a rebuild's merges are provisional, see *Rebuilding a weakly posed map*). An object
    that moved keeps its published state at its new place. The consequence: a false detection
    lying on a real surface (the comb, 30, that the first 6 photos of `office_sequence`
    publish) is seen in place by every later view, since the surface is where its depth puts it, so once
    published it stays for the life of the map; only a later view that sees through its place
    removes it.
  * A box rests on the surface beneath it where no keyframe saw below its visible bottom: the
    object was cut off by the bottom of every image that detected it, or hidden behind its own
    front. The support is the highest level of the detecting keyframes' points on horizontal
    surfaces (normals within 30° of up) around the box's footprint (within 15 cm of it, at most
    0.3 m below the box; levels of 1 cm with their neighbours), leaving out the points inside or
    within 2 cm of another object's box (candidates too) unless that object is the one it stands
    on (its footprint holds the box's centre, its top at most 2 cm above the box's bottom): a
    tomato 5.5 cm from a plate otherwise rested on the plate's rim, 3.3 cm above the counter.
    The level must also surround the foot, as every confident keyframe that sees around it saw
    it within 25 cm of the footprint: at least 3 of its points in front of two opposite edges of
    the footprint, or in three of the four quadrants the box's axes divide that ring into. A
    ledge on one side (a partition's edge, a sill) is no support: on `examples/camera` a cup
    misplaced on a wall had rested 8.5 cm lower on a partition's edge beside it.
    The box is extended down to the support unless one of the detecting keyframes saw the space
    in between empty (30 % of the samples there
    that it has in view seen through by more than the depth noise) or the visible part is a
    sliver (under a fifth) of the extended box. On `b16` a cup cut off in all 5 of its keyframes
    had its box 6.5 cm above the counter it stands on, and a tomato 3.5 cm; both rest on it now,
    while a shelf seen with the floor beneath it keeps its box, and a power
    outlet on a wall has no support.
  * The OBB is fitted to the detections that agree with each other: monocular depth of a small
    object can vary by tens of percent between keyframes, and the union of such detections is a
    streak along the viewing rays. With 3 or more detections, the box covers those whose bounds
    overlap (allowing for depth noise) the detection most others agree with.
  * Only the best evidence shapes the OBB. Once 2 confidently placed keyframes detected an
    object, the detections of low-confidence keyframes no longer shape its box: an uncertain pose
    moves the whole detection, and in a split `office_sequence` map it placed the wallet onto the
    Raspberry Pi case beside it. Of the rest, detections mostly in the image-border band are left
    out once the reliable ones are at least 2 and the majority. The other detections still count
    for the label and for confirmation. Each object records which kind of detection each of its
    points came from, so the box is fitted to the points of the detections that shape it.
  * A mask that ran onto the surface an object stands on or rises from is trimmed before the
    detection is used. The mask points in the object's bottom band (a quarter of its height) that
    lie outside the plan footprint of its points above that band are removed from the mask and the
    points: a strip of the windowsill in front of a window, the floor in front of a chair. This
    happens only when the object is mostly above that band and the strip is at most a quarter of
    its points, so a keyboard or a laptop's base is left whole. Heights decide, not surface
    normals, because monocular depth often bends such a strip into the object's own surface.
  * The OBB covers the **observed surface** only (see Known limitations): no class-typical size
    is assumed.
* **Geometry.** The map's geometry is a point cloud: the surface of a TSDF fusion of the aligned
  depth maps. Each point takes its colour and object id from the latest update that sees it. No
  mesh is produced. A surface is drawn where 3 keyframes updated it in the TSDF, or, where
  fewer keyframes have it in view, where all of them updated it: the laptop and the right half
  of the monitor that only photos 0 and 12 of `office_sequence` show, or a backpack that only
  photo 7 shows. A keyframe has a point in view when the point lies within its fused depth and
  projects onto a pixel it fuses (valid, not a depth edge, within that depth), whatever that
  pixel shows. Speckle that other keyframes look at without seeing it (a blob one keyframe
  places in front of a wall that the others see) still needs 3 of them, and so does the second
  zero crossing that 1 or 2 keyframes leave a centimetre or two beside a surface many see (the
  rim of the TSDF band). What only one or two
  keyframes see is drawn only from keyframes whose depth scale was measured with a spread
  (IQR / median of the depth ratios) of at most 0.1: nothing else checks a keyframe there, and a
  keyframe that fits the map worse (a stretch of `livingroom.mp4` scaled with spreads of
  0.14–0.27) would draw a surface where it is not. Low-confidence keyframes are not fused.


## How the mapping works

### Inference server

`src/oh_my_slam/server` is a FastAPI app on a Unix socket, `~/Library/Caches/oh-my-slam/srv.sock`
(mode 0600). It falls back to a short `/tmp` path if the socket path is too long. `/health`
answers immediately, even while the models load. It loads four models:

| Model | Role |
|---|---|
| MoGe-2 ViT-L normal | Metric point map, depth and validity, intrinsics, plus a DINOv2 class-token descriptor for retrieval. Its normal head is not loaded: nothing reads its normals, and the other outputs are the same without it. |
| GeoCalib (pinhole) | Gravity direction with uncertainty. |
| YOLOE-26x-seg with the MobileCLIP2-B text encoder | Open-vocabulary instance masks over `segmentation/data/default_labels.txt`, a curated list of LVIS and COCO nouns. |
| MapAnything (Apache-2.0 checkpoint) | Metric multi-view poses, used as a fallback. |

The device is MPS when available, else the CPU, with a per-process MPS memory cap of 100 % of Metal's
recommended working set (13.3 GiB on the M4 Max under macOS 27; the weights take 6.6 GiB of it,
and the former 70 % left a multi-view chunk too little). After each request the GPU thread measures the
memory; after a failed one, or with the memory in use at 90 % of the cap or more, it first frees
Python's cycles and the allocator's cache. The server is `degraded` while the last request ran out of
memory or the memory in use stays at 90 % of the cap or more: requests are still accepted (the commands
warn), and `GET /api/health` names the restart. A request the device runs out of memory for
answers HTTP 500 with the error `out_of_memory`: the mapper then sends that multi-view chunk again
with half its new views (its anchors kept), down to 2, and keeps the smaller size for the rest of the
update. The memory a chunk needs grows with its views and their aspect: 4:3 robot frames failed at
13-24 views, where 16:9 ones map in chunks of 24. MPS is not thread-safe, so every model call runs on one GPU worker
thread (loading, warm-up and every request; a failed request's traceback frames are cleared there,
so the tensors they held are freed on that thread too). The queue holds 8 jobs; beyond that the
server answers HTTP 503 and the client retries. Only GeoCalib's network runs there: its
Levenberg-Marquardt refinement, which synchronised with the CPU at each of its 30 steps (about
0.3 s per image of that thread), runs on the CPU on one of two other threads (`CpuFinish`), with
CPU tensors only. MapAnything is built on the `meta` device and given its checkpoint's tensors
(no random initialisation of its ViT-G first): it loads in about 5 s instead of 28 s.
torch lives only in the server process. The commands never import it, because loading torch and
Open3D in one process aborts on a duplicate libomp.

### Mapping (an update)

The mapper's input is images only: video input and frame sampling are removed (high_level_spec.md
§13; the client samples its own frames). What follows still describes how it treats keyframes
of a video in maps an earlier tool built from one (a keyframe whose source is `<video>@<time>`).

1. **Lock and stage.** Resolve the inputs into keyframes.
2. **Per-keyframe inference.** Each keyframe gets depth (768 px grid), gravity, a descriptor and
   detections at the default threshold (the single-image detection, masks on the 768 px grid).
   Two keyframes are processed at a time, each as soon as ingest has written it, so the
   images are written while the first keyframes' inference runs. For a new map whose keyframes have
   one size, the SIFT features of step 3 are extracted on the CPU while the server's GPU runs
   this inference; their camera gets its prior focal length (the median of the keyframes'
   estimates) once inference is done, which leaves the database as extracting afterwards does.
3. **Features and matching.** The Homebrew `colmap` CLI extracts and matches SIFT features.
   SIFT doubles each photo for its finest scale (COLMAP's default), but not the keyframes of a
   video of at least 1600 px: for those it was most of the COLMAP time and memory (the lv walk:
   36 s and 8.7 GB doubled, 10 s and 2.4 GB not). COLMAP extracts one image per thread, and a
   12 MP photo read doubled takes 2.3 GB: the extraction runs on as many threads as three
   quarters of the memory available holds (at least 2; every core when they fit), which leaves
   the features unchanged. On every core beside the inference server, the 13 office photos
   swapped the machine (extraction 305 s, the update 180-335 s; at 2 threads 64 s).
   Pairs are chosen as follows:
   * Photos: every pair up to 200 images.
   * Otherwise: sequential neighbours plus descriptor retrieval, with loop-closure candidates
     for video.
   * Updates: new keyframes are matched against the whole map up to 150 keyframes, and against
     retrieved keyframes beyond that. A new video also gets its own loop-closure candidates, as a
     new map's: `room.mp4` starts in an office that white walls cut off from the rest of its
     walk, and only its later view of the office through the door joins that stretch to the map.
   * **Loosely verified pairs of a video added to a map** (with the map's keyframes, and its
     loop closures)
     that SIFT verified with fewer than 40 inliers are matched again with LightGlue on the same
     keypoints, the 300 most similar by the retrieval descriptor: the office of `room.mp4` and
     its view through the door share 16 SIFT-verified pairs of 15–21 inliers, 53 of up to 95
     with LightGlue. Photos are matched exhaustively up to 200 and are not (on the synthetic test
     rooms LightGlue verified a photo of another room against the map), nor is a new map (given
     38 more loop closures of the dark hallway, the global SfM of `room.mp4` posed six keyframes
     30–37° off their gravity).
   * **A new camera's lens.** When the new keyframes share one camera that no stored keyframe
     has and that has no lens yet, their own pairs are matched first. Multi-view poses of the
     new keyframes alone are refined with the camera's focal length (within 1.15 of an EXIF one:
     step 4) and division distortion (rotation-staged when rotations alone explain the matches within 0.5°: a camera turning in
     place). A lens found by a fit within 1° becomes the database camera, held from then on;
     the keyframes are inferred again on their undistorted images, and every pair is matched
     (again) with it. The wide-angle pan-tilt camera of `examples/camera`, added to a phone
     video's map of the same office, fits 1390 px and k = −0.513 (0.43°).

   **Weak links of a video** are matched again with LightGlue on the same SIFT keypoints
   (COLMAP's `SIFT_LIGHTGLUE`, on the CPU). A cut between two consecutive keyframes is weak
   when at most one verified pair of keyframes at most 12 apart spans it (loop closures do not
   count): what lies beyond hangs on one link. Every listed pair that spans a weak cut, is at
   most 6 keyframes apart and was not verified is matched again; SIFT's result stays where it
   verified more. On the office walk the white wardrobe doors and the door
   (`f000101`–`f000109`, 67–1300 SIFT keypoints each) had no verified pair to the rest at one
   end and 0–1 at the other. The global mapper left these nine keyframes a reconstruction of
   their own in 4 of 5 builds, and the fifth joined them on one 15-inlier pair, 5 % off in
   depth against their neighbours. LightGlue verifies 15–16 of the 41–42 pairs across those cuts
   (15–67 inliers; SIFT found 0–22 raw matches), and every build poses all 124 keyframes in one
   reconstruction, the nine 1.6–1.8 % off in depth against their neighbours. LightGlue costs
   about 1 s per pair and CPU thread (COLMAP's CoreML provider cannot compile its dynamic shapes
   and was 6× slower), so it runs on these pairs only: 7 s on the office walk, nothing on a walk
   without a weak cut (livingroom). The first use downloads COLMAP's `sift-lightglue.onnx`
   (46 MB) into `~/.cache/colmap`; if that fails, the pairs keep SIFT's matches. `map.json`
   (`updates[].notes.weak_links`) records the cuts and the pairs. Photos keep SIFT: on a 12 MP
   photo's ~5000 SIFT keypoints LightGlue took 4.6 s per pair, and the learned features cost
   more than they gave on the photo sets (ALIKED+LightGlue: features and matching +28 s on
   office, +14 s on hallway, where 1 of 3 maps broke; LoMa-B: 8 min of extraction for the 13
   office photos).
4. **Poses (pycolmap 4.2):**
   * **New map:** global mapping (GLOMAP) runs first. If it places fewer than 60 % of the
     keyframes, incremental mapping runs instead. Photos whose matches a plane holds (more than
     half of the verified pairs planar or panoramic, but not a turn: a robot arm's camera over a
     worktop) are mapped incrementally first, from seeds 0, 1, 2 in turn until no keyframe's
     verified matches contradict its pose; GLOMAP's relative poses are ambiguous on a plane. Rotation-dominant input goes to MapAnything
     multi-view poses followed by triangulation and bundle adjustment. Input counts as
     rotation-dominant when more than half of the verified pairs are panoramic (a pair COLMAP
     leaves planar or panoramic counts only when one rotation explains its matches within 1°:
     a textured worktop seen from places centimetres apart is a plane, not a turn), or when the
     baseline-to-depth ratio is below 0.02, or when the SfM points fix no metric scale (no
     keyframe has 50 well-triangulated points: a few photos panned from one spot, whose SfM
     units are arbitrary — the camera 8 cm from the last one placed 3 m away). MapAnything runs
     in chunks of 24, anchored on up to 4 already-posed keyframes, and is also the fallback when
     SfM fails.
   * **A focal length the keyframes carry stays within 1.15 of it.** When every new keyframe has
     its EXIF focal length (or the pinhole of its camera's known lens), an SfM model whose camera
     is further off it is not accepted (`updates[].notes.sfm_focal_rejected`) and incremental
     mapping with the focal length held poses the keyframes, however far the camera turns
     (`sfm_focal_held`); the multi-view refinements below hold it beyond that factor, the
     distortion alone refined. Without EXIF the prior is the keyframes' monocular estimates, and
     the factor 2 (below). A robot head camera (EXIF 270 px, its `camera_info`'s) walking 0.23 m
     straight ahead was refined to 365 px by the multi-view fallback: pure translation cannot
     tell the two apart, every epipolar line running through the focus of expansion, and the
     images located in that map came out stretched 1.4 times ahead and 2.3 times sideways. SfM's
     bundle adjustment of short walks drifted as far (394 and 441 px for that camera, 1204 px
     for one of 656 px). An EXIF focal length is not always exact: a phone's 35 mm-equivalent
     tag (a rounded integer) can be 8 % off, which SfM corrects within that factor.
   * **Refinement of multi-view poses** (`mapping.panorama.refine_turning`, then again on the
     aligned depth). Every verified match, lifted with its keyframe's monocular depth, must
     reproject onto its partner. Pairs whose matches imply a rotation far from the multi-view
     poses' are left out first (repetitive texture: 128 of 425 pairs on the kitchen sequence
     `b16`). Each depth stratum of a pair (depth ratios of 1.25) weighs alike, so the few far
     matches that carry a moving head's parallax are not outvoted by the many on one near
     surface (far points 7.1 → 2.1 px). From the second robust scale on, each residual is
     whitened along the direction its depth moves it by the depth noise measured from the
     matches (5–7 % on `b16`), so the wrong depth of near surfaces no longer pulls the rotations
     of the views that see far ones: `b16`'s two sweeps' pan axes came 1.8° → 0.5° apart.
     `map.json` records the measured noise (`notes.pose_refinement.depth_noise`).
   * **Lens distortion of a new multi-view map.** Its refinement (`mapping.panorama`) fits one
     focal length for the keyframes, and with it one radial distortion coefficient (COLMAP's
     `SIMPLE_DIVISION`). `examples/camera` is a pan-tilt camera turning in place through a 110°
     wide-angle lens whose image corners lie about 500 px from where a pinhole would see them.
     Pinhole SfM collapses its frames, fails, or explains them with a focal length off by a large
     factor (253–294 px from the global mapper, 28,800–271,000 px from the incremental one, for a
     1370 px prior). A new map's SfM model whose focal length is off the camera's prior (the
     keyframes' monocular estimates) by more than a factor of 2 (an EXIF one by more than 1.15,
     above) is not accepted
     (`updates[].notes.sfm_focal_rejected`; the office photos stayed within 1.1), so
     such input takes this path. A focal length within that factor does not make the model right:
     on the camera's first 9 frames alone the global mapper fitted 1398–1515 px and spread the
     centres of the camera turning in place 3.5–8 m apart, its rotations 20–30° off. So an
     accepted SfM model is also tested against a pan from one spot: rotations alone, about one
     centre, with one shared lens (`panorama.refine_turning`, from SfM's own rotations, its
     focal length and distortion refined unless the camera's lens is known), fitted to up to 200
     verified matches per pair. When they explain the matches within 0.5° (median) through a
     lens (the one found, or a known one) that moves the image corners by at least 15 %, SfM's
     translation is the lens's distortion: the model is not accepted
     (`updates[].notes.sfm_turning_rejected`; every fit is in `sfm_turning_fit`) and the
     multi-view fallback poses the keyframes, staged for rotation. The camera's first 9 frames
     fit 0.24° with a coefficient of −0.47 (37 % at the corners). A camera that moves leaves
     degrees; the office photos, taken from about one spot, 0.49° with +0.11 (8.5 %: parallax
     the lens term absorbs; their own refinement fits no distortion); a turning pinhole (the
     rendered `ainex-captures` head) no distortion: their SfM models stand. A rebuild (below) fits the lens again from all its keyframes when they
     share one camera and the new photos have its image size (its stored camera is a pinhole
     again for it; otherwise the stored keyframes keep their `SIMPLE_DIVISION` camera as fitted): held from an update of the first 9 frames (−0.45), the
     camera's lens bent the 27-frame map (the earlier capture of `examples/camera`: 1920×888,
     tilts `down`, `mid`, `up`), its rotations 4° off the one-update map's, where fitted
     again (−0.53) they are within 0.7°. A pinhole fit here ran the focal length from about 1350 px to
     6700–9800 px and shrank the pan steps and the tilts to a fifth to a seventh (on the
     uncropped frames). With the distortion the 27 frames fit 1392 px and a coefficient of
     −0.524: tilts of +13° to +22° and −13° to −18°, pan steps of 13° and 26–28°, camera centres
     within 10 cm. A rotation-only fit of the matches with a fisheye lens model, outside the
     mapper, agrees (+21°/−17° and a 27.7° step for p08/p09). Over few views the focal length and
     the distortion trade off: on the uncropped frames the first 9 fitted 3750 px and −0.77 about
     as well as 1350 px and −0.40, and turned by half as much. A focal length more than twice or
     less than half its prior (1.15 times an EXIF one) is therefore held at the prior and the
     distortion refined alone. A
     coefficient that moves the image corners by less than 10 % of the half-diagonal is set to 0,
     so pinhole cameras stay pinhole cameras: the rendered `ainex-captures` fit 1 %, and the four
     window photos that open `office_sequence` (a phone, which corrects its images itself; trees
     behind glass) +0.06 with a focal length 1.2 times their EXIF one, 3.5 % — what few views of
     a distant scene let the focal length and the lens trade. Kept, that gave the map's camera the
     wrong focal length for good, the next updates' photos (their EXIF focal length) a camera of
     their own, and the split map two cameras its rebuild could not join (the cup then stayed).
     `examples/camera`'s lens moves its corners by 43 %. Otherwise the map's camera becomes a
     `SIMPLE_DIVISION` camera, which later extensions keep as it is; a rebuild fits it again. SfM itself keeps the pinhole model: with
     the distortion it posed the frames orbiting a shallow scene, the centres 0.4–0.8 of the
     scene depth apart and the tilts 1.5–2 times too large.
   * **Keyframes of a camera with distortion are inferred undistorted.** Monocular depth of the
     distorted image, lifted along the lens's rays afterwards, stays inconsistent (the depth was
     solved for a pinhole), so once the multi-view fit has found the lens the keyframes' depth,
     gravity and descriptor are inferred again on their undistorted image. That image is a
     pinhole of the same size and principal point whose focal length holds the whole lens
     (`1 + k r²` times the lens's, `r` the image corners' distance from the principal point over
     the focal length: 0.70 on `examples/camera`, whose undistorted image at the lens's own focal
     length cut a sixth of the width at each side and 9.5 % of the scene's solid angle). Holding
     only the lens's field of view along the image axes (0.75, the lens's corners cut) left that
     map's walls leaning 2–3° and a door frame at the image's side 2–5° from vertical; holding
     the whole lens, within 1–2°. Where it shows nothing of the lens it takes the colours of the
     lens's nearest edge — a black border made MoGe misjudge the surfaces next to it, the tilts of
     one pan position disagreeing by 22 % instead of 5 % — and its depth there is invalid. The
     detections stay those of the keyframe's own image, which the detector sees as the camera
     took it, moved onto the undistorted grid through the lens model (masks resampled, boxes from
     their outline): detecting on the undistorted image changed them (a doorway became a stool, a
     wardrobe and a chair two sinks). Its depth is lifted where segmentation lifts any mask: a
     clock in the very corner of one `examples/camera` frame lies wholly on depth edges there and
     has no points.
     An update of such a map infers its keyframes undistorted from the start. Their depth,
     validity and masks then lie on the undistorted image's grid (`K_grid`: the pinhole of
     `frames.json → K`, `Intrinsics.pinhole`, on its `grid`);
     `frames.json → K` records the lens as `k`, the pose refinement, the contradiction checks and
     locate use the feature matches where the lens's pinhole sees them (read on the
     depth grid where the undistorted image shows them), and the stored keyframe image (the
     input) is undistorted wherever its colours meet the depth. The camera's distortion is
     recorded as OpenCV's rational
     coefficients (k1, k2, p1, p2, k3, k4, k5, k6; within 0.0001 px of the lens) and the exact
     model in `intrinsics_custom`. On `examples/camera` independent SIFT matches, rotated by the
     map's poses, meet within 0.23° (median; p90 0.82°) along the rays the map lifts its depth
     with, where the pinhole's rays left 2.59° (p90 7.1°), and the desk lamp seen at the image
     centre and at its border lifts to one place instead of two 0.5 m apart. It costs one more
     inference pass of the keyframes' geometry (about 12 s for the earlier capture's 27 frames).
   * **Weakly linked parts of a new map** (typical of a video walk through several rooms): a
     stretch that hangs on the rest by one weak link — a doorway crossed with a few dozen
     matches, or one keyframe shared with the rest — has no scale of its own for the global
     mapper, which returns it shrunk onto one point or at an arbitrary scale depending on its
     random start, and its orientation rests on that link alone. After SfM:
     1. An SfM pose needs 20 triangulated points. Keyframes with fewer are not accepted as posed
        (a stretch shrunk onto a point triangulates nothing); incremental mapping with the others
        fixed may register them again. After step 2, a pose that contradicts the keyframe's own
        verified matches (median symmetric epipolar distance above 0.25°; correct poses stay
        within about 0.1°) is not accepted either: on the 6-photo office map the global mapper
        settled one keyframe on 67 matches to one neighbour against 931 to two others. Nor is a
        pose whose SfM points the keyframe's own depth contradicts: its depth ratio over the
        model's metric scale lies outside 0.8–1.25 for photos (the depth alignment would leave
        it unfused, and no neighbour covers its view) or 0.5–2 for video (it would be left out).
        Two photos taken walking down a hallway, a forward motion the global mapper cannot
        resolve, were placed 1.3–3.9 m along it and 0.5–1.6 m apart in height from run to run,
        with ratios of 1.3–4. Such keyframes are joined like unplaced ones (step 3), except in
        an incremental model of photos a plane holds together none of whose keyframes its
        matches contradict: there the depth is wrong, not the pose (a robot arm's views 0.18 m
        above a worktop, within 1.9 cm of its kinematics, at ratios of 0.58–1.54), and the
        keyframe keeps its pose and is fused at the scale of its own points. Photos that hang
        on the rest through one keyframe are joined like unplaced ones too: at most two photos
        whose triangulated points that keyframe sees and no other (a link is 15 shared points).
        Nothing in the
        reconstruction fixes how far from that keyframe they are, and they are too few for step 2
        to judge by their depth. The two hallway photos are such a pair: over 100 seeds of the
        global mapper on one set of matches their depth ratios ranged over 0.015–400, and in 6
        seeds the depth check kept one or both placements (the first photo 0.13–0.92 m from the
        room's first photo instead of 1.46 m). Joined like unplaced ones, they were at 1.46 m in
        all 100. Keyframes of a video are not judged this way. The multi-view refinement itself
        can still go wrong there: in 1 of 10 full runs the global mapper left both photos
        without support, and their refined poses put the second 2.6 m off and the first 0.4 m
        too high, against their depth (both low confidence).
     2. Each keyframe's SfM scale is measured against its MoGe depth (median depth ratio at its
        triangulated points), and its tilt against its GeoCalib gravity (1–3° on correctly posed
        keyframes). Co-visible keyframes whose ratios agree within 15 % and gravity within 10°
        form blocks. A block that hangs on the rest by a bridge or through one viewpoint and
        disagrees with the largest block by more than 12 % in scale or 5° in gravity is scaled and
        levelled about the keyframe it hangs on (the one with the most verified matches to it);
        what hangs on it follows.
     3. Keyframes still unplaced that verified matches connect to the posed ones get MapAnything
        poses anchored on the posed keyframes next to them in capture order (video) or on the most
        similar ones (photos). A secondary reconstruction that shares 3 or more keyframes with the
        main one is merged through the similarity of the shared poses instead.
     4. Realigned and multi-view keyframes are refined with every verified match and the depth,
        the rest fixed, and realigned blocks are levelled with their gravity again (the weak link
        can pull their tilt away).
     5. Guards: a keyframe placed within a tenth of the median step of another keyframe's centre
        while looking elsewhere (optical axes more than 3° apart) is left out, unless its own
        points or matches support the pose or the pair's matches are a pure rotation; a re-placed
        keyframe whose gravity is still more than 25° off is left out too.

     Keyframes with no verified match to the rest are left out and listed. `map.json`
     (`updates[].notes.sfm_unsupported`, `sfm_join`) records what was re-placed and how.
   * **Update:** photos of the same size whose EXIF focal length matches an existing camera's
     prior (the same device and zoom) share that camera, and so its refined focal length;
     without EXIF, frames of the same size and the same kind of input (video frames, or
     photos) share it as before. A video and photos are never one camera: the pan-tilt
     camera's 1920 x 1080 photos took a phone video's pinhole, and their lens was never fitted. Incremental mapping continues
     the stored model only (no further models), with the map's keyframes and cameras fixed and
     a fixed random seed, and the result is mapped back onto the map frame. A fixed keyframe
     that COLMAP dropped and registered again elsewhere (a weakly supported stored pose) is left
     out of that similarity and keeps its stored pose; a result that moved most of them is
     discarded. New cameras keep the focal length the extension refined. Keyframes it cannot
     place, whose depth contradicts the pose, or whose pose contradicts their verified matches
     (as above) are posed by anchored MapAnything and refined with the matches and depth. In
     that refinement each new keyframe's gravity estimate is a prior on its tilt (its GeoCalib
     uncertainty, at least 1°), since the map is gravity-aligned: `room.mp4`'s office, joined to
     its walk by 16 loop-closure pairs of 15–21 inliers, was otherwise refined 13–21° off its
     gravity, and the camera registered on it 17°. A new map's joined keyframes take the same
     prior, about the mean gravity of the keyframes SfM posed (it is not levelled yet): mapped
     alone, `room.mp4`'s dark hallway hung 20–38° off its gravity.
     * *A video placed as a block.* A video whose keyframes the extension leaves unregistered
       (12 or more) is first mapped on its own, as a new map of it would be, from a copy of the
       map's database (its features and matches; only its images registered), levelled with its
       gravity and in metres. That block is placed by the similarity about the vertical (yaw,
       scale, translation) that brings the points its keyframes share with stored keyframes, at
       their depths, onto each other (RANSAC; points within 8 m, agreeing within 5 cm or 8 % of
       their depth), together with the centres of its keyframes the extension did register
       (within 10 cm): at least 40 agreeing points from 3 pairs, scale within 1/3–3. The scale
       is 1 when both are metric (the far points a view down a hallway shares, whose depth is the
       least sure, shrank `livingroom.mp4` to 0.79 of its size), fitted only when the block has
       no metric scale of its own or the map's is a pan's (multi-view depth). Its
       keyframes then take the block's poses and are refined together with the matches, depth
       and gravity, the map's keyframes fixed. Anchored chunk by chunk on the stored keyframes it
       looked most like, `livingroom.mp4` added to a map of `room.mp4` (14 SIFT pairs of 15–20
       inliers between them) was shrunk to a third and stacked onto the bedroom; as a block it is
       one apartment with them (depth agreement with the room's keyframes 0.96).
     * *A camera turning in place* (a new camera of the update whose lens was fitted, or a new
       map's multi-view fallback that found a lens) is given one optical centre, the median of
       its keyframes' (of those SfM registered, when three or more), and its rotations are
       refined alone, with the depth (a pure-rotation model bends them to the parallax of the
       phone views they are matched with: 15° off their gravity); taken when one centre explains
       the matches within 1° (median). The
       pan-tilt camera's views up at a bare ceiling were otherwise placed 0.13–0.17 m from the
       others.
   * **Maps with fewer than 3 keyframes:** SfM is re-run over all keyframes and aligned to the
     stored poses.
   * **Rebuilding a weakly posed map.** An update holds the stored keyframes fixed, so a pose SfM
     did not give would be frozen for good: the four window photos of `office_sequence` mapped
     first are posed by the multi-view fallback (no SfM scale, matches mostly on the trees behind
     the glass, see Known limitations), and the 4 + 4 + 5 map kept boxes up to 3 times longer
     near the camera, two extra objects and one window fewer than the one-update map.
     * *When.* A map of photos (every update) with at most 60 keyframes, one of which SfM did not
       pose (refined by feature matches, or holding fewer than 15 SfM points), is mapped again
       with the new photos, as one update of them all. A map of at least 3 photos that SfM
       posed none of (a pan from one spot: the pan-tilt camera alone is posed by multi-view, at
       the scale of its own depth, about half of metric through its wide lens) is rebuilt with a
       new video as the video and then the pan would be mapped: the video on its own (see *A
       video placed as a block*), the pan's keyframes matched with every keyframe of the video
       and registered onto it with their lens held (incremental mapping; anchored multi-view for
       those it leaves), then given one centre. Mapped together by global SfM, the pan-tilt
       camera's keyframes bent `room.mp4`'s walk (98 keyframes realigned, the lens refitted to
       k = −0.41) or were left out. The photos and the video keep cameras of their own. Not when the last two rebuilds left the
       same keyframes weak and those are still the weak ones (more photos did not help, and a
       rebuild costs more each time), nor when the last update already rebuilt it and left it
       rotation-dominant (a head turning in place: more photos from the same spot give no
       parallax, and it would be rebuilt every time at a cost growing with the map);
       `updates[].notes.restart_skipped` says why. A rebuild that would leave out any stored
       keyframe is abandoned in the same update and the map is extended instead
       (`notes.restart_abandoned`); one that succeeds is recorded in `notes.restarted`.
     * *What it keeps.* The stored keyframes are mapped from what the map holds of them: their
       images, depth and validity (pixels earlier updates retired stay retired, so an object
       they removed does not come back), intrinsics, gravity, descriptors and detections — no
       inference runs again — and the SfM database keeps their features and matches. Each keeps
       the update that added it: latest wins judges the rebuild's verdicts update by update (an
       object's strikes as those updates gave them), and the places of removed objects carry
       over.
     * *Ids.* An id the map published stays with its object. Each detection records the id it
       was first published with (`instances.json → first_id`, never rewritten), and a rebuilt
       object takes the ids of the stored detections it owns that were the first to carry
       them (an id's founding detection): the published ones before a candidate's, then the
       lowest. A rebuilt object that takes a published id is published whatever the rebuild's
       evidence says of its confirmation (published objects stay published), and latest wins
       judges it as any object of the map. The rebuild never gives one object two published
       ids: its grouping keeps instances whose detections carry different ones apart, as it keeps
       two existing objects apart, and its merge of duplicates never joins two objects holding
       the founding detections of different ones (an object with other detections of a published
       object may still join another as its duplicate). Every published id thus keeps an object
       of its own, in the output. A candidate's id (never exported) whose founding
       detection another object took resolves to that object, provisionally
       (`objects.json → rebuild_merged`: each rebuild decides again). The map's other merges
       (`merged_into`) are permanent, and when the extension merges two objects the published id
       stays before a lower candidate's. A published id that no object takes is listed in the
       update's `objects.removed`; none vanishes unreported. A stored detection keeps its ids
       when the rebuild infers its keyframe again on another undistorted image (a lens fitted
       again: the masks move onto the new grid, the ids with them); lost there,
       `examples/camera` (its earlier 27-frame capture) split 9 + 9 + 9 renumbered every object at each rebuild and gave four
       published ids to other objects. Objects first seen by the new photos are numbered on from
       the map's count, as an extension numbers them. So ids can differ from the one-update
       map's where an earlier update had published one (spec §2.3). In `office_sequence` split
       4 + 4 + 5 the four window photos publish two windows, 9 and 22 (the one-update map
       numbers the second 21). Before the rebuild kept published ids apart, its grouping could
       put 22's founding detection with window 9, or both windows in one object: 22 then went
       to the other window's object for an update (`rebuild_merged`), and a geometric rule that
       gave it to a rebuilt object standing where the map had published it did not cover the
       second case (2026-10-05: 9 and 22 in one box for an update). Kept apart, 22 stays on the
       second window after every update.
     * *Cost.* The rebuild re-poses and re-fuses every keyframe: office 4 + 4 + 5, updates 2 and 3
       took 18 s and 17 s (extending: 17 s each); ainex 40 + 39, update 2 took 127 s
       (extending: 84 s; the whole sequence in one update: 158 s).
     Maps posed by SfM, videos and larger maps are extended.
   * If no new keyframe overlaps the map, the command exits 5 and the map is unchanged.
5. **Refinement.**
   1. Geometry is re-run for keyframes whose COLMAP focal length differs by more than 3 %
      (keyframes whose camera turned out to have distortion are inferred again undistorted
      instead, step 4).
      MoGe-2's network does not depend on the focal length, which enters only its
      post-processing (the point map's depth shift is solved for that focal length, then depth
      and intrinsics follow). The first pass therefore asks the server to keep the network
      output of each keyframe without EXIF (the point map before MoGe's output remap and the
      binary mask: 2.2 MiB at 768×432), and the re-run sends the pixels the first pass read and
      gets that output re-solved with the COLMAP focal length: the depth, validity and
      intrinsics a second forward pass gives, bit for bit, in 7 ms instead of 180 ms (on the
      office video, 106 keyframes in 1.3 s instead of 18–20 s). The server keeps at most 1 GiB
      of such outputs, oldest dropped first; it hands each out once, and drops those older than
      30 minutes at its next geometry request. A re-run that finds none runs the network.
   2. For a new map, the metric scale is the median ratio between MoGe depth and SfM depth, and
      the map frame is defined.
   3. Each keyframe's depth is aligned to the map. The scale comes from its SfM points, or
      densely from overlapping keyframes. A scale outside 0.5–2 rejects the keyframe. A scale
      outside 0.8–1.25 marks it low-confidence, and such keyframes are excluded from fusion.
      A dense fit compares the keyframe's depth with what its neighbours see along the same
      rays. A surface much nearer than the rest of a view (`examples/camera`'s ring at the lens)
      is seen by a neighbour beside where the keyframe sees it, against the wall behind, and
      monocular depth may place it anywhere: such comparisons made 25–45 % of a fit at ratios of
      7–9 (or 0.1), and the fit gave scales up to 9.3 where the walls agree at 1.0. Pixels
      nearer than half the view's median depth therefore take no part, on either side, and the
      ratio is the median of the dominant cluster (within a factor 1.5 of the densest 10 % wide
      window). A fit that fails or stays inconsistent (spread above 0.3) is never stored: the
      keyframe takes the median scale of the keyframes it was fitted against and is
      low-confidence (one on `examples/camera` where there were seven, one at ×9.3). Each
      keyframe is first fitted against keyframes before it in capture order, so where a few
      disagree with the rest the order decides which agreement a fit finds (p07_down at ×2.0
      against the p06 frames, whose view of the ring it shares, where p07_mid and the p08 frames,
      which see the same desk, agree at ×1.05); once all are aligned, the densely aligned ones are
      therefore fitted twice more against the 8 aligned keyframes nearest in viewing direction,
      on either side. `ainex-captures` keeps its scales and its frame agreement.
      Dense alignment goes keyframe by keyframe, so its scale drifts along a long sequence, and
      one scale per keyframe cannot reconcile a near field (a counter top 0.3–0.7 m away) that
      disagrees with the neighbours' by 10–30 % while the far walls agree. The depth of all the
      map's keyframes is therefore adjusted together: each keyframe is paired with every
      keyframe (up to its 50 nearest by viewpoint) whose optical axis differs by less than 45°,
      sequence neighbours and loop closures alike. Each pair measures the median log ratio of
      the two depths on the surfaces both see, in both directions, in bins of image place (the
      source keyframe's cells between the field nodes below) and of depth (up to 6 per cell),
      and one correction per keyframe — a scale, a near/far tilt about its median depth and a
      smooth field over the image, `log d' = log d + a + b (log d − log median) + F(x, y)` — is
      solved from all of them at once (robust least squares; the tilt has a prior of 0 and is
      at most ±0.3; F is bilinear between 4 × 3 nodes, each pulled to 0 and to its neighbours,
      its mean over the image 0 so that it moves no scale, and the fields summed over the
      keyframes 0 node by node, since overlapping keyframes see their shared surfaces at the
      edges of both and cannot tell every keyframe bending alike from none; no pixel's depth
      changes by more than a factor 1.5; sparse-scaled keyframes and the map's first keyframe
      hold the metric scale but are tilted and bent like the others; low-confidence keyframes
      follow the others). Monocular depth bends surfaces across the image, differently in every
      keyframe: on `examples/camera` the field brought the pairs' median disagreement from 4.3 %
      to 2.5 %, their p90 from 11.7 % to 4.7 %, the share of pairs above 10 % from 14 % to 0 and
      the worst pair from 22.5 % to 8.1 %, with the walls within 1–2° of vertical. The map's stored
      keyframes take part too, so a later update that closes a loop spreads the correction over
      the whole loop, as one update with the whole sequence would: their depth is rewritten and
      their objects move with them. The field bends the keyframes of a map the multi-view fallback
      posed (every keyframe of the adjustment: a pan from one spot, `examples/camera`,
      `ainex-captures`); a map SfM poses takes none, and a field an earlier update gave its
      keyframes is undone. There the field fitted the overlaps' clutter, and `office_sequence`
      mapped in one update and in several (4 + 4 + 5, 6 + 7) gave boxes agreeing at IoU
      0.41–0.47 (0.57–0.62 without it). `frames.json` records each keyframe's `depth_scale` (at
      its median depth), `stats.depth_exponent` (1 + b), `stats.depth_field` (the field's 4 × 3
      nodes) and `stats.depth_bend` (the field's largest factor away from 1), every adjustment's
      composed.
   4. For a new map, the map is levelled with its horizontal surfaces — before the global
      adjustment, on the depth as aligned: the adjustment bends the keyframes to agree with each
      other, it does not know where up is (on `examples/camera` its floor leaned 2.5° against the
      walls, and levelled with it, so did the walls). Up is the mean of the surface normals of the
      confidently placed keyframes (every 4th pixel, away from depth edges) within 10° of the
      current up, then within 5° of that mean, five times (`mapping.frame.horizontal_up`); a
      ceiling counts like a floor. Unlike a RANSAC plane of the floor band, which levelled the
      kitchen sequence's same keyframes up to 1.5° apart depending on their tilt before (the
      floor seen 2-3 m off at grazing angles, fanned between keyframes), it does not depend on
      the tilt before, and it weighs the counter top the camera looks at as much as its pixels.
6. **Integration.** The update applies latest wins, updates the objects (the fused surface
   tells pieces of one horizontal surface: it is fused only in the boxes where they ask for it),
   applies latest wins within the update in input order (see *Later wins*), fuses the cloud once
   (Open3D TSDF; after the objects this update removed retired their pixels), gives the cloud's
   points their object ids, exports the scene and commits. Each
   keyframe is fused up to 2.5 times the map's median depth (at most 30 m) as it placed that
   depth before its near/far tilt: the tilt moves surfaces, not which of them the keyframe
   contributes (outdoors, where it deepens the far field by 15–35 %, a fixed cut dropped the
   views that make facades 10–20 m from the path reach 3 keyframes). Every step of the fusion is
   local — a voxel depends only on the keyframes, a surface point on its two voxels, the
   few-views and removed-place tests on the point — so a map of more than 300 000 voxel blocks
   (a street walk: millions) is fused in slabs of about as many blocks, one at a time, with the
   same points and the memory of a slab. The per-keyframe projections of the cloud's points
   (few views, attribution, removed places) cull the points in 25 cm cells outside the
   keyframe's frustum and run on up to 8 threads over parts of the map. Monocular depth is
   least reliable near the image border, and the TSDF (a 4 cm band) keeps each disagreeing
   placement of a surface as a layer of its own: on `ainex-captures` the keyframes that saw the
   wall beside door 1 in their outer 15 % placed it up to 6 % nearer or farther than those that
   saw it near their centre, and the wall came out 12–15 cm thick, doubled below the light
   switch. Before fusion, each keyframe's border (its outer 15 % on each side) therefore takes
   the depth of the keyframes that see the same surface near their centre (reconstruction's
   `reconstruction/borders.py`, applied to the keyframes by mapping): every 4th border
   pixel is projected into its 8 nearest keyframes by viewpoint, and where it lands in one's
   central part on the same surface (within 10 %), its cell of 4×4 pixels is scaled by their
   mean depth ratio. Border pixels no keyframe sees centrally keep their depth.
   Then the keyframes are made to agree everywhere, as multi-view stereo fuses its depth maps.
   Neighbouring keyframes still disagree by ~3 % (7–10 % outliers), and on `office.mp4` the
   desk legs came out fat, doubled or tripled and the monitors as slabs with offset copies.
   The copies come from keyframes of other passes 40–55° away: the sequence neighbours agree
   with each other. Every 2nd pixel is therefore projected into every keyframe whose optical
   axis lies within 60° (up to the 96 nearest by viewpoint). A keyframe that sees the same
   surface there (within 3 %) gives its depth along the pixel's ray, and the pixel's 2×2 cell
   takes the median of these depths and its own. A keyframe whose depth there lies more than 3 %
   beyond the pixel sees through it. Where at least 2 keyframes see through a pixel, more than
   see it, the cell is left out of the fusion: these free-space violations are the offset
   copies. A keyframe of an older update never counts as seeing through a newer one's pixel,
   because what it saw through may have been placed there since (latest wins). Most of the gain
   comes from leaving those pixels out (about 10 % of the office's pixels). The median alone
   merges the layers within 3 % (a third fewer cloud points). On the office walk, rendered from
   8 keyframes against their own depth, leg pixels within max(4 cm, 3 %) went from 0.73–0.75 to
   0.85, and the ring around them where the map stands in front of the keyframe went from
   0.39–0.42 to 0.27. For the monitors these went from 0.63 to 0.79 and from 0.40 to 0.22. The
   price is up to 1 point more of pixels where the map lies behind the keyframe (the nearer of
   two disagreeing placements is the one left out). It takes about 2 s for 124 keyframes, at
   every fusion setup, and the fusion of fewer points saves about as much. Both the consensus
   and the border correction change the depth in memory only: the stored depth is unchanged.

### SfM back end (`OH_MY_SLAM_SFM_BACKEND`)

`colmap` (the default) or `visloc`. With `visloc`, the incremental mapping of a *new* map in the
older mapper (the fallback after GLOMAP places fewer than 60 %, the plane seeds, the held-focal
retry, a small rebuild) runs the visloc-rs v0.6.0 mapper `colmap_incremental_mapper`
(`OH_MY_SLAM_VISLOC_MAPPER`, else the `PATH`; a missing binary fails at the mapper's start)
as a subprocess (`mapping/sfm_visloc.py`): the COLMAP database's keypoints and verified pairs
(≥ 15 inliers) are exported to it, and its models come back as COLMAP reconstructions on the
database's camera, image ids and keypoints, so every COLMAP step after it works unchanged.
Everything else stays on COLMAP: features, matching and verification, GLOMAP (the first mapper
of a new map), every extension of a stored map (visloc-rs cannot hold frames fixed: the map
frame would move), triangulation with held poses and `/locate`'s PnP (visloc's has no focal
estimation). The prior-first engine and the service's `/locate` use no SfM at all.
COLMAP maps instead, in the same call, when:

* the images do not share one camera with a focal-length prior (visloc-rs models every camera
  as calibrated); a lens (`SIMPLE_DIVISION`) is held, its keypoints exported where its pinhole
  sees them;
* the mapper exits non-zero (its output goes to the update's `colmap.log`);
* its largest model places fewer than 60 % of the images: its pipeline keeps the first
  reconstruction and drops every later one under 10 images (not configurable), which on the
  10–11 photo subsets of office_sequence left 2–3 images in 7 of 15 runs.

The seed is always explicit (0 unless a caller gives one): the mapper repeats a run exactly. The
largest model is taken and the others kept, as for COLMAP. The update's notes in `map.json`
record `sfm_backend` (`visloc`, or `colmap` with `sfm_backend_fallback`, the reason) whenever
the posing model came from the switched call; with `colmap` nothing changes.
Measured (`~/oh-my-slam-data/experiments/visloc/results/ab.md`, `worktree_smoke.md`): as
accurate as COLMAP's incremental mapper on exact poses, 8× faster on 79 frames (2 s against 17 s)
and about as fast on 13 photos, but less complete on real photos (office_sequence 10–12 of 13
against 12–13) and as seed-dependent; mapper time is seconds of an update dominated by
extraction and inference, so the default stays `colmap`.

### External multi-view engines (`OH_MY_SLAM_NONE_ENGINE`)

A network in the place of MapAnything for the frames without a prior (*Prior-first
registration*). Frames with priors never reach it. An engine is a manifest
(`core/engines/<name>.json`) and a runner (`server/runners/run_<name>.py`); its code and weights
are not in this repository:

| Name | Checkout, package and environment | Views per call | `timeout_s` | Licence |
|---|---|---|---|---|
| `loopmap` | `loopmap/repo` (`loopmap`), `loopmap/.venv` | 32 | 300 | FAIR Noncommercial Research License v1: research only, **the outputs (poses, depth, so the maps built with it) included** |

* *Which engine.* The variable's name, taken as it is, else LoopMap where its environment,
  checkout and weights are there, else MapAnything
  (`multiview_engines.DEFAULT_NONE_ENGINE`: the one switch; `"mapanything"` there makes LoopMap
  opt-in). The service and the inference server both read the variable: start both with the same
  one (`server.sh` passes its environment on). Any commercial use needs
  `OH_MY_SLAM_NONE_ENGINE=mapanything` and the maps built again.
* *Installing LoopMap* (1.3 GB, and 4.6 GB of weights) is accepting its licence; the service never
  downloads it. From this repository's folder:

  ```sh
  P=~/oh-my-slam-data/ports/loopmap && mkdir -p $P
  git clone https://github.com/facebookresearch/loopmap $P/repo
  git -C $P/repo checkout 7f1723b2d8b5a0f3895d989c10513406e456e738
  uv venv --python 3.12 $P/.venv
  uv pip install --python $P/.venv/bin/python -r src/oh_my_slam/core/engines/loopmap.txt
  uvx --from huggingface_hub hf download facebook/loopmap model.safetensors \
      --revision 62fda9617533dc0da792a8ac0062b5fb86dfd051
  ```

  then restart the service and the inference server. The versions listed are those measured on
  the serving machine; a CUDA host needs the torch build of its CUDA (not measured there).
* *Where.* The folders are under `OH_MY_SLAM_MULTIVIEW_HOME` (default `~/oh-my-slam-data/ports`),
  the weights in the Hugging Face cache (`HF_HUB_CACHE`, `HF_HOME`). The inference server verifies
  the commit, the SHA-256 of the package's sources and of the weights when it loads (4-10 s). When
  one is missing or another, it loads MapAnything instead, and says so in its log and in the detail
  of `multiview` in its `/health`.
* *Its process.* Each call is an offline process of the engine's own environment
  (`server/runners/launch.py`), started, awaited and reaped by the inference server on a thread
  beside the GPU worker (`CpuFinish`): the device's memory goes back when it ends, interactive
  requests are served meanwhile, and Metal's one-thread rule holds within each process. MapAnything
  is not resident then: it is loaded when a request needs it (the older mapper, the fallback) and
  freed before the engine runs. One call at a time. The process ends after `timeout_s` (loading
  included), and on a job's cancel, the server's stop or the service's: each looks at least twice a
  second, also while the call still waits for the device thread, a CPU thread, the process before
  it or a busy server. A process that cannot be started or read (its environment removed or
  replaced since the server verified it) is a failed call, so MapAnything takes over; an image
  that does not exist stays the request's error.
* *Turns* (`server/turns.py`). The server's queue gives interactive requests the device first, but
  not before another process: the GPU shares its time between the two, and a dry run beside a call
  took 6.3 s at worst (2.2 s alone), all of the extra time in its one depth request. So the server
  suspends the engine's process (SIGSTOP) from an interactive request's arrival to its answer and
  0.1 s more. PyTorch sends Metal seconds of work ahead, which a suspended process no longer stops:
  the launcher waits for the device after each attention and linear layer (`short_queue`; at most
  0.65 s ahead, the same time in all, the same answer bit for bit). Bounds: one pause lasts 4 s at
  most, the process then runs 0.5 s for every 4 s paused, and the pauses of a call last its
  `timeout_s` at most together, which does not count them (so a call ends within twice that). A
  suspended process still ends with a cancel, a stop, the timeout (SIGKILL) and a crash of the
  server: it has a process group of its own, which the system continues when its parent dies, and
  it then ends itself.
  With a locate and a dry run back to back during a whole update of 33 frames on the serving
  machine (`interactive.latency_under_load`: at most 3.0 s and 2.0 times idle):

  | | locate, median / max | dry run, median / p90 / max | p90 of all | ratio | 32 views |
  |---|---|---|---|---|---|
  | idle | 0.07 / 0.07 s | 2.23 / 2.26 / 2.29 s | | | 89-91 s |
  | MapAnything | 0.08 / 0.19 s | 3.56 / 7.69 / 8.51 s | 7.48 s | 1.58 | (calls of 7-8 s) |
  | LoopMap, no turns | 0.08 / 0.28 s | 3.28 / 5.25 / 6.32 s | 4.61 s | 1.47 | 106 s |
  | LoopMap | 0.08 / 0.21 s | 2.50 / 2.99 / 3.93 s | 2.68 s | 1.12 | 141 s |

  At `evaluate.py`'s own cadence: 2.80 s, ratio 1.13, 122 s for the 32 views. The slowest dry
  runs left are beside fusion, on the CPU. Suspending changes no map: two
  undisturbed runs differ as much as a disturbed one from them (12 mm, one tilt of 0.09 deg).
* *Windows* (`register_ma.Joint`). MapAnything's scheme with larger calls: at most `overlap` (6)
  anchors that together resemble the new frames best, then the new frames in canonical order, no
  poses given. Each call is aligned on its anchors by one similarity and scaled by depth images,
  else by the anchors' stored depth; the calls overlap through the frames registered before. The
  engine's metres and focal lengths place nothing: its depth is lifted with the camera's own
  intrinsics, `scale_source` and `scale_sigma_rel` come from where they came before, and the same
  depth agreement, `too_close` and map-consistency checks decide on every frame.
* *Grids.* Every multi-view depth grid covers the whole image and carries the camera's own
  intrinsics resized to it, LoopMap's and MapAnything's alike (`multiview_mapanything
  .on_full_image`). MapAnything predicts a focal length of its own even when given one (756 px for
  a camera of 1392 on `examples/camera`); its grids kept it, so a reader that projects a pixel onto
  the grid (`sample_depth`, `motion.pair_scale`, the anchors' depth) took the depth of another one.
  A keyframe stored before keeps its grid as it was fused: build such a map again.
  MapAnything without priors places fewer frames since, and places them better: the rendered house
  28 of 57 (41 before), median error 0.08 m (0.25), largest 0.23 m (0.55), but 353 dangerous free
  cells (198); `examples/camera` 3 of 36 (16; the job is rejected either way); `ainex` 69 of 79
  (69). The frame of `examples/camera` without a prior, which it had put 0.78 m off, is rejected.
  An independent harness on the same code placed 41 of 57 (0.25 m, 11.6 % dangerous free against
  25.9 %); each harness repeats its own result and the cause is not known. LoopMap gives the same
  map in both.
* *Focal lengths* (`service.focal_check`, api.md §4 `focal_warnings`). The engine's own estimate
  per view, its resize and crop undone, against the calibration sent. Measured with LoopMap
  (2026-12-22):

  | capture | fx sent | estimate | views | job |
  |---|---|---|---|---|
  | `ainex` | 270 | 433 (+61 %) | 32 | warns; rejected, `rotation_inconsistent` |
  | `ainex` | 430 | - | - | no warning; 79 of 79 placed |
  | street, 65° stated | 1005 | 1094-1103 (+9 to 10 %) | 20-32 | warns in 3 of 4 jobs; 1 of 151 placed |
  | street, 60° stated | - | - | - | no warning; 98 of 151 placed |
  | office | 2556 | 2766 (+8.3 %) | 8 | warns in 1 of 3 jobs; 13 of 13 placed |
  | rendered house (true fx) | - | - | - | no warning, in four orders of the photos |

  The office is at the bound: its calibration is the EXIF focal length, and its other jobs have
  under 8 views.
* *Sigma floors* (map.md §2 step 8; `register_ma.SigmaFloors`, `FLOORS` by engine). LoopMap keeps
  MapAnything's: posed calls 0.05 m or 3 % of the median depth and 1.5°, unposed ones 10 % and 5°,
  a single anchor 6°. Its errors on rendered ground truth, unposed calls, every accepted frame in,
  after one similarity (3-D RMS, median, largest): house 57 of 57, 0.014, 0.004, 0.053 m and 0.09°
  RMS; the same photos under three shuffled orders 0.012-0.015 m and 0.12-0.13°; table 24 of 24,
  0.002 m and 0.09°; turn 36 of 36, 0.10 m (no parallax, so no scale is fitted) and 0.06°.
  `update.sigma_containment` is 1.0. No *real* capture here has true poses, posed and single-anchor
  calls were not measured apart, so no floor is lowered.
* *Order and scale.* The shape does not depend on the order of the photos (above), the metres do:
  the true size is 0.81, 0.97, 0.97 and 1.30 times the map's in the four orders of the house
  (stated `scale_sigma_rel` 0.65), because the scale comes from monocular depth and not from the
  engine. Send a metric prior, a depth image or a camera height where metres matter.
* *Failure.* Out of memory halves the new frames of a call, down to 4. After that, or when the
  engine is missing, not the pinned one, or fails, MapAnything takes the job's frames left; never
  after a cancel or a stop, and a rejected frame is an answer, not a failure. It is never silent: a
  warning in the service's log, `timings_s` of the job (`multiview_<engine>`, the seconds of every
  call by engine, failed ones and retries included: `multiview_mapanything` appears when it took
  over) and the `method` of the frame in the stored version.
* *Known limits, LoopMap, maps without priors.* Do not drive on such a map alone. On the rendered
  house 3.7 % of the obstacle cells are called free (1.5 % with a camera height; the target is
  1 %), and 0.85 m² of them lie over 10 cm from any blocked cell (MapAnything 0.46 m², which
  also blocks 5-7 m² where nothing stands). True depth and metric priors give 0.89 m², so most of
  it is the grid's reading of furniture seen from one side, not the engine. The view through a
  window is drawn on the pane: on the office photos the median reprojection error is 29.7 px
  against MapAnything's 12.3. No capture of a robot's own rooms with measured ground truth exists
  yet: real photos have shown consistency, not accuracy.

### Ownership

import-linter contracts in `pyproject.toml` and `tests/unit/test_ownership.py` enforce it:

* `service` owns the HTTP layer (`server.sh`): routes, validation, jobs, versions, anchoring and
  per-input status. Nothing imports it; it reaches the models only through the mapping,
  reconstruction and segmentation APIs, and the inference server through its client and lock.
* `mapping` owns registration, fusion, objects, the store, the bird's-eye renderer and what a
  frame analysis computes of one frame (`mapping.analysis`: its objects, points, range scan
  and monocular scale; `service.analyse` decodes the request and builds the body). It reaches
  the inference server only through `reconstruction` and `segmentation`. The update's standpoint
  registration and rotation hard limit (`mapping.standpoint`: `stored_views`, `standpoints`,
  `join_standpoint`, `rotation_check`, `views_inconsistent`) and its object fusion
  (`mapping.anchored_objects.fuse_objects`) live here; `service.prior_first` only calls them
  with the job's frames, files and inference futures. The older mapper's anchoring fit and
  post-registration decisions (`service.update`) and the dry run's predictions are still
  orchestrated in `service`.
* `segmentation` owns detection, exclusive masks, lifting, box fitting and colour assignment
  (`segmentation/colors.py`). It writes no PLY.
* `reconstruction` owns depth, intrinsics, gravity, point generation and fusion and the
  derivation of point clouds (`reconstruction/cloud.py`). It never imports segmentation or
  mapping: labels and colours reach it as data.
* `server` (the inference server process) owns the models and nothing else; torch lives only
  there (loading torch and Open3D in one process aborts on a duplicate libomp).
* The layers run `service` > `mapping` > `segmentation` > `reconstruction` > `client` > `core`.

## Display colours

An object's `color` is a display colour, a pure function of its id (`segmentation/colors.py`),
not its appearance (that is `mean_rgb`). A frame analysis' local id (1 000 000 + n) takes the
colour of id n + 1 (`service.analyse.color_of`). Mid-grey `#808080` is reserved for unsegmented points.
Every colour has a WCAG contrast of at least 3:1 against `#1d2027`, OKLab lightness at most 0.93,
chroma at least 0.08 and a distance of at least 0.11 from mid-grey.

Ids 1–19 use this palette. Ten colours come from Sasha Trubetskoy's list of distinct colours; the
entries that fail the rules above (navy, maroon, purple, beige and the palest pastels) are
replaced. Any two differ by at least 0.095 ΔE_OK, about five just-noticeable differences:

| id | colour | id | colour | id | colour | id | colour |
|---:|---|---:|---|---:|---|---:|---|
| 1 | `#e6194b` | 6 | `#9c4dff` | 11 | `#1fb5a3` | 16 | `#ffc49b` |
| 2 | `#3cb44b` | 7 | `#42d4f4` | 12 | `#dcbeff` | 17 | `#5a9cff` |
| 3 | `#ffe119` | 8 | `#f032e6` | 13 | `#9a6324` | 18 | `#b4339c` |
| 4 | `#4363d8` | 9 | `#a8f04a` | 14 | `#8ef0c0` | 19 | `#c9a227` |
| 5 | `#f58231` | 10 | `#ff9ec7` | 15 | `#808000` | | |

Higher ids cycle by hue, and vary lightness and chroma as they go:

* Id `19 + n + 1` aims at the OKLCh hue `n × 137.508°` (the golden angle).
* The candidates are the 8-bit colours within ±30° of that hue, on six lightness tiers
  (0.62–0.91) and three chroma levels (0.24, 0.15 and 0.10, clipped to the sRGB gamut), that meet
  the rules above.
* The id takes the candidate farthest in OKLab from every earlier id, with the last 10 ids counted
  1.5 times as close, so that neighbouring ids differ most.
* A colour that would repeat an earlier id after 8-bit rounding is nudged to the nearest unused
  triple. Every id therefore gets a distinct colour.

For ids 1–120, any two colours differ by at least 0.045 ΔE_OK and consecutive ids by at least
0.15 (`tests/unit/test_colors.py`).

Mid-grey `#808080` (128, 128, 128) is reserved for unsegmented points, and the palette never
produces it.


## Reference captures

### The evaluators

The evaluators are client-side tools outside the package (`specs/evaluation.md`); the service
never imports them, and the package's coverage rule does not cover them (their offline tests are
`tests/replay_eval/`). Both read their thresholds from `examples/targets.json`, keyed by the
metric ids of evaluation.md, and share `tools/replay_eval/rpl_api.py` (client, timing),
`rpl_validate.py` (schema) and `rpl_targets.py` (thresholds, baseline comparison).

* `tools/replay_eval/replay_eval.py` replays recorded episodes against the simulator truth
  (`tools/replay_eval/README.md`).
* `grid.drops` (oms/2.9) is measured by the replay on episodes whose robot stands on a worktop
  whose hello block gives its extent (`worktop.bounds`); the reference run reports it
  `not_measured` (`tools/replay_eval/README.md`). `analysis.label_match` is measured by the
  replay only: keyframes are analysed with the truth labels of the objects in view.
* **Machines.** Both evaluators take `--machine NAME`: `serving` (the default) is the serving
  machine where targets are measured (high_level_spec.md §10); any other name (an M4 Max, a
  CUDA host) labels the result (`machine` in the result, and the summary's first line) as
  reported separately. The reference evaluator compares a run only with a baseline of the same
  machine: by default `baseline_reference.json` for `serving`,
  `baseline_reference-<machine>.json` for the others, and a baseline of another machine is
  not compared (an error says so). The service runs on CUDA hosts (Linux x86_64, installed by
  `uv sync` from the same lock: *Install*): the inference server picks
  MPS, else CUDA, else the CPU (`select_device`), and off macOS its runtime files and weights
  are under `$XDG_CACHE_HOME/oh-my-slam` (by default `~/.cache/oh-my-slam`) instead of
  `~/Library/Caches/oh-my-slam`.
* **Reference captures' cameras.** `examples/ainex-captures` carries no EXIF; its photos fit
  fx = fy = 430 px (420-440 in three independent measurements; 537 pairs: median epipolar residual 2.5 px at 430,
  7.9 px at the 270 px declared before). With 430 all 79 photos register (58), their reprojection
  error falls from 28 to 12 px and their headings' error from 4.3° to 2.0°. The robot client's own
  episodes keep the camera they state.
* `tools/evaluate/evaluate.py` runs the reference captures camera-only, each in one job and split
  (`halves`, `interleaved`: three jobs dealt round-robin, `per_frame`, and `truth`:
  office_sequence's ground-truth splits). Cameras: office_sequence from its EXIF 35 mm focal
  length; ainex-captures 640×480, fx 430 (*Reference captures' cameras*, below); camera 1920×1080 through its wide-angle lens, the one
  capture that sends a `distortion` (high_level_spec.md §11: it covers the camera model's
  distortion for C1 and C8): fx 1392 px and OpenCV's rational model fitted to the lens the mapper
  found (division coefficient −0.524, *Lens distortion of a new multi-view map*; within 0.001 px
  of it to the image corners). No calibration of that lens exists; a calibrated one replaces it
  through `--cameras`. Without truth it measures latencies, `reads.atomic`, `frame.shift`,
  `jobs.eta_accuracy`, `grid.id_stability`, `features.region_set`, `grid.camera_cells_free`,
  locate recall on the keyframes' own images, object id stability, label and centre agreement of
  the split runs with the one-job run, and `update.later_wins`; every other metric is reported
  `not_measured` with its reason. On `ainex-captures` it measures turning in place against the
  headings of the file names (*The `ainex-captures` file names*; a name off the grammar ends the
  capture's part with an error): each run's latest keyframes' map yaws (the optical axis's) less
  their commanded headings, less one offset (the circular mean of those differences), give the
  run's `headings` entry in the result (`median_error_deg`, `max_error_deg`, and per
  same-heading pair the wrapped yaw difference of its two keyframes, null unless both are
  keyframes) and a *Turning in place* table in the summary; no metric id or target holds it. On a service that claims `O11` it also checks the console
  contracts of evaluation.md (`GET /ui/` answers an HTML page, `GET /api/maps` lists each run's
  map, every kept version's `job_id` is answered by `GET /api/jobs/{id}`, every keyframe of the
  latest version has an image) and measures `operator.console_load`: two console sessions
  (`tools/replay_eval/rpl_console.py`, the reference session of ui.md §9 replayed request by
  request at its periods, each following the latest version, on its own client and thread) run
  on each split run's map (a map of several updates; the run's `console_load` entry in the
  result states its `map_version` and `keyframes`); from the moment the sessions start
  (`--console-warmup-s`, default 0, so their opening heavy reads fall inside the measurement)
  the locate of up to 8 of its keyframes and its objects and grid reads are timed five times,
  against the same timed five times just before the sessions started (`ratio`: the larger of
  the locate and read ratios of the medians; `locate_s`, `reads_s`: absolute). The last update of each split run also runs beside two sessions, and the
  locates timed during it give that update's own `interactive.latency_under_load` ratio sample
  (their median over the run's idle median; the run's other updates give one pooled ratio), so
  the metric's `max` judges it on its own. Its `abs_s` is grouped the same way: the p90 over
  the locates of the updates without sessions (all runs together) and, on its own, the p90 of
  each update beside the sessions; the larger is judged against the one `abs_s` target. When
  that update timed no locate, it gives no sample and the pooled value stands. The run's
  `update_beside_sessions` entry states that update's `locates`, `median_s`, `p90_s` and `ratio`
  (null without idle locates). Every frame image the
  contract reads is timed for `operator.frame_image_latency` (the captures' maps standing for
  the house-sized one). `operator.lists_latency`: after the runs, with their maps still in
  place, the data folder is topped up to `--lists-maps` (50) maps with one-frame updates of the
  first capture's first frame as fresh maps, and to `--lists-jobs` (100) kept jobs with updates
  cancelled at once (a cancelled job is kept); then `GET /api/maps` and `GET /api/jobs?limit=100`
  are timed five times each, and the filler maps are deleted with the runs' (unless `--keep`).
  The result's `operator_lists` states the counts the lists answered, the run's largest map
  (`house_map`, standing for the house-sized one) and its keyframes (`house_map_keyframes`).
  With fewer than 50 maps or 100 jobs in the lists the timings are not samples: the metric is
  reported `not_measured` with the counts as its reason; `--lists-maps 0 --lists-jobs 0` skips
  the measurement (reason: switched off). The console sessions are a measurement parameter, like the gate parameters
  (evaluation.md): `rpl_console.PARAMETERS` (2 sessions; light reads every 2 s, heavy reads at
  most every 5 s, points every 30 s with `max_points` 200 000, a frame image every 10 s, the
  job list's `limit` 50), overridable with `--console-session JSON` and recorded in the result
  as `console_sessions`; `targets.json` never holds them. Its baseline is
  `~/oh-my-slam-data/evaluations/baseline_reference.json` unless `--baseline` names one (another
  `--machine` has its own, above).

### The `ainex-captures` file names

The spec no longer spells out the capture names, which encode the **commanded** head motion as
`NNN_<motion>_<tilt>.jpg` (a name that does not follow it is an error):

* `NNN` is the capture order.
* `<motion>` is the commanded yaw relative to frame 001, positive to the left: `bootstrap` (0°),
  `bootstrap_side1` / `bootstrap_side2` (0°, after a small sideways step), `bootstrap_leftYYY` and
  `bootstrap_leftYYY_side` (+YYY°), `left_YYY` (+YYY°), `right_to_YYY` (+YYY°, turning back
  towards 0°) and `right_YYY` (−YYY°).
* `<tilt>` is `level`, or `up` / `down` relative to the `level` frame of the same motion.

The same-heading pairs are 001/053 (053 returns to 001's heading) and 026/078 (`left_210` meets
`right_150`, which closes the 360° loop).

### The `camera` file names

`examples/camera/` holds 36 frames (1920×1080, no EXIF) of a real pan-tilt indoor camera turning
in place in a home office, through a wide-angle lens with visible distortion. The spec gives it
the uses of `ainex-captures`, and its names encode the
**commanded** motion as `img_NNN_pPP_<tilt>.jpg`:

* `NNN` is the capture order (009 to 044).
* `pPP` is the pan position (p03 to p11), numbered in pan order: the camera turns left as `PP`
  increases, by a step angle the names do not record.
* `<tilt>` is `floor`, `low`, `mid` or `high`, in increasing pitch: `floor` and `low` point below
  `mid`, `high` above it. The four tilts of one pan position are consecutive, in serpentine
  order: `floor`, `low`, `mid`, `high` at p03, `high`, `mid`, `low`, `floor` at p04, and so on.

Hidden files such as `.DS_Store` and non-images are ignored. An image of a sequence's folder whose
name does not follow the sequence's grammar ends that sequence's part of the run with an error
(`details.errors`); the rest of the run goes on.
Without an angle in the names, the pose accuracy of `camera` is the pan order and the agreement of
the tilts: a pan position's heading (the circular mean of its registered frames' yaws) must turn
left from one pan position to the next, and the four tilts of a pan position, which share its
heading, are its same-heading pairs (every two of them: their yaws, and their depths in
`map.camera_*.frame_agreement_tilt_*`). Pitch direction compares each `floor`, `low` and `high`
frame with the `mid` frame of its pan position: `floor` and `low` must point below it, `high`
above it.


## Known limitations

* **The older mapper's documented limits** (map.md §1 "Every engine"). No new map uses the
  older mapper engine (the service builds every new map with the prior-first engine); it serves
  maps created before it. It is exempt from exactly these, each a documented limit:
  * *Static-content exclusion, standpoint grouping and the match graph* (map.md §2): its
    registrations are its own internal solve (*Per-input status*, row `prior_conflict`).
  * *The texture-aliasing guards* (map.md §2, oms/2.13: depth consistency, and floor points
    with their rule that a floor fit may confirm a prior but never move it,
    `AnchoredMap._confirms_prior`): they test the prior-first engine's points fits, and the
    older mapper's poses are none (*Texture-aliasing guards*).
  * *The one-view drift rule* (map.md §1 "Drift estimate", No correction from one view,
    oms/2.13): its drift estimate is the robust fit with the support rule only
    (`Updater._drift_estimate`; `quality.drift_correction` has no one-view part on it).
  * *Body links* (oms/2.15, api.md §4): it accepts them and uses none; each linked frame's
    input status reports `body_link.state` `unused`, `reason` `engine` (`Updater._input`).
  * *The detections of the too-close exception* (map.md §2): its too-close kept frames give
    their depth to occupancy and heights only; their detections reach neither its object
    records nor its `detection_votes`, which its process builds from its own keyframes.
  * *Depth gating of its registrations* (next bullet).

  Everything else that map.md §1 "Every engine" lists applies to it: calibrated sigmas, the
  `rotation_inconsistent` limit, the robust drift estimate with its support rule (≥ 100 inliers
  across a frame's references and an 8 × 8 overlap of ≥ 10 % with one of them,
  `update._can_support`) and drift-grown sigmas, the conflict bound with the measurable-pair
  threshold on one single reference (≥ 100 inliers covering ≥ 10 % of the 8 × 8 cells,
  `update._measurable`; else `conflict_unsupported`), acceptance of all-kept updates and the
  too-close content exception for depth.
* **The older mapper's registrations are not depth-gated** (map.md §1 "Every engine", §2 step
  2, P24: a documented limit). Its registrations come from its own internal solve (COLMAP's
  incremental registration), which the service does not re-test against the frames' depth
  images: neither the depth confirmation nor the symmetric-scene rule gates them; only its
  rotation check measures the new frames' pairs with their depth images
  (`update._rotations_bad`). The prior-first engine and MapAnything apply both (*Depth
  confirmation*).
* **A lattice geometry in a symmetric scene.** The depth confirmation cannot reject a false
  geometry the scene's own shape repeats (an empty, nearly square room tiled throughout: 0.97 on
  the test room; an empty rectilinear room seen by a narrow camera: 1.00); the symmetric-scene
  rule (`SYMMETRIC_MIN_DEG`) catches it only when RANSAC also offers the true hypothesis among
  the pair's sequential ones, and the cycle rule (every pair, P28) when a chain of stronger
  pairs exists. It cannot reject one consistent around a whole cycle or a pair with no stronger
  chain (map.md §1, the accepted degenerate case); a pair both of whose frames have two or more
  measurable pairs that all lack a chain is outside the pair limits (P28b), any other is judged.
  A whole sequence registered through a lattice pose, which every measured pair agrees with, is
  left to the depth-consistency limit (P30: rejected `depth_inconsistent` when its views
  contradict the frames they were never measured against); one whose committed depths agree
  everywhere (the empty 2 m room's translational twins of a sub-sequence, 2 m off along the
  wall) still commits wrong.

* **Labels come from an open-vocabulary detector (YOLOE with text prompts) and inherit its
  confusions.** On the rendered `ainex-captures` kitchen, prompting each label alone on the
  mislabelled instances shows that the detector itself prefers the wrong label. A kettle scores
  0.63 as a teapot and 0.10 as a kettle. The counter scores 0.57 as a desk and 0.03 as a
  counter. The light switch scores 0.57 as a power outlet and 0.32 as a light switch. The toaster
  scores 0.77 as a tissue box and 0.05 as a toaster, and the coffee maker scores 0.64 as a water
  dispenser and 0.17 as a coffee maker. A horse picture on a book cover is detected as a person,
  and so are the framed photos on the `examples/camera` shelf (0.50–0.80); a light switch there
  is a wall lamp (0.77, 0.25 as a light switch). The vocabulary size and NMS settings do not
  cause these errors, so they are not patched per scene. The wording of a prompt can matter: the detector scores a monitor far
  higher as `tv` than as `television` or `computer monitor`, and a mouse and a microwave higher
  under those words (Single image, step 4). `wall switch` would name the `ainex-captures` light
  switch, but it also takes the plates of the door handles there, so it is not used. One gap
  was in the vocabulary: common produce was missing, so a tomato or a watermelon took the
  nearest label (apple). Tomato, watermelon and a few other LVIS produce nouns are now included.
* **Large plain built-ins score low.** The detector scores a doorway, a white built-in wardrobe
  or a window with roller shutters seen at a steep angle at 0.1–0.47, so a single frame finds
  no object at the default `--min-score 0.5` in 5 of the 27 frames of the earlier
  `examples/camera` capture (tilts `down`, `mid`, `up`; 3 up frames facing the door and
  wardrobe, 1 facing the window, and the mid frame with the wardrobe and the open door; not
  measured yet on the current 36 frames). Input resolution (640–1920 px), lens undistortion, contrast
  enhancement, flips, tiles, 76 prompt wordings, averaged synonym prompts and the detection head
  were tried: what lifts one of them past 0.5 lowers others or the rest of the image (at 640 px
  the doorway scores 0.54 and the wardrobe 0.22, as a cabinet, instead of 0.47), and the
  vocabulary's size changes no score. Two more detection passes fused with the others (the
  image at 640 px on a 640 px input, and at 512 px upsampled to 1024, without the coarse pass's
  5 % size floor) find the doorway, a light switch and the hanging bunting, so 25 of the 27
  frames, but they also add about 20 false labels on `ainex-captures` (a person on a book cover,
  light switches and a thermostat on door-handle plates, rugs on bare floor, shelves on
  drawers), at least one on a single restaurant photo, an example since removed (a bowl on a pendant lamp), and many on
  `examples/camera`, so they are not used.
* **Label flicker.** When the detector names one object differently from keyframe to keyframe,
  the map keeps one object with the best-supported label and lists the others in `detected_as`.
* **Monocular depth of small, distant objects** varies between keyframes, so their map boxes
  are only as consistent as the agreeing detections (see Update semantics).
* **Boxes cover the observed surface, not the whole object.** An OBB is fitted to the points the
  keyframes saw. An object seen only from the front has the depth of its visible surface: in
  the `ainex-captures` map the refrigerator against the wall is about 0.8 m wide and 1.65 m
  tall but only 0.1–0.15 m deep, because only its front was seen. The fit does not invent the hidden part from a class-typical size,
  which would be wrong for any object that is not typical. The only extensions are floor
  grounding, where the visible bottom floats just above the detected floor (see Coordinate
  conventions), and resting on the surface beneath where no keyframe saw below the box (see
  Update semantics). A box is one upright cuboid: `examples/camera`'s L-shaped workstation (two desks
  butted together, detected as one desk) gets a box yawed about 50° to the walls, across the
  corner, that holds the chair in front of it, and the upper cabinets' fronts there run 5° off
  the wall behind them (monocular depth of a surface seen at a grazing angle).
* **Monocular depth disagrees locally.** Before the global depth adjustment (Refinement), the
  keyframes that close the 360° loop of `ainex-captures` disagreed with those that opened it by
  15–21 %, and the near field of a keyframe (the kitchen island 0.3–0.7 m below the camera, seen
  at a grazing angle) by 10–30 % with its neighbours' while their far walls agreed. A scale and
  a near/far tilt per keyframe remove most of it: over the ~775 overlapping keyframe pairs of
  that map (optical axes < 45° apart, sequence neighbours and loop closures alike), the median
  pair disagreed by about 1.8 %, 90 % of the pairs by less than 3.5 %, and the worst pair by
  9–11 % (with one scale per keyframe: 1.9 %, 5.5 % and 21 %, keyframes two apart). What
  remained varied across an image in a way a tilt in depth does not model: the worst pairs are
  40–45° apart and overlap only near their image borders, where monocular depth is least
  reliable. A smooth field over each keyframe's image (Refinement) takes up most of that: the
  median pair at 0.8 %, 90 % below 1.6 % and the worst at 4.1 %. On `examples/camera` it
  leaves the median pair at 2.5 %, 90 % below 4.7 % and the worst at 8.1 % (with the
  out-of-focus near field invalid, below); within a pair, what remains lies in the thin strips
  in which an up and a down frame of one pan position overlap at the lens's edge (up to 18 %
  at their p90; measured on the earlier 27-frame capture, tilts `down`, `mid`, `up`). The corrections also mean a keyframe's depth is not one scale of MoGe's:
  `frames.json` records `depth_scale` at its median depth, `stats.depth_exponent` and
  `stats.depth_bend`.
* **Large horizontal surfaces at floor height can stay fragmented.** Pieces of a surface seen
  from different keyframes merge when they share surface or when a horizontal patch of the
  fused surface joins them (see Update semantics). At floor height only the first test applies,
  since the floor joins anything: two pieces of one rug that neither overlap nor touch stay two
  objects.
* **Scenery behind glass.** Monocular depth places what is seen through a window (trees, a
  street) on the pane. Where most feature matches lie there, poses that lift keypoints with
  their depth are pulled towards a camera that did not move: the first four photos of
  `office_sequence` mapped on their own have about 90 % of their matches on the trees behind
  the window, and the multi-view refinement leaves their cameras 1-6 cm apart where the
  13-photo map measures 8-25 cm (SfM of the four photos alone is no better: rotations 2.5-4.7°
  off, 15-37 points per photo). Objects near the camera, the cup and the wallet on the
  windowsill, are then placed 5-15 cm apart by each photo, and their boxes are that much
  longer. A later update rebuilds such a map with its photos (Mapping, step 4), so the whole
  sequence split as 4 + 4 + 5 or 6 + 7 photos ends with the one-update map's objects, labels
  and boxes (one window keeps a different id, see there), and with the objects its first
  updates published that the one-update map does not have (a tree behind the glass, see
  *Update semantics*): published objects stay published. In a map of the
  whole sequence the global mapper's result varies from run to run for the same reason: in some
  runs the depth check (step 1 of *Weakly linked parts*) rejects photos whose SfM points are
  mostly those trees (depth ratios of 0.25-0.3 and 1.8-2), and their multi-view poses leave them
  low confidence.
* **Video through several rooms.** Where a walk crosses a doorway in a second or two,
  consecutive keyframes share only a few matches, and the global mapper can leave the stretch
  behind the doorway at any scale or tilt, or shrink it onto one point (see Poses). The mapper
  corrects the scale with the depth and the tilt with gravity, but the stretch's heading and
  position still rest on that one link, or on multi-view poses anchored on its capture-order
  neighbours, so they can be a few degrees and decimetres off. LightGlue on the weak links
  (Mapping, step 3) gives such a cut more matches, but it cannot add keypoints: a keyframe of a
  blank surface (the office walk's `f000101`, 67 SIFT keypoints) rests on four pairs of about
  20 inliers, and in 1 of 5 builds its SfM pose was 0.4 m off its neighbours. Keyframes whose
  gravity still disagrees by more than 25° afterwards are left out: on the user's
  `livingroom.mp4` at `-fps 1`, the dim corridor at 77–81 s. The global mapper starts from
  random positions, so two runs on one video can differ in such stretches.
* **Wide-angle lenses.** A new multi-view map's camera gets its lens distortion, and its
  keyframes are inferred undistorted (Mapping, step 4), on a pinhole of the image's size that
  holds the whole lens: the depth grid has 0.70 times the lens's resolution at the image
  centre, and the viewer's frustums and "Go to" show that pinhole's field of view (89° wide on
  `examples/camera`). The one-coefficient division model fits the feature matches (0.24°
  median residual; a free principal point moves 20 px and changes nothing) but bends long
  straight edges near the image's side (a door frame 700 px long is straight in the camera's
  image and bows 26 px at the lens's focal length in the undistorted one), and the straight
  edges of different frames prefer different coefficients (−0.04 to −0.69); a two-coefficient
  model fitted to the matches bends them as well. Lifted through the map, such edges are
  straight within a few centimetres. A map that SfM poses keeps a pinhole camera, as before.
* **Monocular depth of out-of-focus objects at the lens.** `examples/camera`'s p05–p07 frames see a
  dark ring 0.2–0.3 m from the lens, out of focus, over a third of the image. MoGe places it
  anywhere from 0.2 m to the depth of the wall behind, differently in each frame, so keyframes
  that share it disagree by 10–20 % however their depth is scaled. A keyframe's near field
  (closer than half its median depth) whose outline is out of focus — at least a quarter of its
  edges twice as wide as the image's typical edge — therefore has no depth
  (`reconstruction.defocus`: the ring's outlines have 41–77 % such edges, near surfaces in focus
  0–5 %; a sharp rendering or a uniformly blurred frame has none). It is not in the cloud, and
  the ring's two pairs no longer disagree by 13–14 %. Where MoGe places the ring as far as the
  wall (p06_mid), it is not near and stays.
* **Latest wins cannot see a change that fills a keyframe's far field.** A camera turning in
  place sees the corridor beyond `examples/camera`'s door in several keyframes, and their
  monocular depth there disagrees far beyond the 10 % latest wins allows: the keyframes panned
  beside the door place the corridor at a third of the depth the keyframe facing it gives, which
  reads as a new surface in front of it. With the 10 % margin the corridor floor kept about
  1,300 points of the 35,000 it has without latest wins, and the keyframes facing the door kept
  6–29 % of their far pixels. On a keyframe's far field (beyond 1.6 times its median depth) the
  margin is therefore at least what the two keyframes disagree there on most of it (90 % of their
  far samples): the corridor floor keeps about 25,000 points and those keyframes 90–99 % of their
  far pixels (`ainex-captures` and `office_sequence` are unchanged). A change that fills a pair's
  far field — a door closed on the corridor while the camera turns — is that disagreement
  itself, and latest wins does not see it; nearer changes (a cup taken away) keep the 10 %.
* **Absolute scale of a map without SfM depth.** A map posed by the multi-view fallback takes
  its metric scale from MoGe's depth of its first keyframe (the median over its keyframes
  agrees within 1 %). On `examples/camera` that scale is about 15–20 % small (ceiling 2.16 m,
  door top 1.7 m, desk 0.63 m), and it depends on the image MoGe sees: its depth of the raw
  frames is 0.99–1.72 times that of their undistorted images (median 1.3), frame by frame, so
  neither gives a better metric scale than the other. Proportions hold (door top over desk 2.7).


## Development

```sh
uv run pytest -m "not models" -q --cov=oh_my_slam   # offline suite (stub models); fails below 100 % line and branch
OH_MY_SLAM_TEST_REAL_SERVER=1 uv run pytest -m models   # real models; inference server running
uv run ruff check . && uv run mypy src && uv run lint-imports
uv run python -m oh_my_slam.service.skill                # regenerate SKILL.md
```

Every COLMAP, mapping or model run goes through the machine lock (`~/oh-my-slam-data/bin/heavy`).
The offline suite runs the shipped inference server process with deterministic stub models
(`tests/fakes/stub_models.py`, started by `tests/fakes/stub_server.py`) and the service with a
mapper double (`tests/fakes/service.py`). The mapping end-to-end tests are skipped when `colmap`
is not installed.

| Variable | Effect |
|---|---|
| `OH_MY_SLAM_RUNTIME_DIR` | Replaces `~/Library/Caches/oh-my-slam` (the inference server's socket, log, state, scratch): a second service can run its own inference server. |
| `OH_MY_SLAM_INFERENCE_CMD` | Replaces the inference server's command line that `server.sh` starts (the tests' no-op). |
| `OH_MY_SLAM_TEST_REAL_SERVER=1` | Lets the `models` tests use the running real server. |
| `OH_MY_SLAM_NONE_ENGINE` | `mapanything`, `geometric` or an external engine (`loopmap`): what registers the frames without a prior. Unset: LoopMap where it is installed, else MapAnything (*External multi-view engines*). |
| `OH_MY_SLAM_MULTIVIEW_HOME` | The folder with the external engines' checkouts and environments (default `~/oh-my-slam-data/ports`). |
| `OH_MY_SLAM_SFM_BACKEND` | `colmap` (default) or `visloc`: the new-map incremental mapper (*SfM back end*). |
| `OH_MY_SLAM_VISLOC_MAPPER` | The visloc-rs `colmap_incremental_mapper` binary (else the `PATH`). |
