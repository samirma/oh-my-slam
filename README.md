# oh-my-slam

The map service of the robot-guide skill: it builds and keeps an anchored map of a
scene from a robot's camera frames, with objects and uncertainties, and serves it over HTTP
(`server.sh`). `high_level_spec.md` and `specs/` hold the requirements (API schema
`specs/api.schema.json`, oms/4.x); this file records what the spec defers to it: defaults,
thresholds, encodings, limits, the reference captures' file names, and the measured decisions
behind the mapping pipeline.

## Install

```sh
uv sync                        # Python 3.12 environment in .venv, dev tools included
./server.sh                    # 0.0.0.0:9091; starts the inference server (the first start downloads the weights)
```

On a Linux x86_64 CUDA host (high_level_spec.md §10: it must also run the service, its numbers
reported separately) the same `uv sync` installs from the same `uv.lock`, which resolves that
platform too: there the PyPI torch wheel brings its CUDA libraries (`THIRD_PARTY_LICENSES.md`,
*CUDA hosts only*), and the inference server picks CUDA (`select_device`).
Other platforms are not in the lock (`[tool.uv] environments` in `pyproject.toml`).
"CUDA hosts" means Linux x86_64 with an NVIDIA GPU; no other CUDA platform is required, and the
M4 Max (darwin arm64) installs as the serving machine does. No CUDA host was at hand, so the
first install on one has these open verifications (not failures):

1. `uv sync` completes there, the git dependencies and compiled extensions included.
2. The licences of cuda-toolkit, nvidia-cuda-runtime, nvidia-cudnn-cu13, nvidia-nccl-cu13 and
   nvidia-nvshmem-cu13 are read from the installed wheels' dist-info, and
   `THIRD_PARTY_LICENSES.md` (*CUDA hosts only*) is corrected where they differ.
3. The numbers measured there are reported separately from the serving machine's (the
   evaluators' `--machine`, *The evaluators*).

`server.sh` is a thin wrapper that runs
`.venv/bin/python -m oh_my_slam.service.main` and exits 2 if `.venv` is missing.

Model weights are downloaded on the first start of the inference server:

* MoGe-2 ViT-L normal (`Ruicheng/moge-2-vitl-normal`) and MapAnything
  (`facebook/map-anything-apache`, pinned to revision `00f9c245`) go to the Hugging Face cache.
  Once they are cached the server reads them without contacting the Hub.
* GeoCalib (pinhole weights from its GitHub release) goes to the torch hub cache.
* YOLOE-26x-seg and its MobileCLIP2-B text encoder go to `~/Library/Caches/oh-my-slam/weights`.

`THIRD_PARTY_LICENSES.md` lists every component and its licence.

## The service (`server.sh`, `oh_my_slam.service`)

The HTTP API of `specs/api.md` (schema oms/4.0) for the robot-guide skill. Implemented so far
(`/api/health → capabilities`): **O1** (anchored map frame), **O2** (the map's
state, replaced whole by each commit: *Map state*, below), **O3-jobs**
(asynchronous jobs: 202, then poll, and cancel; no provisional phase or lanes), **O4** (per-input
status), **O5** (locate with uncertainty), **O6** (navigation grid, points near a place),
**O7** (frame analysis: *Frame analysis*, below),
**O8** (object records, support surfaces and relations), **O9** (quality report and `accept_if` gate), **O10** (dry run), **O11** (the operator console at `/ui/` and its reads: *Operator console*, below) and **O12** (*Places*, below), with the service plumbing
they need. New maps take the *geometric registration* (below).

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
* **Service log** (oms/2.5). Every line an update job logs (its registration's `mapping.anchored` /
  `standpoint` lines) carries `[job <id>]`, and every locate line `[locate <map>]`
  (`core.log.log_context`, `ContextFilter`; lines logged on a job's helper threads, such as
  inference, carry none). An ended update job logs one line `job summary {json}`
  (`jobs.job_summary`): its id, map, state and `updated_at`, and per input its name, status and
  committed `sigma_pos_m` / `sigma_rot_deg`. Each locate answer logs `locate summary {json}`
  (`nav.locate_summary`): name, status, reason and sigmas. A client joins these with its own truth
  on job id and input name (locate: map, `updated_at` and frame name) to measure sigma containment;
  no image is logged.
* **Data.** Everything lives under `<data>/oms/`, beside what the older tools keep in the same
  folder: `maps/<name>/` (`map.json`, which names the map's state, `ids.json` and `places.txt`), `states/<id>/`
  (*Map state*, below), `jobs/<id>.json` and the scratch folder `work/`.
* **Endpoints.** Base (every implementation, in no group): `GET /api/health` and
  `GET /api/openapi.json`. `POST /api/maps/{name}/updates` (O1, with O4 statuses in `inputs[]`;
  its job O3, served here by O3-jobs; `accept_if` O9; `?dry_run=1` O10, *Dry run*),
  `GET /api/jobs/{id}` (`?wait_s` ≤ 30) and `DELETE /api/jobs/{id}` (cancel) (O3, served in full
  by O3-jobs), `GET /api/maps/{name}` (O1),
  `/birdseye.png` and `/birdseye` (O1), `GET /api/maps/{name}/grid` and `/points` (O6),
  `/objects` (O8), `POST /api/maps/{name}/locate` (O5; with `update_map` also the update's groups),
  `DELETE /api/maps/{name}` (O2, *Map state*),
  `GET /api/maps/{name}/places` with `PUT` and `DELETE /api/maps/{name}/places/{id}` (O12, *Places*),
  `POST /api/frames/analyse` (O7, *Frame analysis*), and the operator reads `GET /api/maps`
  and `GET /api/jobs` (O11, *Operator console*): every
  endpoint of api.md §2, with the groups it names there.
  `routes.ENDPOINTS` defines them once, each with its groups (`Endpoint.groups`, empty for
  base): the router, `/api/openapi.json` (OpenAPI 3.1, its `components.schemas` the `$defs` of
  `specs/api.schema.json`, each operation's `tags` its groups or `base`) and SKILL.md's *Groups*
  column all derive from it; a test checks the groups against api.md §2's table.
* **Bodies.** Every request body is validated against `api.schema.json` (the package copy,
  `src/oh_my_slam/service/api.schema.json`, equals `specs/api.schema.json`, oms/4.0; a test checks
  it), and the tests validate every response body against it. Errors are `ErrorBody`
  (`{schema, error: {code, message, retryable, details}}`); `details.field` names the failing
  field, a missing or unknown one itself (`frames[0].image`). An unknown route or method is
  `invalid_request` with HTTP 404 or 405.
* **Schema versions** (the rules: high_level_spec.md §7; what each version changed: *Schema
  versions*, below). Every body names `schema.SCHEMA_VERSION`
  (oms/4.0), which `SchemaVersion` holds to the oms/4 line (`^oms/4\.[0-9]+$`; a test checks
  it). A minor only adds fields or enum values, or changes no schema shape; any other removal or
  renaming of a field raises the major version.
* **Uploads.** A request body is at most 512 MiB (`app.UPLOAD_CAP_BYTES`); the data disk must
  have 3 times the upload free. Larger: `payload_too_large`.
* **Map names**: 1-64 letters, digits, `.`, `_`, `-`, starting with a letter or digit. Names are
  matched exactly, also on a disk that ignores case (macOS): `HOME` is `map_not_found` when the
  map is `home` (`Store.meta`), and an update that would create a map whose name differs only in
  case from a map's or a waiting job's is `invalid_request` on `name` (`Api._own_name`).
* **Request JSON** (`schema.parse`): a number that is not finite (`NaN`, `Infinity`, `1e999`,
  which Python reads and writes), a text that is not valid Unicode and a body nested deeper than
  32 levels are `invalid_request`. `dry_run` takes `0` or `1` only.
* **Long polls** (`?wait_s`) wait on the event loop (`Jobs.wait`), so they take no thread from
  the reads, however many clients wait.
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

### Schema versions

This table is a changelog. It states no requirement of its own: the behaviour of each entry is
specified in the sections named, and only there; an entry describes its own time, and a later one
may have removed what it added. In a list of sections, a section belongs to the file named before
it; one with no file before it (§1, Pruning) is of `high_level_spec.md`.

| Schema | Added or changed | Specified in |
| --- | --- | --- |
| oms/2.2 | Four narrowings, accepted within a minor because the single client was updated in step: no passage `kind` `narrow` (a `narrow` flag replaces it), and `door` only with a found leaf; no locate `reason` `too_close`; health `lanes` may be the single `worker` lane; an input status's `reason` is null for `registered` and `provisional` | map.md §6; api.md §6; inference.md; api.md §4 |
| oms/2.3 | Update `labels`: the map's label vocabulary | api.md §3; map.md §5 |
| oms/2.4 | Object `label_scores` and the client-label choice; `quality.floor_inconsistent`; input `depth_scale`; prior `sigma_tilt_deg`; the sent camera height as a z measurement in registration; `floor_sigma_m` as a robust deviation; `timings_s.stored_pairs` | map.md §5, §4, §2, §1, §6; api.md §3, §4 |
| oms/2.5 | Meaning change accepted within a minor because the single client was updated in step, with additive fields: `quality.drift_correction`; the meaning of an input's `T_map_cam` and `prior_residual_*` changed; input `detail` `floor_not_judged`. Also: the monocular noise floor, the sent height measured from z = 0, the floor kept across versions, the drift estimate fitted on the priors as sent | map.md §4, §2, §6, §1; api.md §4, §6 |
| oms/2.6 | `failed_checks` `depth_inconsistent` and `quality.depth_pairs`. No new shape: the parallax choice between depth-confirmed hypotheses; a frame kept at a prior its images contradict contributes nothing; a `floor_not_judged` keyframe as a reference | map.md §4, §1, §2, §6; api.md §4, §6 |
| oms/2.7 | Frame analysis `labels`, `labels_only`, `masks`, `matches` and `centre_cam_m`; a `T_map_cam` without a map | api.md §7 |
| oms/2.8 | `scale_check` in the quality report and in frame analysis | api.md §4, §7 |
| oms/2.9 | Grid drops (`floor_observed` 3) and the grid request's `blind_disc` | map.md §6 |
| oms/2.10 | Frame analysis: horizontality from the pose (`sigma_tilt_deg`, `scale_check.floor_tilt_deg`) and unsupported range-scan beams (`support`) | api.md §7 |
| oms/2.11 | Frame analysis motion stereo: `frames[]`, `motion`, `baseline_check`, `depth_sigma`, and `scale_source` `baseline` | api.md §7 |
| oms/2.12 | No new shape: the `monocular` `scale_sigma_rel` constant; the reference depth's scale error in a located pose's sigma; locate hypotheses from separate groups of references | map.md §1; api.md §6 |
| oms/2.13 | Texture-aliasing guards in registration and locate; no drift correction from one view; `prior_residual_sent_*`, `inlier_floor_share`, locate's `prior_residual_*`, `drift_correction.held` and `agreeing_frames`; ignored pixels never filled before a model sees the image | map.md §2, §1; api.md §4, §6, §7 |
| oms/2.14 | The keyframe depth scale, measured by motion stereo: `stereo_scale` | map.md §1, §2; api.md §4 |
| oms/2.15 | Body links: a frame's `body`, a camera's `body_mount`, `body_link`, `stereo_scale.link_neighbours`; link-measured scales as evidence of a map's scale (`scale_source` `baseline`) | api.md §4; map.md §1, §2 |
| oms/2.16 | A depth contradiction rejects frames (`reason` `depth_inconsistent`, `depth_inconsistent_with`) or marks a stored keyframe suspect (`quality.suspect_keyframes`) instead of rejecting the whole update; `depth_pairs[].outcome` | map.md §4; api.md §4 |
| oms/2.17 | A locate frame's `depth`: `depth_check`, the locate reason `depth_inconsistent`; rivals' `outside_prior` | api.md §6 |
| oms/2.18 | The prior scale (`quality.prior_scale`, `quality.replaced`); odometry epochs (`odometry_epoch`, `drift_correction.restarted`); the reference sigma; locate's prior placement (`prior_residual_placed_*`) | map.md §1, §2, §4; api.md §3, §4, §6 |
| oms/2.19 | No new shape: a depth pair fails only on a supported contradiction; a thin rotation-only fit is kept at its prior | map.md §4, §2 |
| oms/2.20 | The operator console and its reads (O11): `GET /api/maps`, `GET /api/jobs`. Additive optional fields (present from oms/2.20, optional in the schema so earlier minors validate): support-surface `sigma_height_m` and `sigma_polygon_m`; passage `sigma_centre_m`, `sigma_width_m` and `sigma_jambs_m` | ui.md; api.md §10; map.md §5–§6 |
| oms/2.21 | Meaning change accepted within a minor because the single client is updated in step: an input's `depth_scale` is the factor applied to its content in place of k, so it is also present for a confident measured scale (`stereo_scale.judged` false), not only for the floor check's. No new shape: that content rule; silhouettes left out of the depth-consistency counts between two new `metric` frames, and the fewest of them rejected | map.md §1, §2, §4; api.md §4 |
| oms/2.22 | Reject the union of tied minimum depth covers. Add `rotation_inconsistent` as a frame rejection reason for rotation repair without priors, and `prediction_uncertain` on dry-run frames | map.md §2, §4; api.md §4; ui.md §12 |
| oms/2.23 | Optional `Job.focal_warnings` for disagreement with the supplied calibration | api.md §4 |
| oms/2.24 | A map's first update is rejected when its priors are not level (`priors_not_level`); `prior_gravity` on the quality report and the map summary | map.md §1; ui.md §3, §7 |
| oms/2.25 | Locate's `update_map` and `job`. Removals accepted within a minor because the single client is updated in step: every read and field that gave a camera pose or an image of an earlier request, with their errors. Meaning change accepted on the same ground: a job is kept 24 hours after it ends, whatever versions are kept. No new shape: the bird's-eye image draws no camera; the console shows the camera of an input image only | api.md §4, §6; map.md §2, §8; ui.md §1, §13 |
| oms/2.26 | `group_seed` on a job's inputs: whose prior a registered frame's group stands on. No new shape: closing a job weighs each view by its references' sigmas; the grids last asked for are prepared for each new version. Meaning change accepted within a minor because the single client is updated in step: the summary's `bounds_m` covers the cloud alone, and the bird's-eye image the cloud and the object footprints; neither covers a camera | api.md §4; map.md §1, §6, §8 |
| oms/2.27 | Meaning change accepted within a minor because the single client is updated in step: on a map with neither priors nor a camera height, `floor_z_m` is the lowest large plane within a step of the nearest one below the cameras, no longer the lowest of all. No new shape | map.md §6 |
| oms/3.0 | Map versions are removed: a map has one current state, named by `updated_at` where an answer named a version, and in a job. Removed: `GET /api/maps/{name}/versions`, `POST /api/maps/{name}/revert`, `?version`, locate's `version`, every map version number in an answer (those of a job, an object and its relations included), `kept_versions`, `--keep-versions`. `map_unreadable` replaces `version_gone` | map.md §1, §2, §5; api.md §2, §4–§6, §9, §10; ui.md §3 |
| oms/3.1 | Meaning change accepted within a minor because the single client is updated in step: `objects` in the map summary and the map list no longer counts `struck` records. An object is seen gone by images of several updates together, no longer of one only, and its place is cleared from the grid as from the cloud. No new shape: the console locates several images at once | map.md §5; api.md §10; ui.md §13 |
| oms/3.2 | Optional `camera_id` on a job's inputs, for the console (§1, Pruning). No new shape: the console draws the cameras of all the images of the last update, and every camera as a frustum fixed in the map | api.md §4; ui.md §14, §15 |
| oms/3.3 | Places (O12): `GET /api/maps/{name}/places`, `PUT` and `DELETE /api/maps/{name}/places/{id}`; the errors `map_replaced` and `place_not_found` | api.md §12, §9; map.md §2 |
| oms/3.4 | No new shape: when both frames of a pair carry depth, every reading of its matches takes the depth confirmation, and one that explains clearly fewer of them than another is dropped; `rotation_pairs` and `rotation_inconsistent` follow | map.md §1, §4 |
| oms/4.0 | Removed: every pose, motion and mount in a request, and the depth image of an update's and a locate's frame, with all that rested on them (statuses, reasons, details, checks, quality fields, scale sources, the motion stereo of frame analysis). Only a frame analysis takes a depth image, with its own `depth_scale_m`; a camera has none. The images alone place a frame, and one they do not place is `rejected`. The first update fixes the map's scale: `quality.scale_ratio_vs_prev`, `quality.rebuilt` and `gauge_shift.scale_ratio` are removed. Frame analysis answers in the level camera frame, with `T_level_cam`, and at its own scale, not the map's; a detection's id is of its answer alone, never a map object's; a range scan without a known floor is all `unseen`. `camera_id` of a job's input and the two sigmas of a support surface are required. A place stays where it was written. A passage's `kind` loses the value `narrow`, not produced since oms/2.2. Maps and jobs of earlier versions are not read | high_level_spec.md §3–§5; api.md §1, §3, §4, §6, §7, §12; map.md §1, §2, §4, §5, §6 |

### Removed features

No row of the client contract (high_level_spec.md §2) needs these, so they were removed:

* the shell entry points `reconstruct.sh`, `segment.sh`, `mapper.sh`, `view.sh` and
  `start_inference_server.sh`, with the rule that the HTTP API mirrors the command line;
* the web application and 3D viewer with routes and actions of its own; the operator console is a
  page over the public API;
* video input and frame sampling (`-fps`);
* the PLY and PNG variants of update and locate, and the bird's-eye layers option;
* map versions: their list, reads of a past one, comparison, retention and revert;
* the map list as a call of the skill, `agent_skill.md`, and the rule to ask the user before
  updating a map;
* the examples `street2.mp4` and `restaurant.jpg`;
* OpenLABEL output, and one colour per object across all artefacts.

### Map state (O2)

`service/store.py` (map.md §2). A map has one current state, which each commit replaces as a
whole. Nothing numbers it, and no earlier state can be read or brought back.

* **On disk.** `maps/<name>/map.json` names the map's state (`state`, a folder's name) and holds
  `created_at`, `updated_at`, the last commit's job and the counts of the map list;
  `maps/<name>/ids.json` the ids given to regions, passages and frontiers. `states/<id>/` is a
  whole state: `state.json` (the frames as registered, the similarity from the mapper's frame,
  scale, floor, bounds, cameras and mask digests, label vocabulary), `objects.json`, `masks/`,
  `mapper/` (*Folder layout*) and `derived/` (*Derived data*).
* **Commit** (`Store.commit`). The new state's folder is written and derived first; then
  `map.json` is replaced in one rename, which is the commit. A service killed at any point of it
  restarts with the old state or the new one, and deletes the folders no map names
  (`Store.clean`). A commit that fails leaves the map as it was.
* **`updated_at`** (`store.commit_instant`): the commit's instant, UTC to the millisecond, or the
  millisecond after the map's last one when the clock reads no later than that. The map list, the
  summary, every read of one map and the PNG's metadata carry it; a job carries the one its commit
  made, null without a commit.
* **Reads** (`Store.reading`). A read, a locate, a dry run, a frame analysis and a job take the
  current state and hold it until they end: finding which one it is and taking it are one step
  under the store's lock, which no file work holds, so a read never waits for a commit. A state
  that a commit replaced, or whose map was deleted, is deleted when the last of them ends. The
  disk therefore holds one state per map, those still in use, and the one a job is writing.
  Clones (APFS, `cp -c`) make a job's copy of the mapper map cost only what it changes.
* **Delete.** `DELETE /api/maps/{name}` is refused with `map_busy` while a job of the map is
  queued or registering: it never cancels a job. Only this request deletes a map.
* **Ids.** Object and surface ids are never reused in a map's life: their counters are part of
  the mapper map (`objects.json` `next_id`, `next_surface_id`) that each update clones.
* **Unreadable maps.** A map written under another major schema version than the service's
  (its `map.json` or state names it), or whose files are missing or damaged, keeps its files:
  listed, deletable, and `map_unreadable` (410, not retryable) to every read, update, dry run,
  locate and frame analysis. Nothing converts it: its photos, sent again after its deletion, make a
  new map. The service log names each such map at the start (`map <name> was not read`).

### Places (O12)

`service/places.py` (api.md §12; map.md §2, Places). A map's places are one file beside its
`map.json`, `maps/<name>/places.txt`, a line per place (its id, a tab, its record as JSON), absent
until the first write: commits leave it, and a deletion removes it with the map's folder.

* **Constants.** `MAX_PLACES` 1 000 places a map; 1 000 points a route (`maxItems` of the schema's
  `PlaceWrite.route_m`); `BODY_CAP_BYTES` 256 KiB, the body of a write.
* **As sent.** A record holds the points as written and is answered with the same numbers: no
  commit moves the map's frame or a stored keyframe (map.md §1), so nothing in a place needs to move.
* **Reads** take the state and open the file in one step under the store's lock
  (`Store.reading`, `take`): the places are of that state's map, whatever happens to it next.
* **Writes** take turns, and hold no lock of a job. A write reads the line of its own place only
  and copies the others. The new file is made in `work/` and renamed into the map's folder under
  the store's lock (`Store.put`), once the map's `created_at` is seen to be still the one meant: a
  deletion, which renames that folder under the same lock, comes wholly before or wholly after.
* **Times** (this Mac, 2026-12-28; 300 keyframes, 1 000 places; the median of 5, of 3 with routes of
  1 000 points), while another thread of the process finds SIFT features, as a job's registration
  does (alone the requests take at most 4 % or 0.01 s less): with routes of 10 points write 0.01 s,
  delete 0.01 s and read 0.08 s; with routes of 1 000 points write 0.09 s and delete 0.05 s, but
  read 1.7 s: nothing keeps an answer of a million points within 0.2 s. The timing test runs beside
  the same thread. A thread that never leaves Python code holds the interpreter, and the limit then
  fails: write 0.28 s, delete 0.25 s, read 0.25 s (a map summary, 0.001 s alone, takes 0.11 s).
  These were measured on a service that also compared each place with the keyframes near it, so they
  are upper bounds.

### Update jobs (minimal until O3)

`POST /api/maps/{name}/updates` validates the request synchronously (schema; every part present;
masks 8-bit PNGs of the camera's size; cameras not redefined, `camera_conflict`). A frame whose
image does not decode as an 8-bit JPEG/PNG of its camera's size, or whose name is repeated, is no
error: it is the input `rejected` `unusable_image` or `duplicate` (`duplicate_of` the name). It
refuses with `inference_unavailable` when the inference server is not ready, and
answers `202` with the job (`queued`, `Location: /api/jobs/{id}`). One worker runs the jobs one at
a time, in arrival order: `queued` → `registering` → `committed`, or `rejected` (the gate or a
hard limit: nothing committed), `cancelled` or `failed` (`error`). A job commits once, and its
`updated_at` is then the map's, null before; a committed pose is `fused` (`pose_state`; no frame is
`provisional` before O3). A client
disconnect never touches a job; a job still running when the service stops is `failed` at the
next start (`error.details.stage` `service_stop`). One stopped after its commit then has the
`updated_at` its commit made (`Store.commits`), and its error says not to send the update again;
any other has null, and its error says to send it again. Jobs are kept 24 hours after they end (`jobs/<id>.json`, `jobs.JOB_KEEP_S`):
an expired one is `job_not_found` at once, and its file is deleted at the next
submit or start.

**Cancel** (`DELETE /api/jobs/{id}`, map.md §3) answers the job as it then is. A queued job ends
`cancelled` at once. A registering one is asked to stop: it ends `cancelled` at its next
checkpoint (each progress or state change, and just before its commit, `Job.checkpoint`),
committing nothing, so a cancel takes effect within one work step, not at once (the fusion looks
for it between two keyframes, `AnchoredMap.stop`, and leaves the rest out); no checkpoint is
skipped. Once the job's
registration is complete (registration and fusion done) its next checkpoint is its last, once the quality report
exists: a cancel then ends the job there, with its `quality` (map.md §4). A cancel that
arrives once the job has passed its last checkpoint, or after it ended, changes nothing: the job
ends as it would have. With one phase (`O3-jobs`) there is no fusion phase to stop, so a
cancelled job commits nothing.

**Cameras** are known to a map once the job that brought them commits: a job records its
new cameras (and their ignore masks) with its commit, so a rejected or failed job
leaves none, and sending that camera id again with other values is no `camera_conflict`. A
request may omit a camera that an earlier job of the map, still queued or running, sends; if
that job does not commit, the later one fails with `invalid_request`
(`details.field: frames[i].camera_id`). A camera committed meanwhile with other values
fails the job with `camera_conflict`. `GET /api/maps/{name}` lists the map's cameras.

A job works on an APFS clone (`cp -c`) of the map's mapper map; the commit moves the clone into
the new state. A rejected or failed job leaves the map as it was.

### Anchored map frame (O1)

* **Cameras.** A frame whose camera is not a centred pinhole with one focal length already is
  resampled once (OpenCV `initUndistortRectifyMap`, no rotation) to its *canonical pinhole*: same
  size, `f = sqrt(fx fy)`, principal point at the centre, no distortion. The optical frame does
  not change, so the poses are the camera's. A canonical JPEG is kept byte for byte, with or
  without a mask. EXIF orientation is not applied: intrinsics describe the stored pixels.
* **Ignore mask.** The camera's mask and the frame's own (`FrameInput.ignore_mask`) are combined,
  and a pixel in their union contributes nothing anywhere, on every engine (map.md §2 "Ignored
  pixels", oms/2.3 P18). Their pixels take no part in the per-frame checks. **The models see
  the image unaltered** (oms/2.13): every model input — monocular depth (analysis, an update's
  frames, the `too_close` median, `Backend.median_depth` with the
  mask), MapAnything (new frames and anchors), detection — is the rectified image as sent, and
  the outputs drop the ignored pixels afterwards. Until oms/2.13 the image was filled from its
  surroundings (`cv2.inpaint`) before every model: a large filled region (the robot's body) is a
  smooth blob that a monocular depth model reads as a near surface, and its depth blended past
  the mask edge into the unmasked floor, beyond the beam margin: a range scan showed phantom
  returns at 0.3–0.5 m along the mask's edges in open space. Only keypoint extraction sees the
  ignored pixels filled (`core.images.filled`, `anchored.features`), so that no keypoint lies on the body's
  outline or has a descriptor across it; the stored keyframe images stay unaltered. The anchor
  thumbnails (`register_ma._thumb`) average only the unignored pixels. Then, per sink:
  * **keypoints and matches**: the geometric engine's SIFT (`anchored.features`, every job and
    dry-run frame) takes none there; the locate index
    extracts its keyframes' features without them (`InternalMap.ignore`, the mask in the feature
    cache key), as locate's own frames do;
  * **depth, cloud, occupancy, free space and floor**: the monocular depth is zero there
    (`prior_first._waiter`: no scale evidence or scene distance either;
    `prior_first.without_ignored`, the dry run's too) and MapAnything's depth of every view of a
    call, anchors included (`register_ma. _without_ignored`: no scale, agreement or fusion); a
    geometric engine's keyframe stores its depth grid with them zeroed and its mask as
    `kf/<id>.ignore.png` (`AnchoredMap.ignore_of`), so the cloud, the derived occupancy volume (no
    ray: neither occupied nor free evidence) and the floor estimates never see them;
  * **detections and votes**: a detection with more than **`IGNORED_DETECTION_MAX_SHARE` = 0.5**
    of its mask (its box when the mask is empty) on the ignored pixels is dropped
    (`anchored_objects.unignored`); the others lose those pixels
    when lifted. Where an object's centre falls (on ignored pixels or not) does not decide
    whether a keyframe sees it: only the masked-view rule below does (`anchored_objects.in_view`
    is the image's whole frustum, `detection_votes`);
  * **frame quality checks** (`plain`, `blur`, `few_features`): `checks.measure` takes its
    keypoints, texture and sharpness on the unignored pixels only, the sharpness as the
    Laplacian's variance at both scales over the pixels whose 3 × 3 kernel reads no ignored
    one (a coarse pixel counts when its whole 4 × 4 block is unignored);
  * **masked views** (map.md §2, §5, oms/2.4 P21): on every engine a keyframe whose view holds
    an object mostly on its ignored pixels — its box's eight corners projected into that view,
    their bounding rectangle clipped to the image, more than `IGNORED_DETECTION_MAX_SHARE` on
    the mask (`core.images.masked_view`) — is no view of it: it enters no view count, no vote
    (numerator or denominator) and no extent evidence. Geometric engine:
    `anchored_objects.masked_by` (`MapObject.masked`, on the box as fitted and again as it rests
    on its support; `detection_votes`, `extent_seen`).
* **The map frame.** Fixed by a map's first update and never moved (map.md §1): poses are stored
  in it directly, and no later update moves a stored keyframe. The first frame by name of
  that update's largest group fixes it (`AnchoredMap._origin`, `first_camera`): the origin at its optical
  centre, or with a camera height, on a map that is not `monocular`, the floor that far straight
  below it, +z up, +x its heading. A
  camera whose optical axis lies within **5°** of the vertical has no heading of its own: its
  image's top edge (looking down) or bottom edge (looking up) gives it (high_level_spec.md §3).
  The 5° is a choice, not measured: at that tilt, 1° of error in the up direction
  already turns the heading by about 11°. The origin's committed sigmas are the smallest a frame can
  have (`MIN_SIGMA_POS_M`, `MIN_SIGMA_ROT_DEG`): it defines the frame, so its error is none by
  definition, and the up direction's error is not in any sigma. The frame's up is the geometric
  median of the gravity (GeoCalib) of all the photos the first update registers, refined by the
  floor plane (*Up*, below), because one photo's may be far off: over the example photos
  (2026-12-23, M3 Pro) its error has a median of 1.6–3.6° per set, and reaches 37° on the
  rendered house; the same photo asked twice gives an up direction 0–4.5° apart (8 photos, median
  0.1°). A first update of one photo has only that one.
* **Scale source** (`scale_source`, `scale_sigma_rel` on the job, the summary and the frames;
  `AnchoredMap.scale_summary`): `camera_height`, else `monocular` (`σ = 0.65`, one sigma of ln
  scale, the measured constant of *Monocular scale sigma* below). The map's first update fixes them,
  with k (map.md §1, Scale). Stored cameras never move, so with a later k the walls would leave the
  cameras that saw them, and the sigma of a later, better source would not hold for the distances
  between cameras placed before it: those keep the first scale, up to 3.5 × off on a `monocular`
  map, and a residual's spread does not show an error common to them all. The price: a map begun
  without a floor in view under a known camera height stays `monocular`; the client deletes it and
  sends its images again with one. On such a map a sent height is not used: in metres so far off,
  the floor check would withhold the content of nearly every frame that shows the floor.
* **Quality** (map.md §4): `gauge_shift` is the median movement of the stored frames against the
  base state, the one the job started from, null on a first update; `previous_residuals` are the
  stored frames against that state.

### Per-input status (O4)

`inputs[]` has one entry per frame, in request order: `registered` with `T_map_cam`,
`sigma_pos_m`, `sigma_rot_deg` and `inliers` (its image pose's), or `rejected`
with a reason; with `too_close`, `min_distance_m` (0.30) and `scene_distance_m`. `few_features` is
only the checks' verdict: a frame that passes them and gets no pose is `no_overlap`, whatever its
feature count.

| Reason | When (`mapping.checks`, `service.update`) |
| --- | --- |
| `unusable_image` | The image does not decode as an 8-bit JPEG/PNG, or is not its camera's size. |
| `duplicate` | A name the map or the request already holds (whatever the image; `duplicate_of` that name), or, after registration, a *pose duplicate*: a registered pose within 0.02 m and 2° of a stored keyframe or of another frame registered in the same job (one pass after the registration fixed point, in canonical name order: of a pair the later-named frame is the duplicate), of the same camera, whose image agrees with that frame's (`duplicate_of` that frame; `mapping.anchored.duplicate_among`, one test for every engine and the dry run). The image agrees when at least 90 % of its SIFT features re-match in that frame's (`DUPLICATE_REMATCH`, ratio test, `images_agree`); no detection is run for it. A view whose scene changed re-matches less (on the synthetic room a 0.2° turn already re-matches 64 %). A pose duplicate whose image does not agree is `registered`: the later observation wins (map.md §3). A frame that does not register is a duplicate by name only; a duplicate is always `rejected`. The limits are `OH_MY_SLAM_DUPLICATE_M` (default 0.02) and `OH_MY_SLAM_DUPLICATE_DEG` (default 2): each may be raised up to, not reaching, 0.05 m and 5° (a value outside (0, cap) fails the job's registration with a `ValueError`). |
| `too_close` | Median scene depth < 0.30 m (`checks.TOO_CLOSE_M`): from the monocular depth model for a *suspicious* frame (< 150 SIFT features or texture < 0.05), or the depth the engine places it with — unless the frame registers with ≥ 300 image feature inliers (`TOO_CLOSE_INLIERS`): decided after registration. A frame known to be that close that also fails a quality check is rejected `too_close` before mapping. |
| `plain` | Texture < 0.01: the share of pixels with an intensity gradient above 4 grey levels per pixel (Sobel/8) at 512 px, over the pixels whose 3 × 3 Sobel kernel reads no ignored pixel (map.md §2). Bare walls 0.0003-0.0024; the 128 reference frames ≥ 0.0395. |
| `blur` | Sharpness < 0.035: variance of the Laplacian at ≤ 1024 px over that at a quarter of the size. Reference frames ≥ 0.12; a Gaussian blur of σ ≥ 1.2 px < 0.035. |
| `few_features` | Fewer SIFT keypoints at ≤ 1024 px than the registration minimum, 15 (`core.constants.REGISTRATION_MIN`: one constant for the check, registration and locate): the checks' verdict only (api.md §4), never given after registration. |
| `no_overlap` | Not placed by the engine (no verified link to the map), whatever its feature count. |
| `rotation_inconsistent` | The images contradict how the frame is turned, or no verified pair holds it once others are left out (*Repair*, below). |

`plain`, `blur` and `few_features` reject a frame before mapping. An update that registers nothing
fails the hard limit on content (`failed_checks: ["hard_limit"]`). `low_confidence_share` counts
registered frames with `sigma_pos_m` > 0.10 m, over the registered frames. On a job the gate
rejects, `T_map_cam` and the sigmas are those the job would have committed (the input statuses are
built before the gate; a `rejected` frame has none).

**Quality and gate** (map.md §4, `mapping.quality.gate`; the same for a job and the dry run).
`accept_if` is applied to the registration's report before the commit, each field on its own and
only when given:

| Field | Fails when |
| --- | --- |
| `max_residual_m` | `previous_residuals.max_m` (the stored keyframes' movement) exceeds it. New-frame displacement never fails it. |
| `max_gauge_shift_m` | `gauge_shift.translation_m` exceeds it. |
| `max_displacement_m`, `max_displacement_deg` | `quality.max_displacement_m` / `_deg` exceeds it (map.md §1 "New-frame displacement": a frame's committed pose against its image-only pose); null (no measurable frame) passes. |
| `max_rejected_share` | `rejected_share` (rejected over sent) exceeds it. |

`failed_checks` also lists `hard_limit` (nothing registered) and `rotation_inconsistent` (map.md §4,
*Two-view fits* below), measured on registered frames only; with no measurable pair it passes.

**Overlap** (map.md §1, `mapping.anchored.coverage`). The one overlap measure: the 8 × 8
inlier-cell coverage of a reference image, the share of its 64 cells holding at least one
epipolar inlier (SIFT ratio-test matches that fit an essential matrix, RANSAC, at least 30;
`anchored.epipolar`, `cell_share`). A check that names a reference takes that image's coverage;
a pair without one takes the smaller of the two (rotation-consistency neighbours ≥ 10 %).

**Sigma convention** (api.md §6). Every `sigma_pos_m` / `sigma_rot_deg` is 3-D RMS, σ² the
trace of the position or rotation covariance, for update and locate and every engine: the
geometric engine's solve (`Solve.sigmas`) and locate's fit take the trace; MapAnything's (3 % of the median depth, 1.5° floor) and the noise floors below
are 3-D error norms; the evaluator compares each sigma with the error's norm.

**Calibrated sigmas** (api.md §4 "Pose sigmas", §6; `mapping.sigmas`). A registration's own
covariance is far tighter than its real error: the client measured, on replay truth, a reported
0.031° against an actual 2.1°. Every image pose's sigma (update and locate, every engine) is
therefore `hypot(SIGMA_SCALE × covariance sigma, noise floor)`, the floor the image-registration
noise: 0.15 m (the median monocular position error, 0.08–0.22 m) and 2.1° (measured).
A located pose's sigma is σ_rel, the same expression (api.md §6 "Locate sigmas"). Combining σ_rel
with the reference keyframes' map sigmas (their inlier-weighted RMS) is a switch,
`OH_MY_SLAM_LOCATE_MAP_SIGMA`, a process-wide deployment switch (`1`/`true`/`yes`/`on`; unset,
`0`/`false`/`no`/`off`: off, the default; anything else a configuration error at the first
locate). On, σ_rel (after its reference-scale term) becomes hypot(σ_rel, that RMS) for position
and rotation; off, σ_rel alone. The operator turns it on only after a replay run with it on
passes `locate.sigma_containment` and `locate.sigma_tightness_bound` (`pos` and `rot`, thresholds
from `examples/targets.json`) for the deployment's maps, scale sources and cameras, and off again
(then re-verifies) after a failing replay; the service never reads a report, nor switches it
per frame, request or map. The floor is a documented model from that evidence, tunable without code:
`OH_MY_SLAM_SIGMA_FLOORS` (JSON `[m, deg]`) and `OH_MY_SLAM_SIGMA_SCALE`
(default 1). It is calibrated against the client's measurements only: whether
`update.sigma_containment` / `locate.sigma_containment` ≥ 0.99 and the tightness bounds
(`*.sigma_tightness_bound`, median error / σ in [0.3, 1.5]) hold is measured by the replay
evaluator, not offline.

### Geometric registration

* **Engines.** `OH_MY_SLAM_NONE_ENGINE` names the multi-view engine: `mapanything`
  (`mapping.register_ma`, MapAnything), `geometric` (`mapping.anchored`, no multi-view engine) or an
  external engine in MapAnything's place (*External multi-view engines*). Unset: LoopMap where it
  is installed, else MapAnything. What follows says MapAnything for either.
  *Engine order* (map.md §2 Match graph step 7): every frame goes to the geometric engine
  first, as in a dry run; MapAnything takes those it leaves `no_overlap`
  (`prior_first.run_anchored`), against the map's keyframes (the geometric engine registers a new
  map's origin: *Origin*, below). The client's wheeled turns (W1-W3, 803cc9a) showed why:
  MapAnything committed rotations 3-18° off and rejected frames the geometric engine registered.
  *Single-anchor floor*: a MapAnything call with a single anchor (the origin of a first update) has
  no anchor residual to estimate its rotation noise from, so its frames report `sigma_rot_deg` no
  tighter than `register_ma.SigmaFloors.single_anchor_rot_deg` = 6°, whatever pass refines them (a
  standpoint's tree sigma included, `register_ma.Placement.sigma_rot_floor`). Calibration for
  `update.sigma_containment` (error ≤ 3 σ): the largest committed rotation error the client measured
  on such calls was 17.7° (W2; 10.0° W1, 7.0° W3, ≤ 1.9° on the walker), and 3 × 6° = 18° covers it;
  the former floor (1.5°, 1.25° calibrated) was 5-10× overconfident, which dropped
  `update.sigma_containment` from 0.77 to 0.719. The noise floor of `mapping.sigmas` is added in
  quadrature on top. This internal order is free (map.md §3): the objects and the cloud are fused in
  request order after every frame is placed (`AnchoredMap.job_order`), so a later observation still
  wins. One MapAnything call per 4 new frames with up to 4 anchors (the most similar keyframes by
  thumbnail among the 60 most recent); anchors closer than 0.30 m leave a call unposed (a turn in
  place). Its output is aligned rigidly on the anchors and scaled by their stored depth: the map's
  own depth scale, whose camera-height vote (`ScaleState`, `floor_candidates`) each frame the first
  update registers feeds — never MapAnything's metres. A frame is registered where its depth agrees
  with the anchors' (`mapping.anchored.agreement`: ≥ 10 % of its points seen, ≥ 75 % of those within
  15 %), else `no_overlap`; `too_close` under 0.30 m median scene depth whatever its depth
  agreement: MapAnything gives no image feature inliers, so none count toward the 300-inlier
  exemption. Out of memory halves the new frames per call, then keeps 2 anchors. Order-independent
  (map.md §2): the frames go to MapAnything in canonical order (natural order of their names), and
  the ones no reference confirmed (`no_overlap`) are tried again against what the others added,
  until a pass adds nothing (`prior_first._MaRun`).
* **Match graph** (map.md §2, api.md §4 "Choosing a status"; `AnchoredMap._register_job`). A
  job's registration depends on its frames, not on their order in the request:
  * *Canonical order.* Wherever an order matters (the origin, the rounds, the pose-duplicate
    pass, the scale evidence) the frames go in the
    natural order of their names (`anchored.natural_key`: digit runs as numbers, so `f2` before
    `f10` and a capture's numbered frames in capture order; map.md §2). That includes the
    origin (map.md §1; when *Repair* rejects it, the registration that runs again judges the groups
    anew without it) and the pose-duplicate pass (step 5, `AnchoredMap._job_duplicates`: after the
    fixed point of both engines, every frame the job registered, against the stored keyframes and
    the job's frames named before it, the later-named frame of a pair the duplicate, its keyframe dropped; `begin_job`
    marks the stored ones). When a duplicate served the job — a reference of another placement or
    scale evidence (`_evidence_from`) — the job's registration runs once more from its start without
    the duplicates (`plan_rerun`: they are forced `duplicate`), so none of its effects remain; the
    pass of that second registration is final (`reran`). On the MapAnything path both engines run
    again (`prior_first.run_anchored`, `job_start`/`job_restart`). The later-wins content rule and
    `inputs[]` stay in request order.
  * *Edges and rounds.* A points fit registers a frame on at least 15 image inliers (`MIN_INLIERS`,
    `ACCEPT_MIN_INLIERS`) that are at least **15 %** of its matches (`ACCEPT_MIN_RATIO` = 0.15):
    the acceptance minimum and share of map.md §2. Only then is the frame a reference. Rounds place
    every frame not yet registered against the keyframes as they stand, in canonical order, each one
    that registers becoming a reference at once; a frame that fails is placed again in the next
    round against what registered since (only when its candidate keyframes changed), until a round
    registers nothing.
  * *Support* (map.md §2 step 2). Each pair of the frame and a reference is fitted alone, once
    lifted by either one's depth. The rotations of the two fits must agree within **3°**, else the
    pair supports nothing; their positions may differ, as the two depths differ in scale. The fit
    lifted by the reference is the one compared with the points fit, and its inliers are the ones
    counted. The points fit registers the frame only with one agreeing pair of at least 100 of
    them (the measurable-pair count), or two agreeing pairs with different references.
  * *Groups the map does not reach* are `no_overlap`, as is a frame with no edge
    (map.md §2 step 3). The service keeps one connected map because two parts have no
    known relation: one drawn beside the other would be a guess, and a robot could be sent through
    a wall on it. A client therefore maps on from what the map holds (api.md §4, `no_overlap`).
  * *No camera mount.* How a camera sits on the robot is not accepted, although it is a fact of the
    robot's build: the only rule that could use it would place a camera that shares nothing with the
    map from another one exposed at the same instant, so by no image of its own, and the images
    alone place a frame. Two cameras of one robot are therefore tied only by what their images
    share.
  * *The largest group decides.* The frame that fixes a first update's map frame comes from the
    largest group of images (map.md §1), it is not simply the first photo: a first photo that
    nothing overlaps would make a map of one photo and lose all others.
  * *One centre.* When a first update's standpoint group holds the origin, its centre is the origin's
    own, so the origin stays where it defines the frame (map.md §1).
  * *Fusion at the end.* Keyframes are fused into the cloud once the job's statuses are final
    (a frame a re-run leaves out was registered in an earlier pass).
  * *Both engines, one fixed point* (map.md §2, `prior_first._late`). MapAnything takes the
    frames the geometric engine left `no_overlap` after the geometric engine is done, against every
    keyframe the map then has. The frames it leaves unconfirmed are tested again against what
    registered since (`Registration.recheck`), and one still unplaced is inferred again once per
    growth of the anchor pool (`Registration.retry`), until a pass adds nothing. The job is held
    open over both engines (`update(hold=True)`): the pose-duplicate pass and the fusion run once at
    its end (`end_job`).
* **A not-judged keyframe as a reference** (map.md §2 "References"; `Keyframe.lifts`). Its depth
  lifts a later frame's points fit, at the map's k, for the pose only: it gives no scale evidence,
  and MapAnything's anchors take its image and pose without depth (`prior_first._anchor_depth`).
  Without that lifting, the frames of a lap whose references are such keyframes had only the start
  look's floor to match and were placed on the start spot (1 of 31 frames registered, 12 with it).
  Locate takes no depth from it: its state row carries `depth_unused: true`, and `service.derived`
  builds its locate keyframe without depth points (triangulated from the other keyframes' poses
  where it can be, never lifted by its depth).
* **Valid depth range.** Depth points come only from finite depths inside **0.05–6 m**
  (`DEPTH_VALID_RANGE_M`, `valid_depth`), and every fused depth is clipped to it (a multi-view
  engine's reaches further: *Fusion range*).
* **`too_close`.** The scene distance is, for a suspicious frame, the median of its monocular depth
  at the map's scale; below 0.30 m, a frame is placed as any other and then, unless it has ≥ 300
  image feature inliers, rejected `too_close`.
* **Origin** (map.md §1). While the map has no keyframe, the first frame by name of the largest group
  is registered as the origin (method `origin`, `first_camera`): with a camera height (`height_m`,
  else the camera's), and a scale that is not `monocular`, the origin is the floor straight below it
  and the frame stands at that height.
* **Duplicates.** After the job's registration fixed point, one pass in canonical name order
  (`AnchoredMap._job_duplicates`): a registered frame within the duplicate limits
  (`duplicate_limits`, *Per-input status*) of a keyframe of its camera, stored
  or registered in the job and named before it (MapAnything's frames too), whose image agrees
  with it (90 % re-matched), is rejected `duplicate` with `duplicate_of`; its keyframe is
  dropped before fusion. One whose image does not agree is
  registered.
* **Two-view fits** (map.md §1, `mapping.standpoint`). *Two-view fit*: two frames'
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
  other and with the stored keyframes, with no count cap (each pair fitted once,
  `Pairs`) and in canonical name order: they do not depend on the request order. About 27 ms per
  pair of 4000 features on the M3 Pro. *Standpoints*: frames whose pairwise
  parallax is below 1 px over measurable pairs form one group, registered as a pure rotation (method
  `rotation`) about a common centre: the overlapped stored keyframe with the most pair
  inliers with the group, ties to the lowest keyframe id (stored keyframes never move), else the
  mean of the group's image-only centres (or the origin, when it is in the group); position sigma their spread, rotations along
  the strongest pairs from that keyframe (else the group's first frame by name) giving
  the rotation sigma (the path's pair noise), both calibrated. Each frame keeps the engine's
  image-only rotation (MapAnything's multi-view one, or PnP on the map's lifted points): the
  round-5 replay of d5a3ee6 showed that two-view rotations chained along the group bent a robot's
  turn by up to 7° over 8 frames, which the rotation check then rejected
  (`tests/unit/test_turn_in_place.py`). MapAnything's frames are grouped before they are
  added (`standpoint.standpoints`); the geometric engine's are joined one by one to the
  keyframe they share a standpoint with (`standpoint.join_standpoint`). Either way the
  frame's displacement is the rotation between its committed and its image-only pose
  (`max_displacement_deg`, 0 while the rotation is kept; a position is unconstrained and not
  counted); every other MapAnything frame carries a displacement of 0.
  *Rotation consistency*: on every update, over the pairs of overlapping neighbours among its registered frames
  and the keyframes they neighbour, the angle between committed and image-measured
  relative rotations; a median above 3° or a pair above 10° rejects the job
  (`rotation_inconsistent`); a pair is measurable with ≥ 100 epipolar inliers
  (`CHECK_MIN_INLIERS`: a weakly overlapping pair's two-view rotation is 4–8° off on 50 inliers)
  and kept by the cycle rule (*Cycle rule*), and
  a pair both of whose frames have two or more pairs without a chain is outside the limits
  (P28b);
  no measurable pair passes (`standpoint.rotation_check`).
  *Repair* (map.md §4 "Repair", oms/2.22; `standpoint.rotation_plan`): a median above 3° rejects the
  update at once (the pose set as a whole is wrong); while a pair is above 10°, the frames that
  explain those pairs are left out (`rejected`, `rotation_inconsistent`; `contradicted`) and the job
  registers again from its start. With them go the frames that no chain of pairs within 10° then
  joins to the stored keyframes of the check, or without any to the largest group
  (`standpoint.loose`), in every later round and in the final check too. (Measured on the 57-frame
  rendered house: leaving out the contradicted frames alone committed a group of 7 turned by 175°,
  which only they had joined to the rest.) A round beyond `ROTATION_RUNS` = 3 re-runs or
  `ROTATION_MAX_SHARE` = 0.5 of the registered frames is not applied and rejects the update
  (`AnchoredMap.rotation_whole`), whatever its poses then measure. It reads committed poses and
  two-view rotations only, whatever engine placed the frames.
  *Documented limit* (map.md §4): nothing here verifies translation, so a
  multi-view placement can commit with a right rotation and a gross position error. Reprojecting
  the epipolar inliers with freely triangulated points at the fixed poses does not reveal it and
  was removed: the best pair's median error over the image width was 0.0137 for a frame 1.13 m
  off, and 0.0040 and 0.0064 for frames 3.4 and 1.5 m off, against up to 0.0155 for frames within
  0.3 m (a free point hides any error along the epipolar planes; no threshold separates them).
* **Two-view parallax on repeating textures** (map.md §1 "Two-view parallax";
  `standpoint.turn_parallax`). A turn in place satisfies every essential matrix, so on a
  repeating wall texture the largest epipolar consensus of an adjacent turn takes the walls'
  period-shifted matches with it (they lie on the horizontal epipolar lines of a baseline along
  the wall) and its median measured them: 365-591 px on the
  empty 2 m room's f1-f2 / f5-f6 where the true pose predicts 0.3-0.7 px. The epipolar inliers
  of the zero-baseline pose are then the rotation-only fit's own consensus (its residual within
  twice the epipolar threshold): when that consensus holds at least `CHECK_MIN_INLIERS` = 100
  matches and `TURN_MIN_SHARE` = 0.25 of the inliers (the supported-hypothesis share; 40-56 %
  there) and is itself one standpoint (its median below `PARALLAX_MAX_PX` = 1 px), its median is
  the pair's parallax (0.4-0.7 px there). It never fires on a moving base (0.25 m steps: the
  rotation-only consensus holds 3-20 % of the inliers at 6-15 px) nor on any pair whose whole
  consensus is already below 1 px.
* **A second registration reuses the first** (map.md §2 step 5, P16). A pose duplicate that
  served the job makes it register once more from its start; that run used to measure
  everything again. It now keeps the job's caches (`AnchoredMap.begin_job` while `reran`): the
  frames as measured (`_preps`: features and static content, by the frames, the static pass
  and the depth scale) and the placements (`_placed`, keyed by the frame, the depth scale and all
  `place` reads of each candidate, `_kf_state`: identity, pose, depth scale, and the
  content digests of its features, keypoint depths and depth grid). The scale evidence a placement carries
  takes its reference keyframe's centre at placement. So the second run
  redoes only what the removed duplicate touched, and its result is a full re-run's
  (`tests/unit/test_round13.py` compares them).
* **Cycle rule** (map.md §1 "Cycle consistency", P20, P28: every pair). A pair whose two-view
  rotation disagrees by more than `CYCLE_MAX_DEG` = 10° with the chain of stronger measured pairs
  is not measurable (`standpoint.consistent`). Repetitive, square-symmetric texture (floor tiles,
  parquet) makes the largest epipolar consensus of two frames turned by about 90° a false geometry,
  a valid, floor-preserving essential matrix: the lattice looks the same after a quarter turn plus a
  shift. Over the pairs evaluated together (each new view with every view it
  can share a view with, `standpoint.judged`, which the standpoints, the joins and the rotation
  check share), strongest first: a pair is judged against the pairs already kept that have
  strictly more inliers, composing their two-view rotations along the path of their maximum
  spanning forest (ties to the canonical names), so it depends on the pairs' inliers and names,
  never on the request order or any pose (no joint solve, no committed seed). A pair with no
  stronger chain passes, as does a lattice geometry consistent around a whole cycle: the
  accepted degenerate case. On the tiled test room it leaves out every lattice pair
  (85-93° off their chains). Each kept pair records the angle to its chain (`Judged.chain_deg`,
  None without a chain), logged on its rotation check line.
  * *Two readings of a turn* (`standpoint.two_readings`, `standpoint._reading`). The matches of a
    camera that turned in place also fit, almost exactly, a camera that turned about twice as far
    while it moved past points near the circle through its two centres. With a small real
    movement or lens error the false pose is the cheaper one: on `examples/camera` (a pan-tilt
    head) `refined_rotation` measured 37.1° between two photos 18.3° apart, and doubled 15 pairs
    so, at 6-22 times the lower cost. The rotation check then rejected 13 correctly placed photos
    of 36, and agreed with a photo that was pitched 18° off. The two-view fit alone cannot
    choose: on `examples/office_sequence` (a phone carried along) the refined pose is the true
    one, by the same margins. So a pair has two readings when the plain turn holds
    `TURN_READING_SHARE` = 0.5 of its epipolar inliers and lies at least `TURN_READING_MIN_DEG` =
    5° from its refined pose, and the cycle rule's chain of strictly stronger pairs chooses: the
    pair takes the reading nearest to it, and the rule then judges it as any pair. Without such a
    chain the pair's own images leave it ambiguous: it is not measurable, whatever weaker pairs
    say (map.md §1 "Several readings"). No committed or joint pose enters and no limit moves.
    *Measured*: on the
    36 photos of `camera` the check now measures 83 pairs instead of 71, the largest 5.0° off
    their consistent rotations instead of 32.4°; four photos alone still blame exactly the one
    turned 18° off in a control. *Accepted case*: pairs are left out that weaker ones could have
    settled: 14 on `camera`, where one photo (019) loses its only pairs, and 9 of the 31 on
    `office_sequence`, one photo (`tests/unit/test_two_readings.py`). A photo without a measurable
    pair is not covered by the rotation check. With fewer pairs, one can decide alone: with LoopMap
    off (`OH_MY_SLAM_NONE_ENGINE=mapanything`) the first four photos of `office_sequence` are
    rejected on their one pair left, 3.5° off against the 3° median limit, where four pairs
    (median 2.6°) passed before; with LoopMap they commit. Keeping such pairs at their refined
    pose instead puts 11 of 76 pairs of `camera` more than 10° off the committed poses, against
    none of 83, and would reject photos placed right.
  * *Two readings of a plane* (`standpoint.plane_reading`). Matches that lie mostly on one plane,
    a facade walked past, fit two relative poses almost equally (the two decompositions of their
    homography), and the few matches off it can favour the false one. On a 151-photo street two
    pairs measured 13.9° and 6.9° where an essential matrix by another estimator, the homography's
    other pose and the committed poses all say 17.1-17.6° and 8.6-9.1° (costs 13.1 against 14.8,
    7.3 against 6.5), and one pair past the 10° limit rejected a correct job of 50 photos. So a
    pair whose homography holds `PLANE_READING_SHARE` = 0.5 of its epipolar inliers gets the
    plane's other pose as a further reading when, refined on all the inliers, it stays at least
    `PLANE_READING_MIN_DEG` = 2° from the refined pose and costs at most `PLANE_READING_COST` = 2
    times as much. The chain of stronger pairs chooses between the readings by the same rule as for
    a turn, never a committed pose, and no limit moves. Of 391 measurable pairs of that street three
    have such a reading (`tests/unit/test_plane_reading.py`).
  * *Stored-to-stored pairs* (P27). When a pair evaluated involves stored keyframes, the pairs
    among the stored keyframes that are ends of such pairs and can share a view (`close`) join
    the rule's candidates (`standpoint.stored_pairs`), so a chain may pass through them; a
    standpoint join (`join_standpoint`) goes through the same rule. Each is measured from the two
    keyframes' own features (`two_view`, never their poses) and judged by the rule like any pair; it
    is not itself a pair of the rotation check. A chain through a stored keyframe that is not an end
    of an evaluated pair is not looked for (it would need every stored pair near the frames: 435
    pairs for 30 keyframes): such a pair is the degenerate case. The fits are cached with the map
    (`AnchoredMap.pair_cache`, `stored_pairs.json` in the mapper's folder, saved with each
    commit, reused across jobs), keyed by keyframe id and a digest of each
    view's keypoints, descriptors and intrinsics and of the measuring rules'
    revision (`MEASURING_RULES`, `View.digest`), and
    pruned to the keyframes the map still holds (a fit of older rules, about 0.7 kB, goes with
    them); a dry run reads it and writes nothing. The seconds of the
    fits not found there are the job's `timings_s.stored_pairs`.
  * *Outside the pair limits* (P28a, P28b, `standpoint.outside`). Each frame of a measurable
    pair gives it a verdict over its own measurable pairs of the check (after the rule; stored
    keyframes too, the stored-to-stored pairs a chain needed are no pair of the check): a frame
    with two or more, none of which has a chain, puts them outside; a frame whose only pair has
    no chain, or with some chained pairs, keeps its pairs. A pair is outside the pair limits only
    when both its frames put it outside: it is logged (`outside the pair
    limits`) but neither in `rotation_pairs` nor in the limits. So a sequence measured by its
    adjacent pairs only stays judged (its end frames keep their only pairs, and an interior
    pair is outside only when both its frames' pairs all lack a chain), a two-frame job's single
    pair is judged, and a false lattice pair kept this way can cause a rejection; a whole
    sequence locked on a lattice pose is not detected (*Known limitations*).
* **Pooled camera heights** (map.md §1, Scale). The frames that anchor the scale are the first
  update's registered frames with a sent height H and a floor of their own, `floor_not_judged` ones
  left out. A frame offers the ratio H / h of every large horizontal plane below its camera, h the
  camera's height above it in the raw depth; the ratio that most frames of the same camera agree on
  picks the floor of each of them (the vote, `HEIGHT_VOTE_BIN` = 0.03 and `HEIGHT_VOTE_TOL` = 0.15
  in ln), and a frame without a plane near it anchors nothing. Each camera votes alone because the
  errors of two heights can set their ratios further apart than that tolerance: in one vote over all
  cameras, the one with the most images would leave the others without evidence. When ratios tie (such as
  one frame that shows two planes), the camera takes the one nearest the m_c (below) of the camera
  with the smallest σ_c among those without a tie; when every camera ties, the smallest ratio, that of its
  lowest plane. Then, per camera c:
  * m_c is the median of ln(H / h) over its n_c anchoring frames; σ_c the median of their
    `height_sigma_m` / H (0.02 m where no sigma, or 0, is sent: `DEFAULT_HEIGHT_SIGMA_M`);
  * τ, one number for all cameras, is 1.4826 × the median of |ln(H / h) − m_c| over all anchoring
    frames, each against its own camera's m_c;
  * w_c = 1 / (σ_c² + τ² / n_c), divided by the sum of these over the cameras;
  * **k = exp(Σ w_c m_c)**, held within `SCALE_RANGE` (0.2–5).

  A camera's height error is one constant in all its frames, so it is weighed once per camera, never
  per frame: else 50 images of a camera known to 9 % would outvote 2 of one known to 2 %. With one
  camera, k is the median of its frames' scales. Example: the client's cameras, 0.4956 ± 0.01 m
  (2.0 %), 0.3867 ± 0.02 m (5.2 %) and 0.338 ± 0.03 m (8.9 %), with many frames each, weigh 0.83,
  0.13 and 0.04, and the heights' part of `scale_sigma_rel` (below) is 2.7 %.
* **Camera-height scale in every direction** (map.md §1). `scale_sigma_rel` is one sigma that
  must hold for a horizontal distance in any direction (3 σ). The camera heights measure the
  monocular depth's scale along each frame's view, so each height's frame records its viewing
  yaw (`ScaleState.height_yaws`); the per-frame log scales are binned in 4 yaw sectors and the
  standard deviation of the sectors' medians (`direction_spread`) is added in quadrature to the
  heights' sigma, never averaged over the frames. The heights' own sigma is not averaged either:
  with the weights, σ_c, n_c and τ of *Pooled camera heights*, `scale_sigma_rel` =
  sqrt((Σ w_c σ_c)² + τ² Σ (w_c² / n_c) + `direction_spread`²), at least `MIN_SCALE_SIGMA_REL` = 0.002
  (`ScaleState.estimate`). Σ w_c σ_c counts the cameras' errors as common to them all, so neither
  more frames nor more cameras bring it below the best camera's σ_c. Before,
  the sent sigma was divided by √n with the spread: 17 frames sent 0.37 ± 0.03 m (0.081) gave
  0.039, where the height itself was 4 % off (true 0.355 m) and the client's ranges 12 %.
* **`scale_sigma_rel` from the source's residuals** (map.md §1), those of the first update.
  Monocular (oms/2.12): `MONOCULAR_SIGMA_REL` = **0.65**, one sigma of the scale's
  natural logarithm measured against truth (*Monocular scale sigma*, below), a constant: never
  divided by √n nor combined with the keyframes' alignment spread, since a scene's frames share the
  model's error (before: the nominal 10 % with that spread). Camera heights: as above.
* **The new frames' displacement** (`quality.max_displacement_m/deg`, map.md §1 "New-frame
  displacement", `mapping.quality.displacements`): a registered frame's committed pose against
  its image-only pose (PnP, a rotation fit, MapAnything), only its rotation when that pose is
  unconstrained in translation — two-view parallax below 1 px against *every* reference it
  registers to (each keyframe holding ≥ 15 of its inliers; a reference whose pair cannot be fitted
  constrains it: `AnchoredMap._unconstrained`, `Placement.unconstrained`) — or a rotation fit. A
  frame is committed at its image-only pose (0) unless a standpoint turns it or its sent height
  moves it. The origin and rejected frames count nowhere; null when no frame counts.
* **Gauge shift and residuals.** Stored keyframes never move, so `gauge_shift`, the median movement
  of the base state's frames between that state and the poses this job would commit, is 0, and
  `previous_residuals` is over those frames only (`count` = the base state's frames, map.md §1): a
  stored keyframe that moved would show in its `max_m`, which `max_residual_m` checks.
* **Keyframes without features or depth are no references.** A stored keyframe whose features or
  keypoint depths are missing (its `kf/<id>.npz` gone or partial) is skipped by registration,
  never an error. A dry run places its frames on several threads against one loaded map: a
  keyframe's features are loaded once under a lock and set after its depths, so no thread sees
  the features without the depths (before, a dry run could fail with `AssertionError` in
  `_correspondences`, HTTP 500, reproduced by `test_keyframes_load_once_across_threads...`).
* **Pose sigmas** of an anchored map's frames: the image pose's covariance (Gauss-Newton, inflated
  by its χ²) with the depth bias the covariance does not see (1 % of the references' median
  depth), floored at 1 mm and 0.01°.
* **Fusion of image and height** (oms/2.4 P26, oms/2.5 P29; `anchored.fuse_measures`,
  `with_height`). A frame's committed pose is its image pose, or with a sent camera height the
  information-weighted mean of the two about the image pose: the image pose at its calibrated
  sigmas, isotropic (the covariance's shape does not describe monocular error). The reported sigmas
  are the real covariances of the inputs carried through the weights (the RMS over the axes).
* **Sent height in registration** (map.md §2, oms/2.4 P26, oms/2.5 P29; `AnchoredMap._height_z`,
  `map_floor`). With `height_above_floor_m` and `height_sigma_m` sent and a map floor, the camera's z
  is measured as the floor plus the height, weighted by
  hypot(`height_sigma_m`, the floor's own sigma). On a first update whose origin has a camera height
  the floor is z 0, sigma 0; else it is the base state's
  `floor_z_m`, its sigma the root sum of squares of `floor_sigma_m` and the map's
  `scale_sigma_rel` × the height. Before oms/2.5 the
  target was the cloud's plane nearest z 0 at
  `height_sigma_m`: a monocular cloud's plane, biased by the depth's scale and bend (+0.06 m in
  the diagnosis's replay), lifted every frame and, through the covariance's z–xy correlation,
  moved it sideways. MapAnything's poses take the height too; the committed pose and
  sigmas show it, and its displacement counts it. The height gate (below) then tests the frame's
  image-only pose with that pose's calibrated sigma, so it still measures a disagreement; a frame
  with no such term (the origin) is tested on its committed pose.
* **Height gate** (map.md §2, `AnchoredMap.height_consistent`).
  With `height_above_floor_m` and `height_sigma_m` sent (the frame's, else its camera's), a frame
  whose committed camera height — its centre's z over the map's floor (map.md §1) — disagrees with it by
  more than 3 × sqrt(height_sigma² + σ_z²) keeps its status (and stays a registration reference)
  but gives no content: not fused into the cloud, no occupancy or heights (its state row's
  `height_inconsistent: true`, which `service.derived` reads), no objects
  (`Keyframe.contributes`), and `quality.height_inconsistent` lists it. σ_z is its committed
  position sigma along z: the reported 3-D RMS sigma over √3. A map without a camera
  height has no floor convention and no gate. Since oms/2.4 the engine tests the image-only pose where the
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
  ribbon and given an arbitrary own scale; now it is not checked.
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
    monocular scale bound, 0.30 × H; for a frame analysis's depth image,
    3 × sqrt(height_sigma² + (σ_depth H)²), σ_depth = 0.01), so a robot on a worktop that sees wider
    counters 0.2 m lower takes the worktop; when none is near, the widest whose height is
    plausible (the scale it implies within 0.2–5, `SCALE_RANGE`), because a monocular depth's
    metres are the model's (on the client's 0.355 m camera MoGe-2's floor lay at 1.1–3.2 × the
    true height) and say nothing about which plane lies at the sent height; the planes are
    tried widest first and the first plausible one is taken, so a widest plane whose implied
    scale lies outside `SCALE_RANGE` gives way to the next widest; without a height (frame
    analysis), the lowest. The band is always the caller's `floor_band` (there is no default
    band: before, frame analysis's own floor took a fixed 0.06 m, `OWN_FLOOR_BAND_M`, while its
    scale took `floor_band`, so a frame sent with a depth image and a 0.1 m height sigma could take
    one plane for its scale check and another for its floor). Before, the candidate nearest the sent
    height was taken among the planes with 25 % of the best one's sampled count: on 31 of the
    client's 97 keyframes (`dev_ainex_1/2/3/loop1/loop2/loop4`) another plane than the widest,
    holding a median 0.6 % of the frame against the widest's 30 %, whose height was about the sent
    one by construction, so `scale_check` read about 1 and the frame's content took that ratio for
    its own scale (`dev_ainex_loop4` `k000021`: 0.93 where its floor, 8.9 % of the frame, gives
    0.35). With the rule 90 of the 97 have a floor, in every one the widest plane (or, in 3, a
    second fit of the same peak within 2 % of it), and 7 none. Frame analysis (`analysis.height_factor`, `checked`,
    `own_floor_z`), `quality.scale_check` (`AnchoredMap.floor_ratios`) use the same function. The camera-height vote (`add_height_evidence`) is offered the
    planes with that share only.
  * A frame's depth takes its own scale, k · H / h_f (its stored depth grid's factor H / h_f,
    fixed for good: `Keyframe.floor_factor`), for its
    content only: its cloud points, grid evidence (`AnchoredMap.content_depth`) and objects
    (`content_grid`). Its stored grid and keypoint depths stay at k, and registration lifting,
    `depth_of` (MapAnything's anchors) and scale evidence use k (P26-2,
    `_depth_factor`): before, the own scale reached the references' lifted
    keypoints, spreading their scales by up to ±30 %. Its input status reports it as
    `depth_scale` (raw depth to map metres). An own scale more than
    `MONO_FLOOR_BOUND_REL` = 0.30 (the monocular scale bound, its own constant since oms/2.12:
    no longer 3 × `MONOCULAR_SIGMA_REL`, which would now be 1.95) from k,
    relative, is not judged (oms/2.5): the frame keeps k, its registration and its pose, is
    never rejected for it, has no `depth_scale`, and its registered input status has `detail`
    `floor_not_judged` (`Keyframe.floor_unjudged`). Since P29b its content is withheld
    (`Keyframe.floor_withheld`: no cloud points, no occupancy, free space from its depth or
    `height_m`, no objects), because its depth has no scale it can be placed with: the client sees
    the detail and can retake the view. Its depth is no scale evidence either: it is judged
    against the k pooled from every frame with a ratio, and k is then pooled again without it (map.md
    §1, Pooled heights). It still counts for the free-by-rule cells (stand, near
    blind disc): its pose is trusted. On the 0.15-0.22 m raised-floor frames of the client's
    `task_map` (synthetic copy,
    `test_monocular_keyframes_with_a_raised_floor_lose_their_phantom_floor`) the occupied cells
    within 1 m of the cameras went from 158 (P29a: kept at k) to 0.
  * The cloud holds only frames whose content is not withheld, so the floor estimate and
    `floor_sigma_m` (below) come from them.
  * **`quality.scale_check`** (oms/2.8, api.md §4) reports what the check measures, for every
    job and dry run, as pure report fields (nothing in registration, content, objects or grid
    reads them). h_f is `anchored.own_floor` (the rule above), measured again at the end of the
    job (`AnchoredMap.floor_ratios`, before `save` forgets the job's keyframes; a pose duplicate the job dropped is
    gone) on each keyframe the job added with a sent height H (per frame, else its
    camera's, as the floor check takes it): its raw depth (map.md §1), which is its stored grid over
    its `grid_scale`. It counts whether the floor check
    judged the frame or not, and whether the map has a floor convention (the check itself does not
    run without one); a frame rejected or
    given no keyframe does not. `median_ratio`, `spread` and `frames` are
    `mapping.quality.scale_check` (the median of H / h_f; 1.4826 × MAD over the median; their
    count; rounded to 5 decimals); null with no qualifying frame. The stored keyframes of earlier
    updates are not the job's frames.
    The dry run reports the engine's own: the same measure on its prediction.
  * On the client's stored map `task_map` (45 keyframes, camera 0.339 m):
    look008/009/039–041, whose depth is about half the map's in one sector, land their floor
    0.15–0.22 m high; their content is withheld, the frames whose floor is within the bound are
    rescaled; the grid rebuilt from its stored keyframes (half resolution) has 4 occupied cells
    within 1 m of the cameras on the empty floor instead of 244, and the SD of its flat floor
    points' heights within 0.25 m of the floor falls from 0.061 to 0.028 m (their robust SD stays
    0.030 m: the sheets were outliers to it) (`tests/unit/test_round14.py`, measured on a
    copy, 2026-11-12).
* **Static image content** (map.md §1, `anchored.static_content`). Before registration, a feature
  whose image position stays within 2 px (`STATIC_PX`; its RootSIFT descriptor within 0.25,
  `STATIC_DESC`) across at least 3 frames of the job turned pairwise by more than 5°
  (`STATIC_FRAMES`, `STATIC_ROT_DEG`; a rotation fit of the pair's matched rays) is left out of
  those frames' features: the robot's own shadow, a mark on the lens. A job without such rotation
  keeps all its features. Features at the rim of a fixed blob, whose descriptors see the scene move
  behind them, stay. The near keypoints of two frames are found by a spatial hash on a 2 px grid
  (`near_pairs`), so the rule holds on textured frames of thousands of keypoints (the earlier
  all-pairs bound skipped them). It runs once over the whole job (`job_features`), the frames
  MapAnything registers included: MapAnything matches its views inside the model (no feature of ours
  reaches it), so on its frames the rule applies to the features the service matches (standpoints,
  pose duplicates).
* **A look in two halves.** A dry run holds the current state, its mapper map included, until it
  ends (*Map state*), so it never mixes two states and never
  waits for a running job; the jobs run one at a time and each reads the state current when
  it starts (`test_a_look_in_two_halves_with_a_dry_run_between`).
* **Dry run** (map.md §2 step 6). The dry run runs the job's own registration on the state it reads
  (`dry_run._engine`: `AnchoredMap.update` over every frame the checks keep — the match graph,
  the distance limit, pose duplicates, the height gate), then
  discards it, so its statuses are the update's; a frame's monocular depth is asked only when the
  engine needs it (interactive). Both choose a new map's origin by the same rule (*Origin*), and a
  frame the prediction places has the job's pose (`tests/unit/test_round11.py`). A frame that the
  checks keep and the geometric engine leaves unplaced may be placed by MapAnything in the job
  (running it would make a dry run as slow as a job): the documented limit of api.md §4 and map.md
  §2 step 6, which through *Repair* can reach other frames too. It carries `prediction_uncertain`
  (oms/2.22). The console marks them and warns beside the overall prediction. `map_inliers` is null
  on a new map (the schema). Its predicted `quality` is the registration phase's, without fusion:
  `gauge_shift`, the residuals, `max_displacement_*` and `height_inconsistent` as the engine
  computed them, `rotation_inconsistent` on its committed poses. Dry-run frames carry no `detail`.
  Its features are extracted 6 frames at a time (`dry_run.DRY_THREADS`). Its `scale_source` /
  `scale_sigma_rel`: the engine's (`AnchoredMap.scale_summary`).

### Texture-aliasing guards (oms/2.13)

Repeated texture (floor planks, tiles, carpet, a wood-grain panel) matches a frame to the wrong
place with hundreds of inliers. map.md §1-§2 and api.md §6 define the guards; their constants:

* **Depth shape** (map.md §2, `anchored.depth_consistency`, `AnchoredMap._depth_guard`).
  Each inlier of a points fit: r = ln(own depth / depth the fitted pose predicts for its map
  point), taken about its median, bound 3 × sqrt(2 σ_depth² + σ_point²). σ_depth: the
  map's `scale_sigma_rel` (at least 0.03) once camera heights measured it, else
  `MONOCULAR_REGISTRATION_SIGMA_REL` = 0.30. σ_point = `DEPTH_POINT_SIGMA_REL` = **0.10**
  (`core.constants`). The depth's shape is tested, not its scale, which the floor check judges.
  Applies to new frames and their retries, not to rotation-only fits or MapAnything.
* **Floor points** (map.md §2, `anchored.floor_points`, `AnchoredMap._on_floor`;
  `relocalize.floor_points`). Band max(`FLOOR_BAND_MIN_M` 0.06 m, `FLOOR_BAND_SIGMAS` 3 ×
  hypot(floor sigma, the point's height sigma)), the point's height sigma being its depth's
  relative sigma (the measured scale sigma, none for a `monocular` scale, and the per-point noise
  `DEPTH_POINT_SIGMA_REL`) times its reference camera's height above the floor. A reference lifted
  at the map's k while the floor check gave it its own scale (`floor_factor`) has its floor at
  c_z + (floor − c_z) × (k / k_used) / floor_factor (`AnchoredMap._floor_ratio`). A fit with fewer
  than 15 off-floor inliers is fitted again on the off-floor correspondences; locate adds that
  fit as a hypothesis, also when the pooled solve on every correspondence finds no pose, and
  reports only hypotheses with 15 off-floor inliers. No map floor (a
  first update without a camera height, a state without `floor_z_m`): no floor points.
* **A floor fit is no pose.** A fit with fewer than 15 off-floor inliers does not stand, however many
  floor points hold it: floor planks repeat, and one camera's view of a bare floor matches many
  spots. A robot whose camera is low over a patterned floor therefore needs something besides the
  floor in view, or the frame is `no_overlap`. On recorded tours of such a robot, correct views of
  the start look rested on the floor for up to 96 % of 90 inliers, and false ones had 286 and 187
  inliers with 3 and 0 off the floor.
* **Details** (as implemented):
  * `_depth_guard` leaves the contradicted inliers out of the inlier set without refitting the
    pose (the robust refinement already down-weighted them); the off-floor refit, by contrast,
    fits again. A fit below the registration minimum after refinement is no pose.
  * Locate needs no per-keyframe floor ratio: its index lifts each keyframe's content depth
    (`AnchoredMap.content_depth`: its own floor-check scale), so its floor is
    the map floor (`tests/unit/test_texture_aliasing.py`).
  * The image check counts SIFT keypoints at registration's contrast (`checks.SIFT_CONTRAST` 0.01;
    the `suspicious` too-close test keeps OpenCV's default count, `Measures.strong`).
* **The scale of a reference** (measured by replay, 2026-11-15). A reference whose floor check
  gave it another scale than k (1.3–2.1 ×) moves the frames placed on it 0.9–1.1 m along their view
  when the camera only turned, and two groups of references at different scales give one view two
  places 0.45–1.23 m apart, which locate reports as rivals. Lifting each
  reference at its own floor-check scale registered 9 / 8 / 10 / 33 / 17 frames of five recorded tours
  against 11 / 2 / 10 / 32 / 19 at k, so registration keeps k.

### Objects, surfaces and relations (O8)

* **Label vocabulary** (oms/2.3, map.md §5). An update's optional `labels` (at most 64, each
  1-64 characters after trimming; otherwise `invalid_request`, `details.field` `labels`) join
  the map's vocabulary, stored with its state (`state.json` `labels`): the base
  state's, then each new label it does not hold yet, equal when their Unicode case-folded
  forms are equal after trimming, `_` read as a space and whitespace runs collapsed
  (`segmentation.detect.normalize_label`), trimmed, first spelling kept
  (`update.map_labels`), never the defaults. Every detection of
  a job (each frame's, the closer looks and their label scores) prompts with the defaults (`default_labels.txt`) followed
  by the vocabulary's labels the defaults do not hold, as label or prompt
  (`segmentation.detect.prompts`, `extra_labels`). A label gets no other treatment: its own text
  is its prompt, and a detection under it reports it normalised (lower case, single spaces). A
  default label may have several wordings (`stove = stove, cooktop, gas stove, …`), the best of
  which names it; a wording that a client gives as a label stays the client's label
  (`detect.label_of`). *Measured* (2026-12-23) on hand-labelled photos of `camera` and
  `ainex-captures`, given each main object's place in the photo: the right name leads the
  detector's mean scores for 49 of 71 objects with the wordings and the 16 added labels, 43
  before (`office_sequence`, not tuned on: 13 of 18, 11 before), so the detector itself, not the
  mapper, bounds the names at about 70 % of the main objects; all 1 700 names of Objects365, LVIS and Open Images at once name fewer. The
  inference server already takes the prompts with each request (`SegmentRequest.labels`, its
  text embeddings cached per prompt set), so it did not change. `GET /api/maps/{name}` reports
  the map's vocabulary in `labels` (without the defaults), a dry run in `labels` the merged
  one it would use (`segmentation.detect.vocabulary`: the default labels, then the others).
* **Label scores and the label choice** (oms/2.4, map.md §5, P25, P25a). The objects read
  (`service.objects.with_label_scores`, on the read, so an answer kept before
  oms/2.4 gets it too) takes each record's label by the label choice (`chosen_label`) from its
  `detection_votes` shares. `E` is the engine's own choice (its evidence rule: the geometric
  engine takes the label of most *evidence*, the detection scores of the sightings detected as it
  plus the scores the detector gave the others under it, times `label_fit`, a specific label
  beating a generic one from `SPECIFIC_SHARE` of its evidence, `anchored_objects.MapObject.label`), `L` the
  best-share label (the first of the highest share, as the votes list them). A label with no
  share (share 0 or no entry) is never chosen: when `E` has none, `E` becomes `L`, on every
  map. On a map whose stored vocabulary holds client labels (a client label is one
  equal, `normalize_label`, to a label of that stored vocabulary, also when it equals a default:
  `egg`, `bowl`): if `E` is a client label it is chosen; else the client label of the highest
  share within `CLIENT_LABEL_MARGIN` = 0.15 of `L`'s share (`L` itself when it is one); else
  `E`. 0.15 is about one view's vote of an object seen from seven views (a robot's pass): a
  client label wins when it trails by about one view, never against a default two views ahead.
  A record without votes keeps its label. `detected_as`, `score` and `detection_votes` are
  unchanged. On such a map every record then carries `label_scores`: its label first (so its
  score is above 0 whenever it has votes), the other labels with a share by share (ties by
  label, as the votes list them), at most 3, each its `detection_votes` share.

`GET /api/maps/{name}/objects` [`Objects`] on an anchored map (`mapping.anchored_objects`,
called by `service.prior_first` after the engine placed and fused the update's keyframes):

* **Detections.** Every new frame is segmented (YOLOE-26x + MobileCLIP2 in the inference
  server, `segmentation.api.detect_on_grid`) while it is registered, masks on its monocular
  depth grid (640 px on the long side), and only the frames kept as keyframes are used. Each
  detection is lifted on the keyframe's fused depth into the map frame (`lift_on_grid`, without
  the support its mask bled onto, without the floor named as an object: a floor-standing class
  with more than 75 % of its points within the floor band of the map's floor, max(0.06 m,
  3 × `floor_sigma_m`), the grid's (below; map.md §5). An object on any other support keeps its
  detection whatever its height, and no support surface becomes an object).
* **Association, incremental.** Only the new keyframes are folded in, in request order. A
  detection goes to the object it overlaps (points within the object's box grown by 5 cm, or the
  object's within its own; for compatible labels also the nearness of the centres; for other
  labels both ways at 0.7) and the box is refitted at once; else it starts an object whose id is
  never reused.
* **Merge** (`anchored_objects.one_thing`, `ObjectMap._merge`). A detector that names a thing
  differently from two sides starts two objects, each fitted to its own side. After the update's
  views, an object the update created joins the lower id when no keyframe detected both, one was
  detected at least twice, their longest sides are within a factor of 2 and their colours within
  60 sRGB, half of either one's points lie within max(5 cm, 2 % of the distance) of the other's
  and 0.3 of the other's on it, held both ways. A door joins
  a door only (another thing's front seen as one is no leaf, so it would go unlisted). A keyframe
  that judged one side of it judges the whole again. Only an id no commit has given goes.
  *Measured* on stored maps: 2 merges of 48 objects in `office_sequence` and 3 of 99 in
  `ainex-captures`, all right against the photos, none on `camera` or `street2`; on the rendered
  house a box seen as a stool from one side and a tissue box from the other.
* **One place, one thing** (`anchored_objects.one_place`, in the same merge). Two objects that
  each hold `PLACE_ANY` (0.7) of the other's points, within 5 cm and a quarter of the smaller
  one's side, are one, whatever their names and colours and although a view detected both: two
  things cannot fill one place, and an item on another holds little of it.
* **One worktop, one object** (`ObjectMap._join_surfaces`, once the state's surfaces are
  known). A worktop runs out of every view and under what stands on it, so its views name pieces
  of it (a desk, a bed, a counter). Objects named as a support surface (`detect.SURFACES`, no
  floor covering) whose tops lie within 5 cm of one measured surface, with at least 0.2 of their
  points inside its outline, are one. Two tables pushed together at one height, which the cloud
  holds as one plane, are therefore one object. Only an id given in this update goes.
* **One thing at two distances** (`anchored_objects.one_sight`, after `one_thing` in the same
  merge). A camera that only turns gives no parallax, so nothing tells which of its views'
  monocular depth scales is right and each may put the same vase at another range on the same ray
  (`ainex-captures`: 3.1 to 5.9 m). The images still measure the rotation between two such views
  (`standpoint.turned`: a measurable pair whose rotation lies within `PAIR_MAX_DEG` of the
  committed one), and that rotation alone carries one view's mask into the other's image, without
  depth, scale or pose (its pixels are taken through the intrinsics of the depth grid its points
  were lifted on, `Turn.G_a`). Two objects no keyframe detected both, of colours within 60 sRGB and seen
  with monocular depth only, are one when their masks cover each other (each sample within
  `TURN_NEAR_PX` = 4 px or two sample spacings) in the median over the pairs of views that can
  tell: by `MERGE_SHARE` (0.5) for labels that go together, `MATCH_ANY` (0.7) for others. A pair
  whose parallax exceeds half of the smaller mask's side (`TURN_SHIFT`) cannot tell a thing from
  its neighbour and says nothing, so copies a few pixels wide stay apart. *Measured* on the stored
  `ainex-captures` map (fx 430): 72 objects → 56, no merge of two different things against the photos;
  the two vases standing side by side on the rack, twelve records before, are two objects.
* **Latest wins.** A keyframe that has an object in view, within the range its depth is fused to
  (`View.range_m`: 6 m, or a multi-view depth's `anchored.fusion_range_m`, up to 30 m), and does
  not detect it judges it on its depth: samples seen through by more than max(4 cm, 4 % of the depth) against samples in place
  (hidden ones and the bottom quarter, the support, tell nothing). After the object's last
  sighting, in the order the images were added and whatever updates they came in (an image added
  before that sighting says nothing; each object keeps
  these verdicts, `MapObject.since`), more keyframes seeing it gone than in place strike it (at
  least two): `state: struck` until the next update removes it, and the cloud voxels in its box that
  the witnesses see through are carved, as are the grid's hits there (a voxel's horizontal half
  diagonal beside the box: `service.derived`). The place a moved object left is cleared the same
  way. Each cleared place is kept with the map (`Clearing`: its box and its witnesses; the record's
  `cleared`). A witness clears only what keyframes added before it put there: what one added after
  it shows stays, also when both came in one update (in the cloud, the voxels within 2 cm of a
  sample of the later keyframe's depth, `AnchoredMap.shown_after`; in the grid's volume, those its
  depth has a surface in). The grid's volume is cleared by each witness right after that witness's
  own frame. *Measured* on `office_sequence`, photos 1-9, then 10-13 one per update (2026-12-27):
  the cup is `struck` by the update of photo 13 (witnesses 12 and 13), with no cloud point and no
  occupied voxel left in its box above the sill; before, one photo per update never removed it. A
  new object of a compatible label, similar size (×1.6) and colour (60 sRGB) appearing in the same
  update, and not seen gone in it too, is that object moved: `moved`, `moved_from_m`. An object is
  listed from two detections, or one within that range that no later keyframe contradicted by seeing
  its place, in place or gone, without detecting it, and only once its name is trusted. One
  detection beyond that range has no surface in the cloud and no second view: it waits for one (nor
  is an object seen gone moved to it). *Measured* on `street2` (151 frames of a street, not in the
  repository, in four updates, by eye, each movable object's box drawn in the frames before and
  after): of 177 listed objects 80 were passing cars and people; 116 are listed now, 22 of them
  passing (mostly two cars or people matched at one place), and boxes with fewer than 20 cloud
  points went from 80 to 26. Eight of 89 standing objects, each seen once, seven of them 23-81 m
  away, wait for a second view.
* **Trusted names** (`MapObject.trust`). Detections are kept from a score of 0.2, and two weak
  views agreed on a wrong name as easily as on a right one, so an object is listed only once one
  view scored its label `TRUSTED_SCORE` (0.5), or at least `AGREED_VIEWS` (3) all gave it that
  name, none any other, and the best scored `AGREED_SCORE` (0.35; `MapObject.named`), times how
  well the box's longest side fits the
  label (`detect.size_fit` on `label_sizes.txt`, loosened by the map's `scale_sigma_rel`: a
  "person" of 0.26 m is the picture on a book's cover). Until then it is kept, unlisted, and a
  later view can list it. A label the client asked for needs two views and no such score. The
  cost is real objects the detector is never sure of (framed pictures at 0.3-0.5 on `camera`):
  from 0.3 to 0.5 the threshold takes `camera`'s share of right names from 0.55 to 0.61 and its
  main objects found from 0.52 to 0.41, `ainex-captures`' from 0.41 to 0.54 and from 0.72 to 0.69.
  The agreed views bring back 3 of `camera`'s, for one wrong name on `ainex-captures`.
* **A door's leaf** is measured in one view when the views' depths put it at several distances
  (`ObjectMap._fit`): their union would be a block, which map.md §5 allows no door to be.
* **Tried and not kept** (2026-12-23). Dropping every object without cloud points: on `street2` it
  also takes the parked cars and signs beyond the fused range, seen from up to 16 views. Telling
  confident wrong names (0.5 and more) without another model: the runner-up label's evidence, the
  label's share of the sightings, of the `detection_votes` or of the views that saw the place, and
  the mean score each take as many right names as wrong ones on at least one example map.
* **Latest wins in the cloud** (map.md §3 "What a later observation does"; `AnchoredMap._carve`).
  Before a keyframe's depth is fused, the cloud's voxels it sees through are removed: those that
  project inside its view in front of the surface it measures along their ray (the smallest
  depth of the 3 × 3 pixels around, over its usable, unignored pixels, so an edge or a masked
  person carves nothing) by more than `CARVE_SIGMAS` (3) × (depth noise
  × that depth + its position sigma; the map's common scale cancels in a comparison at one scale,
  so `scale_sigma_rel` is not in it), never less than `CARVE_MIN_VOXELS` (3) voxels of 2 cm;
  the depth noise is 5 %, combined with the relative
  sigma of the frame's own measured scale where its content takes it (`Keyframe.content_rel`).
  Voxels at its surface are
  averaged with its samples, those behind it (occluded) or outside its view stay.
  "Later" is the order of addition (map.md §3), not the canonical registration order:
  `end_job` fuses a job's keyframes in request order (`AnchoredMap.job_order`, given by the
  service over both engines' frames), and each keyframe keeps its place (`Keyframe.order`).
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
* **See-through objects.** The depth looks past glass and foliage, and per detection it
  shows no sign of it (the depth inside a globe's or a window's mask matched its own points within
  1-7 % on `office_sequence`). So an object is treated as see-through by its history: a keyframe
  detected it after another keyframe's depth had seen it gone. It is then judged by its detection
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
  id's display colour. `sigma_centre_m`: the sightings' pose sigma and depth noise (5 % of the
  distance) over their number, plus the spread of their centres while an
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
  registered keyframes whose view frustum (in front of the camera by 5 cm and inside its
  image) holds the box centre, together with every keyframe that detected the object (so a
  sighting whose camera does not see the fitted centre still counts in its own denominator),
  highest share first. Objects come from registered keyframes only.
* **Surfaces.** Horizontal planes of the fused cloud's up-facing points (normals within 25° of
  up, turned to the cameras: no object sides, walls or ceiling): 5 cm cells whose points concentrate (50 %
  of ±10 cm) in a ±2 cm slab at a height many cells share; connected areas of at least 0.06 m²
  with a core (no lines of wall cells), up to the highest camera. `height_m` is the median of
  their points; ids are stable (same height within 4 cm and overlapping extent).
* **Surface sigmas** (oms/2.20, map.md §5; `anchored_objects.surface_sigmas`). The *observers*
  are the state's registered keyframes whose image holds the surface's outline or centre
  in front of the camera (all of them when none does). With σ_p² the mean of their
  committed `sigma_pos_m`² over 3 (per axis: a 3-D RMS over √3) and D² the mean of (depth noise ×
  distance to the surface's centre)² over the observers, divided by their number (depth noise 5 %,
  `MONO_DEPTH_REL`):
  * `sigma_height_m` = max(0.005 m, √(SE² + σ_p² + D² + (s × |height_m − floor_z_m|)²)): SE the
    plane points' median standard error, 1.2533 × 1.4826 × MAD / √n (`MEDIAN_SE`, `MAD_SIGMA`),
    and s the map's `scale_sigma_rel` (as the mapper map reports it when the objects are
    fused) over the height above the map's floor (above z = 0 without one). The pose and
    depth terms are common to every point of the plane, so many averaged points never bring the
    sigma to 0; the floor reference adds no term of its own (heights are map z, not measured
    from the floor, and the floor surface carries its own `sigma_height_m`; `floor_sigma_m` is a
    point-spread statistic, not used here). 0.005 m (`MIN_SIGMA_M`) is the floor.
  * `sigma_polygon_m` = √(2 σ_p² + D² + (s × r)² + 2 × 0.05² / 12), r the largest horizontal
    distance of a vertex from the scale origin (the map origin), the last term the 5 cm contour
    cell's discretisation (`SURFACE_CELL_M` / √12 per axis): the largest vertex 2-D RMS. `area_m2`
    has no sigma of its own.
* **Relations.** `supported_by`: the surface or object top within 5 cm of the box's bottom under
  its centre — the surface when both fit unless the object's top is nearer by 1 cm and it is no
  table-like top; of surfaces as near, the largest; a support object is at least as large as the
  object and no floor covering (a rug or carpet is listed only on a room-sized surface). The box
  as fitted then rests on its support: an object seen only from above (its height `partial`)
  finds its support up to 30 cm below its top part and its height is completed down to it. `inside_of`: the centre within the box of a
  larger container (bowl, box, basket, drawer, cup...), which also supports it.
* **Region** is the grid's (`nav.object_regions`, the default grid), set when the read's answer
  is computed. Door objects shaped as leaves feed the grid's passages of kind `door`; the points read
  carries each object's id in `object_id`.
* **Per state.** The records are committed with the state (`objects.json`); the answer with
  regions is computed before the commit takes effect and kept (`derived/objects.json`): a read
  loads it.

* **Latest wins.** Split 4 + 9: after the first update the map lists the cup (`confirmed`, on the windowsill surface,
  `mean_rgb` (159, 155, 147) for a cream mug in shade); after the second it is `struck` (p04, p10,
  p11, p12 see its place 97-100 % through), and the laptop, keyboard, key, wallet and glass keep
  their ids 2, 4, 5, 6, 8. In one update of 13 the cup is `struck` at once.
* **Surfaces.** Desk top at −0.53 m (0.35 m²; the keyboard, key, laptop and speaker on it) and
  windowsill at −0.41 m (0.22 m²; the cup, wallet and glass on it), ids stable across updates;
  a lower ledge at −0.71 m.
* **Speed.** Segmentation per keyframe 0.22 s at 640 × 480 and 0.18 s at 640 × 360 (median of
  11, one pass); about 1 s at 1280 × 960 (two passes). Objects fusion of 13 keyframes 7.8-14 s
  including the detections it waits for. The objects read: 1-2 ms once its answer is
  kept; 0.6-2.6 s for a read that computes it.
* **Arm's view from above** (`e053_evidence`, a rendered kitchen worktop: an arm-mounted
  RGB-D camera at 640 × 360 looking straight down from 0.35 m, 10 keyframes in
  3 updates). The objects were replayed offline from the map's stored keyframes (images, depth,
  poses) with the shared inference server, 2026-11-10. Those keyframes held measured depth, which an
  update no longer takes: on estimated depth these figures are still to be measured. Label
  agreement counts a label the same as or compatible with the true one; the centre error is the
  horizontal distance to the true base position:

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
  and relief fit both classes, so neither can tell them apart. The closer looks at raised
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
`LocateRequest`, one part per image or mask) places each frame in one state without changing the
map (`mapping.relocalize`, from the state's derived keyframes, below). It needs no inference
server. With `update_map: true` (oms/2.25) the same frames and cameras are also checked as an
update before locate runs and queued as an ordinary update once it has answered (`Api._update_work`,
`Api._submit`; the answer's `job`); that needs the inference server, as any update.

* **Checks.** A frame is first measured as in an update (`mapping.checks`): `plain` or `blur`
  before matching (`too_close` is no locate reason). `few_features` is locate's own count: fewer
  SIFT keypoints for matching than a pose needs inliers (**15**, `relocalize.MIN_INLIERS`); the
  update checks' feature count plays no part. A frame with enough keypoints that gets no pose is
  `no_overlap`.
  The camera's ignore mask and the frame's own are combined, rectified with the image to the
  camera's canonical pinhole (lens handling as in an update), and no feature is taken there.
* **Matching.** SIFT (OpenCV, ≤ 2000 keypoints at ≤ 1024 px, contrast threshold 0.01: a quarter of
  OpenCV's default, for low-contrast simulated and indoor frames; in a house of repeated rooms it
  gives more wrong-room poses than the default, 13 against 7 of 30, which the rules below flag as
  rivals, and on other scenes fewer false ambiguities, 1 against 4 of 25) against every keyframe up
  to 24, else the 12 with most nearest-neighbour votes (FLANN, L2 < 230); Lowe ratio 0.8, ≥ 8
  matches per keyframe.
* **Map points.** Each keyframe keypoint's map point is triangulated with the stored keyframe
  poses where a neighbour keyframe (4 nearest with a baseline ≥ 5 % of the scene depth, optical
  axes within 60°) sees it (reprojection ≤ 2 px at 640 px, rays ≥ 2° apart); the others come from
  the keyframe's depth, rescaled to the triangulated ones (median over ≥ 20). The derived `locate.npz`
  marks, per keypoint, the points still *lifted* from the stored depth as it is (no
  triangulation measured that keyframe's scale: `relocalize.triangulated`, `l<i>` beside
  `p<i>`; an index written before oms/2.12 has no marks and counts every point lifted), and each
  keyframe carries the scale sigma of its depth (`Keyframe.scale_sigma_rel`): the map's
  `scale_sigma_rel` (`monocular` read as 0.65), or the keyframe's own when the floor check
  gave it its own depth scale (`depth_scale`): the sent height's relative sigma, `height_sigma_m`
  (default 0.02 m) over the height, at least 0.2 % (`anchored.Keyframe.own_scale_sigma`, state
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
  meets the others as a rival even for a robot turning on one spot (one *place*). A solve far from every keyframe, outside
  their bounds or held by one keyframe's few inliers (`plausible`) is no hypothesis. A
  hypothesis's **support** is its inliers (query keypoints it explains) over the best
  hypothesis's, at most 1; it is *supported* at **0.25** (`SUPPORT_MIN`). The reported pose is
  chosen among the supported hypotheses (`relocalize.choose`): the best-supported, preferring those
  whose height agrees with the floor
  plus the frame's `height_above_floor_m` (else the camera's), within 3 σ + 5 cm. A turn fit's
  position sigma is its standpoint's.
  * **Camera-height scale** (api.md §6, oms/2.2 P10; `relocalize.height_consistent`,
    `height_sigma`). When the map's `scale_source` is `camera_height` and the frame (else its
    camera) carries `height_above_floor_m`, z_expected is the floor plus that height, and a
    hypothesis is height-consistent when |z − z_expected| ≤ 3 × sqrt(height_sigma² + σ_z²) (σ_z =
    σ_rel / √3). height_sigma is, in order (oms/2.2 P15, `relocalize.z_sigma`): the locate frame's
    own `height_sigma_m`; else the median `height_sigma_m` that the answer's reference keyframes
    carried when they were sent (the state's rows record the sigma each frame used: its own, else
    its camera's); else the median `sigma_pos_m` / √3 of those keyframes; else, with no reference
    keyframe, the default **`DEFAULT_HEIGHT_SIGMA_M` = 0.02 m**. The locate camera's registered
    `height_sigma_m` is not used. A height-inconsistent hypothesis ranks below every
    height-consistent supported one. The located `sigma_pos_m` is hypot(σ_rel, |z_located −
    z_expected|), and `height_consistent` reports the test (null on any other scale or without a
    height).

  It is refined (Levenberg-Marquardt) on its inliers, then refined against every
  matched keyframe at once (`relocalize.refine_keyframes`): each inlier correspondence of each
  keyframe is one residual, whitened by its own uncertainty — 1 px (at 640 px) across the image
  of the keyframe's ray (the epipolar line), and along it the pixel plus the keyframe depth's
  5 % (`DEPTH_SIGMA_REL`) — Gauss-Newton with a Huber weight at 2 σ, 8 steps. A keyframe's depth
  error thus moves the pose only where the geometry cannot tell, and several keyframes average
  out. Without enough correspondences
  (< 15 inliers), a frame whose matched keyframes were taken from one spot (centres within
  max(5 cm, 2 % of the depth)) is placed at their centre with the rotation that turns its rays onto
  theirs (the turn fit, `relocalize.turn_ransac`, ≥ 15 inliers that are ≥ 25 % of the matches), its
  height included: the frame's `height_above_floor_m` does not move it (api.md §6), it only
  tests it (`height_consistent`).
* **Sigmas.** The chosen hypothesis's own only (api.md §6), never the spread of its rivals: `√(fit² + keyframes²)`, calibrated (*Calibrated sigmas*); *fit* is the covariance of
  that refinement (scaled by its RMS whitened residual when above 1), as the 3-D RMS of the
  centre (m) and of the rotation (deg); *keyframes* the matched keyframes' own sigmas from the
  state (RMS weighted by the inliers on each: a pose is no better placed than the keyframes it
  is measured against). With an `inlier_ratio` below 0.4, at least 5 cm and 1° (the chosen
  hypothesis explains few of its matches), for a point fit and a turn fit alike (a turn's rays
  can stand at 25-40 %); a turn's rivals keep their own sigmas. These weak-consensus minimums are
  defaults (`sigmas.WEAK_CONSENSUS_SIGMA`), tunable without code:
  `OH_MY_SLAM_WEAK_CONSENSUS_SIGMA` (JSON `[m, deg]`, both ≥ 0; read at each locate, set in the
  service's environment; a malformed value raises `ValueError`, as `OH_MY_SLAM_SIGMA_FLOORS` does).
  * **Reference scale** (api.md §6, oms/2.12; `relocalize.reference_scale`). The position sigma of
    every hypothesis is hypot(σ_rel, s × d): s the mean over its inlier correspondences of their
    keyframe's depth scale sigma (*Map points*; 0 for a triangulated or rescaled point, so a pose on
    triangulated points only has no such term), d the median distance from the located camera to its
    inlier points. Before, a pose had only the 0.15 m floor, whatever
    its references' depth scale: the client saw two locates of a standing robot 0.9 m apart, both
    0.15 m and without ambiguity, on a camera-height map. The camera-height
    scale's term (above) is added after it.
* **Rivals and ambiguity.** A rival is any other plausible hypothesis farther than **0.10 m** or
  **5°** from the reported pose (`RIVAL_POS_M`, `RIVAL_ROT_DEG`) with support ≥ 0.25, whatever
  else its inliers explain (`relocalize.rivals_of`). `rivals` lists them strongest first with
  `pos_m`, `rot_deg` (their distance to the reported pose) and `support`; a hypothesis within
  0.10 m and 5° of a stronger rival is that rival solved again from other keyframes and is
  listed once. `ambiguity` repeats `rivals[0]`, or is null when there is none. Turn fits have
  two hypotheses: the turn and a second turn fit without its inliers (≥ 15 of them), chosen and
  ranked by the same rules.
* **`inlier_ratio`**: query keypoints the pose explains over those with a correspondence (turn
  fits: inlier rays over matched rays).
* **Index.** Each state's locate index, its nearest-neighbour
  index of every keyframe descriptor included (`Index.prepare`), is built before the commit takes
  effect; no locate waits for it. Concurrent locates share it under a lock (built once).

### Navigation grid and points (O6)

`GET /api/maps/{name}/grid?cell_m=&z_min=&z_max=&footprint_radius_m=&blind_disc=&height_cap_m=`
(defaults 0.05 m, 0.05 m, 1.8 m; `height_cap_m` `z_max` when given, else 2.0 m, > 0; `cell_m` 0.01–1 m) and `GET /api/maps/{name}/points?min=x,y,z&max=x,y,z&voxel_m=
&max_points=` (defaults 0.01 m, 200 000; at most 2 000 000), from the state's derived data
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
  became an obstacle); a volume derived before it (no `hit_dz`) keeps its voxel centres for the
  reads of its state, and the next commit does not extend it but rebuilds the volume
  from all the frames (`Derived._base_volume`). Walls — occupied structures ≥ 1.5 m long — grow by one cell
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
  Measured on the maps the service held on 2026-11-14 (83 stored states of 11 maps, by
  `navgrid.layers` on their stored volumes; cameras 0.33–0.70 m up, `floor_sigma_m`
  0.012–0.080 m): 34 of them have candidates, from 8 cells to 3646, the largest sets on
  plain room floors (the keyframes of `dev_ainex_1`, `dev_ainex_loop1` and `dev_ainex_loop4`
  show a simulated room's wooden floor, nothing below it) — 871–2653 cells a state in
  `dev_ainex_loop1`, down to 0.68 m below the floor, 2667–3646 in `dev_ainex_loop4`, down to
  1.19 m (5.6 floor bands), a band 0.7–2.5 m wide along a wall — the floor's own far sheets
  as monocular depth and a walking robot's poses place them. As drops they
  would be occupied cells on open floor, what `grid.floor_false_obstacles` counts; no depth
  below the floor tells them from a real drop (a rule "more than 3 bands down is a drop",
  tried for a drop joined to the floor by a wall, made 2100–3070 of them in
  `dev_ainex_loop4`). With the step, 0–11 cells a state are left, in pieces of at most 7 (a
  fixed step of 0.075 m left pieces of 60 cells); with both tests, none on any of the 83
  states, whose grids (layers, camera stands, a 0.2 m resampling, features) are the same as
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
* **The floor: one estimate per state** (map.md §5). `floor_z_m` and `floor_sigma_m` are the
  state's, estimated once at commit, before the objects are fused, which use the same
  two (`AnchoredMap.floor`, `_floor_estimate`): the surface the robot stands on, among the large
  horizontal planes of the fused cloud below every keyframe camera.
  * **When a camera height fixed z = 0** (map.md §1): z 0 (the floor that height
    defines), refined to the observed plane nearest it when that lies within 3 × its
    own points' spread of z 0 (`FLOOR_BAND_SIGMAS`; `floor_sigma_m` that spread), else 0.
  * **Otherwise** (`anchored.standing_floor`, oms/2.27) the lowest plane at most the furniture step,
    `FURNITURE_STEP_M` = 1.6 m, below the nearest one; without a plane, the lowest dense layer. The
    planes are looked for again among the points more than that step above the nearest one found,
    until there is none, each time with the shares below taken of those points. Such a later plane
    counts only when it stands out (`_stands_out`): the layer about it, ±4 % of its depth and at
    least ±2 voxels (4 cm), holds at least `FLOOR_STAND_OUT` = 1.5 times the points of the layer as
    thick just above it, and of the one just below. How planes lie to each other is read from their
    levels (the depth of their points), so each pass takes points away and the search ends; the
    floor's height stays the plane's distance below the lowest camera.
    * *Why.* Before, it was the lowest plane. A square mapped from phone videos had its floor at
      −1.10 m until a second update looked down at the river beside it: the floor became
      −10.90 m, and the plan view, the grid band and the object boxes with it. The nearest plane
      alone is no rule either: over a table or a worktop that is the furniture, not the room
      floor.
    * *The constant.* What a camera looks down on and does not stand on is furniture, at most
      about 0.95 m above its floor (a worktop); the next level down past a balcony or a landing
      is a storey, at least about 2.7 m. 1.6 m is their geometric mean, 1.7 × from each. The
      monocular scale's sigma is larger (0.65 in ln, a factor of 1.9), so a map scaled wrong can
      still take furniture for the floor (depth read too long) or the lower storey (too short,
      from 1.7 ×); the limits below say from which error. The two heights are assumptions, not
      measurements.
    * *Measured* (2026-12-27, the floor estimated again on stored maps, commit by commit): the
      square's four −1.10 m (−1.10, −10.90, −10.90, −11.07 before). The estimate of the
      last three is −1.21 m, a part of the ground elsewhere on the square, 0.11 m lower: the band
      across updates keeps −1.10 m after a first commit of −1.10 m, and a wrong −10.90 m gives
      way to −1.21 m. The same place without the river images, `ainex-captures`, `camera`,
      `office_sequence` and `street2` keep every commit's floor, to the 0.1 mm. The search takes
      0.02–0.19 s a commit (0.19 s for 4.2 million points, 0.15 s before).
    * *The later passes.* They are for a far surface that holds so many points that the ground is
      no large plane beside it; on the stored maps they find nothing, the ground being found in
      the first. Looking right above the nearest plane, not only from the step above it, would
      find more grounds (the quay below) but takes furniture about 1.2 m high for the floor:
      `ainex-captures` scaled by 1.4 had its floor 0.55 m below the camera instead of 1.49 m.
    * *Standing out.* What a later pass sees is mostly walls. On 370 random rooms of points
      (2.5–9 m wide, floor 0.8–3.0 m below the cameras, walls seen from below them to 2.5 m
      above, point noise 3–50 mm, up to three boxes), put through the map's voxel cloud, the
      floor was wrong (by over 0.1 m and 7 %) in 32 without the test, a slice of the walls being
      the nearest plane, and in none with it. With the test on the first pass too it was wrong in
      24: a noisy floor does not always stand out itself. A layer thinner than ±2 voxels can hold
      one voxel layer of a wall between two gaps and stand out by that alone. On 110 squares over
      a river that holds up to 40 times their points the floor was right, to about 0.3 m, in 107
      (in 1 before).
    * *What it cannot decide* (a camera height settles all of these):
      * Furniture, when its top is a large plane more than 1.6 m above the floor in the map's
        metres: it is then the nearest plane and the floor is out. That can happen from a scale
        error of 1.6 m over its height: 1.7 × for a worktop of 0.95 m, 1.33 × for a dresser of
        1.2 m, none for a wardrobe over 1.6 m seen from a raised camera (one of eight synthetic
        rooms with the camera at 2.15–2.4 m). Lower tops beside it, found first, put it off: in a
        synthetic room with a table and a worktop the dresser hid the floor from 1.8 ×.
        `ainex-captures`, with a plane 0.96 m above its floor and smaller ones at 1.16 m, loses
        it from 1.7 ×, or from 1.4 × with its walls cut 0.6 m above the camera.
      * Stairs seen from their foot: the treads below the camera are such planes too. On
        synthetic flights the floor was lost from 1.6 ×, with wide treads and 1 m of floor in
        front.
      * A surface within 1.6 m below the ground the cameras stand on (a quay, a terrace, a
        stair's half landing) is taken as the floor, as before, at any scale. When it also hides
        that ground by its points, the ground is not looked for there, and a third surface within
        1.6 m below it is the floor: a square 1.1 m below the camera with 1.4 % of the points, a
        quay at 2.5 m and a river at 3.9 m give the river.
      * A nearer ground hidden by a lower surface's points, when it is so uneven or sloping that
        no layer of it stands out: the three squares above.
      * A ground that holds no large plane (a climbing street) is no candidate, so a level
        surface far below it is the floor. While the images show only the far surface, it is the
        floor, until an update shows a nearer one.
      * Among cameras on several levels only planes below the lowest camera count. A robot on a
        worktop that sees the room floor gets the room floor.
      * A tilted far surface seen alone can read up to 0.5 m nearer than before this rule, and a
        steep downhill street 0.2–0.3 m off.
    * *Not used:* the camera's height above a plane, whose limit would have to hold a person's
      1.7 m apart from a low camera on a balcony; the planes' extent, a long worktop's being a
      balcony's; the cameras standing over the plane, true of a phone held over a table; the
      previous state's floor, which would hold a wrong one and make the estimate depend
      on the order of the updates.

  The planes are those of the whole cloud (without a camera height, also of
  its part more than the step above a plane found, above) holding ≥ 50 % of the best one's points
  counted on the 5000-point sample they are fitted on (`MAP_FLOOR_SHARE`,
  `floor_candidates(sampled=True)`), at their distance below the lowest camera. Each must
  also hold `FLOOR_MIN_SHARE` (2 %) of all the cloud's points, counted on all the points on it
  (map.md §2: one minimum share defines a large plane everywhere, the map level too), for the
  floor estimate and the levelling (`_floor_estimate`, `_level`). Before, a sliver far below the
  floor whose sample inliers reached half the floor's (both capped near the 5000-point sample)
  was the lowest candidate and became `floor_z_m`. **Across updates** (oms/2.5, map.md §6, on
  every map): a commit keeps the base state's `floor_z_m` while the new estimate lies
  within max(0.06 m, 3 × the new `floor_sigma_m`) of it (`AnchoredMap.floor`, the previous one in
  `state.json` `floor_z_m`; `anchored.kept_floor`), so frames on a monocular map no longer
  flip the floor from update to update. `floor_sigma_m` is a robust standard deviation of the
  floor's own points' heights (`anchored.floor_spread`, oms/2.4 P26: 1.4826 × their median
  absolute deviation, over the points within `FLOOR_SPREAD_M` = 0.12 m of the floor's level, the
  tolerance map.md §6 "Floor sigma" leaves to this README, under the robot (within
  `FLOOR_NEAR_M` = 1.0 m, horizontally, of a keyframe camera: walls and counters away from it at the
  floor's level do not count, while the floor's level is chosen on the whole cloud);
  before, the half width at half maximum of their peak as a normal sigma, which a floor
  made of a few bad frames' sheets underestimated), over the points of the frames the floor
  check (above) did not exclude, so the floor band holds the floor's noise and drift; 0.02 m
  (`FLOOR_SIGMA_DEFAULT_M`) with fewer than 200 such points. A state recorded before oms/2.2
  (no `floor_sigma_m`) keeps the earlier rule: of the peaks of the volume's flat points (1 cm
  bins, smoothed over 3) below the lowest camera (by 5 cm) holding ≥ 50 % of the highest, the one
  within 0.10 m of the map's floor, else the lowest, its height the mean of the points within
  3 cm; else the map's floor, else the cameras' heights, else 1 m below the lowest camera;
  and `floor_sigma_m` 0.02 m.
* **Stands** (map.md §6, Where the robot stood is free). The cell under every keyframe camera
  (and the disc of `footprint_radius_m`) is free whatever was seen; so is its blind disc: radius `h / tan(depression)` of the bottom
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
  to such pockets, which the old code reported (e305 14, x3_a 19, ax 71 over 20 states), are
  gone. Region and passage counts over 20 archived states, before → after: e305 44 → 32
  regions, 23 → 11 passages; rev8_wheeled_depth 12 → 11, 6 → 5; rev9_x3_a 122 → 122,
  113 → 66; rev9_ax_a 137 → 147, 190 → 143. On rev9_ax_a the 1.5 m opening at (0.6, −2.9)
  that vanished at v54 (a blob grown on its west jamb plus specks: the 0.47–0.52 m chords left
  free channels beside them) stays a passage: v54 0.91 m between 25.9 and 20.8 m² instead of one
  53.9 m² region; v55–v58 0.30 m, where the grid shows the blob across most of the opening (its
  free width). Passages that flickered for the same reason now persist (rev9_ax_a (−0.42, −7.2)
  from v41, rev9_x3_a (−3.65, −7.67) v17–v23, (−6.54, −6.77) from v22).
* **Door objects' passages.** For each door-labelled object of the state that no chord passes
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
  so `leaves` is not empty; else `opening`. `narrow`: true when
  `width_m < 2 × footprint_radius_m`, false when not, null without `footprint_radius_m`.
  `leaves[]` (largest first), one per such door object, with its `object_id`: the open leaf the
  grid shows nearest the object's centre (within 0.5 m, `LEAF_MATCH_M`) — the occupied cells
  within the gap's width of the jamb line (off it by > 0.15 m), along it within 0.15 m of the
  gap, in a connected piece spanning ≥ 0.3 m — as its rectangle, else the object's box
  footprint; `intrudes` when it reaches between the jambs. An open leaf the grid shows that no
  door object names is no leaf. `leaf` is `leaves[0]` or null.
* **Passage sigmas** (oms/2.20, map.md §6; `navgrid.passage_sigmas`). Each jamb's covariance is
  an own part, independent between the jambs, plus two correlated parts. *Own*, per axis: c² / 12
  (c the answer's `cell_m`, at least the 5 cm the features are computed on) + D² / (2 n) +, when
  no occupied cell within one cell of the jamb was observed (n = 0), one more c² (`JAMB_UNSUPPORTED_CELLS`);
  D² the mean of (depth noise × horizontal distance to the jamb)² over the *observers* within
  6 m of it (`MAX_RANGE_M`; every observer when none is that near), n the largest
  `observations` count of the occupied cells within one cell of it. *Common* (both jambs, fully
  correlated): σ_p², the mean of the observers' committed `sigma_pos_m`² over 3. *Scale*: s² a aᵀ,
  s the map's `scale_sigma_rel` and a the jamb's offset from the map origin (rank one,
  correlated between the jambs). The observers are the state's registered frames whose content is not
  withheld; the depth noise is 5 %. `sigma_jambs_m` is the larger jamb √trace;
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
  object of a map still hints where to look for a passage (above).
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
and changes nothing: no map, camera, job or id registry is written, and its one scratch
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
* **Depth.** The depth image, read with the request's `depth_scale_m`, when it holds a value;
  else the monocular model's on its 640 px grid (`MONO_GRID_SIDE`).
* **Frame of the outputs.** The level camera frame (api.md §7): the camera at the origin, z up along
  the gravity the model sees (GeoCalib, refined by the floor plane), x the camera's heading
  (`anchored.first_camera`, the rule that also fixes a map's frame). `T_level_cam` is that rotation.
  A request with `map` reads the map's camera and labels from its current state, held until the
  answer ends (*Map state*); the `Analysis` body has no `updated_at`.
* **Scale.** `depth` (σ 0.01, `DEPTH_SIGMA_REL`) with a depth image; else
  `camera_height` when the camera gives `height_above_floor_m` and the frame shows a measurable
  floor plane: the depth is scaled by that height over the camera's height above its own floor plane
  (`analysis.height_factor`, the floor check's scale of map.md §2: the scale an update gives the
  same frame's content; σ = `height_sigma_m`, default 0.02 m, over the height); else
  `monocular` (σ 0.65, `MONOCULAR_SIGMA_REL`, oms/2.12). A camera height with no floor plane
  in view cannot scale the frame: it is `monocular`. The map's own scale is not used: an analysis
  has no place in the map, so nothing ties its depth to the map's.
* **Floor.** The frame's own floor: the plane the floor check takes (`anchored.own_floor`, *Which
  plane* above: with real support, the one near the camera's height within the same `floor_band` as
  the scale and the scale check, of the depth's kind and `height_sigma_m`, else the widest
  plausible), the lowest one without a height; without such a plane, the camera's height below it;
  else unknown: no object is grounded on it or dropped as the floor, and every beam of the range
  scan is `unseen`. A floor guessed at a fixed height would show a robot obstacles and free floor
  that no measurement supports.
* **Scale check** (oms/2.8, api.md §7). With the camera's
  `height_above_floor_m`, the response's `scale_check` is measured on the frame's raw depth: the
  depth image's, else the monocular model's own metres, taken before `height_factor` rescales it
  (`analysis.checked`). The floor plane is the floor check's rule, `anchored.own_floor_plane`
  (`own_floor`'s plane and its unit normal: the plane nearest the sent height among the large
  horizontal planes below the camera), so the check and the scale agree on which plane is the
  floor. `floor_inlier_share` is the share of the frame's valid depth pixels (finite and above 0:
  depth edges included, ignored pixels already out) whose distance to that plane (its fitted
  normal, not exactly level) is within `FLOOR_PLANE_TOL_REL` = 2 % of the plane's height, the
  tolerance the plane was fitted with (`anchored.floor_share`). The values are rounded to 4
  decimals. A depth image with no value is none: the source is then `monocular`. It is not
  produced when the sent height is not above the floor (<= 0, ignored as for the scale).
  `floor_tilt_deg` (oms/2.10) is the angle between that plane's normal, in the raw depth, and
  the gravity GeoCalib sees in the image, before that plane refines it, rounded to 3 decimals, null
  without the plane. Only a plane within `FLOOR_TILT_DEG` = 10° of that gravity is a floor plane at
  all, so a depth tilted further shows none. Against the refined up axis the angle would be about 0
  whatever the depth's tilt.
* **A tilted depth.** A monocular depth's floor can lean from the camera's true up axis: on 15
  frames of a humanoid's head camera (2026-11-15; 0.37 m high, 18.7° down) by 2.9–8.1°, median 5.2°,
  against the robot's own up axis. The estimated gravity is refined by that same floor, so the level
  camera frame leans with the depth and the floor stays out of the obstacle band. `floor_tilt_deg`
  shows the lean only together with the gravity estimate's own error.
* **The error of up** is in no sigma (high_level_spec.md §9): one photo's gravity is off by a median
  of 1.6–3.6° per set of example photos and by up to 37° (*The map frame*, above), too far from a
  normal distribution for one sigma to describe it. At 3 m, 3° move a surface by 0.16 m in height.
* **Objects.** The detections are lifted and filtered as a keyframe's
  (`anchored_objects.observe`: exclusive masks, no support fringe, no floor named as an object,
  no opening, nothing nearer than 12 cm, no mask over 40 % of the image), boxed as a sighting is
  (`fit_object_obb`, floor-standing classes grounded on the floor); a box under 3 cm
  (`MIN_OBJECT_M`) and a door that is no leaf are no objects. The detector is asked from
  `request_floor(min_score)` (0.5 from the default threshold up, 0.05 below it), overlaps are
  resolved among everything it returns, and only then are the objects below `min_score`
  dropped: an object never depends on the threshold. The closer look and the label scores of a
  map update (`look_closer`) are not run: one detector call per frame. `sigma_centre_m` and
  `extent_seen` are a map object's with this one sighting (the pose's sigma taken as 0; no support
  plane is looked for, so `z` is `full` only when seen from
  the side). `detected_as` is the one label. `bbox_px` is the bounding box of the object's
  pixels (its `mask`: its exclusive mask, without ignored pixels), in the pixels of the image as
  sent, as `[x_min, y_min, x_max, y_max]` with the maxima exclusive; an object without a pixel
  there is not returned.
* **Ids.** Every detection takes a local id from 1 000 000 in the detections' order
  (score first). Its `color` is the palette colour of its rank (1 000 000 takes id 1's:
  the palette is built id by id), so it stays a pure function of the id.
* **Labels.** Prompts are the default vocabulary, the map's (`map` given)
  and `labels`, equal ones once (`detect.prompts`); with `labels_only` the labels alone,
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
  the 3 × 3 window, and its depth bends at the border (up to 6 % in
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
  in millimetres (metres = value × 0.001, fixed, whatever the request's `depth_scale_m`, with
  which the input is read; a non-finite value is 0, beyond 65.535 m it saturates), at the outputs' scale, on the pixels of the image
  as sent (nearest); a monocular depth is resampled from its grid.
* **Depth sigma** (oms/2.11, output `depth_sigma`). σ(ln z) per pixel of `depth`, `uint16`,
  value × 0.001 (`SIGMA_OUTPUT_UNIT`), 0 where `depth` is 0, on the image as sent:
  hypot(`scale_sigma_rel`, the depth's own relative noise: `MONO_DEPTH_REL` = 0.05,
  `SENSOR_DEPTH_REL` = 0.01).
* **Concurrency.** The request runs in the service's thread pool beside the job worker; its
  inference requests are interactive ones, served before a job's waiting fusion requests
  (inference.md, single worker). The gravity comes with the monocular depth
  (`Backend.infer`), so every analysis asks for it, also beside a depth image.
* **Timings.** `timings.analyse_per_frame` is the analysis stage of each request (the
  `Server-Timing` stage `analyse`), upload and validation aside.
* **Measured** (2026-11-13, M3 Pro, heavy lock held, a scratch service on the resident inference
  server, `examples/ainex-captures` at 640×480 with the camera inline, no depth image: monocular
  depth, gravity and detection): 1.33–1.70 s per frame with objects, masks, points, range scan and
  depth (median 1.4 s; upload and validation 1–2 ms). The first request with a new prompt list took
  3.4 s (labels alone) to 6.5 s (the service's first request, the defaults with three labels): the
  detector embeds a prompt list once and keeps the embeddings of 16 lists
  (`server/models/seg_yoloe.py`), so a client that changes its `labels` on every request pays that
  each time. The C12 target is 3 s under load.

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
  and the camera height picks the right one (`tests/unit/test_relocalize.py`).
* **Grid.** Derivation of a state (volume, features, triangulation): 1.8–2.7 s for 11–23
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
  123-frame tour, keyframes off by σ 3 cm / 1° and one in ten by a further 0.25 m / 6° their sigmas
  do not state, monocular-like depth; 30 held-out frames). Before (the merged locate line): 30/30
  located, p90 position error 8.0 m, 7 poses outside 3 σ with a 3 cm sigma (a twin room 4–8 m away).
  The causes, by ablation: the right room's hypothesis was often missing (only the 6 best keyframes
  were fitted alone), and sigmas covered only a rival of ≥ 0.6 support; AP3P, the joint refinement
  and the sigma floors change nothing measurable (13 wrong rooms of 30 with each removed), contrast
  0.01 against 0.04 gives 13 against 7 wrong rooms, the prebuilt index only latency. After (place
  fits): 30/30 located, 13 in a twin room (no image can tell the rooms apart), 10 of the 13 with
  `ambiguity`. So in a building of repeated rooms a located pose with rivals must not be driven on:
  the client looks from another place, or sends the camera height where the twins differ in height.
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
depth scale): each of the 24 keyframes' image located against the other 23 (points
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

### Monocular scale sigma (oms/2.12, measured 2026-11-13, M3 Pro)

`MONOCULAR_SIGMA_REL` = **0.65**: one sigma of the natural logarithm of the monocular depth's
scale (MoGe-2 ViT-L as the service runs it, given field of view), measured against truth
(scripts and outputs in `~/oh-my-slam-data/experiments/mono-scale/`):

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

### Derived data

What the grid, points and locate read is derived from each state once, in the job, before the
commit takes effect (`Store.preparing` → `Derived.prepare`, from the state's record, its mapper
map and its cameras): the files below, the locate index (built once,
`Derived.index`: no locate builds it) and the answers of the default grid (5 cm, the default
band) and of the objects read. A read never waits for a derivation (high_level_spec.md §8):
derivations hold only their own state's lock. A state's loaded parts, index and read answers per
parameters (`ANSWERS`: 16 keys; the first read computes, concurrent ones wait for it) stay in
memory until the state is deleted: with the next commit, once no read uses it. After a commit, the
worker computes the last two distinct grids (`GRIDS_KEPT`) asked of that map with
parameters of their own, the most recent first (`Derived.published`, `Api.grid_asked`; map.md §6,
Prepared answers): two, so that the operator's console does
not displace the robot's grid. A state that preparation could not
derive (an error) is derived by its first read, and its
index by the worker. Under `states/<id>/derived/`: `volume.npz` (the volume of the state before
plus the new frames' rays), `cloud.npz`
(map frame), `locate.npz` (keyframe points), `meta.json` (floor, objects, door positions),
`objects.json` (the objects read's answer) and
`features/<image sha>.npz`, each keyframe image's SIFT, cloned from state to state;
`birdseye.png` with `birdseye.json` are added on first use.

The volume in memory: one `Volume` of a long street is 145 M voxels, 1.4 GB (2.4 % of them seen).
Reading its layers takes slabs of rows (`navgrid.LAYER_VOXELS`), not arrays of the whole volume;
growing it uses memory mapped apart, given back at once (`navgrid._grown`: the allocator kept the
freed copies of every step); and the volume of the state a job extends is read apart, for
that job only.
The service's peak on 151 frames of a street went from 14.6 to 5.1 GB.

The derivation uses two interfaces only: the state's record (`frames[]` with `name`,
`camera_id`, `internal`,
`T_map_cam`, sigmas, `sha256`; `sim3`; `floor_z_m`) and the backend's `InternalMap`
(`depth`, `image`, `cloud`, `objects` by internal frame name).

### Bird's-eye image

`GET /api/maps/{name}/birdseye.png` draws the map from above (`service.birdseye`,
`mapping.birdseye.render`): an orthographic view along +z, image right map +x, image up map +y,
1 cm per pixel or the smallest 1-2-5 step that keeps the drawn extent within 2000 px, with a
24 px margin; the fused cloud (each pixel the highest point, the ceiling or roof above
the keyframe cameras left out), every confirmed or moved object of its objects read (not the
struck ones) as its footprint outlined in its display `color` with its id. No camera is drawn
(oms/2.25), and the extent is that of the cloud and the footprints (oms/2.26).
`GET /api/maps/{name}/birdseye` [`Birdseye`] gives `width`, `height` and `pixel_to_map`, which
maps a pixel's centre, by its column and row indices `(u, v)`, to map `(x, y) = A (u, v, 1)`. The
PNG's text metadata records the same `map`, `updated_at`, `pixel_to_map` and its inverse
`map_to_pixel`, the map's `scale_source` and `scale_sigma_rel` (a JSON number or `null`; C2:
every metric output carries its scale), plus `Description`, `metres_per_pixel`
and a `legend`. Both are drawn once per state and kept (`derived/birdseye.png`, `birdseye.json`);
files kept from an earlier drawing (`service.birdseye.DRAWING`) are drawn again.

### Operator console (O11)

Specified in `specs/ui.md` and `specs/api.md` §10, and served: `capabilities` lists `O11`;
`/ui/` answers the console's files (`service/ui/`, served by `service/console.py`; `GET /` and
`GET /ui` redirect there with 307), and `GET /api/maps` and `GET /api/jobs` are served. The
console is plain ES modules (`service/ui/js/*.mjs`, served as `text/javascript`), its texts in `service/ui/texts.json`; its logic is tested by Node's
runner (`tests/ui/*.test.mjs`, started by `tests/unit/test_service_console.py`, skipped without
`node`). What the spec defers to this file, decided for the implementation:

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
  | Input image's camera (ui.md §13) | `#00ff00` | its frustum in edges only |
  | Last cameras (ui.md §14) | `#22d3ee` (9.0:1) | their frustums filled, translucent, and drawn under the input images' |
  | Weak scale in the status bar | `#ffb020` (8.9:1) | the word "weak" |
  | Control borders, legend mark edges | `#6b7382` (3.4:1; 3.0:1 on panels `#252932`) | |

  Every mark over a base layer has a 1 px `#1d2027` edge. The two colour scales (`height_m`,
  `observations`) interpolate in sRGB between `#440154`, `#3b528b`, `#21918c`, `#5ec962` and
  `#fde725`, low to high; a drop cell in the height layer is the drop colour with the state
  layer's cross hatch (`geom.mjs` `dropTexel`), so it is told apart from the scale's violet low
  end by more than hue.
* **Polls** (ui.md §9). Every poll goes through one `PollSet` (`load.mjs`), which keeps each
  read's last start and period by name across a stop: a part closed and opened again (the jobs
  view left and entered) still sends its read at most once every 2 s. A watched job (ui.md §7 *Active jobs*) stops being polled only when its last body
  holds a terminal state or a read answers `job_not_found`; any other failed read keeps it
  polled with the back-off, and its panel shows the error above the last answer
  (`fields.mjs` `jobEnded`). At most five reads are polled at once (`LIGHT_POLLS`): the watched
  jobs share the places the other reads leave (`main.mjs` `readJob`: the one read longest ago
  first, none again within 2 s, whatever is selected meanwhile; the back-off is the job's own,
  whichever place reads it, so a job that fails slows no other).
* **Feedback** (ui.md §10). A read's in-progress state is set in the task that sends it and
  drawn at the next animation frame; a failed read shows its code and message in its part: the
  map list beside the map picker, health in the status bar and the service view, the job list
  above the list last read.
* **Constants the spec fixes** (ui.md), listed here for reference: poll period 2 s, back-off
  to 30 s, heavy reads again at most every 5 s and points every 30 s, 4 requests in flight, the
  overview `voxel_m` L / 250 within 0.01–0.10 m, the closer look a 1 m cube at 0.01 m, the
  weak-scale bound 0.10, and the file budget 2 MiB.
* **3-D drawing.** Hand-written WebGL 2 (`service/ui/js/view3d.mjs`, `mat.mjs`): nothing is
  vendored, so `service/ui/vendor/` does not exist and `THIRD_PARTY_LICENSES.md` lists nothing for
  the console. Points are drawn 3 px wide (1-8 px, a control of the view). Objects are boxes in
  their display colour: a struck one's edges dotted (0.02 m every 0.07 m), a moved one with a
  dashed arrow (0.10 m every 0.15 m, a 0.1 m head) from `moved_from_m` to `centre_m`, their labels
  ending "(struck)" or "(moved)", each in the 3-D legend (`geom.mjs` `dashes3d`, `movedArrow3d`).
  Both points reads, the overview and the closer look, are sent again after a commit, at most every
  30 s (`reads.mjs` `MapReads.want`); until the new answer they show the earlier one, marked stale.
  The overview's box is the summary's `bounds_m`, so its read waits for the summary read after the
  commit: a commit that changes the bounds makes one read, not two.
* **Grid layers.** A grid layer is drawn unsmoothed as a texture of K × K pixels per cell, K 4
  up to 250 000 cells, 3 up to 1.5 million, else 2 (`geom.mjs` `layerScale`), so the state
  layer's dots, hatch and cross show at every grid size (`stateTexel`).
* **Raw body and later minors** (ui.md §3). Every panel has a *Raw body*: the JSON it was drawn
  from, `schema` included (a detail panel: its record, then the whole body), written only when
  opened; only the base64 `data` of a binary array (api.schema.json `Binary`) over 400 characters
  is shortened, to its first 64 and its full length (`fields.mjs` `rawText`), and only the
  `T_map_cam` of a job's `inputs[]` is left out, with a line saying so, but for the input images'
  own and, in the last cameras' panel, those of that update (`withoutPoses`); no other value (a
  message, a name, a label) is ever shortened. The plan and 3-D views list their other bodies (map
  summary, grid header, bird's-eye metadata, points reads), each with every field, its `updated_at`
  and, while a later commit is known and its own answer has not come, "(stale)" there and a stale
  note inside; the camera panel, drawn from the summary, likewise. Fields the console does not know
  are rows or table columns of their own, by name, in italics, with their raw value (a string as it
  is, anything else as its JSON: never rounded or given a unit by the name's suffix, `fields.mjs`
  `rawValue`). A body's own top-level fields are kept likewise in the panel drawn from its lists:
  the objects (objects body), the jobs view, the service view for the map list, and each map's line
  of the map picker for its entry (`panels.mjs` `unknownFields`, `main.mjs` `entryExtra`). A field
  removed from a body removes its row or column, and a part that still cannot be drawn says so in
  that part while the rest of the page works. In the two views a removed list (a grid's `passages`,
  `frontiers` or `regions`, `surfaces`) is read as empty, and a record that lacks a field it needs
  is left out of the drawing and of the picks, the rest drawn and pickable; a summary without
  `bounds_m` fits the plan view to a 10 m square, has no 3-D floor squares and no overview points
  read; an object without `color` is drawn in white (`fields.mjs` `listOf`, `boundsOf`, `colourOf`;
  `view3d.mjs` `lineArrays`).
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
  contrasts of ui.md §10, and a stale `updated_at` in the status bar is italic and dash-underlined.
  A disabled control keeps its `#6b7382` border, dashed.
* **Job list.** Reading it deletes no job: a job past its keep time is left out of the list
  until the next submit removes it.
* **Uncertainty beside its estimate** (ui.md §3-§6). A panel writes `centre_m ± sigma_centre_m`,
  `floor_z_m ± floor_sigma_m`, `height_above_floor_m ± height_sigma_m` and
  `scale_source ± scale_sigma_rel` (`fields.mjs` `SIGMA_OF`); a located camera's position and height
  carry `± sigma_pos_m` and its heading, pitch and roll `± sigma_rot_deg`. The status bar's floor
  height carries the default grid's `floor_sigma_m` once that grid is read (the summary has none).
* **Camera frustums** (ui.md §15), in both views: 0.25 m deep. Their lines are solid, dashed when
  stale; in 3-D the dash is 0.03 m with a gap of 0.02 m. A selected one has a second image
  rectangle, 1.3 times as far from the apex, in the selection's colour. The nominal lens is 4:3 with
  a horizontal field of view of 60°. Lines are 1.5 px wide in the plan and 2 px in 3-D, on a dark
  edge. A last camera is filled to 25 % in the plan and, since several faces lie behind each other,
  10 % a face in 3-D; what something hides in 3-D is drawn at 40 % of its opacity. A click selects a
  frustum inside its outline or up to 3 px beside it.
* **Last cameras** (ui.md §14). `last_camera.mjs` holds the logic: the images of the map's last
  update, of which each camera's newest placed one is drawn, are found in the map's job list and
  that one job, whose `updated_at` is its commit's; the service has no read for them, and one field,
  the input's `camera_id`. An update by a camera new to the map is drawn once a summary as new as
  its commit gives the lens (or cannot be read); until then it counts as being read.
  `last_switch.mjs` is the switch of both views, on by default; off, neither read is sent for them.
* **Changing maps and locating images** (ui.md §12, §13). `images.mjs` (headers, cameras),
  `compose.mjs` (checks, request, split, following) and `located.mjs` (the located cameras, then
  their job) hold the logic; `image_form.mjs` (what both forms share), `update_form.mjs`,
  `locate_form.mjs` and `dialogs.mjs` the dialogs, native
  `<dialog>` elements; `api.mjs` `send` refuses any request that is not one of `paths.mjs`
  `WRITES`. It uses XMLHttpRequest, the only browser interface that reports upload progress.
  * The service's one limit on an update's size is `app.UPLOAD_CAP_BYTES` (512 MiB a request) and
    the free disk (3 times the upload); it limits no frame count. The console splits an update, and
    refuses a locate, at the cap less 1 MiB, and counts 2 KiB an image for its JSON and headers. Polls stop while the page is hidden, so a split set waits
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
  apart and turning, committed in one update through the backend double (at least 500 kept), with
  24 objects; from the navigation's start (the page's `performance.now()`) to the plan view
  drawn with all its objects takes at most 3 s. The backend double places the frames at poses of
  its own while that map is built: their random textures share no feature. Last run on 2026-12-28
  on the serving machine, on the
  console and tests of oms/3.4, each camera of the last update drawn at its newest placed image only (with Playwright in an environment of its own, the project's venv
  untouched): all 18 tests pass. In the run of 2026-12-20 the first view of that map came about 0.1 s after the navigation's start
  on the loopback.
* **Why the console is specified as it is.** The reasons behind the requirements of ui.md and
  api.md §10 (the requirements themselves are stated there; this table only records why):

  | # | Decision | Reason |
  | --- | --- | --- |
  | D1 | The operator is a second audience, not a second client. The console is one more consumer of the public API. | The operator then checks exactly what the skill's scripts read, and the scope test stays one question: which contract row needs it. |
  | D2 | The console creates, updates and deletes maps and cancels jobs, on an explicit action only. | The operator has to tend maps without a command line (the console was read-only in oms/2.20's first form). The skill stores positions and object ids, so a write behind its back can break what it holds: hence the confirmations and the warning of active jobs. The service has no authentication, so the console opens nothing the API did not. |
  | D3 | The map list is back, as a read (`GET /api/maps`). | A page cannot choose a map it cannot list. It was removed because the skill never called it; the skill still does not need it. |
  | D4 | A job list. | A rejected job commits nothing, so no other read tells of it; it is the first thing an operator looks for. |
  | D5 | The only camera poses shown are those of the images the operator gives and of the images of the map's last update; of the latter, one frustum per camera is drawn, at its newest placed image. | The operator asks where those images stand, and where the cameras are now. A robot that turns on the spot sends several images of each camera in one update: a frustum for each shows every view of the turn, not where its cameras are. An answer gives a camera pose only for an image of its own request (high_level_spec.md §5), so the second are read from that update's own job, and go away with it: no read is added for them. One field is, the input's `camera_id`: a map can hold several cameras, and the job did not say which took an image; the console needs that to find each camera's newest image and its lens. |
  | D6 | Same service, same port, under `/ui/`; the API stays under `/api/`. | One entry point and one address to give a person. No second process to start, and no cross-origin rule to open. |
  | D7 | Static files, no build step, nothing fetched from outside, vendored code only. | The robot's LAN may be offline, and the repository has no JavaScript toolchain to maintain. |
  | D8 | No new bird's-eye option. The overlays lie on what the image already draws. | The removed layers option stays removed; the coincidence is itself a check of `pixel_to_map`. |
  | D9 | The 3-D view uses the existing points read with a coarse voxel, and a 1 m box for a closer look. | There is no whole-map cloud read and none is added: the cap bounds the service's work and the page's memory. |
  | D10 | Polling at 2 s, heavy reads one at a time and kept until the next commit, no `wait_s`, no model work by viewing. | The robot's client comes first (C12). A held request occupies the service for up to 30 s per page; a state that has not changed needs reading once. |
  | D11 | The scripts are tested by Node's built-in runner with no package, plus optional browser tests; no coverage threshold for them. | The coordinate arithmetic is where such a page goes wrong, and it is testable without a browser. Node 20, on the serving machine, has no coverage threshold flag, and a package manager is excluded by D7. |
  | D12 | The console shows unknown fields raw and tolerates missing ones; pruning follows the skill alone. | The console must not freeze the API: a field no skill script reads can still be removed. |

### Expected durations

`/api/health → timings` defaults before any measurement (`service.timings.DEFAULTS`, seconds,
measured 2026-11-10 on the M3 Pro at 640x480; `examples/ainex-captures` by MapAnything, objects
fused): registration
0.6 per frame (a placeholder until a job measures it), MapAnything's 1.9, checks 0.02 per frame, job overhead
0.4; fusion 8.5 per frame (the client measured 5.8–11.2 s); commit and derivation 0.01 per keyframe
of the committed map; locate 2.0 per frame and grid read 0.5 (the
targets: measured values replace them as soon as the service has run them); frame analysis 1.5
per frame (measured 1.3–1.7 s, *Frame analysis*); objects read 0.1 is a placeholder until its
group measures it. Each kind
keeps its last 50 measurements in `<data>/oms/timings.json`; a job records its frames' mean.
A prediction adds up a job's phases, each measured as run (`Timings.predict_phases`):
`job_overhead` (per job: clone, save, commit) + `checks_per_frame` × frames sent +
`registration_per_frame` × frames the checks keep +
`registration_multiview_per_frame` × frames the geometric engine leaves to the multi-view engine +
`fusion_per_frame` × frames kept (measured as the engine's fusion plus the objects and the save
over them) + `commit_per_keyframe` × keyframes of the committed map (the
commit and its derivation grow with the map). `job_overhead` is what a job costs beyond those.
`eta_s` = the remaining predicted time of the jobs ahead + the job's own (every frame counted as
kept, the map's keyframes when it was queued); a dry run's `predicted_s` uses its own predicted
checks and statuses (`registration` = overhead + checks + registration, `fusion` = fusion,
commit and derivation). The reads' timings (`grid_read`, `objects_read`) are the whole read as
the client waits for it, its body serialised, a first read of a state included.

## Maps

### Folder layout

A map is `<data>/oms/maps/<name>/` and the state it names, `<data>/oms/states/<id>/` (*Map state*).
The state's `mapper/` is the engine's own folder:

| Path | Contents |
|---|---|
| `state.json` | The keyframes (pose, sigmas, reason, depth scales), the map's monocular scale, and the floor. |
| `kf/<id>.jpg`, `kf/<id>.depth.npy`, `kf/<id>.ignore.png`, `kf/<id>.npz` | Per keyframe: its canonical image, depth grid, ignored pixels and features. |
| `cloud.npz` | The map cloud. |
| `objects.json` | Object state (evidence, votes, ids). |
| `stored_pairs.json` | The measured pairs of stored keyframes. |

An update works on a clone (APFS `cp -c`, else a plain copy) that the commit renames into the new state, so an update killed
before its commit leaves the map untouched, and readers never lock. Keyframe files are immutable
once written.

## How the mapping works

### Inference server

`src/oh_my_slam/server` is a FastAPI app on a Unix socket, `~/Library/Caches/oh-my-slam/srv.sock`
(mode 0600). It falls back to a short `/tmp` path if the socket path is too long. `/health`
answers immediately, even while the models load. It serves these models:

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
memory or the memory in use stays at 90 % of the cap or more: requests are still accepted, and `GET /api/health` names the restart. A request the device runs out of memory for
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
torch lives only in the server process.

### External multi-view engines (`OH_MY_SLAM_NONE_ENGINE`)

A network in the place of MapAnything (*Geometric registration*). An engine is a manifest
(`core/engines/<name>.json`) and a runner (`server/runners/run_<name>.py`); its code and weights are
not in this repository:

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
  one is missing or another, MapAnything answers instead, and it says so in its log and in the detail
  of `multiview` in its `/health`.
* *Its process.* Each call is an offline process of the engine's own environment
  (`server/runners/launch.py`), started, awaited and reaped by the inference server on a thread
  beside the GPU worker (`CpuFinish`): the device's memory goes back when it ends, interactive
  requests are served meanwhile, and Metal's one-thread rule holds within each process. MapAnything
  is never loaded at the start: the first request that needs it loads it, with an external engine
  or without, and it is freed before an engine runs. One call at a time. The process ends after `timeout_s` (loading
  included), and on a job's cancel, the server's stop or the service's: each looks at least twice a
  second, also while the call still waits for the device thread, a CPU thread, the process before
  it or a busy server. A process that cannot be started or read (its environment removed or
  replaced since the server verified it) is a failed call, so MapAnything takes over; an image
  that does not exist stays the request's error.
* *Loading LoopMap* (`run_loopmap.load`). With its own `from_checkpoint` loading takes 16-19 s of
  every call: on the CPU of the serving machine 7.6 s to draw random weights and 6.1 s to copy the
  checkpoint over them. The runner draws none and gives the model the file's own tensors, mapped: 0.1 s for
  both. Every weight and buffer is the same bit for bit. Importing torch (1.6 s) and moving the
  weights to the device stay.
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
  anchors, then the new frames in canonical order, no
  poses given. Each call is aligned on its anchors by one similarity and scaled by the
  anchors' stored depth; the calls overlap through the frames registered before. The
  engine's metres and focal lengths place nothing: its depth is lifted with the camera's own
  intrinsics, `scale_source` and `scale_sigma_rel` come from where they came before, and the same
  depth agreement, `too_close` and map-consistency checks decide on every frame.
  The anchors are the views with the most verified image matches (epipolar inliers) with the new
  frames among the 60 most recent, taken one by one for what each adds (`Registration._linked`);
  once no view adds any, the views that match the ones taken, so that a call always has a
  baseline to be scaled on; thumbnails choose only where nothing matches. Thumbnails alone chose
  five views of other places for the second call of a 151-photo street. The engine places a view
  that shares no content with the others anywhere, and the similarity onto the map bent with it:
  anchor residuals up to 1.8 in map units, the call's first photo 2.1 units behind the one before
  it, three photos rejected `no_overlap`. With linked anchors all 50 photos of that job register.
  Measured once per pair and job, 25 ms a pair on six threads.
* *Fusion range* (`anchored.fusion_range_m`). One view's monocular depth counts from 0.05 to
  6 m. The same 6 m cut on a multi-view engine's depth left out 69 % of the
  wall pixels of that street (over 95 % in the photos of a facade 12 m away), although such depth
  does not get worse with range: two views of one surface differ by a median of 0.8-2.1 % in every
  bin from 0-3 m to 50-200 m. 6 m is also no fixed distance in a map whose scale is known to 65 %.
  So a keyframe placed by such an engine (`Keyframe.multi_view`, stored with it) is fused to 2.5
  times its median depth, at least 6 m and at most 30 m: the limit follows the scene, not the
  scale. The
  occupancy grid keeps its own range (`tests/unit/test_fusion_range.py`). Past the depth where
  every second pixel of its grid would lie more than `SPARSE_VOXELS` = 4 voxels apart, every pixel
  is fused: a facade 20 m away fell into dots. The same holds along the one image axis on which a
  surface seen aslant runs away from the camera (`anchored._lattice`): 9 of 10 loose points of
  `examples/camera` were the walls, floor and ceiling of a hallway seen through a door, real
  surfaces sampled too thinly. Nothing is removed for being loose.
* *The sky, and what stands right before the lens* (`prior_first.no_surface`). A multi-view engine gives every pixel a depth, the
  sky's too, and sheets of it stood above the roofs. The monocular depth model says where it sees
  no surface; those pixels lose their depth, one inference per placed photo (about 0.5-0.7 s,
  once per job). On 151 photos of a street its mask follows roofs, trees and white houses against
  the sky; on 49 indoor photos, white walls and windows included, it is empty. The same depth, at
  the scale of the median pixel, also shows what the engine cannot place because no other view
  shares it: a post 20 cm before the lens, painted on the wall behind in seven photos of
  `examples/camera`. A pixel it puts more than `IN_FRONT` = 3 times nearer than the engine loses
  its depth: up to 38 % of those photos, 0.4 % of the street's pixels, none of the office's.
  Four more photos of that post misread it in both depths and painted dark panels on a wardrobe
  and a wall. The photos of a job are therefore judged together (`prior_first.shared_front`): the
  thing as one photo measured it is projected into the others and taken out where it is again
  more than 3 times nearer than their depth and looks the same (`FRONT_COLOUR` = 25 levels per
  channel), from the inside of a recognised region only and in pieces at least `FRONT_PX` = 15
  pixels wide. Colour alone is weak evidence on white things: with the lens rectified, the
  model took wardrobe and wall beside the post for the post, and strips up to 1.4 m high were cut
  out of the clean wardrobe in eight photos from that place, so nothing filled them again (with
  the lens as it is sent, thinner ones out of the white wall). A
  photo's surface therefore stays where the other photos speak for it (`prior_first._votes`):
  those that see the place past the thing and measure the surface there (within `FRONT_AGREE` =
  10 %) in the same colour, against those that recognise the thing there themselves. The same
  test holds for the photo the evidence comes from, without the vote of the one being judged,
  which may have the thing painted on that surface. Several photos that misread the post speak for
  each other, which left dark notches in it: what looks like the thing right beside a taken piece,
  in that piece's colour, goes with it (`FRONT_BESIDE`). The post still goes and the wardrobe stays;
  no pixel of the street, the office or `examples/ainex-captures` is taken by this rule.
  *Accepted cases*: a thing that no photo of the job recognises is still painted; a surface like
  the thing that no other photo sees may still be taken for it; and where most of the photos that
  see a place misread the thing there alike, it stays painted (a lost wall is the worse error).
* *Views of one surface* (`anchored.AnchoredMap._carve`, `_held_surface`; map.md §3 "What a later
  observation does"). A multi-view engine's depth is compared with the cloud at 2 % of its
  distance (`MULTI_VIEW_DEPTH_REL`, the measured spread between its views) plus the depth its
  surface spans over `SLOPE_PX` = 5 pixels, and three times the position error of its solve
  against the map (`Placement.solve_m`: how far the call's stored views land from where the map
  has them, and what a standpoint or a camera height moved the photo since). It is not the
  reported position sigma, which holds the least noise a pose may report (0.15 m) and the sigma to
  the map's origin, which grows to metres along a walk and is shared by neighbouring views; 0 where the call has one stored view, whose solve
  the photo shares. A photo another engine placed since counts its own sigma. The depth also shows
  free space beyond the range it is fused to, so that what crossed an empty street goes. Where
  two views put one surface more than 3 voxels apart within that tolerance, the one much closer
  to it (`CLOSER_VIEW` = 0.7 of the other's distance over the cosine of its viewing angle) keeps
  it. From 30 m, almost edge-on, a facade reads a fifth too far: that is the depth's error at such
  an angle. So where a view sees its surface at least 60° off its normal (`ASLANT_REACH` = 2, one
  over the cosine), it does not cut what a much closer view measured at most that error in front:
  `FAR_OVER_REL` = 20 % of its distance from `FAR_OVER_M` = 30 m on, and from closer in proportion
  to the distance (8 % at 12 m, 4 % at 6 m, where the tolerance above is the wider), as a
  triangulated depth's noise grows. The 20 % is measured at 30 m only; the 60° and the
  proportion are set, not measured. A
  wall seen less aslant has the tolerance above at any distance. Whatever it sees through by more goes,
  however close the earlier view was: an object seen from 2 m that is gone in a photo from 4 m
  is removed and the wall behind it filled. *Accepted case*: a thing gone from right before a
  wall that the later photo sees that much aslant from far off, within that share, stays
  until a photo from closer or more in front sees its place. *Accepted case*: two views from like distances that disagree leave two layers:
  2-6 cm on a fridge two metres away, all of it one depth factor per photo. *Tried and dropped*:
  preferring the view whose depth error moves the surface least off its own plane (a wall seen
  aslant). It thinned a second layer before a facade, but left holes in the storey around two
  balconies in the photos that face it; so that second layer stays. On a blank
  patch of the photo (at most `BLANK_RANGE` = 8 grey levels over `BLANK_PX` = 9 pixels) nothing
  tells the depth, and the tolerance is too narrow: a white window pane stood twice, 12 % apart.
  A surface of the patch's colour (`BLANK_COLOUR`) up to `BLANK_REL` = 20 % behind it is the same
  one, and the later view has it. *Accepted case*: a blank thing put up close before a wall of its
  own colour removes the wall behind it from the cloud.
  A single image's depth that agrees with a surface the cloud already holds within the
  tolerance, but lies more than 1.5 voxels off it, is not drawn again: its scale differs by
  several percent from photo to photo (none is measured without a
  baseline), and one kitchen wall stood at six distances. The first photo's position of it stays;
  the steps where one photo's coverage ends remain (`tests/unit/test_fusion_views.py`).
* *Up* (`anchored.AnchoredMap._level`; map.md §1, "+z is up"). The first camera's gravity alone is
  up to 6° off, and the largest plane below the cameras may be a climbing street, a sill or a desk:
  turning onto it tilted a street by 3.8° and an office by 4.9°. The first job now takes the
  geometric median of every photo's gravity in the map frame, and the floor plane refines it only
  within three sigma of it (`GRAVITY_SIGMA_DEG` = 2° over the root of the number of photos; for a
  single photo within `FLOOR_TILT_DEG`, as before), and only when `LEVEL_FITS` = 8 samples of its
  points give it the same tilt within one sigma: a real floor repeats within 0.01-0.3°, the things
  on the desk of `examples/office_sequence` within 4°, and 0.6 % more points tipped that map by
  2.7°. A stored map is never turned.
* *Grids.* Every multi-view depth grid covers the whole image and carries the camera's own
  intrinsics resized to it, LoopMap's and MapAnything's alike (`multiview_mapanything
  .on_full_image`). MapAnything predicts a focal length of its own even when given one (756 px for
  a camera of 1392 on `examples/camera`); its grids kept it, so a reader that projects a pixel onto
  the grid (`sample_depth`, the anchors' depth) took the depth of another one.
  MapAnything places fewer frames since, and places them better: the rendered house
  28 of 57 (41 before), median error 0.08 m (0.25), largest 0.23 m (0.55), but 353 dangerous free
  cells (198); `examples/camera` 3 of 36 (16; the job is rejected either way); `ainex` 69 of 79
  (69). The frame of `examples/camera` that it had put 0.78 m off is rejected.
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
  | street, 60° stated | - | - | - | no warning; 151 of 151 placed (98 before *Fusion range*, linked anchors and *Two readings of a plane*) |
  | office | 2556 | 2766 (+8.3 %) | 8 | warns in 1 of 3 jobs; 13 of 13 placed |
  | rendered house (true fx) | - | - | - | no warning, in four orders of the photos |

  The office is at the bound: its calibration is the EXIF focal length, and its other jobs have
  under 8 views.
* *Sigma floors* (map.md §2 step 7; `register_ma.SigmaFloors`, `FLOORS` by engine). LoopMap keeps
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
  engine. Send a camera height, with the floor in view, where metres matter.
* *Failure.* Out of memory halves the new frames of a call, down to 4. After that, or when the
  engine is missing, not the pinned one, or fails, MapAnything takes the job's frames left; never
  after a cancel or a stop, and a rejected frame is an answer, not a failure. It is never silent: a
  warning in the service's log, `timings_s` of the job (`multiview_<engine>`, the seconds of every
  call by engine, failed ones and retries included: `multiview_mapanything` appears when it took
  over) and the `method` of the frame in the stored state.
* *Known limits, maps placed by LoopMap.* Do not drive on such a map alone. On the rendered
  house 3.7 % of the obstacle cells are called free (1.5 % with a camera height; the target is
  1 %), and 0.85 m² of them lie over 10 cm from any blocked cell (MapAnything 0.46 m², which
  also blocks 5-7 m² where nothing stands). True depth and true poses give 0.89 m², so most of
  it is the grid's reading of furniture seen from one side, not the engine. The view through a
  window is drawn on the pane: on the office photos the median reprojection error is 29.7 px
  against MapAnything's 12.3. No capture of a robot's own rooms with measured ground truth exists
  yet: real photos have shown consistency, not accuracy.

### Ownership

import-linter contracts in `pyproject.toml` and `tests/unit/test_ownership.py` enforce it:

* `service` owns the HTTP layer (`server.sh`): routes, validation, jobs, the maps' states, anchoring and
  per-input status. Nothing imports it; it reaches the models only through the mapping,
  reconstruction and segmentation APIs, and the inference server through its client and lock.
* `mapping` owns registration, fusion, objects, the engine's store, the bird's-eye renderer and what a
  frame analysis computes of one frame (`mapping.analysis`: its objects, points, range scan
  and monocular scale; `service.analyse` decodes the request and builds the body). It reaches
  the inference server only through `reconstruction` and `segmentation`. The update's standpoint
  registration and rotation hard limit (`mapping.standpoint`: `stored_views`, `standpoints`,
  `join_standpoint`, `rotation_check`) and its object fusion
  (`mapping.anchored_objects.fuse_objects`) live here; `service.prior_first` only calls them
  with the job's frames, files and inference futures. The dry run's predictions are still orchestrated in `service`.
* `segmentation` owns detection, exclusive masks, lifting, box fitting and colour assignment
  (`segmentation/colors.py`). It writes no PLY.
* `reconstruction` owns depth, intrinsics, gravity, point generation
  (`reconstruction/pointcloud.py`), the multi-view calls. It never imports segmentation or mapping:
  labels and colours reach it as data.
* `server` (the inference server process) owns the models and nothing else; torch lives only
  there.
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

The evaluators are client-side tools outside the package (`specs/evaluation.md`); the service never
imports them, and the package's coverage rule does not cover them (their offline tests are
`tests/replay_eval/`). Both read their thresholds from `examples/targets.json`, keyed by the metric
ids of evaluation.md, and share `tools/replay_eval/rpl_api.py` (client, timing), `rpl_validate.py`
(schema), `rpl_targets.py` (thresholds, baseline comparison) and `rpl_keyframes.py` (evaluation.md
*Camera poses*: of the images sent, from each job's own `inputs[]`, which hold for every later
state; `frame.shift`, from at least 5 images located just before and
just after an update). `reads.atomic` (`rpl_reads.py`) repeats each kind of read of the map from the
sending of an update until after its commit; an answer counts when its `updated_at` is one the map
is known to have had, no older than any answer received before, and its body that of every other
answer with the same `updated_at`. Both evaluators also check that `updated_at` rises with each
commit and with nothing else.

* `tools/replay_eval/replay_eval.py` replays recorded episodes against the simulator truth
  (`tools/replay_eval/README.md`).
* `grid.drops` (oms/2.9) is measured by the replay on episodes whose robot stands on a worktop
  whose hello block gives its extent (`worktop.bounds`); the reference run reports it
  `not_measured` (`tools/replay_eval/README.md`). `analysis.label_match` is measured by the
  replay only: keyframes are analysed with the truth labels of the objects in view.
* **Targets of oms/4.0.** Without poses in the requests, and without the depth images of updates and
  locates, these metrics are removed or restated.
  * *Removed*, since what they measured does not exist: `scale.error_metric` (≤ 0.03; maps scaled by
    `metric` priors, with the replay run that sent such priors): no other metric takes that threshold
    over, since maps are no longer scaled by depth images either, and the best scale target left is
    `scale.error_camera_height`, ≤ 0.10;
    `grid.unconfirmed_occupancy` (0; the content of frames kept at a prior) and
    `update.sigma_containment_kept` (information; the sigmas of those frames).
  * *Restated, threshold kept*: `gate.warping_rejected` (1.0) and `gate.others_accepted` (0.9): an
    update warps by the poses its job answers, not by the priors sent, and is rejected by
    `accept_if` or by a hard limit. `max_displacement_m` / `_deg` no longer detect a wrong
    placement: they compare a pose with the frame's own images, not with the robot's odometry.
    `max_residual_m` and `max_gauge_shift_m` read about 0. What is left to reject a warping update
    is `rotation_inconsistent` and `max_rejected_share`; nothing detects a slip that keeps the
    rotations right, nor a whole sequence placed through a repeating texture. So 1.0 may not be met,
    and C6 is open to that extent.
  * *Restated, threshold kept*: `analysis.range_scan_error` and `analysis.label_match`, placed
    through `T_level_cam` and the truth pose, so they measure the analysis's own levelling too;
    `grid.floor_height` and `scale.error_by_direction`, whose floor is the first camera's where a
    camera height fixed z = 0, never a prior's; `jobs.eta_accuracy`, without its clause on dry runs
    without priors: every dry run is one.
  * *Not measured on every episode any more*: a metric that compares the map with the truth uses a
    transform fitted on the answered poses, once the registered cameras span 0.5 m
    (evaluation.md). An episode that never spans it (one image, only turns on the spot) no longer
    measures them; before, the known start frame aligned such an episode.
  * *Missed by the measurements on record*, threshold kept, until a new measurement shows otherwise:
    * C3: `fusion.time_per_frame` (≤ 3.0 s): the client measured 5.8–11.2 s for a frame without a
      depth image (*Expected durations*), and now every frame is one.
    * C3: `update.readable_latency` (≤ 2.0 s): with `O3-jobs` the one commit follows that fusion.
    * C8: `locate.median_pos_error` (≤ max(2 cm, 1 % of the scene depth)): the median monocular
      position error is 0.08–0.22 m (*Calibrated sigmas*).
    * C8: `locate.sigma_right_median` (< 0.10 m): every located pose carries the noise floor of
      0.15 m (*Calibrated sigmas*).
  * *At risk, threshold kept*, since a map's depth is now always estimated from the images (noise
    about 5 % of the distance, 1 % with a depth image), and its metres come from a camera height or
    the monocular model:
    * C1: a placement through a repeating texture commits when its rotations agree with each other
      (*Known limitations*): `update.sigma_containment`, `frame.shift`.
    * C2: `scale.error_by_direction` (≤ 0.10); an episode without a camera height and the floor in
      view is `monocular` (σ 0.65). `scale.error_camera_height` (≤ 0.10) on a map scaled only by a
      camera whose height sigma is near 9 % (0.338 ± 0.03 m): the error of that height alone passes
      10 % about one time in four.
    * C4: `inputs.reason_agreement` (≥ 0.8). The distance behind `too_close` is estimated, and
      before a frame is placed only a *suspicious* one's (*Per-input status*): a textured frame that
      is too close and that nothing places is reported `no_overlap`. On a `monocular` map the
      distance is as far off as the scale (σ 0.65).
    * C4, C8: the lower bound 0.3 of `update.sigma_tightness_bound` and
      `locate.sigma_tightness_bound`, against floors of 0.15 m and 2.1°.
    * C7, which has no metric of its own: a dry run does not ask the multi-view engine, so the
      prediction for each frame that only this engine can place is uncertain
      (`prediction_uncertain`), and more frames are such.
    * C8: `locate.recall` and `locate.ambiguity_flagged`; more answers are ambiguous: on a
      turn in place in a tiled room 13 of 17 located frames were.
      `locate.sigma_containment` (≥ 0.99): without the frame's own depth to contradict it, nothing
      refuses a wrong place whose image matches agree with each other (a repeating texture); it is
      answered `located`, with a sigma of about 0.15 m.
    * C9: `grid.floor_height` (≤ 0.02 m), `grid.floor_observed` (≥ 0.9; 0.60 on the wheeled-base
      bench, *O5 and O6 measured*), `grid.floor_plan_agreement`, `grid.band_occupied`,
      `grid.floor_false_obstacles`, `grid.drops`, `grid.camera_cells_free`,
      `passages.door_recall`, `passages.geometry`.
    * C10: `objects.support_height` (≤ 0.02 m), `objects.centre_error` (≤ 0.10 m),
      `objects.id_stability`, `objects.relations`.
    * C12: `interactive.latency_under_load` (≤ 3.0 s and ≤ 2 × idle): every frame of a dry run may
      need the monocular model, on the device that the update's models use too.
    * C13: one image never strikes an object; two must show it gone.
  * *Same definition, other maps*: every other metric of a replay is measured on maps made
    without priors only; before, each episode also ran with its `metric` priors.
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
  the first split of office_sequence's ground truth, photos 1-9, then 10-13, with a locate of
  photos 12 and 13 between them; the other splits listed there are not run). Cameras: office_sequence from its EXIF 35 mm focal
  length; ainex-captures 640×480, fx 430 (*Reference captures' cameras*, below); camera 1920×1080 through its wide-angle lens, the one
  capture that sends a `distortion` (high_level_spec.md §11: it covers the camera model's
  distortion for C1 and C8): fx 1392 px and OpenCV's rational model fitted to a
  division model of the photos themselves (coefficient −0.524; within 0.001 px
  of it to the image corners). No calibration of that lens exists; a calibrated one replaces it
  through `--cameras`. Without truth it measures latencies, `reads.atomic`, `frame.shift`,
  `jobs.eta_accuracy`, `grid.id_stability`, `features.region_set`, `grid.camera_cells_free`,
  that the bird's-eye image shows each present object's footprint where `pixel_to_map` puts it
  (at least half of its outline within 2 px of its display colour),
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
  map, every job of the run is answered by `GET /api/jobs/{id}`) and measures
  `operator.console_load`: two console sessions
  (`tools/replay_eval/rpl_console.py`, the reference session of ui.md §9 replayed request by
  request at its periods, each following the map's `updated_at`, on its own client and thread) run
  on each split run's map (a map of several updates; the run's `console_load` entry in the
  result states its `updated_at` and `keyframes`); from the moment the sessions start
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
  (null without idle locates). `operator.lists_latency`: after the runs, with their maps still in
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
  most every 5 s, points every 30 s with `max_points` 200 000, the
  job list's `limit` 50; the watched job is the map's newest), overridable with `--console-session JSON` and recorded in the result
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
Without an angle in the names, the evaluator measures no pose accuracy on `camera`.

## Known limitations

* **The example maps against their photos** (2026-12-23, M3 Pro; the maps rebuilt from
  `examples/` and a street video that is not in the repository, compared with the input photos
  by an evaluator that did not see the code). Accepted as they are; the marks are that
  evaluation's own, not `examples/targets.json`'s:
  * *Flat things that are not quite flat.* On the street, 16 of 21 facade patches are flat to
    the evaluation's limit (76 %, 80 % asked; the main building 98 %), and one facade stands
    twice where two parts of the walk measured it at different depths. On `office_sequence` the
    window sill leans about 9° (its true slope is 2–3°) and the window's left reveal 3.7°, and
    53 % of the desk top is flat.
  * *Views rendered back from the map* match the photo less than asked on `office_sequence`
    (0.527 as rendered from the photos' own positions).
  * *Kitchen fridge.* The front of the `ainex-captures` refrigerator is uneven: a plain glossy
    surface gives the depth models little to measure.
  * *`camera` is mapped with the lens parameters it is sent with.* They do not describe the
    photos' distortion fully, so a door and a blank wall stand twice near the image edges, and
    1.9 % of the points float off a surface (1 % asked; most belong to a hallway seen at a slant).
  * *Ceilings.* The 3-D view opens at full height, so from above the ceiling hides the rooms of
    `ainex-captures` and `camera`; the console's *Clip* slider takes it off.
  * *Objects.* Names are right for 67–74 % of the listed indoor objects (the detector's
    confusions, below). On `office_sequence` 11 % of the objects are listed twice and 75 % of
    those a person listed from the photos are found. On the street, parked and moving cars and
    people walking by are listed as objects, and about a quarter of the boxes hold few points.
* **A lattice geometry in a symmetric scene.** A scene that repeats itself (an empty room tiled
  throughout, a row of equal doors) fits a false geometry as well as the true one. Only the cycle
  rule (every pair, P28) detects it, and only when a chain of stronger pairs exists: not a geometry
  consistent around a whole cycle, nor a pair with no stronger chain (map.md §1, the accepted
  degenerate case). A pair both of whose frames have two or more measurable pairs that all lack a
  chain is outside the rotation check (P28b), any other is judged. A whole sequence registered
  through a lattice pose, which every measured pair agrees with, commits wrong, as does a shift
  along a repeating wall that keeps the rotations right.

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
  under those words. `wall switch` would name the `ainex-captures` light
  switch, but it also takes the plates of the door handles there, so it is not used. One gap
  was in the vocabulary: common produce was missing, so a tomato or a watermelon took the
  nearest label (apple). Tomato, watermelon and a few other LVIS produce nouns are now included.
* **Large plain built-ins score low.** The detector scores a doorway, a white built-in wardrobe
  or a window with roller shutters seen at a steep angle at 0.1–0.47, so a single frame finds
  no object at the default `min_score` 0.5 in 5 of the 27 frames of the earlier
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
* **Boxes cover the observed surface, not the whole object.** An OBB is fitted to the points the
  keyframes saw. An object seen only from the front has the depth of its visible surface: in
  the `ainex-captures` map the refrigerator against the wall is about 0.8 m wide and 1.65 m
  tall but only 0.1–0.15 m deep, because only its front was seen. The fit does not invent the hidden part from a class-typical size,
  which would be wrong for any object that is not typical. The only extension is resting
  on the support beneath (*Objects, surfaces and relations*). A box is one upright cuboid: `examples/camera`'s L-shaped workstation (two desks
  butted together, detected as one desk) gets a box yawed about 50° to the walls, across the
  corner, that holds the chair in front of it, and the upper cabinets' fronts there run 5° off
  the wall behind them (monocular depth of a surface seen at a grazing angle).

## Development

```sh
uv run pytest -m "not models" -q --cov=oh_my_slam   # offline suite (stub models); fails below 100 % line and branch
OH_MY_SLAM_TEST_REAL_SERVER=1 uv run pytest -m models   # real models; inference server running
uv run ruff check . && uv run mypy src && uv run lint-imports
uv run python -m oh_my_slam.service.skill                # regenerate SKILL.md
```

Every mapping or model run goes through the machine lock (`~/oh-my-slam-data/bin/heavy`).
The offline suite runs the shipped inference server process with deterministic stub models
(`tests/fakes/stub_models.py`, started by `tests/fakes/stub_server.py`) and the service with a
backend double (`tests/fakes/service.py`).

| Variable | Effect |
|---|---|
| `OH_MY_SLAM_RUNTIME_DIR` | Replaces `~/Library/Caches/oh-my-slam` (the inference server's socket, log, state, scratch): a second service can run its own inference server. |
| `OH_MY_SLAM_INFERENCE_CMD` | Replaces the inference server's command line that `server.sh` starts (the tests' no-op). |
| `OH_MY_SLAM_TEST_REAL_SERVER=1` | Lets the `models` tests use the running real server. |
| `OH_MY_SLAM_NONE_ENGINE` | `mapanything`, `geometric` or an external engine (`loopmap`): the multi-view engine. Unset: LoopMap where it is installed, else MapAnything (*External multi-view engines*). |
| `OH_MY_SLAM_MULTIVIEW_HOME` | The folder with the external engines' checkouts and environments (default `~/oh-my-slam-data/ports`). |
