# oh-my-slam

The map service of the robot-guide skill: it builds and keeps a map of a scene from a robot's camera
frames, with objects and uncertainties, and serves it over HTTP (`server.sh`). `high_level_spec.md`
and `specs/` hold the requirements (API schema `specs/api.schema.json`, oms/5.x); this file records
what the spec defers to it: defaults, thresholds, encodings, limits, the reference captures' file
names, and the measured decisions behind the mapping pipeline.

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

* MoGe-2 ViT-L normal (`Ruicheng/moge-2-vitl-normal`) goes to the Hugging Face cache.
  Once it is cached the server reads it without contacting the Hub.
* GeoCalib (pinhole weights from its GitHub release) goes to the torch hub cache.
* YOLOE-26x-seg and its MobileCLIP2-B text encoder go to `~/Library/Caches/oh-my-slam/weights`.

LoopMap, which places the images, is installed by hand (*LoopMap*).

`THIRD_PARTY_LICENSES.md` lists every component and its licence.

## The service (`server.sh`, `oh_my_slam.service`)

The HTTP API of `specs/api.md` (schema oms/5.0) for the robot-guide skill. Implemented so far
(`/api/health → capabilities`): **O1** (anchored map frame), **O2** (the map's
state, replaced whole by each commit: *Map state*, below), **O3-jobs**
(asynchronous jobs: 202, then poll, and cancel; no provisional phase or lanes), **O4** (per-input
status), **O5** (locate with uncertainty), **O6** (navigation grid, points near a place),
**O7** (frame analysis: *Frame analysis*, below),
**O8** (object records, support surfaces and relations), **O9** (quality report and `accept_if` gate), **O10** (dry run), **O11** (the operator console at `/ui/` and its reads: *Operator console*, below), **O12** (*Places*, below) and **O13** (*The client's label*, below), with
the service plumbing they need.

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
* **Service log.** Every line an update job logs carries `[job <id>]`, and every locate line
  `[locate <map>]` (`core.log.log_context`, `ContextFilter`; lines logged on a job's helper threads,
  such as inference, carry none). An ended update job logs one line `job summary {json}`
  (`jobs.job_summary`): its id, map, state and `updated_at`, and per input its name, status and
  committed `sigma_pos_m` / `sigma_rot_deg`. Each locate answer logs `locate summary {json}`
  (`nav.locate`): name, status, reason and sigmas. A client joins these with its own truth on job id
  and input name (locate: map, `updated_at` and frame name) to measure sigma containment; no image
  is logged.
* **Crash logs.** Nothing restarts a crashed process; its log keeps what is needed to fix it. Both
  logs above get the stacks of every thread at a crash in native code (`faulthandler`), the error
  with its stack at any other, and a line for each piece of work as it starts, so the last one is
  the work in hand. How the inference server ended (`SIGKILL`: often the system, out of memory) is
  in the service's log. A process killed without a word is reported by the next one at its start.
  LoopMap's own process writes to the inference server's log; its crash fails the call, and the
  process is loaded again at once.
* **Data.** Everything lives under `<data>/oms/`, beside what the older tools keep in the same
  folder: `maps/<name>/` (`map.json`, which names the map's state, `ids.json` and `places.txt`), `states/<id>/`
  (*Map state*, below), `jobs/<id>.json` and the scratch folder `work/`.
* **Endpoints.** Base (every implementation, in no group): `GET /api/health` and `GET
  /api/openapi.json`. `POST /api/maps/{name}/updates` (O1, with O4 statuses in `inputs[]`; its job
  O3, served here by O3-jobs; `accept_if` O9; `?dry_run=1` O10: the job's own checks and
  registration, thrown away), `GET /api/jobs/{id}` (`?wait_s` ≤ 30) and `DELETE /api/jobs/{id}`
  (cancel) (O3, served in full by O3-jobs), `GET /api/maps/{name}` (O1), `/birdseye.png` and
  `/birdseye` (O1), `GET /api/maps/{name}/grid` and `/points` (O6), `/objects` (O8), `POST
  /api/maps/{name}/locate` (O5; with `update_map` also the update's groups), `DELETE
  /api/maps/{name}` (O2, *Map state*), `GET /api/maps/{name}/places` with `PUT` and `DELETE
  /api/maps/{name}/places/{id}` (O12, *Places*), `PUT /api/maps/{name}/objects/{id}/label` (O13,
  *The client's label*), `POST /api/frames/analyse` (O7, *Frame analysis*),
  and the operator reads `GET /api/maps` and `GET /api/jobs` (O11, *Operator console*): every
  endpoint of api.md §2, with the groups it names there. `routes.ENDPOINTS` defines them once, each
  with its groups (`Endpoint.groups`, empty for base): the router, `/api/openapi.json` (OpenAPI 3.1,
  its `components.schemas` the `$defs` of `specs/api.schema.json`, each operation's `tags` its
  groups or `base`) and SKILL.md's *Groups* column all derive from it; a test checks the groups
  against api.md §2's table.
* **Bodies.** Every request body is validated against `api.schema.json` (the package copy,
  `src/oh_my_slam/service/api.schema.json`, equals `specs/api.schema.json`, oms/5.0; a test checks
  it), and the tests validate every response body against it. Errors are `ErrorBody`
  (`{schema, error: {code, message, retryable, details}}`); `details.field` names the failing
  field, a missing or unknown one itself (`frames[0].image`). An unknown route or method is
  `invalid_request` with HTTP 404 or 405.
* **Schema versions** (the rules: high_level_spec.md §7; what each version changed: *Schema
  versions*, below). Every body names `schema.SCHEMA_VERSION`
  (oms/5.0), which `SchemaVersion` holds to the oms/5 line (`^oms/5\.[0-9]+$`; a test checks
  it). A minor only adds fields or enum values, or changes no schema shape; any other removal or
  renaming of a field raises the major version.
* **Uploads.** A request body is at most 512 MiB (`routes.UPLOAD_CAP_BYTES`); the data disk must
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
* **Server-Timing** on every response: the request's stages (`upload`, `validate`) and `total`. A
  job's stages are in its body, `timings_s` (`checks`, `register`, `fusion`, `objects`, `commit`,
  `total`; `objects` is the part of `fusion` after the cloud).
* **Lanes.** No lanes until O3: one job worker, reported as the single lane `lanes.worker` (busy
  while a job runs, the queue, the age of the oldest job; inference.md). The inference server's
  device queue is a priority queue: requests sent with `x-oms-priority: interactive` (locates, dry
  runs and frame analyses: `Backend.interactive`) run before every waiting fusion request
  (`server.gpu_worker`), and suspend LoopMap's process while they need the device (*LoopMap*).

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
| oms/4.0 | Removed: every pose, motion and mount in a request, and the depth image of an update's and a locate's frame, with all that rested on them (statuses, reasons, details, checks, quality fields, scale sources, the motion stereo of frame analysis). Only a frame analysis takes a depth image, with its own `depth_scale_m`; a camera has none. The images alone place a frame, and one they do not place is `rejected`. The first update fixes the map's scale: `quality.scale_ratio_vs_prev`, `quality.rebuilt` and `gauge_shift.scale_ratio` are removed. `rotation_inconsistent` is removed as a `reason` and a failed check: where images contradict each other, the newer ones win. Frame analysis answers in the level camera frame, with `T_level_cam`, and at its own scale, not the map's; a detection's id is of its answer alone, never a map object's; a range scan without a known floor is all `unseen`. `camera_id` of a job's input and the two sigmas of a support surface are required. A place stays where it was written. A passage's `kind` loses the value `narrow`, not produced since oms/2.2. Maps and jobs of earlier versions are not read. An unknown query parameter and an empty `name` or `camera_id` of a locate's frame are `invalid_request`. | high_level_spec.md §3–§5; api.md §1, §3, §4, §6, §7, §12; map.md §1, §2, §4, §5, §6 |
| oms/5.0 | Removed: the height of a camera above the floor in every request, with all that rested on it (`height_above_floor_m`, `height_sigma_m`, locate's `height_consistent`, `scale_check`, `quality.height_inconsistent`, an input's `detail`), and `scale_source` but in a frame analysis, where it loses `camera_height`: a new map's size is always the service's own estimate, and `scale_sigma_rel` says how well it is known. On a new map z = 0 is no longer the floor: subtract `floor_z_m`. Maps made since oms/4.0 are still read, and keep their frame, scale and `scale_sigma_rel`; where z = 0 came from a height, `floor_z_m` may move at the next update. Added: `candidates` of each entry of a frame analysis's `matches`, up to 3 objects by their score for that label, whatever they were labelled; the client's label of an object (O13), `PUT /api/maps/{name}/objects/{id}/label` with the error `object_not_found`, answered as its `client_label`, which counts wherever `label` does and is part of the map's vocabulary. Changed meaning: `inside_of` goes by where the two objects are, whatever they are, no longer by a container's shape, so it may name a flat thing with a rim. No new shape: a limit for the map's up direction; one rule for the floor of every map; an object between several regions, such as a door, belongs to the one its newest image was taken from; a rejected image has the first reason of one order | high_level_spec.md §3, §4; api.md §3, §4, §6, §7, §9, §13; map.md §1, §2, §4, §5, §6; ui.md §3 |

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

### Advice to a client

* **`no_overlap` after a stretch without a pose**, such as a bare corridor: go back to what the map
  holds, and send images that overlap from there on.
* **`focal_warnings`:** check the calibration of the camera it names. Without a warning nothing is
  confirmed.
* **A free cell with `floor_observed` 0** was seen through, above a floor that nobody saw: a low
  obstacle or a step may be there, so look before driving over it.
* **Free in the grid** means free at the map's floor, `floor_z_m`. A robot that stands on something
  higher, such as a table, must not take it as safe to drive, and the edge of what it stands on may
  not be marked as a drop.
* **Glass panes:** do not take a space for free, or a surface for near, by the map alone where a window
  or a glass door may be (*Known limitations*).

### Map state (O2)

`service/store.py` (map.md §2). A map has one current state, which each commit replaces as a
whole. Nothing numbers it, and no earlier state can be read or brought back.

* **On disk.** `maps/<name>/map.json` names the map's state (`state`, a folder's name) and holds
  `created_at`, `updated_at`, the last commit's job and the counts of the map list;
  `maps/<name>/ids.json` the ids given to regions, passages and frontiers. `states/<id>/` is a whole
  state: `state.json` (the frames as registered, scale, floor, bounds, cameras and mask digests,
  label vocabulary), `objects.json`, `masks/`, `mapper/` (*Folder layout*) and `derived/` (*Derived
  data*).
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
* **Unreadable maps.** A map written before oms/4.0 (its `map.json` or state names the version), or
  whose files are missing or damaged, keeps its files:
  listed, deletable, and `map_unreadable` (410, not retryable) to every read, update, dry run,
  locate and frame analysis. Nothing converts it: its photos, sent again after its deletion, make a
  new map. The service log names each such map at the start (`map <name> was not read`).
* **Maps of oms/4** (`schema.readable`) are read, updated and located in, with their own frame, scale
  and `scale_sigma_rel`. The heights that their cameras may hold are neither answered nor compared
  (`State.cameras`), an image whose content was withheld gives nothing but its place
  (`Keyframe.withheld`), and an objects answer kept by older rules is computed anew. Their jobs are
  not read: `job_not_found`.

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

### The client's label (O13)

`service.objects.write_label` (api.md §13; map.md §2, Client labels; §5, Two labels).

* **A commit that is no update.** The object's record in the state's `objects.json` gets the label, and
  the new state is derived as after an update. The vocabulary (`labels.vocabulary`), the grid's
  passages and regions and the objects' `region` follow at once. `state.json` keeps the last update's
  `label_choice`, the vocabulary its labels were chosen from, so no `label` changes before the next
  update, and `job_updated_at`, the instant that update committed.
* **Nothing is lost.** A commit names the state it was made from (`Store.commit`, `base`). When the map
  has another one by then, it is refused, and a write or a job does its part again on that one. A job
  takes over the client labels as it starts to fuse (`ObjectMap.hear`) and again right before each
  try to commit.
* **Body.** At most `BODY_CAP_BYTES`, as a place.

### Update jobs (minimal until O3)

`POST /api/maps/{name}/updates` validates the request synchronously (schema; every part present;
masks 8-bit PNGs of the camera's size; cameras not redefined, `camera_conflict`). A frame whose
image does not decode as an 8-bit JPEG/PNG of its camera's size, or whose name is repeated, is no
error: it is the input `rejected` `unusable_image` or `duplicate` (`duplicate_of` the name). It
refuses with `inference_unavailable` when the inference server is not ready, and answers `202` with
the job (`queued`, `Location: /api/jobs/{id}`). One worker runs the jobs one at a time, in arrival
order: `queued` → `registering` → `committed`, or `rejected` (the gate or a hard limit: nothing
committed), `cancelled` or `failed` (`error`). A job commits once, and its `updated_at` is then the
map's, null before; a committed pose is `fused` (`pose_state`; no frame is `provisional` before O3);
the fusion's commit interval (map.md §3) is its default, 10 s, and takes effect with O3. A client
disconnect never touches a job; a job still running when the service stops is `failed` at the next
start (`error.details.stage` `service_stop`). One stopped after its commit then has the `updated_at`
its commit made (`Store.commits`), and its error says not to send the update again; any other has
null, and its error says to send it again. Jobs are kept 24 hours after they end (`jobs/<id>.json`,
`jobs.JOB_KEEP_S`): an expired one is `job_not_found` at once, and its file is deleted at the next
submit or start.

**Cancel** (`DELETE /api/jobs/{id}`, map.md §3) answers the job as it then is. A queued job ends
`cancelled` at once. A running one ends at its next checkpoint (each progress or state change, and
just before its commit, `Job.checkpoint`), committing nothing. The long steps look for a cancel
themselves: the matching before each pair of images (`Models.stop`), a LoopMap call twice a second,
and the fusion ten times a second (`Updater._fuse`); what still runs then is dropped once done, and
a service told to stop meanwhile ends after it. A job cancelled while it fuses has its `inputs` and
its `quality`. A cancel that arrives once the job has passed its last
checkpoint, or after it ended, changes nothing: the job ends as it would have.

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
* **Ignore mask.** The camera's mask and the frame's own are combined. The models see the image
  unaltered: filled regions made depth models see surfaces that are not there. What they answer on
  ignored pixels is dropped: no depth, point, free space, floor or scale evidence there, no keypoint
  (`matching.features`), no part in the frame checks. The border of a canonical pinhole that the camera's image does not
  reach is ignored in the same way (`Camera.ignored`). A detection with more than
  `IGNORED_DETECTION_MAX_SHARE` = 0.5 of its mask on them is dropped, and a view that has an object
  mostly on them, by the same share, is no view of it. LoopMap sees the ignored pixels while it
  finds the poses (*Known limitations*).
* **The map frame** (`placement.first_pose`). The first usable image in name order fixes it, with
  the up direction of *Up and scale* below; its camera is the origin. A camera within about 6° of straight down or up
  (`HEADING_MIN` = 0.1) has no heading of its own: the image's top or bottom edge gives it. Poses
  are stored in this frame and never change.

### How images are placed

One way for an update, a dry run and a locate (`mapping.register`; the geometry without state in
`mapping.placement`):

1. **Old images to go along** (`_along`). As many as new ones, but 4 to 8 at most: for each new
   image in turn the stored one with the most verified matches (SIFT, ≤ 1500 a photo, ratio 0.8, an
   essential matrix, at least 15 inliers), then in the same way those that match these. No other
   goes along, as one of another place misleads the model: with two of them it placed none of 5
   images, without them all. When none matches, the last ones added go.
2. **One LoopMap call** (*LoopMap* below) with the old and the new images, at most 32. It gives each
   image a pose, a focal length and a depth in one frame and one unit of its own. More images take
   several calls, in name order; the images one call placed are known to the next, and an image
   nothing ties is asked about again after a call that placed some.

   An answer can put the cameras too near each other for its depths. The matches of two images give,
   with their depths, how far apart the cameras are (`travel`, asked of pairs that are 0.1 of the
   depth apart or more, and not counted where they point another way). When all pairs say more than
   15 % more than the answer, and 3 pairs or more, not all of one image, are 0.4 of the depth apart,
   its positions are scaled by what these say (`stretch`, their median). Pairs that far apart say up
   to 12 % more in right answers, those of a camera that looks straight down at a table from 0.4 m
   50 % more at least. Pairs that say less are not followed: a repeated pattern says that. It was
   measured on one recording that needs it. It adds up to 4 s to a call of 32 images.
3. **Which images hold together** (`ties`). Two images do when LoopMap's last two passes agree on
   their relative pose (0.5°, and 2 % of the scene's median depth), or nearly do (3°, 10 %) and the
   two share 15 verified matches. A pair with an image of few features needs the matches in any
   case. On the 29 updates below, the 1131 pairs of the first kind were right within 3.6° and 0.16
   m, and the 21 of the second within 2.0° and 0.22 m. The passes can agree on images that show
   nothing in common, too: beside old images it matched nothing of, an image held together with some
   in 56 of 185 calls, and 11 of the 46 places with a known error were 0.5 to 7 m off. So each new
   image must share details with another one of the call (`_doubt`): 3 SIFT matches that lie where
   the answer puts them, within 3°, or half of the matches, 15 at least, that give a pose of their
   own near the answer's (`bearing_out`: 6°, and 0.3 of the depth). A wide lens turns the answer by
   more than 3°, and close to things a small shift moves every match; the tiles of a floor match
   anywhere, but seldom so as to give the answer's pose. Of new images that hold together, one at
   least must share them with an old one. That refuses all 11, 26 of the 35 right ones, and 5 of the
   172 images the double-wall episode places.
4. **Onto the map** (`fits`). Each old image that holds together with another gives a similarity:
   its stored pose, and its stored depth over the new one. Old images that agree (3°, 10 % in place
   and size) form a set. The set of two or more with the newest image places the new ones that hold
   together with it, directly or through each other, but not through one that is itself rejected.
   The next set places those that hold together with it alone. Single old images come last, the
   newest first (map.md §3). The images of the same update that an earlier call placed count as the
   newest, in request order. An answer has one unit: its metres are the median of those that the old
   images give within 10 % of the first set's. The stored cameras stay. Every other image is
   `no_overlap`.

   **How far the cameras travelled.** Where LoopMap takes the lens for another than it is, its depths
   have the map's size but its cameras stand too far apart, or too near each other. Above a table,
   where it takes the focal length for 5 to 18 % too short, old and new cameras stood up to 1.5 times
   too far apart, more so sideways than along the view, also with images from clearly different
   heights in the call. The map knows how far apart its own cameras are, so the old images show it:
   the answer is corrected when that puts each old camera nearer its place as the others have it
   (`_shows_travel_off`, leaving out one at a time), by a fifth of the squared error at least
   (`TRAVEL_SHOWN`). It takes 3 old images; one that alone lies wrong on the map does not show it.
   The answer's positions are then spread or drawn together in each direction by least squares over
   the old images (`_travel`, `Similarity.travel`), against no change: a travel may be off by 3 times
   what the lens is off (`TRAVEL_PER_LENS`, ln, one sigma), and by nothing where the lens is right.
   Only then do old images agree (above) when a common factor within that sigma explains their
   distance. What they leave open goes into `sigma_pos_m`: all of it with a single one; where they do
   not show it, as much as could have escaped them.
   *Measured* on 24 later calls onto 14 maps from above a table (2 to 4 new images, 3 or 4 old ones),
   against all images of each map adjusted together on dense matches (0.2-0.6 px): the distances
   between the new images were 1.24 times too long on average and 1.51 at worst, and are 1.10
   and 1.22. Both constants were chosen on these calls and on made-up answers. In made-up rooms, with
   a right answer and an image 3 m beyond 4 old ones that stand within 1 m, its median error is 0.05 m
   whether the lens is right or 12 % off, but its `sigma_pos_m` overstates that: 0.08 m with the right
   lens and 0.3 m from 3 % on (0.12-0.13 m at 1 m beyond). Not measured in real rooms.
5. **A first update** has no old images: those that hold together with the first one are placed. One
   that is `too_close` gives way to the next.
6. **The stated lens** (`register._cured`, `mapping.adjust`). LoopMap estimates the lens itself, and what
   it is off by goes into the cameras' places. The steps above are then only the start: the images of
   the call are found in each other spot by spot, and moved to where the lens that the request states
   sees those spots together.
   * *The same spots in two images* (`_match`). Images are matched at 640 pixels at most (`SIDE`), with
     their light evened out. Each is taken with the 8 that show most of it, 12 % at least. One is
     carried into the other by LoopMap's own poses, depths and lenses, and optical flow (OpenCV's DIS)
     goes the rest of the way. A spot counts when the flow back leads to the same pixel (1 px), the two
     images look alike around it (correlation 0.8 in 21 x 21 px), and no ignored pixel is near in the
     one or under it in the other. It counts across its texture, not along a straight edge.
   * *Cameras and spots together* (`_solve`). Least squares over the cameras and the depths of the spots,
     the lenses fixed, a wild match counting little. The map's images do not move. The depths of each
     image are held together near what they were, to 3 % (`DEPTHS`): beside two or more images of the
     map that hardly matters, and where there are fewer it alone gives the size. Then all is done once
     more from the result, with the stated lenses.
   * *The depths* (`_bent`). Last, each new image's depth is multiplied by a factor and a tilt, as its spots
     say, each as far as they are surer of it than the depth's own 3 %: wholly where they are much
     surer, by half where they are as sure. How sure they are counts the cameras' own sigmas and a lens
     centre that is one pixel off (`CENTRE_PX`, at the matched size), which between cameras that see a
     thing from 1 to 3 degrees apart makes a right depth look 2 to 6 % wrong.
   * *Whether it is taken* (`holds`). For the whole call or not at all: in rooms wrong matches can agree
     with each other, and one image moved wrongly is worse than all left as they were. Of every new image
     97 % of the matches must lie within 2 px of where the adjusted cameras see them, these by 0.35 px
     at most (RMS, at the matched size), and they must fix its place to 1.5 % of the scene's median depth
     and its turn to 0.6°, half of LoopMap's own sigmas (`SURER`; the size of a first update, which no
     image knows, aside): with few matches nothing is left to disagree, and an adjustment hardly surer
     than the answer that it replaces is not worth taking. The 0.35 px
     (`OFF_PX`) decide in the end: in a room wrong matches that agreed lay at 0.44 px, and right ones of
     noisy images lie at 0.42 to 0.58. Otherwise the places of the steps above stand, *How far the
     cameras travelled* included; the first image that fails ends it.

   *Measured* on 72 calls from above tables with known camera places (M3 Pro, 2027-01-01), by the worst
   camera of each call (rooms: *Known limitations*):

   | | before: median, worst | adjusted: median, worst | distances, over the true ones |
   | --- | --- | --- | --- |
   | 23 first updates | 21.8, 31.6 mm | 0.9, 1.2 mm | |
   | 49 later ones | 18.5, 45.9 mm | 1.1, 2.4 mm | 0.99-1.02 (0.86-1.36 before) |

   No call got worse. Images located one at a time on such a map came from 4.8 to 1.0 mm and from 1.4°
   to 0.4° (medians), none more than 5 mm worse. The points of the map are 2.2 mm off after a first
   update and 2.9 mm after later ones (medians; 39 and 33 mm before). All that the service itself does to place such a call then takes 1 to 7 s, in rooms
   too. For 32 images in a made-up room the adjustment alone takes 8 to 11 s, and 4 to 7 s where it is
   not taken. The same answer gives the same places, bit for bit.

Measured on 29 updates of a robot's rooms (229 images, M3 Pro, 2026-12-29), against the true camera
poses: direction 0.6° (median) and 2.7° (worst), position 0.04 m (median), 0.07 m (p90) and 0.13 m
(worst). 162 images were placed; 31 were `few_features`, 19 `no_overlap`, 15 `plain` and 2
`duplicate`. 22 % of the points at wall height lie more than 10 cm from a surface that the robot's
depth sensor saw. LoopMap's depth is the main cause, not the poses: the depths of these images, laid
at the true poses, give 21 %, at the map's 16 %. Some of these walls the sensor never saw.

**Up and scale** (`placement.level`, `register._own_size`), from all the images that a first update
registers, once every call has answered.
* **Up.** GeoCalib sees an up direction in each image. It is right to a few degrees in rooms, but 44 to
  90° off, each time another way, in images that look straight down at a table, so it only chooses
  among the directions that the surfaces of LoopMap's depth face. Each counts by the surfaces that face
  it within 10° (`LEVEL_COS`), the less the farther the images' ups lie from it. An up counts nothing
  from twice the mean angle between the images' ups on, that angle taken as at least 7°
  (`LEVEL_TILT_DEG`). The one that counts most is taken, and is the median of the surfaces facing it.
  Without such surfaces it is the image's up that lies nearest to the others.
  *Measured* on 5 recordings of an arm's camera (8 to 11 images, 0.3-0.5 m above a worktop), with the
  names in both orders, against the plane that holds most of the points (73-93 % of them): 0.15-0.36°.
* **Scale.** The metres are those of the monocular depth model over the same images: each image's size
  is the median of its depth there over LoopMap's, the map's the median of these.
  `scale_sigma_rel` is 0.65 (*Monocular scale sigma*).

**Pose sigmas** (`SIGMA_SHIFT`, `SIGMA_DEG`). 3 % of the scene's median depth and 1.2°, as measured
above; larger by how much the agreeing old images disagree on their own poses, the position's also by
how far the image is from them where the lens that LoopMap found is off (*How far the cameras
travelled*), and never below the sigmas of those. An image that *The stated lens* moves has the sigmas
that its matches leave it, together with 0.5 % of its own median depth and 0.4° for what no match tells
(`LEAST`, `LEAST_DEG`; most of it is the map's frame, which cameras close together fix), and is never
surer than the median of the map's images that it goes along with. Measured on 385 adjusted images of
recordings of tables, the errors are 0.3 to 0.6 of the position's sigma and 0.8 to 1.1 of the turn's;
on made-up, exact pictures they are about 0.1 of them. All sigmas are 3-D RMS.

**Duplicates** (`register._equal`, `matching.shows_same`). Within 0.02 m and 2° of a frame of the
same camera, and showing the same: one image turned onto the other by their matches, blurred, differs
by more than 15 grey levels in at most 0.1 % of the pixels. Photos of a camera standing still differ
by up to 10 levels; a changed patch of 25 x 25 pixels of 640 x 480 gives 20 or more. Of two
frames of one job the later in name order is the duplicate, whatever call placed it, and what only it
held is not on the map (`_Links.settle`). Where the earlier one is on the map by the later alone, the
earlier is the duplicate: else neither could be. Where several such pairs depend on each
other, the first names stay as a rule.

**Fusion range** (`FusedMap`, `fusion_range_m`). A frame's depth is LoopMap's from the call that placed
it. It is fused up to 2.5 times its median depth, at least 6 m and at most 30 m: LoopMap's depth does
not get worse with the distance (two views of one surface differ by 0.8-2.1 % at every range), and
6 m alone left out 69 % of the wall pixels of a street. Where every second pixel would lie more than
4 voxels apart, every pixel is fused. A new frame removes what it sees through by more than three
sigmas (2 % of the depth, `DEPTH_REL`, and how far its call's old images land from their places),
never less than 3 voxels; of two views of one surface within that, the one much closer (0.7) keeps it.
A surface seen 60° or more aslant may read up to 20 % too far from 30 m, and proportionally less from
closer, without removing what a closer view measured. On a blank patch the depth is worth little: the
later view replaces a surface of the same colour up to 20 % behind it.

### Per-input status (O4)

`inputs[]` has one entry per frame, in request order: `registered` with `T_map_cam`,
`sigma_pos_m` and `sigma_rot_deg`, or `rejected` with a reason; with `too_close`, `min_distance_m` (0.30) and `scene_distance_m`. A frame
that passes the checks and gets no pose is `few_features` when it has that few, else `no_overlap`. An
image has one reason, the first that applies in the order of api.md §4; the dry run's `plain` and
`too_close` are true exactly when that one is it.

| Reason | When (`mapping.checks`, `service.update`) |
| --- | --- |
| `unusable_image` | The image does not decode as an 8-bit JPEG/PNG, or is not its camera's size. |
| `duplicate` | A name the map or the request already holds, whatever the image; or a view the map or another image of the job already gives (*Duplicates*, above). |
| `too_close` | Median scene depth < 0.30 m (`checks.TOO_CLOSE_M`), in LoopMap's depth (as *The stated lens* leaves it) for a placed frame unless it holds together with 2 other images or more (`CONFIRMED_BY`), in the monocular model's for one that fails a check, or that nothing ties to the map nor to 2 other images. |
| `plain` | Texture < 0.01: the share of pixels with an intensity gradient above 4 grey levels per pixel (Sobel/8) at 512 px, over the pixels whose 3 × 3 Sobel kernel reads no ignored pixel (map.md §2). Bare walls 0.0003-0.0024; the 128 reference frames ≥ 0.0395. |
| `blur` | Sharpness < 0.035: variance of the Laplacian at ≤ 1024 px over that at a quarter of the size. Reference frames ≥ 0.12; a Gaussian blur of σ ≥ 1.2 px < 0.035. |
| `few_features` | Fewer than 60 of the SIFT keypoints that are matched (`register.FEW_FEATURES`), and no image it holds together with shares 15 verified matches with it (`matching.MIN_MATCHES`), in an update and in a locate. On the recorded run LoopMap placed images with fewer keypoints up to 9° off and was sure of them; those with such matches were within 0.7°. |
| `no_overlap` | Nothing ties it to the map (*How images are placed*). |

`plain` and `blur` reject a frame before mapping. An update that registers nothing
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
| `max_displacement_m`, `max_displacement_deg` | `quality.max_displacement_m` / `_deg` exceeds it: always 0, since a frame is committed where its images place it. |
| `max_rejected_share` | `rejected_share` (rejected over sent) exceeds it. |

`failed_checks` also lists `hard_limit` (nothing registered).

### Objects, surfaces and relations (O8)

* **Label vocabulary** (map.md §5). An update's optional `labels` (at most 64, each 1-64 characters
  after trimming; otherwise `invalid_request`, `details.field` `labels`) join the map's vocabulary,
  stored with its state (`state.json` `labels`): the base state's, then each new label it does not
  hold yet, equal when their Unicode case-folded forms are equal after trimming, `_` read as a space
  and whitespace runs collapsed (`segmentation.detect.normalize_label`), trimmed, first spelling
  kept (`labels.distinct`); one equal to a default is kept too. The client labels of the map's objects belong to it too
  (`labels.vocabulary`). Every detection of a job (each frame's, the closer
  looks and their label scores) prompts with the defaults (`default_labels.txt`) followed by the
  vocabulary's labels that no default prompt equals (`segmentation.detect.prompts`). A label gets no other treatment: its own text is its prompt, and a detection
  under it reports it normalised (lower case, single spaces). A default label may have several
  wordings (`stove = stove, cooktop, gas stove, …`), the best of which names it; a wording that a
  client gives as a label stays the client's label (`detect.label_of`), `mouse` and `microwave` too,
  which are the wordings of the defaults `computer mouse` and `microwave oven`. *Measured* (2026-12-23) on
  hand-labelled photos of `camera` and `ainex-captures`, given each main object's place in the
  photo: the right name leads the detector's mean scores for 49 of 71 objects with the wordings and
  the 16 added labels, 43 before (`office_sequence`, not tuned on: 13 of 18, 11 before), so the
  detector itself, not the mapper, bounds the names at about 70 % of the main objects; all 1 700
  names of Objects365, LVIS and Open Images at once name fewer. The inference server takes the
  prompts with each request (`SegmentRequest.labels`, the text embeddings of up to 4096 labels cached: `MAX_CACHED_LABELS`).
  `GET /api/maps/{name}` reports the map's vocabulary in `labels` (a default only when a client gave it), a dry run
  in `labels` the merged one it would use (`segmentation.detect.vocabulary`: the default labels,
  then the others).
* **Label scores and the label choice** (map.md §5). The objects read
  (`service.objects.compute`) takes each record's label by the label choice
  (`labels.chosen_label`) from its `detection_votes` shares. `E` is the record's own label (the one of
  most *evidence*, the detection scores of the sightings detected as it plus the scores the detector
  gave the others under it, `map_objects.MapObject.label`), `L` the best-share label
  (the first of the highest share, as the votes list them). A label with no share (share 0 or no
  entry) is never chosen: when `E` has none, `E` becomes `L`, on every map. A vocabulary label is one
  equal (`normalize_label`) to a label of the vocabulary at the map's last update, also when it equals
  a default (`egg`, `bowl`): if `E` is one it is chosen; else the vocabulary label of the highest share
  within `VOCABULARY_LABEL_MARGIN` = 0.15 of `L`'s share (`L` itself when it is one); else `E`. 0.15 is
  about one view's vote of an object seen from seven views (a robot's pass): a vocabulary label wins
  when it trails by about one view, never against a default two views ahead. A record without votes keeps its label. `detected_as`, `score` and
  `detection_votes` are unchanged. On a map with a vocabulary every record then carries `label_scores`: its label
  first (so its score is above 0 whenever it has votes), the other labels with a share by share
  (ties by label, as the votes list them), at most 3, each its `detection_votes` share.

`GET /api/maps/{name}/objects` [`Objects`] (`mapping.map_objects`, called by `service.update`
once the update's frames are placed):

* **Detections.** Every frame that the model is asked to place is segmented (YOLOE-26x + MobileCLIP2 in the
  inference server, `segmentation.api.detect_on_grid`) while it is matched with the map's images,
  masks on a grid of 640 px on the long side. Those of a placed frame that gives content are
  brought onto the keyframe's depth grid. Each detection is lifted
  on the keyframe's fused depth into the map frame (`lift_on_grid`, without the support its mask
  bled onto). An object on any other support than the floor keeps its detection whatever its height,
  and no support surface becomes an object.
* **The floor named as an object** (`segmentation.api.on_the_floor`) is dropped, by its depth alone,
  whatever the label. It is a detection with more than 75 % of its points within the floor band of
  the map's floor, max(0.06 m, 3 × `floor_sigma_m`), the grid's (below; map.md §5), of whose mask at
  most 8 % rises from the floor. The floor is looked for among the other pixels within the band and
  within 40 px of the mask: the plane with the most of them within 4 mm of it, half of the least
  rise (`core.geometry.ransac_plane`), fitted again, twice, to those within 8 mm, the least rise. A
  least-squares plane of them all does not serve: the walls of a box are within the band too, and
  often most of what is around a thing in it. What rises is above 8 mm and above 5 times the noise,
  which is how far those within 8 mm lie off the plane; taken from those within 4 mm only, the noise
  of a floor that waves in the depth came out too small, and the floor was kept as an object. Both
  are means over 3 × 3 pixels, of the mask's own or of the others within the band, so that nothing
  beside the mask counts for it. With next to no floor around the mask, or when the plane found is
  too steep for a floor (`FLOOR_MIN_UP`: a wall with more pixels there than the floor), such a
  detection is taken for the floor. Measured on the monocular depth of recorded images, things by
  their exact masks, floor and table top by patches cut from them (*before*: the least-squares
  plane, fitted again without the quarter farthest off it):

  | Kept as an object | Before | Now |
  | --- | --- | --- |
  | Drumstick in a box | 9 of 60 | 59 of 60 |
  | Marshmallow in a box | 30 of 45 | 44 of 45 |
  | Marshmallow on the table | 33 of 33 | 33 of 33 |
  | The boxes themselves | 134 of 150 | 134 of 150 |
  | Patches of a bare table top | 0 of 363 | 0 of 363 |
  | The same, with the up direction 5° off | 1 of 363 | 1 of 363 |
  | The same, 10° off, in the images where a floor is still found | 21 of 204 | 21 of 204 |
  | Patches of other bare level surfaces in rooms | 0 of 80 | 0 of 80 |

  Now, a flat body laid over the patches of the table top is told from it in none of 363 cases at a
  height of 6 mm, in 249 at 8 mm and in 362 at 1 cm. Over those in rooms (82: two more that lie on
  cables and on a window frame, and so are not bare) it is told up to 1.5 m away in 45 of 48 at 8 mm
  and in all at 1 cm, from there to 3 m in 21 of 34 at 8 mm and in 30 at 1 cm. On a made-up floor
  with smooth waves in the depth (standard deviation 10, 15 and 20 mm) the bare floor is dropped in
  20, 19 and 11 of 20 cases (before: in all), and a body of 1 cm on open floor with a depth noise of
  1.5 % is kept in 58 of 60 (before: in all; fitted again only once: 48). The test takes 22 ms for a
  detection in the band (before: 9 ms).
* **Association, incremental.** Only the new keyframes are folded in, in request order. A
  detection goes to the object it overlaps (points within the object's box grown by 5 cm, or the
  object's within its own; for a label that the object goes by, `MapObject.called`: the model's, those it
  was detected as and the client's, also the nearness of the centres; for other
  labels both ways at 0.7) and the box is refitted at once; else it starts an object whose id is
  never reused.
* **Merge** (`map_objects.one_thing`, `ObjectMap._merge`). A detector that names a thing
  differently from two sides starts two objects, each fitted to its own side. After the update's
  views, an object the update created joins the lower id when no keyframe detected both, one was
  detected at least twice, their longest sides are within a factor of 2 and their colours within
  60 sRGB, half of either one's points lie within max(5 cm, 2 % of the distance) of the other's
  and 0.3 of the other's on it, held both ways. A keyframe
  that judged one side of it judges the whole again. Only an id no commit has given goes.
  *Measured* on stored maps: 2 merges of 48 objects in `office_sequence` and 3 of 99 in
  `ainex-captures`, all right against the photos, none on `camera` or `street2`; on the rendered
  house a box seen as a stool from one side and a tissue box from the other.
* **One place, one thing** (`map_objects.one_place`, in the same merge). Two objects that
  each hold `PLACE_ANY` (0.7) of the other's points, within 5 cm and a quarter of the smaller
  one's side, are one, whatever their names and colours and although a view detected both: two
  things cannot fill one place, and an item on another holds little of it.
* **Latest wins.** A keyframe that has an object in view, within the range its depth is fused to
  (`View.range_m`, *Fusion range*), and does not detect it judges it on its depth: samples seen
  through by more than max(4 cm, 4 % of the depth) against samples in place (hidden ones and the
  bottom quarter, the support, tell nothing). After the object's last sighting, in the order the
  images were added and whatever updates they came in (an image added before that sighting says
  nothing; each object keeps these verdicts, `MapObject.since`), more keyframes seeing it gone than
  in place strike it (at least two): `state: struck` until the next update removes it, and the cloud
  voxels in its box that the witnesses see through are carved, as are the grid's hits there (a
  voxel's horizontal half diagonal beside the box: `service.derived`). The place a moved object left
  is cleared the same way. Each cleared place is kept with the map (`Clearing`: its box and its
  witnesses; the record's `cleared`). A witness clears only what keyframes added before it put
  there: what one added after it shows stays, also when both came in one update (in the cloud, the
  voxels within 2 cm of a sample of the later keyframe's depth, `FusedMap.shown_after`; in the
  grid's volume, those its depth has a surface in). The grid's volume is cleared by each witness
  right after that witness's own frame. *Measured* on `office_sequence`, photos 1-9, then 10-13 one
  per update (2026-12-27): the cup is `struck` by the update of photo 13 (witnesses 12 and 13), with
  no cloud point and no occupied voxel left in its box above the sill. A new object that has a
  label in common (`MapObject.called`), similar size (×1.6) and colour (60 sRGB) appearing in the
  same update, and not seen gone in it too, is that object moved: `moved`, `moved_from_m`. An object is listed from two detections, or
  one within that range that no later keyframe contradicted by seeing its place, in place or gone,
  without detecting it, and only once its name is trusted. One detection beyond that range has no
  surface in the cloud and no second view: it waits for one (nor is an object seen gone moved to
  it). *Measured* on `street2` (151 frames of a street, not in the repository, in four updates, by
  eye, each movable object's box drawn in the frames before and after): 116 objects are listed, 22
  of them passing cars and people (mostly two matched at one place), 26 with fewer than 20 cloud
  points. Eight of 89 standing objects, each seen once, seven of them 23-81 m away, wait for a
  second view.
* **Trusted names** (`MapObject.trust`). Detections are kept from a score of 0.2, and two weak
  views agreed on a wrong name as easily as on a right one, so an object is listed only once one
  view scored its label `TRUSTED_SCORE` (0.5), or at least `AGREED_VIEWS` (3) all gave it that
  name, none any other, and the best scored `AGREED_SCORE` (0.35; `MapObject.named`). Until then it is
  kept, unlisted, and a later view can list it. A label the client asked for needs two views and no such score. The
  cost is real objects the detector is never sure of (framed pictures at 0.3-0.5 on `camera`):
  from 0.3 to 0.5 the threshold takes `camera`'s share of right names from 0.55 to 0.61 and its
  main objects found from 0.52 to 0.41, `ainex-captures`' from 0.41 to 0.54 and from 0.72 to 0.69.
  The agreed views bring back 3 of `camera`'s, for one wrong name on `ainex-captures`.
* **Latest wins in the cloud** (map.md §3; `FusedMap._carve`). Before a keyframe's depth is fused,
  the voxels it sees through are removed (*Fusion range*): those in its view in front of the surface
  it measures along their ray (the smallest depth of the 3 × 3 pixels around, over its usable,
  unignored pixels, so an edge or a masked person carves nothing). Voxels at its surface are
  averaged with its samples; those behind it or outside its view stay. "Later" is the order of the
  request.
* **Latest wins in the grid** (map.md §3 "A later observation wins"; `navgrid.Volume._change`,
  called by `Volume.integrate` before a frame's own evidence is added). Beyond `CHANGE_SIGMAS` (3) ×
  (depth noise × depth + position sigma), never less than a voxel's diagonal: the hits a frame sees
  through (a surface in front of the one it measures along the ray, the smallest of the 3 × 3 pixels
  around, at its voxel's centre and all over its border) are removed, and a surface it measures
  where earlier rays passed on, with no earlier hit within the tolerance along its ray, clears that
  voxel's free evidence — but not where a camera stood (`navgrid.stood_places`: each stand's blind
  disc, its own cell at least, whatever `blind_disc` a request asks for; only the stands of the
  frames whose depth gives grid evidence). There one frame's surface only counts against the free
  rays (`OCC_RATIO`). Evidence that agrees within the tolerance accumulates. Frames are integrated
  in the order of addition; the histogram of flat heights that proposes a floor is not reduced.
* **See-through objects** (`map_objects.see_through`). The depth looks past glass, wire and foliage. An
  object is see-through, whatever its label, when 2 of its sightings or more, and a third of them
  (`SEE_THROUGH_VIEWS`), show it: 30 % of the depth inside its mask (`BEHIND_SHARE`) lies beyond its
  own points, or the median depth of the mask lies beyond its box by more than half its size. No
  keyframe judges it on depth, so it is never `struck` (*Known limitations*). Nor does a keyframe judge
  any object on depth where one of its detections of a comparable size (≤ 4×) covers the object's place.
* **Fragments.** A detection cut by the image border that has half its points within an
  object's box grown by 5 cm is that object, whatever its label (an apple's edge seen as an
  orange), and votes for its label with a quarter of its score; one cut detection alone is not
  listed until another view confirms it.
* **Views from above** (`segmentation.regions`, `segmentation.api.look_closer`, called from
  `map_objects.fuse_objects`). A keyframe whose optical axis is within 45° of straight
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
  No rule weighs a label by the object's size or shape. `detected_as` lists the labels detected, most votes first, and the
  label chosen first when only the label scores gave it. The vocabulary has the simulated
  kitchens' items (lettuce, spatula, ladle, salt and pepper shakers, sponge, spray bottle,
  credit card, besides the produce and tableware it had).
* **Fields.** `mean_rgb`: the pixel-weighted mean of the robust mean colours (inner mask, 10-90 %
  luminance) of the 3 sightings that saw it best (uncut masks first, then largest). `color`: the
  id's display colour. `sigma_centre_m`: the sightings' pose sigma and depth noise (5 % of the
  distance) over their number, plus the spread of their centres while an axis is only partly seen,
  or where the centres seen from one place (cameras within 15 cm of their mean) spread more than
  that noise (depths that disagree); a masked view's sighting counts in neither (map.md §5 "Ignored
  pixels"), unless every sighting is masked. `extent_seen`: an axis is `full` when an uncut sighting
  sees it across (|cos| ≤ 0.8 to the ray, `ACROSS_COS`) or sightings from both ends see it; `z` when
  one sees top and bottom uncut from the side (|ray z| ≤ 0.8), or when a sighting that no border
  cuts sees the top from above — ray z below −`TOP_VIEW_COS` = −0.8, the same |ray z| threshold —
  and a support plane is measured under the footprint (`supported_by`, a surface or an object top,
  measurable from other views): the support bounds the bottom. The support search itself (below)
  judges the height on the side views alone (`extent_seen(o, support=False)`). Sightings of masked
  views are no evidence. `detection_votes` (map.md §5, `map_objects.detection_votes`): per
  label, the keyframes whose sightings gave it over the registered keyframes whose view frustum (in
  front of the camera by 5 cm and inside its image) holds the box centre, together with every
  keyframe that detected the object (so a sighting whose camera does not see the fitted centre still
  counts in its own denominator), highest share first. Objects come from registered keyframes only.
* **Surfaces.** Horizontal planes of the fused cloud's up-facing points (normals within 25° of
  up, turned to the cameras: no object sides, walls or ceiling): 5 cm cells whose points concentrate (50 %
  of ±10 cm) in a ±2 cm slab at a height many cells share; connected areas of at least 0.06 m²
  (`SURFACE_MIN_AREA_M2`) with a core (no lines of wall cells), up to the highest camera. `height_m` is the median of
  their points; ids are stable (same height within 4 cm and overlapping extent).
* **Surface sigmas** (map.md §5; `map_objects.surface_sigmas`). The *observers* are the state's
  registered keyframes whose image holds the surface's outline or centre in front of the camera (all
  of them when none does). With σ_p² the mean of their committed `sigma_pos_m`² over 3 (per axis: a
  3-D RMS over √3) and D² the mean of (depth noise × distance to the surface's centre)² over the
  observers, divided by their number (depth noise 5 %, `MAP_DEPTH_REL`):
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
* **Relations** go by the boxes and points of the objects, whatever they are. `supported_by`: the surface
  within `SUPPORT_TOL_M` (8 cm) of the box's bottom under its centre (of surfaces as near, the
  largest), else the object whose top is, one at least as large; but the object when it stands on that
  surface itself and its top is nearer by 1 cm; else the object that it lies in. The box as fitted then
  rests on its support: an object seen only from above (its height `partial`) finds its support up to
  30 cm below its top part and its height is completed down to it.
  * *8 cm.* A map's metres may read twice too long (*Monocular scale sigma*), and its depth errors with
    them. On 331 synthetic things in bowls and boxes, 5, 6, 7, 8 and 10 cm find 224, 236, 239, 255 and
    266 of them, with one wrong one each.
  * `inside_of` (`map_objects.innermost`): the smallest object that it lies in. An object lies in another
    when it fits in it and rests on it, or on something that lies in it. It fits when at least half of
    its foot, the lowest tenth of its points (`LOW_SHARE`), is within the other's box seen from above,
    and its bottom is lower than the other's top by more than `INSIDE_M`, 1.5 cm, and at most 5 mm
    (`LEVEL_M`) lower than the other's bottom: by the noise a bottle can read lower than the tray it
    stands in. It rests on what its foot is over and touches (`SUPPORT_TOL_M`) at the bottom, at the
    top (no more than `INSIDE_M` below it) or at a surface within the box; what touches it farther up
    its side it only leans on. Of two that lie in each other by this, the higher lies in the lower.
* **Region** is the grid's (`nav.object_regions`, the default grid), set when the read's answer is
  computed. The objects labelled `door` give the grid's passages of kind `door` their leaves; the
  points read carries each object's id in `object_id`.
* **Per state.** The records are committed with the state (`objects.json`); the answer with
  regions is computed before the commit takes effect and kept (`derived/objects.5.0.json`): a read
  loads it.

* **Synthetic worktop** (an arm's view from above at 640 × 360, depth noise 1 % + 3 mm): the worktop
  within 1 cm, the apple, egg, plate and mug bottoms on it within 1 cm, the tomato `supported_by`
  the plate.
* **Synthetic table** (`tests/unit/test_map_objects.py`, exact depth and masks): floor and
  table top within 5 mm, `supported_by`, `inside_of` (apple in basket, egg in bowl), box resting
  on the top, `mean_rgb` exact, struck and moved with ids kept.
### Locate (O5)

Each frame is placed by itself with at most 4 images of the map, as an update places it (*How images
are placed*; `register.locate`), its inference requests ahead of an update's fusion. It needs the
inference server.

* **Checks.** `plain`, `blur` and `few_features` as in an update; `too_close` is no locate reason.
* **Rivals.** Each set of agreeing old images that holds together with the image, directly or
  through other old ones, is a place. The one reported is the one an update would take. `support` is
  the number of its old images over the largest one's. Another place farther than 0.10 m or 5° with
  a support of 0.25 or more is a rival. Only places of the images asked about can be one.
  Only what was another place in LoopMap's answer, before *The stated lens* moved the one reported, and
  is one from the place reported too, is a rival; its distance is that from the latter.
* **Time.** About 4 s for a frame, most of it LoopMap's (*Known limitations*); *The stated lens* adds
  less than 1 s.

### Navigation grid and points (O6)

`GET /api/maps/{name}/grid?cell_m=&z_min=&z_max=&footprint_radius_m=&blind_disc=&height_cap_m=`
(defaults 0.05 m, 0.05 m, 1.8 m; `height_cap_m` `z_max` when given, else 2.0 m, > 0; `cell_m` 0.01–1 m) and `GET /api/maps/{name}/points?min=x,y,z&max=x,y,z&voxel_m=
&max_points=` (defaults 0.01 m, 200 000; at most 2 000 000), from the state's derived data
(`mapping.navgrid`, `service.nav`).

* **Free space.** The map's cloud holds only surfaces, so the grid keeps its own occupancy volume of
  5 cm voxels, the resolution at which `observations` are counted (map.md §6): per voxel the frames
  whose rays passed through it (`free`), ended in it (`hit`), and ended in it on a horizontal
  surface (`flat`, normal within 25° of vertical); per column the frames that observed it. A
  keyframe adds its aligned depth: surface points from (almost) every pixel (≤ 400 000), free-space
  rays every few pixels (one voxel apart at 4 m, ≤ 40 000), each ray free up to 5 cm + 2 % short of
  its hit, depth edges skipped, ranges ≤ 6 m.
* **Weights.** Each frame's evidence in a voxel counts `round(4 m / range)`, 1 to 4 (its most
  precise ray there): near views outvote far ones on where a surface ends. Normals of the flat
  test come from points 3 cm apart at 4 m (a wider stencil than adjacent pixels); a flat point
  seen from above at a grazing angle also stands for the floor of its footprint along the ray
  (≤ 0.3 m), so the far floor between pixel rows counts as seen.
* **A band.** A voxel is a surface when `hit ≥ 0.2 (hit + free)` — a thin panel (an open door leaf)
  hit from any view stays a surface unless rays saw through it four times as often — unless it is
  floor-like: its surface height within the floor band of the floor, max(0.06 m, 3 ×
  `floor_sigma_m`) (`core.constants.floor_band_m`: `FLOOR_BAND_MIN_M`, `FLOOR_BAND_SIGMAS`),
  whatever its normals. The band counts on both sides of `floor_z_m`, as "within" in map.md §5–§6
  reads: the floor's own points lie on both sides of its estimate; a surface lower than the band (a
  step down) is no floor. The surface height is the mean height of the voxel's hits
  (`Volume.hit_dz`, each frame's mean per voxel weighted as its hit count; `Volume.surface_z`), so
  the band does not depend on where the floor falls on the 5 cm lattice. Walls — occupied structures
  ≥ 1.5 m long — grow by one cell where they are less than 4 cells thick (`navgrid.inflate_walls`):
  a wall's face lies anywhere in its cell, and a thin wall seen from both sides sits on a cell
  boundary. Passages and regions use the grid before that growth. A cell is `occupied` when a
  surface voxel's surface height (its hits' mean, as the floor band reads it) lies in `[floor +
  z_min, floor + z_max]`, `free` when not occupied and a ray passed through it in the band (or its
  floor was seen), else `unknown`; an overhang above `z_max` never makes a cell occupied. `height_m`
  is the highest surface or floor voxel's surface height at or below the height cap, relative to the
  floor: the request's `height_cap_m`, else its `z_max` when it gives one, else 2.0 m
  (`navgrid.HEIGHT_CAP_M`), echoed as `height_cap_m`; a ceiling above it is left out.
  `floor_observed` 1 for a floor-like voxel in the column, 2 for a cell free by rule (below) whose
  floor was not seen, 3 for a drop (next), else 0.
* **Drops** (map.md §6; `navgrid.layers`, `navgrid._drops`). A column is a drop candidate when it
  holds no floor-like voxel and a surface voxel — the evidence of an occupied cell, `hit ≥ 0.2 (hit
  + free)` — whose surface height (its hits' mean, as the floor band classifies) lies below
  `floor_z_m − max(0.06 m, 3 × floor_sigma_m)`. A drop is `occupied` whatever the band,
  `floor_observed` 3, and `height_m` is the surface height of its highest voxel below the band,
  relative to the floor (negative; of several surfaces below the band the highest, as the layer's
  rule is). A candidate where an obstacle of the requested band stands above the floor is no drop:
  it reads as that obstacle (occupied, `floor_observed` 0, `height_m` the obstacle's) — a wall that
  rises from the lower floor, and a wall's foot under a floor estimated too high. Two tests keep the
  floor's own noise out (nothing sees through a voxel below the floor, so one hit is a surface
  there):
  * **A step.** A candidate is no drop when its surface continues the seen floor without a
    step: it is reached from a floor-like surface through neighbouring columns (8-connected)
    whose heights differ by at most `navgrid.drop_step_m` = max(0.06 m, half the floor band)
    (`DROP_STEP_MIN_M`, `DROP_STEP_BANDS`), along the surfaces below the band alone (per column
    the highest; those lying under a seen floor carry it on), never down a column (the room
    floor seen under the top's last cell continues nothing). That is the floor's own sheet,
    below the band where far monocular depth or a tilted pose put it, or a ramp; a drop has a
    step (a top's edge, a stair, a hole) or lies beyond the strip its edge hides.
  * **A size.** Drop cells in a connected piece (8-connected) smaller than `DROP_MIN_M2` = 0.05 m²
    (20 cells) are no drop: flying pixels.

  A lower floor that a slope or a leaning face joins to the floor's height reads as its
  continuation. A candidate that is no drop is free where seen through in the band, else unknown,
  `floor_observed` 0.

  **What is no drop: the strip an edge hides.** A drop needs a surface below the band (map.md §6).
  From a camera `h` above a top whose edge is `d` away, the floor `D` below is seen only from `d · D
  / h` past the edge (0.5 m up, 1.1 m down: 2.2 `d`); the cells between hold no surface, so they
  stay free (seen through in the band) with `floor_observed` 0 and `height_m` NaN. A planner must
  not take a free cell with `floor_observed` 0 for floor.

  **Not a wall.** `inflate_walls` neither grows a drop nor grows a wall into one; in the features a
  drop bounds regions as an obstacle does and makes no frontier (it is not unknown), but it is never
  a jamb or a leaf: a chord "walled" by drops at both ends cut a free top 1.1 m wide in two regions
  with a passage between.

  **Resampling.** A coarser cell that covers a drop cell is a drop (its worst state is occupied;
  `floor_observed` 3 over 1 over 2 over 0), `height_m` the highest of its drop cells' surfaces.
* **The floor: one estimate per state** (map.md §5). `floor_z_m` and `floor_sigma_m` are the
  state's, estimated once at commit, before the objects are fused, which use the same
  two (`FusedMap.floor`): among the large horizontal planes of the fused cloud below every keyframe
  camera (`floor.standing_floor`),
  * the lowest one at most the floor step, `FLOOR_STEP_M` = 1.6 m, below the nearest one; without a
    plane, the lowest dense layer. The planes are looked for again among the points more than that
    step above the nearest one found, until there is none, each time with the shares below taken of those points. Such a later plane
    counts only when it stands out (`_stands_out`): the layer about it, ±4 % of its depth and at
    least ±2 voxels (4 cm), holds at least `FLOOR_STAND_OUT` = 1.5 times the points of the layer as
    thick just above it, and of the one just below. How planes lie to each other is read from their
    levels (the depth of their points), so each pass takes points away and the search ends; the
    floor's height stays the plane's distance below the lowest camera.
    * *Why.* The lowest plane alone is no rule: a square that looks down on a river beside it would
      have its floor on the water, 10 m down. The nearest alone is none either: over a table or a
      worktop that is the furniture, not the room floor. A robot that stands on the worktop gets the
      room floor too, when the images show enough of it.
    * *The constant.* What a camera looks down on and does not stand on is furniture, at most about
      0.95 m above its floor (a worktop); the next level down past a balcony or a landing is a
      storey, at least about 2.7 m. 1.6 m is their geometric mean, 1.7 × from each. The monocular
      scale's sigma is larger (0.65 in ln, a factor of 1.9), so a map of a wrong size can still take
      furniture for the floor (depth read too long) or the lower storey (too short, from 1.7 ×); the
      limits below say from which error. Both, 0.95 and 2.7 m, are assumptions, not measurements.
    * *Measured* (2026-12-27, the floor estimated again on stored maps, commit by commit): a square
      1.1 m below the cameras, beside a river 11 m below them, keeps its floor through four commits.
      The search takes 0.02–0.19 s a commit (0.19 s for 4.2 million points).
    * *The later passes.* They are for a far surface that holds so many points that the ground is no
      large plane beside it; on the stored maps they find nothing, the ground being found in the
      first. Looking right above the nearest plane, not only from the step above it, would find more
      grounds (the quay below) but takes furniture about 1.2 m high for the floor: `ainex-captures`
      scaled by 1.4 had its floor 0.55 m below the camera instead of 1.49 m.
    * *Standing out.* What a later pass sees is mostly walls. On 370 random rooms of points (2.5–9 m
      wide, floor 0.8–3.0 m below the cameras, walls seen from below them to 2.5 m above, point
      noise 3–50 mm, up to three boxes), put through the map's voxel cloud, the floor was wrong (by
      over 0.1 m and 7 %) in 32 without the test, a slice of the walls being the nearest plane, and
      in none with it. With the test on the first pass too it was wrong in 24: a noisy floor does
      not always stand out itself. A layer thinner than ±2 voxels can hold one voxel layer of a wall
      between two gaps and stand out by that alone. On 110 squares over a river that holds up to 40
      times their points the floor was right, to about 0.3 m, in 107.
    * *What it cannot decide*:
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
      * A surface within 1.6 m below the ground the cameras stand on (a quay, a terrace, a stair's
        half landing) is taken as the floor, at any scale. When it also hides that ground by its
        points, the ground is not looked for there, and a third surface within 1.6 m below it is the
        floor: a square 1.1 m below the camera with 1.4 % of the points, a quay at 2.5 m and a river
        at 3.9 m give the river.
      * A nearer ground hidden by a lower surface's points, when it is so uneven or sloping that
        no layer of it stands out: the three squares above.
      * A ground that holds no large plane (a climbing street) is no candidate, so a level
        surface far below it is the floor. While the images show only the far surface, it is the
        floor, until an update shows a nearer one.
      * Among cameras on several levels only planes below the lowest camera count.
      * A tilted far surface seen alone can read up to 0.5 m off, and a steep downhill street
        0.2–0.3 m.
    * *Not used:* the camera's height above a plane, whose limit would have to hold a person's
      1.7 m apart from a low camera on a balcony; the planes' extent, a long worktop's being a
      balcony's; the cameras standing over the plane, true of a phone held over a table; the
      previous state's floor, which would hold a wrong one and make the estimate depend
      on the order of the updates.

  The planes are those of the whole cloud (and of its part more than the step above a plane found,
  above) holding ≥ 50 % of the best one's points counted on the 5000-point
  sample they are fitted on (`MAP_FLOOR_SHARE`, `floor.large_planes`), at their distance
  below the lowest camera. Each must also hold `FLOOR_MIN_SHARE` (2 %) of all the cloud's points,
  counted on all the points on it.
  **Across updates** (map.md §6): a commit keeps the base state's `floor_z_m` while the new estimate
  lies within max(0.06 m, 3 × the new `floor_sigma_m`) of it (`FusedMap.floor`, the previous one in
  `state.json` `floor_z_m`; `floor.kept_floor`), so new frames do not flip the floor from update to
  update. `floor_sigma_m` is a robust standard deviation of the floor's own points' heights
  (`floor.floor_spread`: 1.4826 × their median absolute deviation, over the points within
  `FLOOR_SPREAD_M` = 0.12 m of the floor's level, under the robot (within `FLOOR_NEAR_M` = 1.0 m, horizontally, of a keyframe camera:
  walls and counters away from it at the floor's level do not count, while the floor's level is
  chosen on the whole cloud); 0.02 m (`FLOOR_SIGMA_DEFAULT_M`) with fewer than 200 such points. A
  map without a floor has `floor_z_m` null, and its grid an assumed one: the lowest of the volume's
  flat layers of enough points below the cameras, else
  1 m below the lowest camera (`derived.DEFAULT_CAMERA_HEIGHT_M`).
* **Stands** (map.md §6, Where the robot stood is free). The cell under every keyframe camera (and
  the disc of `footprint_radius_m`) is free whatever was seen; so is its blind disc: radius `h /
  tan(depression)` of the bottom row's centre ray at camera height `h`, that of its pose above
  the floor (0 when that ray looks < 2° below
  the horizon; at most 2 m). A disc cell stays occupied only when its highest surface in the band
  lies more than 0.10 m above the camera's lowest line of sight there (`h (1 − d / radius)`: a wall,
  a jamb, a table leg the camera could see), and only the cells the camera cell reaches without
  crossing those are freed. Every other cell of the disc is free, cells that rays already made free
  included, and those whose floor nobody saw get `floor_observed` 2. This is done at 5 cm for the
  features and again on the cells asked. **`blind_disc`** (`nav.blind_disc`, `navgrid.mark_stands`):
  `full` (default) as above; `footprint` frees the footprint's disc alone (the blind disc limited to
  `footprint_radius_m` is that disc; without the radius 400 `invalid_request` with `details.field`
  `footprint_radius_m`; a radius of 0 is the camera's own cell); `none` frees the camera's own cell
  alone, not the footprint either, which still decides `narrow`. Another word is `invalid_request`
  (`details.field` `blind_disc`). It is echoed in the header, is part of the answer's cache key, and
  the features are computed on the cells it frees. **Never over or past a drop**
  (`navgrid._past_drop`): a cell is not freed when it is a drop cell or the straight segment from
  the camera to its centre crosses the square of a drop cell, tested exactly against every drop cell
  in the disc's bounding box (a segment that only touches a square's edge or corner does not cross
  it). This holds for the camera's own cell and its footprint too: a camera over a drop cell (an
  arm's, past the worktop's edge) frees no cell. A disc cell before the first drop cell is still
  free by rule: with `full`, the strip an edge hides (Drops) inside a blind disc is free by rule,
  which `footprint` and `none` avoid.
* **Resolution.** Passages, regions and frontiers are computed at the volume's 5 cm whatever
  `cell_m` is asked (the layers are then resampled), so they do not change with the cell size.
* **Passages.** Through every free cell on the medial axis of the free space with a clearance below
  1 m, the chord toward its nearest obstacle and on to the opposite one, refined to the shortest
  within ±10°; kept when it lies in a wall — beyond both ends the obstacle goes on along the chord
  for 0.4 m, no free cell on the line, ≥ 50 % occupied (beside the line included) — and ≤ 2 m long;
  the shortest one per gap.
* **A chord must cut the free space** (`navgrid._separates`). Each chord (plain, after narrowing, or
  a door's) is cut together with the chords kept before it and judged within 3 m of its midpoint
  (`SEPARATE_M`), its sides voted as `features` votes (the commonest region 1–3 cells off its
  midpoint each side). *no*: its sides still connect, or one side has no part of 0.25 m²
  (`MIN_REGION_M2`) beside its midpoint: not kept, suppresses no other chord of the gap; *beside*:
  they were apart already (a chord beside a kept one): dropped; *pocket*: it cuts off less than 1 m²
  (`POCKET_M2`) on a side: suppresses the chords beside it and goes to the global test; *cuts*:
  kept. 3 m holds the detour around an obstacle beside a gap (within a door's width, 2 m, of it) and
  is less than a room, so a doorway is not judged through the room's other doorways before they are
  cut; chords that cut only together (two doorways nearer than 3 m) still go to the global test
  unless they cross a kept chord or lie beside one (`_together`). A door object takes the
  best-ranked chord that cuts, else the shortest of a door's width or walled that cuts, else its old
  pick for the global test, unless its midpoint lies within 0.3 m of a cut chord's; no door object
  gets a chord when one already found (cut, a pocket's, or an earlier door's fallback) passes within
  0.6 m of it. **Specks** (`navgrid._specks`): 8-connected occupied pieces under 0.05 m² (as
  `DROP_MIN_M2`) with only free cells around them count as free in the chord search — no chord ends
  on one, none is wall evidence — and stay obstacles for the regions and for `width_m`: the longest
  free run along the chord (`navgrid._blocked`, sampled every quarter cell), so a chair leg in a
  doorway still narrows it.
* **Pockets** (`navgrid._pockets`). A region under 1 m² (`POCKET_M2`) that a chord bounds is merged,
  smallest first, into its smallest neighbour across one of its chords, that chord dropped, until
  none is left: a niche, a corner or a slice of a corridor is no place of its own (1 m² is about the
  smallest room a robot is sent to, a WC; 0.25 m², `MIN_REGION_M2`, only drops slivers). A closed
  pit 1.1 × 2 m therefore has no passage (no narrowing; its halves are pockets), a 3 m one a single
  passage; a corridor is cut in parts of 1 m² at least.
* **Door objects' passages.** For each door-labelled object of the state that no chord passes within
  0.6 m of: through the free cells within 1 m of it, every 10°, the free chords 0.55–2.5 m wide (a 2
  m double door) across the gap (their midpoint at least 0.4 of their length from any obstacle) that
  lie in the door's wall line (`navgrid._door_walled`): beyond each end, along the chord for up to 1
  m, no free cell before 0.4 m of wall is seen (on the line or beside it, perhaps after a stretch
  hidden behind an open leaf), or nothing free at all (a wall wholly hidden), with the wall seen
  beyond one end at least; each end on an occupied cell, or on a jamb hidden behind a leaf (unknown,
  the wall going on beyond it). Of those, the one with most wall seen beyond its ends (the wall
  line, not a chord between two open leaves or across a room's corner), then the shortest; failing
  any, the shortest ending on occupied cells of a door's width (≤ 1.3 m).
* **Narrowest.** Each passage's chord is then replaced by the narrowest free chord beside it
  (from free cells, shifted along its normal by up to ±0.5 m, turned by up to ±20°, both ends on
  obstacles, its midpoint between the walled chord's jambs), of equal ones (within a tenth of a
  cell: leaves open at 90°) the nearest to the walled chord, so that an open leaf or a deep frame
  counts as an obstacle and the jambs stay on the wall line. Its ends, moved half a cell outward (a jamb's face lies inside the cell the chord ends on), are `jambs_m`, their distance `width_m`, its midpoint
  `centre_m`, `normal_deg` perpendicular to it from `regions[0]` to `regions[1]`. `kind`:
  `door` when the centre of an object labelled `door` lies within 0.6 m of its jamb segment,
  so `leaves` is not empty; else `opening`. `narrow`: true when
  `width_m < 2 × footprint_radius_m`, false when not, null without `footprint_radius_m`.
  `leaves[]` (largest first), one per such object, with its `object_id`: the open leaf the
  grid shows nearest the object's centre (within 0.5 m, `LEAF_MATCH_M`) — the occupied cells
  within the gap's width of the jamb line (off it by > 0.15 m), along it within 0.15 m of the
  gap, in a connected piece spanning ≥ 0.3 m — as its rectangle, else the object's box
  footprint; `intrudes` when it reaches between the jambs. An open leaf the grid shows that no
  door object names is no leaf. `leaf` is `leaves[0]` or null.
* **Passage sigmas** (map.md §6; `navgrid.passage_sigmas`). Each jamb's covariance is an own part,
  independent between the jambs, plus two correlated parts. *Own*, per axis: c² / 12 (c the answer's
  `cell_m`, at least the 5 cm the features are computed on) + D² / (2 n) +, when no occupied cell
  within one cell of the jamb was observed (n = 0), one more c² (`JAMB_UNSUPPORTED_CELLS`); D² the
  mean of (depth noise × horizontal distance to the jamb)² over the *observers* within 6 m of it
  (`MAX_RANGE_M`; every observer when none is that near), n the largest `observations` count of the
  occupied cells within one cell of it. *Common* (both jambs, fully correlated): σ_p², the mean of
  the observers' committed `sigma_pos_m`² over 3. *Scale*: s² a aᵀ, s the map's `scale_sigma_rel`
  and a the jamb's offset from the map origin (rank one, correlated between the jambs). The
  observers are the state's registered frames; the depth noise is 5 %
  (`MAP_DEPTH_REL`). `sigma_jambs_m` is the larger jamb √trace; `sigma_centre_m` √trace of (Σ₁₁ +
  Σ₂₂ + Σ₁₂ + Σ₂₁) / 4; `sigma_width_m` √(uᵀ(Σ₁₁ + Σ₂₂ − Σ₁₂ − Σ₂₁)u), u along the gap from jamb to
  jamb: the common part cancels, the scale's gives s × the jamb distance.
* **To a never-observed side.** A chord with a region on one side only — beyond it a sliver
  smaller than a region, then unknown — is a passage `regions [a, null]` when a frontier has a
  cell within 1 m of its centre (`PASSAGE_FRONTIER_M`), not more than 0.1 m behind the jamb line;
  `frontier` names it (null otherwise), and `normal_deg` points toward the unobserved side.
  Without such a frontier (the far side seen and closed) it is no passage. The narrowest-chord
  search never ends a chord on an unknown cell: where nothing was seen there is no jamb.
* **Door objects** (map.md §5, §6). `door`, `doorway` and `gate` are labels like any other. Two
  labels count here, the one the objects read gives (`service.labels.chosen_label`) and the client's,
  compared as labels are (`normalize_label`); the objects with `door` as either, whatever their shape, are the leaves
  of the passages near them and say where to look for one.
* **Regions.** The chords are cut out of the free cells; each connected part of ≥ 0.25 m² is a
  region (a chord whose two sides stay connected is dropped). `polygon_m` its outer boundary,
  `coverage_share` its cells with `floor_observed` 1 over its free cells plus the unknown cells its
  boundary encloses (holes filled).
* **Frontiers.** Free cells next to an unknown cell (or the grid's edge), in 8-connected runs of
  more than 0.3 m; `region` the region most of its cells belong to (cells on a cut: the nearest region).
* **Ids.** `maps/<name>/ids.json` registers every region, passage and frontier answered; a new one
  takes the id of the registered one of its kind whose centre lies within 0.75 m (regions, area
  within a factor 2), 0.3 m (passages) or 0.5 m (frontiers), else the next id.
* **Objects.** The objects read (O8) asks `nav.object_regions` for each object's `region`
  (`navgrid.object_region`), by its footprint and the outlines of the default grid's regions alone,
  not by their cells. The stands come from the map's own detections (`MapObject.views`, without
  those that lie mostly on ignored pixels), when the answer is computed: a map made with oms/4.0
  has them too, and its first objects read computes its answer anew.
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
  own) giving nothing anywhere, while the models see the image unaltered: no detection (one with more than half
  its mask on them is dropped, `IGNORED_DETECTION_MAX_SHARE`), no point, no beam, no depth, no
  mask pixel. For a camera that is not its canonical pinhole, the pixels of that pinhole the
  image does not reach are ignored too, and the pixels of the image that pinhole does not cover
  give nothing (as in a map). A canonical JPEG reaches the models as sent,
  so its detections are an update's of the same frame. An image, depth image or mask that is not
  the camera's size is `invalid_request`: there is no input status here.
* **Depth.** The depth image (only a frame analysis takes one), read with the request's
  `depth_scale_m`, when it holds a value; else the monocular model's on its 640 px grid
  (`MONO_GRID_SIDE`).
* **Frame of the outputs.** The level camera frame (api.md §7): the camera at the origin, z up along
  the gravity the model sees (GeoCalib, refined by the floor plane), x the camera's heading
  (`placement.first_pose`, the rule that also fixes a map's frame). `T_level_cam` is that rotation.
  A request with `map` reads the map's camera and labels from its current state, held until the
  answer ends (*Map state*); the `Analysis` body has no `updated_at`.
* **Scale.** `depth` (σ 0.01, `DEPTH_SIGMA_REL`) with a depth image; else `monocular` (σ 0.65,
  `MONOCULAR_SIGMA_REL`), the model's own metres. The map's own scale is not used: an analysis has no
  place in the map, so nothing ties its depth to the map's.
* **Floor.** The frame's own (`floor.own_floor`): the lowest of the large horizontal planes that its
  depth shows; without one unknown: no object is dropped as the floor, and every beam of the range scan
  is `unseen`. A floor guessed at a fixed height would show a robot obstacles and free floor that no
  measurement supports.
* **A tilted depth.** A monocular depth's floor can lean from the camera's true up axis: on 15
  frames of a humanoid's head camera (2026-11-15; 0.37 m high, 18.7° down) by 2.9–8.1°, median 5.2°,
  against the robot's own up axis. The estimated gravity is refined by that same floor, so the level
  camera frame leans with the depth and the floor stays out of the obstacle band.
* **The error of up** is in no sigma (high_level_spec.md §9): one photo's gravity is off by a median
  of 1.6–3.6° per set of example photos and by up to 37°, too far from a normal distribution for one
  sigma to describe it. At 3 m, 3° move a surface by 0.16 m in height.
* **Objects.** The detections are lifted and filtered as a keyframe's (`map_objects.observe`:
  exclusive masks, no support fringe, no floor named as an object, nothing nearer than 12 cm, no
  mask over 40 % of the image), boxed as a sighting is (`map_objects.fitted_box`); a box under 3 cm
  (`MIN_OBJECT_M`) is no object. The detector is asked from `request_floor(min_score)` (0.5 from the default threshold up, 0.05 below it), overlaps are
  resolved among everything it returns, and only then are the objects below `min_score` dropped: an
  object never depends on the threshold. The closer look and the label scores of a map update
  (`look_closer`) are not run: one detector call per frame. `sigma_centre_m` and `extent_seen` are a
  map object's with this one sighting (the pose's sigma taken as 0; no support plane is looked for,
  so `z` is `full` only when seen from the side). `detected_as` is the one label. `bbox_px` is the
  bounding box of the object's pixels (its `mask`: its exclusive mask, without ignored pixels), in
  the pixels of the image as sent, as `[x_min, y_min, x_max, y_max]` with the maxima exclusive; an
  object without a pixel there is not returned.
* **Ids.** Every detection takes a local id from 1 000 000 in the detections' order
  (score first). Its `color` is the palette colour of its rank (1 000 000 takes id 1's:
  the palette is built id by id), so it stays a pure function of the id.
* **Labels.** Prompts are the default vocabulary, the map's (`map` given)
  and `labels`, equal ones once (`detect.prompts`); with `labels_only` the labels alone,
  equal ones once, a label equal to a default one in the wording the detector knows for it
  (`detect.own_prompts`: `computer mouse` is shown as `mouse`). The background prompts (`wall`,
  `floor`, …) are then not shown, and a detection named as one is never reported. A detection's
  `label` is the first client label equal to its label (`analyse.client_form`), in the client's
  form (trimmed), else the label as the map reports it.
  `matches` compares by map.md §5 equality on those labels; `labels` (an empty list too) adds
  `objects` and `matches` to the answer. `labels_only` without labels, or with an empty list, is
  `invalid_request` (`details.field: "labels_only"`).
* **Candidates** (`matches[].candidates`). The detector scores every candidate box under every prompt of
  the pass and passes on only the best; its head keeps the other scores of the boxes that it selects
  (`seg_yoloe._keep_candidates`), and the detection call returns those under the client's labels.
  They are thus on the scale of an object's `score`, and also below every threshold: a returned
  object is a candidate of a label from any score above 0 on. No second pass is run. What labels
  cost is their text embedding, once per label (`MAX_CACHED_LABELS`, 4096 of them are kept).
* **Points.** Every pixel with a valid depth that is no flying pixel (the cloud's edge rule) and
  not ignored, with the id of the object whose points it was lifted into (the pixels a mask
  loses in lifting stay 0) and its colour; one point per `voxel_m` voxel (the first), all of
  them with 0. There is no cap.
* **Range scan.** One beam per bearing k × `bearing_step_deg` in (−180, 180], the whole circle (a
  beam the frame does not see is `unseen`), each holding the points nearest its bearing; when the
  step does not divide 360 the two end beams share what is left at ±180. At least 0.1° (3600 beams;
  smaller: `invalid_request`). `obstacle`: the nearest point within `z_band_m` above the floor and
  above the floor band (max(0.06 m, 3 × the floor's sigma), which is floor, map.md §6); else
  `floor_end`: the farthest point within the floor band; nearest and farthest are the beam's third
  point, so one or two flying pixels are no surface. Ranges are horizontal, from the camera, with no
  cap. `z_band_m` needs its top above its bottom. **Beams that are not sure**
  (`reconstruction.pointcloud.supported_pixels`, `analysis.range_scan`). Only the points of
  supported pixels hold a return: a valid depth more than `BEAM_MARGIN_PX` = 3 px (Chebyshev) from
  every pixel without depth (the model's low-confidence pixels, which MoGe's validity mask leaves at
  0 — its mask is binary, so this is the confidence there is; a sensor's holes; ignored pixels,
  whose border is a depth edge: 4 px in all) and from every depth edge (the flying-pixel rule, a 4 %
  jump in a 3 × 3 window), and outside the image's outer `BEAM_BORDER_REL` = 2 % of its larger side
  (13 px on the 640 px grid). A model's depth blends across an occlusion over a few pixels, wider
  than the 3 × 3 window, and its depth bends at the border (up to 6 % in the outer 15 %, which is a
  scale error, not a phantom; the band here only drops the outer rows and columns where the bend and
  the resampling are largest, keeping the beams of the whole field of view). An obstacle return is
  the nearest point whose window — itself and the points up to max(`RETURN_TOL_M` = 0.05 m,
  `RETURN_TOL_REL` = 5 % of its range) beyond it — holds at least `MIN_BEAM_SUPPORT` = 12 supported
  points, its range that window's third point and its `support` their number; a floor end needs as
  many supported floor points in the beam, all of which hold it (`support`). A beam whose returns
  are all unsupported is `unseen`, `support` 0, never a short-range `obstacle`; one with no
  supported obstacle return but a supported floor is a `floor_end`. 12 pixels: a 1° beam is 4–5 px
  wide at the image centre on the 640 px grid at fx 270 (0.5 px at the 0.1° minimum step), so a wall
  or a chair leg at a few metres holds tens to hundreds of pixels, while a phantom of a few pixels
  along an edge does not; walls in two rendered rooms hold 30–900.
* **Depth output.** The schema's `Binary` (`uint16`, the image's rows × columns, 0 = no value)
  in millimetres (metres = value × 0.001, fixed, whatever the request's `depth_scale_m`, with
  which the input is read; a non-finite value is 0, beyond 65.535 m it saturates), at the outputs' scale, on the pixels of the image
  as sent (nearest); a monocular depth is resampled from its grid.
* **Depth sigma** (output `depth_sigma`). σ(ln z) per pixel of `depth`, `uint16`, value × 0.001
  (`SIGMA_OUTPUT_UNIT`), 0 where `depth` is 0, on the image as sent: hypot(`scale_sigma_rel`, the
  depth's own relative noise: `analyse.MONO_DEPTH_REL` = 0.05, `SENSOR_DEPTH_REL` = 0.01).
* **Concurrency.** The request runs in the service's thread pool beside the job worker; its
  inference requests are interactive ones, served before a job's waiting fusion requests
  (inference.md, Health: the lanes). The gravity comes with the monocular depth
  (`Backend.infer`), so every analysis asks for it, also beside a depth image.
* **Timings.** `timings.analyse_per_frame` is the analysis stage of each request (the
  `Server-Timing` stage `analyse`), upload and validation aside.
* **Measured** (2026-11-13, M3 Pro, heavy lock held, a scratch service on the resident inference
  server, `examples/ainex-captures` at 640×480 with the camera inline, no depth image: monocular
  depth, gravity and detection): 1.33–1.70 s per frame with objects, masks, points, range scan and
  depth (median 1.4 s; upload and validation 1–2 ms). The first request with new labels took 3.4 s
  (labels alone) to 6.5 s (the service's first request, the defaults with three labels): the
  detector embeds each label once (`server/models/seg_yoloe.py`), so only labels it has not seen
  cost that. The C12 target is 3 s under load.

### Monocular scale sigma

`MONOCULAR_SIGMA_REL` = **0.65**: one sigma of the natural logarithm of the monocular depth's scale
(MoGe-2 ViT-L as the service runs it, given field of view), measured against truth on 2026-11-13 (M3
Pro). It is what `scale_sigma_rel` says of a new map, and of an analysis without a depth image:

* **Data.** 93 frames with a known camera height: 55 keyframes of the client's maps (a 640 × 480
  camera 0.355–0.37 m above a kitchen floor, pitched 10–35° down) and 38 frames of
  `examples/ainex-captures` (the robot on the worktop, 0.34 m above it). The widest horizontal plane
  below the camera in the model's depth over the true height is the frame's scale error.
* **Result.** Floor frames read 1.86 × (median; p10–p90 1.10–3.23, worst 3.55), worktop frames
  0.71 × (0.57–1.15): no fixed sign, a bias (+0.62 in ln on the floor, −0.34 on the worktop)
  with a frame-to-frame spread of 0.2–0.4 inside each set. The pooled RMS of ln(ratio) is 0.62.
* **Coverage.** σ(ln) = 0.65 covers, pooled, 70 % of the frames within 1 σ and 100 % within 3 σ (100
  % already within 2 σ). 0.10 would cover 6 % within 1 σ and 22 % within 3 σ; 0.50 covers 100 %
  within 3 σ but fewer within 1 σ, 0.80 more than the 1 σ share calls for.
* **Why constant.** No truth-free cue (crop or model disagreement, the model's own field of view,
  pitch, floor share) predicts the error with the same sign on both sets, and the error is shared
  by a scene's frames, so averaging them does not reduce it: the sigma never shrinks with the
  number of frames (map.md §1).
* **Limits.** One rendered kitchen, one camera, one height: nothing measured at eye level or on
  a real camera.
* **On whole maps** as they are made now, the true size over the map's was 0.48-0.52 with an arm's
  camera over a plain wooden worktop, 0.76-0.93 over a granite one, and 0.71-1.22 in rooms. So
  distances come out from 18 % too short to 2.1 times too long. The least sigma of which every one of
  them is within three is 0.36; the RMS of the errors at the ends of these ranges is 0.62. With so few
  scenes, all of one kind of worktop off the same way, the constant stays at 0.65.

### Derived data

What the grid and points read is derived from each state once, in the job, before the commit takes
effect (`Store.preparing` → `Derived.prepare`, from the state's record, its mapper map and its
cameras): the files below and the answers of the default grid (5 cm, the default band) and of the
objects read. A read never waits for a derivation (high_level_spec.md §8): derivations hold only
their own state's lock. A state's loaded parts and read answers per parameters (`ANSWERS`: 16 keys;
the first read computes, concurrent ones wait for it) stay in memory until the state is deleted:
with the next commit, once no read uses it. After a commit, the worker computes the last two
distinct grids (`GRIDS_KEPT`) asked of that map with parameters of their own, the most recent first
(`Derived.published`, `Api.grid_asked`; map.md §6, After a commit): two, so that the operator's
console does not displace the robot's grid. A state that preparation could not derive (an error) is
derived by its first read. Under `states/<id>/derived/`: `volume.npz` (the volume of the state
before plus the new frames' rays), `cloud.npz` (map frame), `meta.json` (the floor and the objects
labelled `door`) and `objects.json` (the objects read's answer); `birdseye.png` with `birdseye.json`
are added on first use.

The volume in memory: one `Volume` of a long street is 145 M voxels, 1.4 GB (2.4 % of them seen).
Reading its layers takes slabs of rows (`navgrid.LAYER_VOXELS`), not arrays of the whole volume;
growing it uses memory mapped apart, given back at once (`navgrid._grown`: the allocator kept the
freed copies of every step); and the volume of the state a job extends is read apart, for
that job only.

### Bird's-eye image

`GET /api/maps/{name}/birdseye.png` draws the map from above (`service.birdseye`,
`mapping.birdseye.render`): an orthographic view along +z, image right map +x, image up map +y, 1 cm
per pixel or the smallest 1-2-5 step that keeps the drawn extent within 2000 px, with a 24 px
margin; the fused cloud (each pixel the highest point; left out is everything from 0.15 m below a
ceiling or roof up: the lowest 15 cm layer, 0.10 m or more above the highest camera, that holds
twice the points of the median layer and covers 35 % of the map's 25 cm cells,
`birdseye.CEILING_*`), every confirmed or moved object of its objects read (not the struck ones) as
its footprint outlined in its display `color` with its id. No camera is drawn, and the extent is
that of the cloud and the footprints. `GET /api/maps/{name}/birdseye` [`Birdseye`] gives `width`,
`height` and `pixel_to_map`, which maps a pixel's centre, by its column and row indices `(u, v)`, to
map `(x, y) = A (u, v, 1)`. The PNG's text metadata records the same `map`, `updated_at`,
`pixel_to_map` and its inverse `map_to_pixel`, the map's `scale_sigma_rel` (a
JSON number; C2: every metric output carries its scale), plus `Description`,
`metres_per_pixel` and a `legend`. Both are drawn once per state and kept (`derived/birdseye.png`,
`birdseye.json`); files kept from an earlier drawing (`service.birdseye.DRAWING`) are drawn again.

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
  `floor_z_m ± floor_sigma_m` and the like (`fields.mjs` `SIGMA_OF`); a located camera's position and height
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
  * The service's one limit on an update's size is `routes.UPLOAD_CAP_BYTES` (512 MiB a request) and
    the free disk (3 times the upload); it limits no frame count. The console splits an update, and
    refuses a locate, at the cap less 1 MiB, and counts 2 KiB an image for its JSON and headers. Polls stop while the page is hidden, so a split set waits
    until the page shows.
  * EXIF focal length: `fx = f35 / 36 × the longer side`, as the evaluator; a guess starts at 60°.
    The camera id is `console-<W>x<H>-<hash of its values>`: the same lens gets the same id, another
    one another id, and `camera_conflict` cannot arise from the form.
  * Upright copies are JPEGs of quality 0.95 made by the browser, without EXIF.
* **Browser tests** (ui.md §11): `tests/browser/test_console_browser.py` (marker `browser`), through
  Playwright with Edge, else Chrome, else Playwright's Chromium, against the service with its
  offline mapper double on an ephemeral loopback port; skipped when Playwright or a browser is
  missing. Playwright is not a dependency of the package nor of the default `dev` group: it is the
  opt-in dependency group `browser` (the Python package only; never `playwright install`, the test
  launches the Edge or Chrome already in `/Applications` by channel), run as `uv run --group browser
  pytest -m browser`. The offline gate does not run it. ui.md §10 "Time to a first view" is its test
  on a synthetic house-sized map (module fixture `big_house`): 500 frames on a 12 m square, 0.5 m
  apart and turning, with 24 objects (four frames come from an update, the others are copies of
  their rows at poses of their own); from the navigation's start (the page's `performance.now()`) to
  the plan view drawn with all its objects takes at most 3 s. Last run 2026-12-29: 18 of 18 passed,
  in headless Edge on macOS, against the backend double.
* **Why the console is specified as it is.** The reasons behind the requirements of ui.md and
  api.md §10 (the requirements themselves are stated there; this table only records why):

  | # | Decision | Reason |
  | --- | --- | --- |
  | D1 | The operator is a second audience, not a second client. The console is one more consumer of the public API. | The operator then checks exactly what the skill's scripts read, and the scope test stays one question: which contract row needs it. |
  | D2 | The console creates, updates and deletes maps and cancels jobs, on an explicit action only. | The operator has to tend maps without a command line. The skill stores positions and object ids, so a write behind its back can break what it holds: hence the confirmations and the warning of active jobs. The service has no authentication, so the console opens nothing the API did not. |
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

`/api/health → timings` defaults before any measurement (`service.timings.DEFAULTS`, seconds, M3 Pro):
registration 1.5 and fusion 6.0 per frame, checks 0.02 per frame, job overhead 0.4, commit and
derivation 0.01 per keyframe of the committed map, locate 4.0 per frame, frame analysis 1.5 per frame,
grid read 0.5, objects read 0.1. Each kind keeps its last 50 measurements in
`<data>/oms/timings.json`; a job records its frames' mean.
A prediction adds up a job's phases, each measured as run (`Timings.predict_phases`):
`job_overhead` (per job: clone, save, commit) + `checks_per_frame` × frames sent +
`registration_per_frame` × frames the checks keep +
`fusion_per_frame` × frames kept (measured as the mapper's fusion plus the objects and the save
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
The state's `mapper/` is the mapper's folder:

| Path | Contents |
|---|---|
| `state.json` | The keyframes (pose, sigmas), the scale and the floor. |
| `kf/<id>.jpg`, `kf/<id>.depth.npy`, `kf/<id>.ignore.png`, `kf/<id>.npz` | Per keyframe: its canonical image, depth grid, ignored pixels and features. |
| `cloud.npz` | The map cloud. |
| `objects.json` | Object state (evidence, votes, ids). |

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
| MoGe-2 ViT-L normal | Metric point map, depth and validity, intrinsics: frame analysis, and the metres of a new map. Its normal head is not loaded: nothing reads its normals, and the other outputs are the same without it. |
| GeoCalib (pinhole) | Gravity direction with uncertainty. |
| YOLOE-26x-seg with the MobileCLIP2-B text encoder | Open-vocabulary instance masks over `segmentation/data/default_labels.txt`, a curated list of LVIS and COCO nouns. |
| LoopMap, in a process of its own | Poses and depth of a few images together (*LoopMap*). |

The device is MPS when available, else the CPU, with a per-process MPS memory cap of 100 % of
Metal's recommended working set. After each request the GPU thread measures the memory; after a
failed one, or with the memory in use at 90 % of the cap or more, it first frees Python's cycles and
the allocator's cache. The server is `degraded` while the last request ran out of memory, while the
memory in use stays at 90 % of the cap or more, and while LoopMap's process is not loaded (it loads
again after a call that failed or was cancelled; one that does not load stays so until the next
call): requests are still accepted, and `GET /api/health` tells why. A request the device runs out of memory for answers HTTP 500 with the error
`out_of_memory`, and the job fails with it. MPS is not thread-safe, so every model call runs on one
GPU worker thread (loading, warm-up and every request; a failed request's traceback frames are
cleared there, so the tensors they held are freed on that thread too). The queue holds 8 jobs;
beyond that the server answers HTTP 503 and the client retries. Only GeoCalib's network runs there:
its Levenberg-Marquardt refinement, which synchronised with the CPU at each of its 30 steps (about
0.3 s per image of that thread), runs on the CPU on one of two other threads (`CpuFinish`), with CPU
tensors only. torch lives only in the server process and in LoopMap's.

### LoopMap

[LoopMap](https://github.com/facebookresearch/loopmap) places the images of the maps. Its code and
weights are not in this repository. Its licence is the FAIR Noncommercial Research License v1: research
only, **the outputs (poses, depth, so the maps built with it) included**.

* *Installing it* (1.3 GB, and 4.6 GB of weights) is accepting its licence; the service never
  downloads it. From this repository's folder:

  ```sh
  P=~/oh-my-slam-data/ports/loopmap && mkdir -p $P
  git clone https://github.com/facebookresearch/loopmap $P/repo
  git -C $P/repo checkout 7f1723b2d8b5a0f3895d989c10513406e456e738
  uv venv --python 3.12 $P/.venv
  uv pip install --python $P/.venv/bin/python -r src/oh_my_slam/server/models/loopmap.txt
  uvx --from huggingface_hub hf download facebook/loopmap model.safetensors \
      --revision 62fda9617533dc0da792a8ac0062b5fb86dfd051
  ```

  `OH_MY_SLAM_LOOPMAP_HOME` names another folder. The inference server checks the commit, the sources
  and the weights as it starts. The versions listed are those measured on the serving machine; a CUDA
  host needs the torch build of its CUDA (not measured there).
* *Its process* (`server/models/multiview_loopmap.py`, `run_loopmap.py`). One offline process in
  LoopMap's own environment. It is loaded with the server and stays loaded; the server is ready 6.5
  s after its start with LoopMap alone. It holds 3.7 GB, up to 4.8 GB after 20 images, and runs out
  of memory at Metal's recommended working set (`PYTORCH_MPS_HIGH_WATERMARK_RATIO` 1.0) instead of
  swapping. The images, the model and its settings are those of LoopMap's own `from_checkpoint`, and
  so is the answer, bit for bit. A call that gives no answer (an error, a cancel, a crash, or 300 s,
  `TIMEOUT_S`) ends the process, and a new one loads at once; a cancel is answered in 0.04 s. A
  server that is killed leaves the process only until the call in hand is done.
* *Images of several shapes* (`run_loopmap.framed`). LoopMap brings every image of a call to the shape
  of the first, so one of another shape went in squashed: a second camera's group then came out turned
  by 5° to 13° and 0.7 to 1.5 times as large. Now each is resized in its own proportion, its longer side
  to the 384 pixels that it has alone, into the middle of a grey frame: the smallest of whole patches
  (16 pixels) that holds them all, whatever their order (640×360 with 640×480: 384×288; with an upright
  image: 384×384). LoopMap resizes such a frame no more, so each image covers whole pixels of the depth,
  and these are cut out before the answer leaves the process. The shorter side is rounded to a pixel,
  which its stated lens takes into account (`Intrinsics.resized`). Images of one shape go in as they are.
* *Times* (M3 Pro, 2026-12-28): 1 image about 2.2 s, 2 images 2.4 s, 5 images 4.7-5.0 s, 6 images
  5.7 s, 20 images 12.2-14.7 s, 32 images 33 s.
* *Turns* (`server/turns.py`). The process is suspended while an interactive request needs the
  device: at most 4 s at a time (`PAUSE_MAX_S`), then it runs for 0.5 s (`RUN_MIN_S`). It waits for
  the device after each attention and linear layer (`run_loopmap.short_queue`; the answer is the
  same), so that little is still queued there when it is suspended. Two LoopMap calls do not
  interrupt each other: a locate waits for an update's call in hand.
* *Requests that hang.* Every other request to the inference server ends after 900 s
  (`client.REQUEST_TIMEOUT_S`); the job fails with it.
* *Focal lengths* (`service.focal_check`, api.md §4 `focal_warnings`): LoopMap's own estimate per
  view against the one sent, both in the terms of the camera's `fx` as sent, over at least 8 views (`MIN_VIEWS`) that agree within 3 %
  (`MAX_MAD_REL`), warns from 8 % (`MIN_DEVIATION`). The warning places and rejects no
  image differently; how far each call's lens is off counts in *How far the cameras travelled* and
  *The stated lens*.

### Ownership

import-linter contracts in `pyproject.toml` and `tests/unit/test_ownership.py` enforce it:

* `service` owns the HTTP layer (`server.sh`): routes, validation, jobs, the maps' states and
  per-input status. Nothing imports it; it reaches the models only through the mapping,
  reconstruction and segmentation APIs, and the inference server through its client and lock.
* `mapping` owns registration, fusion, objects, the mapper's store, the bird's-eye renderer and what a
  frame analysis computes of one frame (`mapping.analysis`: its objects, points, range scan
  and monocular scale; `service.analyse` decodes the request and builds the body). It reaches
  the inference server only through `reconstruction` and `segmentation`. Its object fusion is
  `mapping.map_objects.fuse_objects`.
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
* `grid.drops` is measured by the replay on episodes whose robot stands on a worktop whose hello
  block gives its extent (`worktop.bounds`); the reference run reports it `not_measured`
  (`tools/replay_eval/README.md`). `analysis.label_match`, `analysis.label_candidates` and
  `analysis.labels_latency` are measured by the replay only: keyframes are analysed with the truth
  labels of the objects in view, and without them.
* `frame.up` is measured by the replay, on its episodes and on the recordings of `--up-recordings`,
  and `update.error_by_camera` on the recordings of `--camera-recordings`. Heights that a recording
  holds are never sent.
* **What the targets measure without poses in the requests.**
  * `gate.warping_rejected` (1.0) and `gate.others_accepted` (0.9): an update warps by the poses
    its job answers. A warping update is rejected by `max_rejected_share` or the hard limit only:
    `max_displacement_m` / `_deg`, `max_residual_m` and `max_gauge_shift_m` read 0, since a stored
    pose never moves. Nothing else detects a slip: it goes in as the newest state (map.md §3).
  * `analysis.range_scan_error` and `analysis.label_match` place an analysis through `T_level_cam`
    and the truth pose, so they measure its own levelling too.
  * A metric that compares the map with the truth uses a transform fitted on the answered poses,
    once the registered cameras span 0.5 m (evaluation.md). An episode that never spans it (one
    image, only turns on the spot) does not measure them.
  * The missed targets are listed in *Known limitations*. None is lowered. The replay with the
    simulator's truth has not run with LoopMap yet, so whether the targets that need the
    simulator's truth (`grid.*`, `passages.*`, `objects.*`, `scale.*`, `locate.*`) are met is not known.
* **Machines.** Both evaluators take `--machine NAME`: `serving` (the default) is the serving
  machine where targets are measured (high_level_spec.md §10); any other name (an M4 Max, a CUDA
  host) labels the result (`machine` in the result, and the summary's first line) as reported
  separately. The reference evaluator compares a run only with a baseline of the same machine: by
  default `baseline_reference.json` for `serving`, `baseline_reference-<machine>.json` for the
  others, and a baseline of another machine is not compared (an error says so). The service runs on
  CUDA hosts (Linux x86_64, installed by `uv sync` from the same lock: *Install*): the inference
  server picks MPS, else CUDA, else the CPU (`select_device`), and off macOS its runtime files and
  weights are under `$XDG_CACHE_HOME/oh-my-slam` (by default `~/.cache/oh-my-slam`) instead of
  `~/Library/Caches/oh-my-slam`.
* **Reference captures' cameras.** `examples/ainex-captures` carries no EXIF; its photos fit fx = fy
  = 430 px (420-440 in three independent measurements; 537 pairs: median epipolar residual 2.5 px at
  430, 7.9 px at 270 px).  The robot client's own episodes keep the camera they state.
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

The capture names encode the **commanded** head motion as `NNN_<motion>_<tilt>.jpg` (a name that
does not follow it is an error):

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

* **Not measured yet with LoopMap**: the targets that need the simulator's truth (*The evaluators*).
  50 of the robot's recordings (813 images, 128 updates) were sent through oms/4.0 and oms/5.0, and the
  cameras compared with the true ones after one factor per map. Both placed the same 682 images in the
  same time. Above tables the cameras were 11.8 mm (4.0) and 0.9 mm (5.0) off in the middle, and the
  size of later updates 12.5 % and less than 0.1 % off their map's; in rooms 11.9 and 9.8 mm, and 5 %
  with both. In no recording was 5.0 worse by more than 5 mm and a fifth in the middle, in 20 it was
  better by that much.
* **Ceilings.** The 3-D view opens at full height, so from above the ceiling hides the rooms; the
  console's *Clip* slider takes it off.
* **Targets that are missed** (`examples/targets.json`; M3 Pro, 2027-01-02, with the example maps; the last three rows from earlier runs):

  | Target | Asked | Measured |
  | --- | --- | --- |
  | `locate.latency_idle` | ≤ 2.0 s | 5.2 s |
  | `interactive.latency_under_load` | ≤ 3.0 s and ≤ 2 × idle | a locate up to about 15 s beside an update of up to 12 images, 36 s beside one of 40, 2.9 × idle; a dry run of 5 images 11.5 s alone |
  | `operator.console_load`, its `locate_s` | ≤ 2.0 s | 5.3 s |
  | `reads.latency` | ≤ 0.5 s | 1.6 s |
  | `jobs.eta_accuracy` | ≥ 80 % | 43 % |
  | `grid.camera_cells_free` | 100 % | 9.6 % |
  | `features.region_set` | 100 % | 99.9 %: 1 of 1224. Of the two rules it checks, only the one for frontiers can miss: a free spot too small for a region, behind a thin obstacle, borders none (map.md §6), but the check counts any frontier within two cells of a region |
  | `objects.centre_error` | ≤ 0.10 m | 0.14 m |
  | `objects.label_agreement` | ≥ 95 % | 73 % |
  | `update.sigma_containment` | ≥ 99 % | 96.5-99.3 % |
  | `scale.error_by_direction`, its `error` | ≤ 0.10 | from 0.18 too short to 1.1 too long (*Monocular scale sigma*): the images alone do not say how large a scene is. The other part, within 3 × `scale_sigma_rel`, is met |
  | `gate.warping_rejected` | 1.0 | not met: a warping update goes in as the newest state (*The evaluators*) |

  A locate is that slow because it waits for LoopMap: its own call, and under load the
  update's call in hand, which takes 33 s (47 s at worst) with 32 images. Nothing works around it.
* **What lies in another** (`inside_of`). In synthetic scenes (bowls and boxes 14 to 30 cm wide and 5 to
  12 cm deep, 25° to 80° down) 255 of 331 things were found in theirs and one in a wrong one. The
  others are mostly things whose foot no camera saw, behind the side of a deep container: they get no
  `inside_of` and are said to rest on what the container stands on. A thing beside the round one it
  seems to lie in, at the corner of its box, may be said to lie in it, and so may one that stands under
  a table within 8 cm of a leg: a leg and the side of a container look the same to the rule.
* **Flat things on the floor** (a rug, a sheet of paper, a key, the flat inside of a tray seen
  without its rim) are objects whatever their height (map.md §5), but those that the depth does not
  tell from the floor are missed (*The floor named as an object*): nearly all below 8 mm; at 8 mm
  three of ten on a table and four of ten on a floor 1.5 to 3 m away, where one of nine is missed at
  1 cm. So is a low thing when more of what is around it within the floor band is a wall (of a room
  or of a box, seen from low down), or the level tops of other things, than the floor.
  Bare floor may still be listed where the depth bends it up by 1 to 3 cm, or where a detection of
  it takes in things standing on it that were not detected themselves: of the 13 detections of the
  table top itself in recordings from above it, 2 were kept and one made an object (measured with
  the former least-squares plane).
* **A table whose legs were hardly seen** has a box that ends above the floor, and `supported_by` is
  null.
* **A see-through object that was taken away** stays in the map: the images that no longer show it cannot
  be told from those that look through it.
* **A long worktop** may be listed as several objects, one for each part that the images show.
* **Glass panes.** They are not reliably detected, and the geometry behind one is not reliable: the
  scene beyond a pane may appear on the pane itself, in the points and in the grid.
* **Places that look alike.** Images that agree on a wrong place, in twin rooms or along a repeating
  wall or floor, are not told from right ones: nothing looks for repeated texture, and a locate knows
  only the rivals among the images it asked about.
* **A wrong answer where the map's images disagree.** The newest images of the map then place the
  new ones, however many older ones say otherwise, on the place as on the direction, and nothing
  tells an outdated map from a distorted answer of LoopMap. In the recorded runs the 35 images that
  a single one placed were within 0.15 m. Their `sigma_pos_m` does not say that another image of the
  map contradicts them; a locate names the other place as a rival.
* **A second camera that shares little with the first.** With enough in common its images go in well: two
  robot arms with 640×360 and 640×480 images were at most 1.5 mm and 0.03° off each other, whichever
  began the map. In a sparse survey in which things were moved meanwhile, half of the second arm's
  images were refused and the others went in 0.65 times as large and 143 mm off, with a `sigma_pos_m`
  of about 20 mm: it does not say that a whole group hangs on few or contradicting matches.
* **Strangers of one place beside a good image.** Images that show nothing of the map but share
  details with each other (one image sent twice is enough) go in with a good one when LoopMap holds
  one of them together with it, in a first update too. They then stand at a wrong place with a small
  `sigma_pos_m`. Of 70 updates built that way, LoopMap put such a group wrong in 4, by 0.8 to 5.5 m
  and up to 178°. Asking for an unbroken chain of shared details or surfaces to the map would refuse
  all 4, and 14 more of the 172 images that the double-wall episode places rightly.
* **Directions of hand-held photos** are less exact than the robot's, and `sigma_rot_deg` (1.2°) does
  not say so. The turn between two images is off what their matches and depths say by 2.6° (median)
  and 5.6° (p90) on `examples/camera`, taken through a wide-angle lens, by 1.6° and 7.4° on
  `office_sequence`, and by 0.5° and 1.5° in the robot's rooms. There this measure is itself 0.7° and
  1.8° off the truth, 13° at worst, so single large values say little.
* **A camera on an arm** that looks straight down at a table is placed less exactly. In the one
  recording of one, 6 images, the directions were 3.0° (median) and 5.0°
  (worst) off, the turn between two images up to 6.9°, and the positions 1.5 cm and 6.4 cm, up to 3.1
  times their `sigma_pos_m`. A point of the table lies 3 cm (median) and 7 cm (p90) apart in two
  images. The size can be off by twice (*Monocular scale sigma*).
* **Where the stated lens cures nothing** (*How images are placed*, step 6) the cameras stand as LoopMap
  and the map's own cameras have them, and their distances can be off.
  * It acts on clear images of well-textured scenes. With noise of 2 grey levels 9 of 12 first updates
    and 17 of 30 later ones still passed; with noise of 4 and JPEG quality 85, with strong blur, or with
    half the texture or less, every call was left as it was. A later update that is left so on a map
    whose first one was adjusted can have an image up to 15 mm farther off than without any adjustment.
  * Rooms mostly are. Of 80 calls in a simulated house none was adjusted, all 3 in a bathroom were:
    their worst cameras came from 3 to 1, from 27 to 23 and from 93 to 60 mm.
    There is no other evidence for rooms. In the house the worst camera of a call was 27 mm off in the
    middle in a first update and 43 mm in a later one, 0.46 m at most.
  * In 43 later updates from above a table without the adjustment the cameras stood 1.12 times as far
    apart as the map's first update had them (median; 1.26 at worst), 15 mm off in the middle and 51 mm
    at worst, all within 3 times their `sigma_pos_m`. Images all from one height and close together
    (cameras within 0.15 m) came out up to 1.5 times too wide or 0.7 times too narrow.
* **What is wrong in a map stays.** No update moves a camera that the map holds, so a map made without
  the adjustment keeps its warp, and new images are fitted to it: an old camera 20 mm wrong doubled the
  error of the new ones without the adjustment. On tables mapped without the adjustment, 50 of 50
  later updates were left as they were, and of 179 images located one at a time 29 were adjusted; for
  6 of these the things on the map, itself 20 to 30 mm off, fit 5 to 11 mm worse. In the house one
  located image in ten was adjusted; on a map whose cameras are some 5 cm off, 7 came out better and
  5 worse by more than 5 mm, 11 mm at most. An image taken from nearly where an old one was can get a
  worse depth: the worst of 88 went from 0.4 to 8 % off.
* **A stated lens that is itself wrong** is followed. Above a table a focal length 1, 2, 3 or 5 % off
  leaves cameras up to 6, 11, 9 or 13 mm off, and a centre 5 pixels off 5 mm (8 mm for an image located
  alone). Distortion that the request does not state leaves them up to 10 mm off at k1 = -0.02, with
  depths up to 7 % off; 7 of 30 later updates were then not adjusted although the map's first one was,
  and 6 of these stood 33 to 72 mm off instead of 16 to 30. At -0.05 a first update was left as it was.
  Only `focal_warnings` says that LoopMap sees another lens, from 8 % on. The sigmas do not cover a
  focal length 2 % or more off, or distortion that is not stated.
* **A stated lens that bends outwards** (k1 > 0) is not always undone. Of four surveys from above a table
  bent to k1 = +0.05, two stood 5 mm off and two less than 1 mm; at +0.15 two stood 13 and 50 mm off and
  two 1 mm at most; at -0.05 all four less than 1 mm. Where it failed, `sigma_pos_m` was 14 to 18 mm
  instead of 2 to 4.
* **On a wall or a floor that repeats** an answer that is off by nearly half of what it repeats by is
  moved on to the next repeat, as all matches agree there: 200 mm off became 290 in a made-up scene.
* **Walls.** 22 % of the points at wall height lie more than 10 cm from the true wall (*How images
  are placed*), mostly by LoopMap's depth.
* **A right image can be refused** (`no_overlap`): when the old images that go along show nothing of
  it although others do, or when it shares too few details. In 15 recordings that nothing was tuned
  on, 2 updates were refused whole that way; no image was placed wrong. Photos of another place in
  the same request make it worse: 2 to 4 in every update of the run with 162 placed images kept 32
  of these out.
* **Time.** An update of 2 images takes 9-11 s, the first one after a start 13-14 s, and one of 12
  images 20-31 s.
* **A shortened stretch.** LoopMap can shorten a straight drive past little detail: it once made 3.6 m
  into 3.1 m, and two updates went in up to 0.63 m off. Images that show almost nothing
  are not asked about (`Photo.can_match`), but nothing tells such an answer from a right one, and new
  images win over old ones.
* **Cameras too near each other** (*How images are placed*, step 2) are corrected call by call, and
  only where 3 pairs of images tell. A first update of 1 or 2 images is not, and the later images
  then disagree with it. Right images that share details only with two wrong ones are moved with
  them: in 1 of 253 made-up scenes with a misplaced group of 2 or 3 by more than 3 sigma.
* **An earlier image as the duplicate of a later one**, where it is on the map by that one alone, and
  in rare cases of several equal images that depend on each other (*Duplicates*).
* **A robot on a table.** The map's floor is the room's when the images show enough of it within 1.6 m
  below the table's top, in the map's own metres; else it is the top. It can change from the one to
  the other with an update. A map's metres may read 0.8 to 2.1 times the true ones, so the limits act
  at other heights than they say. In a made-up room with a top 0.92 m above the floor, maps of 0.8, 1.0,
  1.3 and 1.6 times the true size take the room's floor: the whole top is an obstacle, what lies on it
  is not told from it in the grid, and its edge is no drop. One of 2.1 times takes the top: it is free, a
  5 cm thing on it an obstacle and the floor past its edge a drop. The 1.6 m change it at 1.7 times
  there. Where the images show the top alone, it is the floor at each size, and the thing on it an
  obstacle at 1.6 times and more.
* **Small things on the floor** are no obstacle in the grid when they lie within the floor band, 0.06 m
  or more in the map's own metres: at least 7.5 cm in truth on a map that reads 0.8 times the true
  size, and 3 cm on one that reads 2.1 times. In the same room a 5 cm thing on the floor was none at 0.8, one
  at 1.6, and between them one or the other by the depth's noise.
* **The robot's own body** in the image, and any ignored pixel, is seen by LoopMap as the rest is,
  so it can influence the poses (how much is not measured). Its depth is dropped afterwards.
* **The sky** gets a depth from LoopMap and is fused where that is within the fusion range.
* **A small change before a camera that stands still** (a patch under about 35 pixels of 640 that
  differs little in brightness) may be taken for a `duplicate`.
* **Labels come from an open-vocabulary detector (YOLOE with text prompts) and inherit its
  confusions.** On the rendered `ainex-captures` kitchen, prompting each label alone on the
  mislabelled instances shows that the detector itself prefers the wrong label. A kettle scores 0.63
  as a teapot and 0.10 as a kettle. The counter scores 0.57 as a desk and 0.03 as a counter. The
  light switch scores 0.57 as a power outlet and 0.32 as a light switch. The toaster scores 0.77 as
  a tissue box and 0.05 as a toaster, and the coffee maker scores 0.64 as a water dispenser and 0.17
  as a coffee maker. A horse picture on a book cover is detected as a person, and so are the framed
  photos on the `examples/camera` shelf (0.50–0.80); a light switch there is a wall lamp (0.77, 0.25
  as a light switch). The vocabulary size and NMS settings do not cause these errors, so they are
  not patched per scene. The wording of a prompt can matter: the detector scores a monitor far
  higher as `tv` than as `television` or `computer monitor`, and a mouse and a microwave higher
  under those words. `wall switch` would name the `ainex-captures` light switch, but it also takes
  the plates of the door handles there, so it is not used. Produce that the vocabulary lacks takes
  the nearest label (a tomato without its own name is an apple). Tomato, watermelon and a few other
  LVIS produce nouns are therefore in it.
* **Large plain built-ins score low.** The detector scores a doorway, a white built-in wardrobe or a
  window with roller shutters seen at a steep angle at 0.1–0.47, so a single frame can show no
  object at the default `min_score` 0.5 (5 of 27 frames of a home office). Input resolution
  (640–1920 px), lens undistortion, contrast enhancement, flips, tiles, 76 prompt wordings, averaged
  synonym prompts and the detection head were tried: what lifts one of them past 0.5 lowers others
  or the rest of the image (at 640 px the doorway scores 0.54 and the wardrobe 0.22, as a cabinet,
  instead of 0.47), and the vocabulary's size changes no score. Two more detection passes fused with
  the others (the image at 640 px on a 640 px input, and at 512 px upsampled to 1024, without the
  coarse pass's 5 % size floor) find the doorway, a light switch and the hanging bunting, so objects
  in 25 of the 27 frames, but they also add about 20 false labels on `ainex-captures` (a person on a
  book cover, light switches and a thermostat on door-handle plates, rugs on bare floor, shelves on
  drawers), and many on `examples/camera`, so they are not used.
* **Boxes cover the observed surface, not the whole object.** An OBB is fitted to the points the
  keyframes saw. An object seen only from the front has the depth of its visible surface: in the
  `ainex-captures` map the refrigerator against the wall is about 0.8 m wide and 1.65 m tall but
  only 0.1–0.15 m deep, because only its front was seen. The fit does not invent the hidden part
  from a class-typical size, which would be wrong for any object that is not typical. The only
  extension is resting on the support beneath (*Objects, surfaces and relations*). A box is one
  upright cuboid: `examples/camera`'s L-shaped workstation (two desks butted together, detected as
  one desk) gets a box yawed about 50° to the walls, across the corner, that holds the chair in
  front of it, and the upper cabinets' fronts there run 5° off the wall behind them (monocular depth
  of a surface seen at a grazing angle).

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
| `OH_MY_SLAM_LOOPMAP_HOME` | LoopMap's folder (default `~/oh-my-slam-data/ports/loopmap`; *LoopMap*). |
