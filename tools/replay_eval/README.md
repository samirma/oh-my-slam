# Replay evaluator

`replay_eval.py` is the standalone replay evaluator of `specs/evaluation.md`. It replays recorded
robot-guide episodes against a running oh-my-slam service through the public HTTP API
(`specs/api.md`), then compares the answers with the simulator truth. The comparison uses one
similarity transform from the map frame to the simulator world, fitted once on the poses the jobs
answered, at the first commit whose placed cameras span 0.5 m in the truth. No request carries a
camera pose: the poses an episode recorded are used only to find the truth.

It runs on the machine that holds the episodes, which is not the serving machine. It needs:

* Python 3.11 or later, with `numpy` and `requests`;
* optionally `jsonschema`, for full schema validation.

It imports nothing from `oh_my_slam`. Its only file outside this folder is
`specs/api.schema.json`, which it finds at `../../specs/api.schema.json` by default. If you copy
this folder alone, pass `--schema PATH`.

## Usage

```sh
# 1. check that the episode keys match the layout (no server needed); send the output back if not
python3 tools/replay_eval/replay_eval.py --episodes ~/robot_guide_skill.state/experiments \
    --episode e041 e017 e044 --dump-layout > layout_dump.json

# 2. replay and measure
python3 tools/replay_eval/replay_eval.py --server http://HOST:9091 \
    --episodes ~/robot_guide_skill.state/experiments --house PATH/TO/house.json \
    --map-prefix rg- --out ~/replay_eval/result-$(date -u +%Y%m%dT%H%M%SZ).json \
    [--episode e041 ...] [--up-recordings PATH/TO/recordings] \
    [--camera-recordings PATH/TO/camera_recordings]
```

At least one of `--episodes`, `--up-recordings` and `--camera-recordings` is needed: without any of
the three, nothing is sent.

| Option | Meaning |
| --- | --- |
| `--server URL` | The service under test. |
| `--machine NAME` | The machine that serves it: `serving` (the default) is the serving machine where targets are measured (high_level_spec.md §10); any other name (an M4 Max, a CUDA host) labels the result as reported separately (`machine` in the result, the summary's first line). |
| `--episodes DIR` | A folder of `e<NNN>/` episodes. `--episode` (repeatable) picks some of them. |
| `--house PATH` | A ProcTHOR house JSON, or a folder of them named after the episodes' scenes (`<scene>.json`, `<scene with : as _>.json` or `<last token of scene>.json`). Without it, the house JSON the episode holds is used (evaluation.md: ProcTHOR episodes hold one): the first file matching the layout's `files.house` globs (`house.json`, `<scene>.json`, `house/*.json`, then any `*.json` in `e<NNN>/`) that reads as a house, rooms with `floorPolygon`; `--dump-layout` names the one it finds. The conductor's layout note does not name that file, so the globs are a guess, overridable with `--layout`. With neither, the floor-plan metrics are `not_measurable`. Scenes starting with `ithor` (the arm) never use it: their objects come from `truth.jsonl`. |
| `--map-prefix NAME` | Each replay is a fresh map `<prefix><episode>`, deleted at the end unless `--keep` is given. A map of that name is deleted first. |
| `--out FILE.json` | The result. A summary table also goes to stdout. |
| `--dump-layout` | Prints what each episode folder holds, key by key, plus the result of loading it, then exits. |
| `--layout FILE.json` | Overrides any key or convention of the layout table (`rpl_layout.py`, deep-merged), with no code change. |
| `--targets FILE.json` | The targets file, by default `examples/targets.json` (`rpl_targets.py`): `{"metrics": {metric id: threshold}}`, keyed by the metric ids of `specs/evaluation.md`. |
| `--record-requests DIR` | Also writes every request as a request set (`DIR/<episode>/requests.jsonl` and `files/`) that `tools/evaluate/evaluate.py --requests DIR` replays. A set recorded before oms/4.0 holds requests the API no longer has: record it again. A set that holds camera heights is replayed without them. |
| `--accept-if JSON` | The `accept_if` sent with every update when O9 is served. The default is the gate parameters of `specs/evaluation.md` ("Gate parameters"): `{"max_residual_m": 0.10, "max_gauge_shift_m": 0.05, "max_displacement_m": 0.10, "max_displacement_deg": 3, "max_rejected_share": 0.5}`. They are measurement parameters, not targets. `{}` checks nothing. |
| `--passing e041,...` | The passing episodes whose updates that do not warp the gate must accept (C6). Without it, `meta.json`'s `verdict`, or else `verdict.md`, decides (see below). |
| `--no-probes` | No reads while a job runs. This drops C3 one-state reads, the busy C12 latencies and the C3 fusing cadence. |
| `--no-jsonschema` | Minimal required-keys validation, even if `jsonschema` is installed. |
| `--wait-s`, `--probe-interval-s`, `--job-timeout-s`, `--timeout-s`, `--retries`, `--retry-wait-s`, `--range-scans`, `--align-min-spread-m` | Polling, timeouts, retries of retryable errors, frame-analysis samples and the alignment spread (see below). |
| `--up-recordings DIR` | A folder of up recordings (below), measured after the episodes. |
| `--camera-recordings DIR` | A folder of recordings of several cameras (below), measured after the up recordings. |
| `--keep` | Keeps the episodes' maps. The maps of the recordings are always deleted. |

The exit status is 0 when at least one episode or recording was measured, and 1 otherwise.

## What a replay does

Each episode is replayed once.

1. `GET /api/health` reads `version`, `capabilities` and `timings`. Metrics whose group is not
   in `capabilities` are `not_measurable`, and each one names the missing group.
2. Every frame set that has a `views.json` is replayed, in time order: the humanoid's `stamp`,
   else the file-name time, else the set folder order (a set without a time keeps its place after
   the set before it). `oms/agent_requests.jsonl` is not used: it is a log of the agent's shell
   commands, and most updates never appear in it.
   * Each set is one update job: a multipart request with a `request` JSON part plus one file
     part per frame, and the camera from the intrinsics table.
   * Every fifth frame of a set (`replay.holdout_every`) is held out of its update and located
     right after it (`POST locate`, O5).
   * Sets whose name starts with `loc` or `look` (`replay.locate_prefixes`) are located whole,
     never mapped: they are turn-in-place frames.
   * With O10, a dry run (`?dry_run=1`) precedes each update, for `predicted_s`. With O9,
     every update carries `accept_if` (the gate parameters, or `--accept-if`).
3. Each job is polled with `GET /api/jobs/{id}?wait_s=` until it ends. Meanwhile a second thread
   sends each kind of read of the map (summary, objects, grid, points, bird's-eye; those whose
   group is served) every `--probe-interval-s`, and also runs a one-frame locate (O5),
   analyse (O7) and dry run (O10) on a keyframe of an earlier update. An answer must
   have an `updated_at` the map is known to have had, no older than any answer received before,
   and the body of every other answer with that `updated_at` (`rpl_reads.py`). After the commit
   the objects are read (O8). One idle one-frame locate, analyse and dry run follow.
   * **Camera poses** (evaluation.md, `rpl_keyframes.py`) are those each job answered for its own
     images, in `inputs[]`; each holds for every later state of the map.
   * **`frame.shift`** (O5): at least 5 images of earlier updates, spread over them, are located
     just before and just after each update.
4. At the end come the map summary, the grid (`cell_m=0.05&z_min=0.05&z_max=1.8`, O6), the
   objects (O8), and `--range-scans` of the images the map holds, each analysed with its inline
   camera, `outputs` `range_scan` and `objects`, and the labels of the truth objects in its view; when
   it has any, it is analysed again without them (O7). The map is then deleted.
   * If nothing was located during the replay, every sent frame that is not a keyframe is
     located, in batches of 8.

Every response is validated against `specs/api.schema.json`, as is every error body
(`ErrorBody`). A missing `Server-Timing` header is counted too.

## Up recordings (`rpl_up.py`)

`specs/evaluation.md` ("Up recordings") says what a recording holds, how it is sent and what is
measured. An episode counts as one, named `<episode>-first-update`, when the frames of its first
update meet the conditions of map.md §1 (Up) by its own truth, with the worktop or the room floor as
the level surface. How the tool checks the conditions:

* The surface must be on a third of every image of the update; the frames that the update registered
  are checked for their number, their elevations and their steps.
* The surface's share of an image is counted on every fourth pixel both ways, along the true ray of
  the pixel: it must meet the surface, inside `worktop.bounds` when that is the worktop, and be
  neither ignored nor hidden by a wall of the floor plan, by the upright box of a truth object whose
  size is known or, for the room floor, by the worktop. An object of unknown size hides nothing.
* The truth of a recording folder names no surface. There the check can only refuse an image: every
  pixel that is not ignored and looks below the horizon counts as the surface. Whoever records the
  folder sees to it that the images do show one.
* Masks are read as 8-bit grey PNG. A `request.json` that holds camera heights is read without them.

In the result, `up_recordings.<recording>` holds `maps` (`as_recorded` and `names_reversed`: the job's
state, how many frames it registered, and `up_deg` or, with the condition not met, `not_judged`) and
`metrics`; or `error`.

## Recordings of several cameras (`rpl_cameras.py`)

`specs/evaluation.md` ("Recordings of several cameras") says what a recording holds, how it is sent
and what `update.error_by_camera` measures:

* Each recording is a folder with `requests.json` (a list of `UpdateRequest`, read without legacy
  camera heights and sent in order to one new map, each once the job before it has ended) and
  `judging_only_true_camera_poses.json`.
* Only registered frames of jobs that ended `committed` count.
* The map-to-truth similarity is fitted on the anchor camera's counted frames of the first committed
  update (the anchor is the camera of its first registered frame in natural name order): rotation on
  their rotations, then scale and shift on their positions (least squares).
* A recording is judged when two of those frames are at least 0.1 m apart in truth. A camera with no
  counted frames adds nothing to the metric.
* For each camera with counted frames, the mean position error (scaled to true metres) and mean
  rotation error are divided by what is allowed: `max(0.03 m, 1.5 × mean sigma_pos_m)` (with
  `sigma_pos_m` scaled to true metres) and `max(5°, 1.5 × mean sigma_rot_deg)`.
  `update.error_by_camera` is the largest `pos` and `rot` ratio over all cameras and judged
  recordings.

In the result, `camera_recordings.<recording>` holds `jobs` (each job's state and counted frames),
`metrics`, and either `anchor_camera`, `scale` and `cameras` (per camera: `frames`, and when
non-zero, `pos_error_m`, `rot_error_deg`, `sigma_pos_m`, `sigma_rot_deg`, `pos_ratio` and
`rot_ratio`) when judged, or `not_judged` (with `anchor_camera` once an anchor camera was found,
and no `scale` or `cameras`) when not judged; or `error` alone if loading or sending failed.

## Skill-v2 episodes (picked automatically)

An episode is read as v2 when `agent_files/runs/<run>/frames/*.json` sidecars exist and no
`<run>/<set>/views.json` does (`rpl_episode_v2.py`). The old reader stays for the old layout.

* **Frames.** `frames/<name>.png`, `<name>.depth.png` (16-bit, mm) and a `<name>.json` sidecar
  `{name, image, depth, camera_id, width_px, height_px, stamp, ros_stamp, state_ros_stamp,
  T_body_cam, T_body_cam_source, pose_source, pose_state, prior {T_map_cam, sigma_pos_m,
  sigma_rot_deg, trust}}`. A recorded camera height is not read.
  * `T_map_cam` is the robot's own estimate. It is never sent: it only helps to find the truth pose
    (below), and a pose whose `trust` is `none` is left out.
  * Any field may be null or missing, except `stamp` and the image file. Files starting with
    `_` (`_select.json`) are not frames.
  * Errors name the file and the key.
* **Plan.**
  * **Updates:** every job of `oms/jobs.json` (`{"jobs": [{job_id, frames, accept_if, state,
    submitted_at, measured}]}`, or a bare list), in submission order. Each carries its frames,
    and the thresholds of the job's own `accept_if` that the API has. The run's `oms/jobs.json` is read first, else the episode's.
  * **Locates:** the `loc*` frames that are in no job, located at their stamps. Frames less than
    10 s apart are grouped into one request.
  * Other frames (`close*`, `probe*` outside jobs, …) were not sent, and are not sent here.
  * Each job's `measured.s` is reported as `recorded_s` next to the replayed time.
* **Intrinsics, per run and camera:**
  1. `calibrate_camera.json` → `intrinsics {fx_px, fy_px, cx_px, cy_px, width_px, height_px}`,
     when its size matches the frames;
  2. `camera_info_<camera_id>.json` → ROS CameraInfo `msg` (`K`, `width`, `height`; `D` with
     `plumb_bob` or `rational_polynomial` becomes OpenCV distortion when non-zero);
  3. the episode's `robot_control/<robot>/calibration.json` (URDF robot names, e.g.
     `yahboomcar_x3plus`, `re_bot_arm_rs`) whose values hold `camera.<sidecar camera_id>.*`.
     * The harness layout is parsed first: `{"robot_id", "values": {"camera.<id>.fx_px":
       {"value", "unit", "source", "run_id", "date", "confirmed"}, …}}`, with `fx_px`,
       `fy_px`, `cx_px`, `cy_px`, `width_px` and `height_px`.
     * Failing that, a tolerant search is tried: the id as a key or a `camera_id`/`id`/`name`
       value; `fx`… keys or a `K`/`camera_matrix` 3×3; the size from `width`/`height` or
       `resolution`.
     * A calibration of another size is skipped. One without a size is taken at the frame's
       size.

     `--dump-layout` prints each `calibration.json`'s key tree (keys and types only).
  4. the episode's `robot_control/<robot>/calibration.md` (prose, `specs/evaluation.md`), when
     it states one camera's `fx`, `fy` (`fx = fy = 270.0` included), `cx` and `cy`, at the
     frames' size `W x H` or with no size stated;
  5. `--camera '{"fx": …, "fy": …, "cx": …, "cy": …, "width": …, "height": …}'`.

  The error lists what was tried. A camera id calibrated differently in a later run is sent
  as `<id>@<run>`.
* **Truth.** The truth `cams.<camera>` position at the sidecar `stamp` (no matching needed). The
  orientation comes from the robot's link, as in v1. The run's start frame (the frame
  of the recorded poses) is fitted by a gravity-aligned similarity of their positions to the truth
  positions; its scale is reported as `odometry_scale`. When it cannot be fitted, the start
  frame is the arm's `base_link` or the base pose at the first stamp.
* **Replay.** A depth image goes only with an analysis of its frame, never with an update or a locate.
* **`--dump-layout`** prints, per run: sidecar counts by name prefix, sidecar keys, the trusts of
  the recorded poses, depth count, camera ids and the intrinsics source, job count and keys, `oms/` file names, and
  the line count and keys of `log.jsonl`. Never values.

## Assumptions about the episode keys (to confirm with `--dump-layout`)

They follow the conductor's layout (`~/oh-my-slam-data/robot-guide/episode_layout.md`). Each is a
key of `LAYOUT` in `rpl_layout.py`.

* **Frames.** `agent_files/runs/<run>/<set>/*.jpg`, with one `views.json` per set. File names are
  not assumed to follow `<set>-date-time-NN`: the first `YYYYMMDD-HHMMSS` found anywhere in the
  name is a UTC time (the agents ran in Docker on UTC; `frame_time.utc_offset_h` is 0), and a name without one has no time. Frames of a
  set are ordered by `stamp`, then by file name.
* **`views.json`.** A dict keyed by file name. The base's value is `{"pose", "base": [x, y,
  yaw]}`, with `base` the odometry in the start frame. The humanoid's is `{"pose", "pan", "tilt",
  "pitch", "roll", "imu_yaw", "stamp"}`. The arm's is the bare 4x4. The pose is the full optical
  pose in the run's start frame.
* **`truth.jsonl`** (keys confirmed by the conductor).
  * `meta`: `{cameras, kind, objects, placement, robot, robot_row, t, t0}`, plus the
    simulator's hello block:
    * at `meta.sim.hello` (the arm episodes), or else at `meta.hello` (`truth.meta_hello` lists
      the paths, in order);
    * it holds `{engine, scene, floor_z, worktop: {name, z, area_m2, centroid, bounds},
      starting, rtf}`.

    `scene`, `floor_z` and `worktop.z` are all read from that block. `robot` is an id; the kind
    comes from the robots table. `placement` is kept: `"worktop"` puts the robot on the worktop.
  * `robot` lines: `{bodies, cams, kind, pos, quat, sim_time, t}`, plus `joints` on the arm.
    `t` is epoch s, `quat` is `[w, x, y, z]`, and `cams.<camera>` is the optical centre in the
    world.
  * `objects` lines: `bodies.<name>.{pos, quat}`.
* **Robots.** The table maps `meta.robot` to a kind, a camera name and intrinsics:
  * `ainex`: humanoid, `camera`, 640×480, f 270, c (319.5, 239.5);
  * `rebot_b601_rs`: arm, `camera_color_optical_frame`, 640×360, f 337.2, c (319.5, 179.5);
  * `rosmaster_x3_plus`: base, `camera_color_optical_frame`, 640×480, f 655.8, c (319.5,
    239.5). The EXIF agrees.

  A frame whose size is not the table's takes its EXIF (FocalLength × FocalPlaneX/YResolution,
  with mm as the unit when the tag is absent, and c at the image centre). Without EXIF, it takes
  the table scaled to its size, with a warning.
* **Camera.** The episode's calibration comes first: the first
  `robot_control/<robot>/calibration.md` whose prose states `fx`, `fy` (`fx = fy = 270.0`
  included), `cx` and `cy` with one value each, at the frame's size `W x H` or with no size
  stated (`calibration_md` in `rpl_episode.py`). It is free prose, so a file that states them
  for several cameras, or not at all, is not used: the robots table and the EXIF above give the
  camera, with a warning. `--dump-layout` shows which file was read (`load.calibration`).
* **Truth pose of a frame.**
  * **Start frame to world.** It depends on the robot:
    * **Base:** a 2-D similarity fit (yaw, translation and scale) of the views `base` odometry
      [x, y] to the truth base track at the frames' file-name times. The scale is reported as
      `odometry_scale`. The truth base yaw at odometry yaw 0 is fitted too: it is used when
      matching, so the body's quaternion need not point along its heading. When the frames
      span less than 0.3 m, the fallback is the truth base pose at the run's first frame (its
      yaw and its (x, y) at `floor_z`).
    * **Arm:** truth `bodies.base_link.pos`, with identity rotation (`start_link`), at the run's
      first frame. The robot line's `pos` is another body. Only when `base_link` is missing
      does the fallback refine the line's pose: first by the translation that best lays the
      views positions on the truth camera samples, then by ICP until it settles.
    * **Humanoid:** the truth base pose at the run's first frame (its yaw and its (x, y) at
      `floor_z`).
  * **Time.** The frame's time is found as follows:
    * **Humanoid:** its `stamp`.
    * **Base:** the time in its window at which the truth base track, taken relative to the
      start pose, best matches the views `base` odometry rescaled by `odometry_scale` (cost:
      hypot(position error, 0.5 m × yaw error in rad)).
    * **Arm:** the truth `cams` sample nearest the views position, in that window.

    The window is ±3 s (`frame_window_s`) around the frame's own file-name time, when its set
    names each frame with its own time (the base). Otherwise it is the set's window: from the
    set before it to the set after it, with 2 s of slack. File-name times are UTC, as is the
    epoch truth `t`. A frame with no
    time keeps the views pose composed with the start pose (`truth_source: views`), with a
    warning.
  * **Position.** `cams.<camera>` at that time: `camera` (humanoid), or
    `camera_color_optical_frame` (base and arm).
  * **Orientation.** From the link quaternion at the matched sample: `head_tilt_link`
    (humanoid), `camera_link` (base) or `gripper_end` (arm).
    * **Humanoid and base:** their links are x forward, y left, z up, so optical x = −link y,
      optical y = −link z and optical z = link x.
    * **Arm:** its wrist camera sits at a fixed, unknown mount rotation from `gripper_end`
      (`mount_fit`). That rotation is estimated once per episode as the robust mean of
      gripper_end⁻¹ · views rotation (through the `base_link` start pose), over all frames,
      then applied to every sample. The dump reports the spread of the per-frame estimates as
      `mount_rot_spread_deg`; it should be small. The arm's truth position is the simulator's
      `cams.camera_color_optical_frame`, so `views_vs_truth_m` for the arm should be a few
      millimetres, not exactly 0.
    * A kind without a link (`rotation_body`), or a frame whose sample lacks it, keeps the views
      rotation composed with the start pose.
  * **Check.** `--dump-layout` prints `views_vs_truth_m: {pos_m, rot_deg}`: the median
    difference between the views poses (via the start pose) and the truth poses. For the
    humanoid, it shows the odometry drift.
* **Pass or fail.** `meta.json` decides when it has `verdict`, as a bool, or as text read with
  the words below. Otherwise `verdict.md` is read as prose: the episode passed when the earliest
  of the pass words (`pass`, `success`, `succeeded`) or fail words (`fail`, `abort`, `timeout`,
  `timed out`, `error`) is a pass word. When neither file decides, the episode is not judged.
  `--passing` overrides all of this.
* **`--dump-layout`.** It prints only keys, counts and parsed values: never raw lines of
  `agent_requests.jsonl` (only its line count and keys) or of any other file.
* **House JSON.** Simulator world (x, y, z) = THOR (x, z, y).
  * Rooms: `floorPolygon`. Walls: `polygon`, or ids `wall|room|x0|z0|x1|z1`.
  * Doors: the `holePolygon` x range along `wall0` from its first point.
  * Objects: `position`, with `children` resting on or in their parent. Their label is the id before the first `|`.

## Metrics (`rpl_metrics.py`)

The metric ids are those of `specs/evaluation.md`; their thresholds are the entries of
`examples/targets.json` (none is in the code). Each metric is a list of samples, reduced to a
share, a median, a p90, a maximum or a count, and compared with its target; a compound metric
(`frame.shift`, `interactive.latency_under_load`, `locate.sigma_tightness`) has one value per
part and passes when every part does. The overall value pools the samples of all episodes.
Statuses are `pass`, `fail`, `info` (no target), `no_samples`, `no_target` and
`not_measurable` (with `missing`). `diag.*` entries are diagnostics (information only), and
`contract.*` entries are contracts (zero violations).

| Group | Metrics |
| --- | --- |
| Always | `fusion.time_per_frame` (p90 over committed jobs whose map has at most 500 keyframes after them: the seconds from the first `fusing` state seen, else the job's `timings_s.fusion`, else upload to commit, per non-rejected input); `reads.atomic`; `inputs.reason_agreement`; `update.sigma_containment` (non-rejected inputs of committed jobs, within 3 sigmas of the truth after the alignment); `update.sigma_tightness` and `update.sigma_tightness_bound` (`pos`, `rot`: median error / sigma of the registered inputs, the bound two-sided between 0.3 and 1.5); `scale.error_by_direction` (one sample per replay: the linear map from the keyframes' horizontal map positions to their truth positions, its relative scale error along 0°, 45°, 90° and 135° over 3 × the `scale_sigma_rel` stated by the job that committed that state (a stated 0 allows no error); no sample when the keyframes lie along a line, where the four directions cannot all be measured (the reason in the replay's info); parts `error`, the worst relative error, and `within`, the worst ratio, ≤ 1 passing); `contract.inputs`, `contract.schema_valid`, `contract.server_timing` |
| O2 | `contract.updated_at_increases` (each commit's `updated_at` is later than the one before); `contract.unchanged_without_commit` (after a job that did not commit, and after a dry run, the map's `updated_at` is the one before) |
| O3 | `jobs.eta_accuracy` (job `eta_s`, and dry-run `predicted_s` when O10 is served, within the targets' `time_tolerance_rel`; also measured with `O3-jobs`); `fusion.intermediate_interval` (when fusion lasts longer than the interval, the target's `value` in targets.json) |
| Always (look sweeps) | `diag.sweep_yaw_error_deg` (each look-sweep keyframe's map yaw after the gravity-aligned fit against truth, median) and `diag.sweep_yaw_span_ratio` (map over truth yaw span of each sweep, median; > 1 over-counts). A sweep is a run of consecutive `look*` frames, in time order, from one stand (within 0.25 m of its first; `sweep` in the layout). `info.sweeps` lists each sweep's median, max, spans and ratio. |
| O5 | `frame.shift` (`pos_m`, `rot_deg`: per update, just before and just after it, the median change of the poses of the same images, beyond `quality.gauge_shift`; `info.frame_shift` lists each update with the images left out because one of the two locates did not place them); `locate.recall`; `locate.median_pos_error` (median of error / max(`abs_m`, `scene_depth_share` × the scene depth), both from the targets); `locate.ambiguity_flagged` (located frames off by more than 0.10 m or 5° carrying an `ambiguity`); `locate.sigma_right_median` (world metres, frames within 0.05 m with `rivals` empty); `locate.sigma_containment`; `locate.sigma_tightness` (`pos`, `rot`) and `locate.sigma_tightness_bound` (the same medians, each judged between 0.3 and 1.5: the targets' `between` op); `locate.latency_idle` (p90, per frame of each idle request); `interactive.latency_under_load` (`ratio` of busy over idle medians, `abs_s` p90 of busy locates and analyses); diagnostics `diag.locate_pos_error_m`, `diag.ambiguity_null_on_right`, `diag.ambiguity_rule`, `diag.locate_first_s` |
| O6 | `grid.camera_cells_free`, with `diag.camera_stand_free` (the camera cells alone); cells over or within one cell of a truth drop (below) are left out of the disc. `grid.drops` (parts `marked`, `free_by_rule`), on episodes whose robot stands on a worktop (`meta.placement` `worktop` or the arm) and whose hello block gives `floor_z`, `worktop.z` more than 0.06 m above it and `worktop.bounds` (`[[x_min, y_min], [x_max, y_max]]`, world; layout key `truth.worktop_bounds`), checked against the same block: `worktop.centroid` must lie inside the bounds and `worktop.area_m2` must agree with their area within 10 % (a rectangular top). Bounds that are absent, do not parse or fail either check leave `grid.drops` `not_measurable` with that reason (`rpl_episode.worktop_issue`; the bounds' format still needs confirming with the conductor): the truth drop is the room floor past the top's edge. An episode where the room floor is the floor (below, `grid.floor_height`) is left out too: its `grid.drops` is `not_measurable` and says so. A cell is over it when its centre (through the alignment) lies more than one cell past the edge (on floor-plan floor when there is a floor plan); cells within one cell of the edge are judged neither way. `marked`: the drop cells some keyframe observes (their floor point projects into its image from its truth pose, within 3 m horizontally, `Params.drop_view_m`, and the line of sight passes the top's edge, not through the top: the strip just past the edge is hidden; with a floor plan it also crosses no wall) that are `occupied` with `floor_observed` 3. `free_by_rule`: the number of `floor_observed` 2 cells over the drop in a second grid of the same state read with `blind_disc` `footprint` and `footprint_radius_m` 0.15 (`Options.footprint_radius_m`), read only on such episodes. Both index the grid by `origin_m` (the corner of cell [0, 0]), rows = y and cols = x, with the keyframe poses of the grid's state (above); `features.region_set`; `contract.band_as_asked`; `grid.floor_height` (against the floor of map.md §6 among the truth's level surfaces, the room floor and the worktop: of those below every keyframe camera that are on at least 2 % of what the keyframes show, counted as in Up recordings, the lowest at most the floor step, 1.6 m, below the nearest; not measured when the extent of a worktop below the cameras is not known); `grid.id_stability` (a grid is read after each commit: a region of the same area within 2 % and centroid within one cell, or a passage of the same centre and width within one cell, keeps its id); `reads.latency` (with `GET objects`). With a floor plan: `grid.floor_plan_agreement`; `passages.door_recall`; `passages.geometry` (the targets' centre and width tolerances); `grid.floor_observed` (cells with `floor_observed` 2, free by rule, are left out); `grid.band_occupied`; `grid.floor_false_obstacles` (a count: occupied cells, and present floor-standing objects lower than 0.06 m, on observed floor-plan floor more than one cell from every truth object, inside some keyframe camera's horizontal field of view — the band's frustum projected on the floor) |
| O7 | `interactive.latency_under_load` (analyses); with a floor plan, `analysis.range_scan_error` (median, below); `analysis.label_match`: the images analysed for the range scans are sent with, as `labels`, the labels (canonical form of the label rule) of the truth objects in their view (the object's centre in the image from the truth pose and intrinsics, in front within 4 m and, with a floor plan, before the first wall; at most 64). Per client label of the answer's `matches`: whether it names a returned object whose `centre_m` lies, through `T_level_cam` and the frame's truth pose, within 0.10 m of a truth object of that label (the same point `objects.centre_error` compares), and whose `centre_cam_m`, through that truth pose, lies within 0.10 m of that same truth object's centre; a null entry is a miss. `analysis.label_candidates`: on the same entries, whether one of the `candidates` is such an object. `analysis.labels_latency`: the median time of those analyses over that of the same ones sent without `labels`, per replay (the worst replay overall) |
| O8 | `reads.latency` (with `GET grid`); `objects.centre_error`; `objects.label_agreement`; `objects.id_stability`; `objects.support_height`; `objects.relations` (one sample for `supported_by`, right when it names a surface or the object that the truth's rests on, and one for `inside_of`, against map.md §5 on the truth's boxes: the nearest of the objects it rests on, one on another, whose box holds it more than 0.015 m below the top, or null. `inside_of` is not judged where the truth lacks a size that this needs, as a house JSON does for every object that rests on another. An arm scene does not say what an object rests on: another object whose box holds its base point, else the worktop. An object that a relation names is told by the truth object nearest to it, within 1 m, whatever its label; an object whose support the truth does not give is not judged) |
| O9 | `gate.warping_rejected` and `gate.others_accepted`, per update at the gate parameters. A warping update is one whose poses, as its job answers them in `inputs[]` (also when the gate rejected it: the poses that would have been committed), slip by at least 0.3 m against the truth after its first frame: in the world through the map's alignment, the first put on its truth pose, the largest offset of the later ones. Every other update of the passing episodes must not end `rejected`. A map without the alignment gives no sample |
| O10 | `interactive.latency_under_load` (one-frame dry runs of the probe frame, idle after each update and while one runs: the C12 latency target stays O10's test, high_level_spec.md §12) |

  * **Per-object section** (`run.info.objects`, no images or paths).
    * `truth[]`, one row per truth object:
      * its name, label, canonical label, world centre and size (when the truth has one);
      * the matched map object: the same label within 1 m, else the nearest within 1 m. Its
        id, label, canonical label, `detected_as`, world centre after alignment, size,
        `mean_rgb`, state, `supported_by` and `inside_of`;
      * `centre_error_m`, `label_agreed` and `support_height_error_m`.
    * `unmatched_map[]`: the map objects matched to no truth object, with label and centre.

    So a low `objects.label_agreement` can be split into matching (a label that should have agreed)
    and real misdetection. The support height is judged against the worktop (arm) or the floor
  (ProcTHOR objects without a parent). What an object rests on is
  the house's `children` nesting.
* **C11.** Beams of kind `obstacle` are compared with a ray cast against the floor-plan walls.
  A beam is placed by the level camera frame of the answer, through `T_level_cam` and the frame's
  truth pose; its range is in the metres the analysis answers. No alignment is needed.

The C10 targets are in `examples/targets.json` (`objects.centre_error`
≤ 0.10 m, `objects.label_agreement` ≥ 0.95, `objects.id_stability` ≥ 0.8).

These items are not measured by the replay:
* C13 and the split runs: the reference evaluator measures them;
* the reference captures;
* the contracts "job continues after a client disconnect" and "bird's-eye `pixel_to_map`";

## Output

`--out FILE.json` (`format` 3) holds the following:
* `health.start` and `health.end`: the server's `/api/health`, with its version, capabilities
  and timings;
* `client`: host, Python, whether `jsonschema` was used, and the total time;
* `episodes.<id>`:
  * robot, kind, scene, frames, events and warnings;
  * `run`: `metrics` (each with value, target, status, n and detail),
    `info` (the alignment, the locate tolerance and `frame_shift`), `timings_s`, `calls` (per route: n,
    median, p90, errors), `jobs` (state, `updated_at`, readable and total seconds, rejected inputs,
    quality) and `warnings`;
* `up_recordings.<recording>` (Up recordings, above);
* `camera_recordings.<recording>` (Recordings of several cameras, above);
* `overall`: every metric over all episodes and recordings.

## Sending results back

Copy the `--out` JSON to the serving machine, along with the `--dump-layout` output when a key
did not match:

```sh
scp ~/replay_eval/result-*.json USER@HOST:oh-my-slam-data/evaluations/replay/
```

## Tests

The tests run offline against synthetic episodes: two box rooms joined by a door, with header-only
JPEG and PNG frames. A fake service on a free loopback port gives schema-valid answers derived
from the truth through a known similarity. Run them, with their own coverage gate (100 % line and
branch), from the repository root:

```sh
uv run pytest tests/replay_eval -q --cov=tools/replay_eval --cov-branch --cov-report=term-missing
uv run ruff check tools/replay_eval tests/replay_eval && uv run mypy tools/replay_eval
```

The `[tool.coverage.report] fail_under = 100` setting in `pyproject.toml` applies to this run too.
