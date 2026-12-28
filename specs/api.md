# HTTP API — `server.sh`

Part of the [high-level specification](../high_level_spec.md) (§6). Every JSON body is defined in
[api.schema.json](api.schema.json) under the `$defs` name given in brackets, e.g.
[`UpdateRequest`].

```sh
server.sh [--port <n>] [--host <addr>] [--data <folder>]
server.sh --status | --stop
```

## 1. Service

* **Starting.** `server.sh` binds `--host` (default `0.0.0.0`) on `--port` (default **9091**):
  * it is reachable from the LAN and from Docker containers using host networking;
  * it starts the inference server ([inference.md](inference.md)) if it is not running;
  * once it accepts connections, it writes one line to stderr:
    `server.sh: listening on http://<host>:<port>/`.
* **Data.** Maps live under `--data` (default `~/oh-my-slam-data/`). One service runs per data
  folder.
* **`--status`** prints `GET /api/health` on stdout.
* **`--stop`** stops the service and the inference server it started.
* **Request bodies.**
  * Requests that carry images (`updates`, `locate` and `analyse`, dry runs included) are
    `multipart/form-data`. A part named `request` holds the JSON body, and every other part is a
    file, referenced from the JSON by its part name. Every part other than `request` must be
    referenced by at least one file field of that JSON (`PartName` fields: `image`, `depth` or
    `ignore_mask`); an unreferenced part is `invalid_request` with `details.field` equal to that
    part's name (the first unreferenced part in multipart order), on updates (`dry_run` 0 or 1),
    locate and analyse alike, once `request` and the parts it references have been checked.
    Parts are identified by their multipart `name`: a `filename` parameter in
    `Content-Disposition` is not required on a file part and, when present, is transport metadata
    whose value need not equal the part name; the `request` part needs no `filename` either.
  * All other requests are `application/json`.
* **Responses.**
  * Every JSON response carries `schema` (the schema version, e.g. `"oms/4.0"`), except
    `/api/openapi.json`, which is an OpenAPI document.
  * Every response carries per-stage timings in a `Server-Timing` header. `Server-Timing` is
    diagnostic request telemetry for operators and profilers, and is the stated exception to
    the rule below: a per-request HTTP stage such as `upload`, `validate` or `total` need not
    have a body field. Where a body reports durations too, each body field keeps its own scope
    (`Job.timings_s` the job's execution stages, `Health.timings` rolling summaries,
    `DryRun.predicted_s` predictions); a header figure that measures the same stage is the same
    measurement in the header's unit, not an independent timing, and no client-decision fact or
    estimate is taken from the header.
  * No information the client acts on or uses to interpret an answer — a map name or its
    `updated_at`, job id or state, pose, scale, object, grid value, status, uncertainty or error fact — is carried
    only in headers. Other headers serve transport (`Location`, which duplicates `job_id` in
    the body, `ETag` and cache headers) or the diagnostic `Server-Timing` above.
* **Access.** Requests from the LAN are accepted without authentication: the service is meant
  for a trusted network. Upload caps are recorded in `README.md`.
* **Console** (O11). The same service serves the operator console at `/ui/`, and
  `GET /` redirects to it ([ui.md](ui.md) §2). The console is not part of the API: its
  responses are files, with no `schema`, and `/api/openapi.json` does not describe them.

## 2. Endpoints

Health, `GET /api/openapi.json`, timings (§8) and errors (§9) are base: every implementation
serves them, in no group. Each other endpoint's group or groups are named below or in map.md.

| Method and path | Purpose | Body → response |
| --- | --- | --- |
| `GET /api/health` | Service, inference server and lane states | → [`Health`] |
| `GET /api/openapi.json` | This API, generated from its definitions (base) | → OpenAPI 3.1 |
| `GET /api/maps` | The maps of the data folder (O11) | → [`Maps`] |
| `GET /api/jobs` | The jobs still kept (O11) | → [`Jobs`] |
| `POST /api/maps/{name}/updates` | Start an update job (creates the map) (O1, O4; job and gate groups below) | [`UpdateRequest`] → 202 [`Job`] |
| `POST /api/maps/{name}/updates?dry_run=1` | Check frames, write nothing (O10) | [`UpdateRequest`] → 200 [`DryRun`] |
| `GET /api/jobs/{id}` | Job state and result (O3, or O3-jobs) | → [`Job`] |
| `DELETE /api/jobs/{id}` | Cancel a job (O3, or O3-jobs) | → [`Job`] |
| `GET /api/maps/{name}` | Map summary, with the map's label vocabulary (O1) | → [`MapSummary`] |
| `GET /api/maps/{name}/objects` | Object records (O8) | → [`Objects`] |
| `GET /api/maps/{name}/grid` | Navigation grid (O6) | → [`Grid`] |
| `GET /api/maps/{name}/points` | Fused points inside a box (O6) | → [`Points`] |
| `GET /api/maps/{name}/birdseye.png` | Bird's-eye image (O1) | → `image/png` |
| `GET /api/maps/{name}/birdseye` | Its metadata (O1) | → [`Birdseye`] |
| `POST /api/maps/{name}/locate` | Locate frames in the map (O5); with `update_map`, also start an update with them (§6; the update's groups too) | [`LocateRequest`] → [`Locate`] |
| `DELETE /api/maps/{name}` | Delete the map (O2, §5) | → 204 |
| `GET /api/maps/{name}/places` | The map's places (O12, §12) | → [`Places`] |
| `PUT /api/maps/{name}/places/{id}` | Write a place, or replace it (O12) | [`PlaceWrite`] → [`Place`] |
| `DELETE /api/maps/{name}/places/{id}` | Delete a place (O12) | → 204 |
| `POST /api/frames/analyse` | Analyse one frame, no map change (O7) | [`AnalyseRequest`] → [`Analysis`] |

Groups of §4's endpoints: non-dry-run `POST /api/maps/{name}/updates` is the `O1` update of the
anchored map and returns `O4` per-input statuses in `inputs[]`. When it runs an asynchronous job,
that behaviour belongs to `O3`, or to its part `O3-jobs` (high_level_spec.md §12); `capabilities`
lists `O3-jobs` instead of `O3` for that subset, and either entry serves `GET /api/jobs/{id}`,
`DELETE /api/jobs/{id}` and polling the update. With neither `O3` nor `O3-jobs` an update commits
once, after a fusion that blocks, before answering `202` with that job
(high_level_spec.md §12), so its `inputs[]` are in the `202` body. `accept_if` is `O9` (map.md §4),
and `?dry_run=1` is `O10`. `O4` is per-input status in update and dry-run results; map deletion is
`O2` (§5).

Every `GET` under `/api/maps/{name}`, a locate and a dry run answer from the map's current state and
name it in `updated_at` (map.md §2, `updated_at` and Reads). No parameter or field asks for an
earlier one.

An unknown route answers HTTP 404 and a known route with another method HTTP 405, both with the
error code `invalid_request` (§9).

## 3. Cameras and frames in requests

* **`cameras`** — a dictionary from `camera_id` to [`Camera`]. A camera already known to the map
  may be omitted; sending it again with other values is refused (`camera_conflict`). A camera
  id, once defined, stays known to the map with its values (map.md §2, Ids). A camera sent by an
  earlier job of the same map that is still queued or running counts as known, so a later job may omit it. If that
  earlier job does not commit, the later job fails with `invalid_request`.
* **No poses in a request.** The service alone works out where the cameras are. No request says
  where a camera or the robot is or how it moved, or how a camera sits on the robot, its height
  above the floor (`height_above_floor_m`) apart: a field that does is an unknown field, and an
  unknown field anywhere in a request is `invalid_request`. The map frame is the map's own (map.md
  §1), not the frame of a robot's odometry or of its start: a client learns where a camera stands in
  it from the poses the service gives for the images it sent, in a job's `inputs[]` (§4; from the
  map's first job on) and by locate (§6). The map frame, the map's scale and the cameras placed
  never change afterwards (map.md §1); the content does, where later images show something else
  (map.md §3). What a place says (§12) is a client's note, used for no pose.
* **The first update fixes the scale**, `scale_source` and `scale_sigma_rel` (map.md §1, Scale).
  Depth images, or a camera height with the floor in view, belong in it: sent later they do not
  correct the map. A map that answers `monocular` and must be driven on is deleted (§5) and made
  again with them.
* **`frames[]`** — each [`FrameInput`] has:
  * `name`, unique within the map: a name the map or the request already holds is rejected
    `duplicate`, whatever the image;
  * `image`, a part name;
  * `camera_id`;
  * an optional `height_above_floor_m` with `height_sigma_m`, overriding the camera's;
  * an optional `depth`, a part name: a 16-bit single-channel PNG of the colour image's size,
    pixel-aligned with it (registered depth); a value times the camera's `depth_scale_m` (default
    0.001) is metres along the optical axis (z-depth), 0 no value. Another size, or a part that
    is not a 16-bit PNG, refuses the request with `invalid_request` (`details.field`
    `frames[i].depth`). The ignore masks remove its pixels as they remove the image's. A locate
    frame may carry one too (§6, Query depth);
  * an optional `ignore_mask`, a part name, combined with the camera's mask: a pixel in the
    union of the two masks contributes nothing anywhere (map.md §2, Ignored pixels).
* **`labels`** (update requests, optional) — text prompts added to the map's label
  vocabulary (map.md §5): at most 64 entries, each 1–64 characters after trimming. Labels are
  compared as map.md §5 defines (case-folded, `_` as a space). An invalid label refuses the
  request with `invalid_request` (`details.field: "labels"`); it is never a frame status. The
  objects read reports the effect on each record's label as `label_scores` (map.md §5).
* **Request order** is the order of addition (map.md §3). A client sends the images of one camera in
  the order they were taken: in the map a later frame wins, and the console draws each camera at
  the last of its placed images (ui.md §14). The service does not check this order and refuses no
  request for it.
* **`analyse`** takes one frame, with its camera inline or by id of a map's camera (`map`
  given).

## 4. Updates (O3, O4, O9, O10)

Only `O3` itself requires two phases, provisional frames and commits during fusion (map.md §3).
With `O3-jobs` a job commits once, after fusion.

* **Starting a job.** `POST /api/maps/{name}/updates` creates the map if it does not exist. It
  answers `202` with the [`Job`] in state `queued`, and a `Location: /api/jobs/{id}` header that
  duplicates `job_id`. A locate with `update_map` also starts one (§6).
* **Watching a job.** `GET /api/jobs/{id}` returns:
  * its state, `progress` and `eta_s`;
  * `updated_at`, the map's `updated_at` (map.md §2) that its last commit made; null while it has
    committed nothing, so also in a job that ended without a commit;
  * `created_at` and `ended_at`. Once registration has run, the job also carries
  `inputs[]` and `quality`.
  * `timings_s`, the seconds the job spent per execution stage, a map of stage name to seconds.
    Stages are additive and a consumer ignores those it does not know. `stored_pairs`
    is the time spent measuring stored-to-stored pairs for the cycle rule (map.md §1, Measurable
    pair); it is 0 when no such pair was measured, and cached pairs cost nothing. An HTTP
    request's `upload` and `validate` stages run before the job is submitted, and its request
    `total` spans the HTTP request: neither is a job execution stage, so they are not added to
    `timings_s` or folded into its `total` (they are reported in `Server-Timing`, §1, for the
    requests that measure them).
    When an external multi-view engine is selected, `multiview_<engine>` totals seconds
    spent calling each engine attempted, including failed attempts and retries.
    `multiview_mapanything` then signals fallback. These stages are part of registration;
    they do not identify which frames were placed.
  * `focal_warnings`, optional on the job, including a rejected job. For each
    multi-view call that estimates focal length independently, group distinct views by
    `camera_id` before placement checks. Convert estimated horizontal focal lengths to
    rectified input pixels (undo crop and resize). With at least 8 finite positive estimates,
    let m be their median. If their median absolute deviation is ≤ 3% of m and
    `abs(m / stated_fx_px − 1) > 0.08`, report `{camera_id, stated_fx_px, estimated_fx_px,
    views}` with estimate m and the number of valid views. Keep one warning per camera
    (largest absolute ratio deviation, first on ties); omit the field if none qualify.
    This suggests checking calibration. It changes no intrinsics, checks or statuses.
  * An optional `?wait_s=<s>` (≤ 30) holds the answer until the state changes or the time
    passes. A job already in a terminal state (`committed`, `rejected`, `cancelled`, `failed`)
    answers at once, whatever `wait_s`.
  * Jobs are kept for 24 hours after they end, so that the client that sent one can read its
    answer; the poses in its `inputs[]` are given only there. A job stored in a format the service
    does not read is not kept (`job_not_found`).
* **Cancelling a job.** `DELETE /api/jobs/{id}` answers `200` with the [`Job`] as it is at
  that moment, at once: it never waits for the job to end (map.md §3, Cancel).
  * A `queued` job is `cancelled` in that answer.
  * A running job is asked to stop and may still be in its running state in the answer. It
    ends `cancelled` at its next checkpoint, within one step of its work; the client polls
    `GET /api/jobs/{id}` for the terminal state.
  * A cancel that arrives after the job's last checkpoint, or after the job ended, changes
    nothing and is no error: the answer is the job, in the state it ended or will end in. A
    client may therefore repeat a cancel, and reads `state` to learn what became of the job.
  * An id the service does not keep is `job_not_found`.
* **Inputs.** `inputs[]` has one [`InputStatus`] per frame sent, in request order:

  | Field | Meaning |
  | --- | --- |
  | `name` | The frame's name. |
  | `camera_id` | The `camera_id` the request gave for the frame, whatever the frame's `status`. Once the job has committed, it is the camera of that id in the map summary's `cameras`. |
  | `status` | `registered`, `provisional` (registered, not yet fused: the O3 two-phase state) or `rejected` (Choosing a status, below). A `rejected` frame is no part of the map. |
  | `reason` | Null for `registered` and `provisional`. Set for `rejected`: `no_overlap`, `few_features`, `plain`, `too_close`, `blur`, `duplicate`, `unusable_image`, `depth_inconsistent` (Depth consistency, below) or `rotation_inconsistent` (map.md §4, Repair). |
  | `inliers` | Number of inliers. |
  | `T_map_cam`, `sigma_pos_m`, `sigma_rot_deg` | The pose and its uncertainty. Null for a frame whose `status` is `rejected`. In a job that ends `rejected` (map.md §4) the frames keep their own statuses, and these fields hold the pose and sigmas that would have been committed. |
  | `depth_scale` | Optional. The factor applied to a monocular frame's raw depth for its content in place of the map's k: the floor check's scale (map.md §2, Floor check). Absent otherwise, including `detail` `floor_not_judged`. |
  | `inlier_floor_share` | Optional. The share of the inliers of the frame's pose that are floor points (map.md §2, Texture-aliasing guards): near 1 when the pose rests on the floor's texture. Null when the frame has no points fit (no pose, a rotation-only fit) or the map has no floor. |
  | `min_distance_m`, `scene_distance_m` | With reason `too_close` only: the distance limit applied, and the frame's median scene depth. |
  | `duplicate_of` | With reason `duplicate` only: the name of the frame it duplicates. |
  | `depth_inconsistent_with` | With reason `depth_inconsistent` only: the names of the frames whose sensor depth its committed view contradicts (failing pairs, map.md §4), or, for a frame rejected because its registration rested only on rejected frames, the names of those frames; in canonical order. |
  | `detail` | `floor_not_judged` for a `registered` or `provisional` monocular frame the floor check did not judge (map.md §2, Floor check): it has no `depth_scale` and keeps its pose, and its content is withheld. Null for every other frame. |

  **Choosing a status.** Registration runs over the job's match graph (map.md §2, Match graph),
  which gives each frame its fitted pose, or none. The outcome does not depend on frame order,
  and a dry run predicts the same statuses subject to the limits under Dry run below. The images
  alone place a frame: one they do not place is `rejected`, never put at a guessed place. These
  rules give the status:
  * `registered`: the frame passes the checks below, and its images tie it to the map, directly or
    through other frames of the job (map.md §2). On a map's first update the first frame in
    canonical name order (map.md §2, Match graph) that ends `registered` fixes the map frame (map.md
    §1), and the frames tied to it are the map. The order of the request plays no part in this: the
    client gives the first name to the image that most others overlap, since the images not tied to
    it are `rejected`.
  * `no_overlap`: the frame passes the checks, but nothing ties its images to the map. So end
    * the frames of a first update that are not tied to its first registered frame, even when they
      are tied to each other;
    * every frame of a later update that shows nothing the map holds;
    * the frames of one of a robot's cameras while they share nothing with the map, whatever its
      other cameras see.

    Nothing of a rejected frame is stored: the client can send it again under the same name, once
    the map holds what joins it. A map is always one connected whole: past a stretch that gives no
    pose, such as a bare corridor, every image is `no_overlap` until one shares enough with an
    image of the map. The client then goes back to what the map holds and sends images that
    overlap from there on.
  * A camera that turns on the spot is placed by its rotation, at one common centre (map.md §1),
    in a first update too. The metres of such an update come, as any first update's, from the depth
    images, else from the sent camera heights, else from the monocular model with its wide
    `scale_sigma_rel` (map.md §1, Scale).
  * `unusable_image`: the image does not decode, or its size is not the camera's.
  * `too_close`, `plain`, `blur`, `few_features`: the frame fails a check; the reason is the first
    that fails in this order. `few_features` is fewer keypoints than the registration minimum (§6);
    one `README.md` constant serves both.
  * `rotation_inconsistent`: repair dropped the frame for contradictory rotation measurements or
    loss of connectivity during repair (map.md §4). Only failure of the update's combined repair or
    final check puts this reason in `quality.failed_checks`.
  * `depth_inconsistent`: Depth consistency, below.
  * The job of an update that registers no frame is `rejected`, `quality.failed_checks` holding
    `hard_limit` (map.md §4); when it was the map's first, no map is created.
  * `duplicate`: a name duplicate, or a pose duplicate whose image agrees. `duplicate_of` names
    the frame it duplicates.
    * A name duplicate holds a name the map or the request already holds (§3). It is always
      rejected.
    * A pose duplicate lies within 0.02 m and 2° of a stored keyframe of the same camera,
      or of another frame registered in the same job with the same camera. The one
      pose-duplicate pass, and the single re-run that may follow it, are defined in map.md §2
      (Match graph). The pose test uses the frame's registered pose: a frame that does
      not register can be a duplicate only by name. A pose duplicate is rejected only when its
      image also agrees with that keyframe: at least 90 % of its features re-matched. That
      agreement test uses feature re-matches alone and runs no object detection of its own. The
      job's object detection may run earlier and overlap registration and this pass; a frame
      rejected as a duplicate has any such detections discarded, and they never enter object
      records, `detection_votes`, object ids or content, consume no persistent object id, and
      change neither its `rejected` status nor its first `duplicate_of`. A name duplicate or
      unusable image already rejected before detection is not detected for the map. The
      committed result is the same whether detection ran early or after the pass, and lane
      rules (inference.md) apply. Otherwise it is `registered`, and the later observation wins
      (map.md §3, C13).
    * 0.02 m and 2° are defaults; `README.md` may raise them up to, but not reaching, 0.05 m
      and 5°, so a frame 0.05 m or 5° away is never a duplicate. A view the map already has,
      beyond those limits, is `registered`.
  * `too_close` is only the camera-to-scene distance limit, with `min_distance_m` and
    `scene_distance_m`. Depth never overrides it.
  * A frame with at least 300 image feature inliers to neighbouring keyframes is never rejected
    for distance alone. Depth correspondences never count toward these 300.

  **Pose sigmas** (`sigma_pos_m`, `sigma_rot_deg`) include the
  image-registration noise, calibrated so that the containment targets
  (`update.sigma_containment`, evaluation.md) are met. A registered frame's
  sigmas (map.md §2, Reference sigma) also carry its references' own: a frame resting on a loosely
  placed keyframe reports that looseness. All sigmas are 3-D RMS (§6) and mean the same for every engine.

  **Scale check.** `quality.scale_check` compares the camera heights the client sent with what the
  frames' own depth measures: `{median_ratio, spread, frames}`, over the job's frames that carry a
  sent height (`height_above_floor_m`, per frame or per camera) and show a measurable floor plane of
  their own (map.md §2), whether or not the floor check judged them: the `registered` and
  `provisional` frames of the job. A frame's ratio is H / h_f: its sent height over its own floor
  height in its raw depth (the sensor depth's metres, or the monocular model's own metres, before
  any map scale or per-frame `depth_scale`). `median_ratio` is their median, `spread` 1.4826 × their
  median absolute deviation over `median_ratio`, `frames` their count. Null when no frame qualifies.
  A ratio far from 1 means the sent height and the depth disagree: a wrong height, or a wrong depth
  scale.

* **Gate.** `accept_if` ([`AcceptIf`]) gates the job. The quality report and the gate are
  defined in map.md §4.
* **Depth consistency.** The rules are in map.md §4 (Depth consistency). A client
  sees them as:
  * a frame `rejected` with reason `depth_inconsistent`, its `depth_inconsistent_with` naming
    the frames it contradicts or depended on;
  * `quality.suspect_keyframes[]`, `{name, contradicted_by[{name, agree_ratio_keyframe,
    agree_ratio_frame}]}`: the stored keyframes the job marked suspect;
  * `quality.depth_pairs[]`, `{a, b, agree_ratio_ab, agree_ratio_ba, fails, outcome}`, on jobs
    and dry runs: `outcome` is `frame_rejected`, `keyframe_suspect` or `update_rejected` for a
    failing pair, and null for a pair that passes;
  * `failed_checks` holding `depth_inconsistent` when the whole update is rejected. The last
    round's decision is then reported with `applied: false` on its `depth_pairs` rows and
    `suspect_keyframes` entries.
* **Dry run.** `?dry_run=1` answers synchronously with a [`DryRun`] and writes nothing. It never
  waits behind fusion: it runs on the interactive lane (required once `O3` is claimed), or ahead of
  fusion on a single worker before `O3` (inference.md). It predicts with the procedure of map.md §2
  (Match graph), within the limit documented there for the frames a job places with the multi-view
  engine. On first and later updates it applies the input checks, and predicts pose duplicates for
  the frames predicted `registered` by the rules above, at its predicted poses. Per frame it gives:
  * `features`;
  * the predicted link to the map: `map_inliers`, `predicted_status` (`registered` or
    `rejected`), `predicted_reason`;
  * `prediction_uncertain: true` whenever the job may use the multi-view engine for
    this frame but the dry run uses geometry alone (map.md §2, Match graph).
    Omit otherwise. Even a predicted `registered` frame may be rejected and the update's
    predicted acceptance may change;
  * the predicted links to its neighbours in the request: `neighbour_inliers[]`;
  * the flags `plain` and `too_close`;
  * with `predicted_reason` `duplicate`: `duplicate_of`, as in `inputs[]`;
  * with `predicted_reason` `depth_inconsistent`: `depth_inconsistent_with`, as in
    `inputs[]`;
  * with `predicted_reason` `too_close`: `min_distance_m` and `scene_distance_m`, as in
    `inputs[]`.

  It also gives a predicted `quality`, without fusion, `scale_source` and `scale_sigma_rel`, and
  `updated_at` (null for a new map). It accepts `labels` and reports in `labels` the vocabulary it
  would use (map.md §5).

## 5. Deleting a map (O2)

`DELETE /api/maps/{name}` deletes the map and answers `204`.
* It is refused with `map_busy` while a job of that map is queued, registering or fusing: it never
  cancels a job.
* A read already running ends with its answer.
* An update sent later under the same name makes a new map, with its own `created_at`.

## 6. Locate (O5)

* **Request.** `POST /api/maps/{name}/locate {frames[], cameras?, update_map?}` registers each frame
  against the map's current state. The map does not change unless `update_map` is true (Adding the
  frames to the map, below). A locate frame may carry a `depth` part, with the conventions and
  validation of an update frame's (§3): see Query depth, below. Unlike an update, locate answers
  `invalid_request` for a frame whose image does not decode or is not its camera's size
  (`details.field` `frames[i].image`), and for a `name` repeated in the request (`frames[i].name`).
* **Response.** [`Locate`] gives `updated_at`, `scale_source`, `scale_sigma_rel`, and one entry
  per frame, in request order:

  | Field | Meaning |
  | --- | --- |
  | `name` | The frame's name. |
  | `status` | `located` or `rejected`. |
  | `reason` | When rejected: `no_overlap`, `few_features`, `plain` or `blur`; also `depth_inconsistent`, for a frame that sent depth (Query depth, below); otherwise null. |
  | `T_map_cam`, `sigma_pos_m`, `sigma_rot_deg` | The pose and its uncertainty. The sigmas describe the chosen hypothesis only, not the spread of rivals; they include the image-registration noise, calibrated so that `locate.sigma_containment` (evaluation.md) is met. |
  | `inlier_ratio` | The share of inliers. |
  | `ambiguity` | `{pos_m, rot_deg}` of the strongest supported rival, or null; see below. |
  | `rivals` | `[{pos_m, rot_deg, support}]`, every supported rival; empty when none. |
  | `height_consistent` | With a camera-height scale (see below): whether the located camera height agrees with the expected one within 3 sigma; null otherwise. |
  | `inlier_floor_share` | Optional. The share of the located pose's inliers that are floor points (Floor points, below); null for a turn fit, without a pose or without a map floor. |
  | `depth_check` | Optional. Present only when the frame sent `depth`: `{pose, refused}` (Query depth, below). `pose` is `confirmed` or `untested` for the reported pose, null without a pose; `refused` counts the distinct hypotheses the depth refused, those within the rival tolerance (0.10 m and 5°) of each other counting once. Absent for a frame without depth. |

* **The reported pose** is the hypothesis with the most support (Ambiguity, below), one that
  disagrees with the expected camera height ranking below every supported one that agrees
  (Camera-height scale, below).
* **Sigma convention.** `sigma_pos_m` and `sigma_rot_deg` are 3-D RMS, for update and locate
  alike: σ² is the trace of the position or rotation covariance.
* **Locate sigmas.** A located pose's sigmas come from the images, the map and, on a `camera_height`
  map, the camera height, never from an estimate of where the camera is, so a client may fuse the
  answer with its own.
  * σ_rel = hypot(scale × covariance σ, floor[depth kind]), for position and rotation
    separately: the registration covariance sigma in map metres, and the noise floor below.
  * **Reference scale.** When the located pose rests on points lifted from stored
    depth, the position sigma also holds the reference depth's scale error: hypot(σ_rel,
    s × d), with s the `scale_sigma_rel` of the depth those points came from (the map's, or a
    monocular keyframe's own; over the pose's inliers, the mean, a triangulated point or a depth
    point rescaled to triangulated ones counting 0) and d the median distance from the located
    camera to its inlier points. A pose on triangulated points only has no such term. After this
    bullet and the map-sigma bullet below, σ_rel denotes the updated position and rotation
    sigmas, so weak consensus and camera-height scale below apply to them.
  * **Reference map sigmas** (`OH_MY_SLAM_LOCATE_MAP_SIGMA`, a deployment switch). For a
    points-fit pose, the reference map-sigma term is the inlier-count-weighted root mean square
    of the matched reference keyframes' committed sigmas (their inliers' counts weighting each
    keyframe, position and rotation separately). When the switch is on, σ_rel becomes
    hypot(σ_rel, that term) for position and for rotation; when it is off, that term is 0 and
    σ_rel is unchanged. The switch is process-wide configuration read from the environment:
    `1` (also `true`, `yes`, `on`) turns it on, `0` (also `false`, `no`, `off`) or an unset
    variable turns it off (**default off**); an invalid value is a configuration error.
    * The operator turns it on only after the replay evaluator, run with the switch on, passes
      both `locate.sigma_containment` and `locate.sigma_tightness_bound` (both `pos` and `rot`
      parts, evaluation.md's monocular lower-bound exemption applied, thresholds from
      `examples/targets.json`) for the deployment's maps, scale sources and sensor setup. When
      those metrics have not been shown to pass, or a later replay fails them, the operator
      sets the switch off (`σ_rel` alone) and re-verifies before enabling it again.
    * The service never reads replay or evaluation report files (no per-map or per-machine
      metrics JSON is a source of truth at runtime), never infers ground-truth tightness or
      containment online, and never turns the switch on or off per frame, per request or per
      map. Tightness and containment are aggregate replay metrics, not per-pose quantities;
      there is no per-pose "tightness below lower bound" fallback. Ground-truth metrics belong
      to client-side evaluators (high_level_spec.md §11), which the service never depends on.
  * **Weak consensus.** When the located pose explains less than 40 % of the frame's matched
    keypoints (`inlier_ratio` below 0.4), most matches are unexplained and the covariance of
    the inliers alone is not trusted: the reported sigmas are then at least 0.05 m and 1.0°.
    These are defaults, tunable in `README.md`.
  * **Camera-height scale.** When the map's `scale_source` is `camera_height`, the reported
    position sigma is hypot(σ_rel, |z_located − z_expected|).
    * z_expected is the floor height plus the locate frame's `height_above_floor_m`, or else
      the camera's registered height in the map.
    * Without any height, `height_consistent` is null and the position sigma is σ_rel.
    * `height_consistent` is false when |z_located − z_expected| > 3 × sqrt(height_sigma² +
      σ_z²), with σ_z = σ_rel / √3 (the sigmas are 3-D RMS). height_sigma is, in this order:
      1. the locate frame's own `height_sigma_m`;
      2. else the median `height_sigma_m` that the answer's reference keyframes carried when
         they were sent (the map frames' `height_sigma_m`);
      3. else, when none of them carries one, the median of those reference keyframes'
         `sigma_pos_m` / √3;
      4. else the default recorded in `README.md`.
    * Such a hypothesis ranks below any height-consistent rival.
  * Noise floors, position / rotation. These are defaults, tunable in `README.md`:

    | Depth | Floor |
    | --- | --- |
    | with depth | 12 mm / 1.25° |
    | without depth | 0.15 m / 2.1° |
* **Query depth.** A frame that sends `depth` (§3) has every pose hypothesis tested, in the map's
  metres (map.md §1, Scale), against its references' sensor depth images, with registration's depth
  confirmation (map.md §1, Measurable pair and Depth agreement: `SENSOR_DEPTH_TOL`, `MIN_AGREEING`,
  `DEPTH_CONFIRM_AGREEMENT`, the occlusion rule):
  * the references taken, in order, are those carrying a sensor depth image that hold at least
    the registration minimum of the hypothesis's inliers, most inliers first, as the
    registration gate takes them (map.md §2, Match graph). The query's depth points at
    the hypothesis are mapped into the reference's view and the reference's into the query's.
    The first reference whose pair fails in either direction (at least `MIN_AGREEING` points
    agree or contradict, fewer than `DEPTH_CONFIRM_AGREEMENT` of them agree: the failing pair of
    map.md §4) refuses the hypothesis; the first whose pair passes both ways confirms it; a pair
    measuring too few points either way passes the decision to the next reference. With none
    left the hypothesis is untested;
  * between confirmed hypotheses the depth tells which pose the scene is, as the parallax does
    for translational twins in registration (map.md §1): each is measured against every
    reference that decided (confirmed) one of the confirmed hypotheses, its agreement the lowest
    ratio over the pairs' ways that measure at least `MIN_AGREEING` points (agreeing or
    contradicting; a way measuring fewer is left out, so a reference that measures neither way
    of the hypothesis is out of its score, which is over the references that do measure it; with
    none it has no score and is kept), and one whose agreement falls short of the best score by more
    than a margin (`README.md`, 0.05) is refused too;
  * a refused hypothesis is no hypothesis: it is neither the reported pose nor a rival, nor the
    best hypothesis that support is counted against. When every hypothesis is refused the frame
    is `rejected` with `depth_inconsistent`: its depth contradicts the map at every pose its
    images give;
  * a reference without a sensor depth image (a monocular keyframe, whose depth scale is
    estimated) tests nothing: the query depth measures no reference's scale. A scene symmetric in
    depth too (a translational twin along a plain wall that agrees with every reference's depth,
    a symmetric room's flip) keeps its rival: it is the accepted degenerate case of map.md §4;
  * the query depth does not change the located pose, its sigmas (they keep the noise floors above
    and the calibration of `locate.sigma_containment`), the floor points rule below or a turn
    fit (placed at its keyframes' own centre, reported `untested`): it only tests hypotheses;
  * `depth_check` reports it.
* **Floor points.** The depth-consistency guard of registration (map.md §2,
  Texture-aliasing guards: each inlier against the frame's own depth) does not apply to a locate
  frame, even one that sends depth (Query depth tests whole hypotheses instead); the floor guard
  does. With a map floor (`floor_z_m`, when the map has one), a map point
  within max(0.06 m, 3 × hypot(`floor_sigma_m`, its height sigma)) of it is a floor point (its
  height sigma: its depth's relative sigma, the map's `scale_sigma_rel` unless that is
  `monocular` and a per-point noise, `README.md`, times its keyframe camera's height above the
  floor), and
  repeated floor texture (planks, tiles, carpet) must not place a frame alone:
  * the hypotheses also include a fit on the off-floor correspondences alone;
  * only a hypothesis with at least the registration minimum of off-floor inliers can be the
    reported pose; support is as below, counted against the best such hypothesis;
  * every other supported hypothesis, a fit dominated by floor points included, can be a rival:
    one that disagrees with the reported pose by more than the rival distances makes it
    `ambiguity`;
  * when no hypothesis qualifies, a floor-only fit is no pose: the frame is `rejected`
    `no_overlap`.

  Without a map floor there are no floor points and this rule does not apply. The locate
  index's points are lifted from each keyframe's content depth, the depth at its own scale
  (map.md §2, Floor check: a monocular keyframe's own scale when the floor check gave it one),
  so its floor lies at the map floor: unlike registration, which lifts at the map's k, no
  per-keyframe floor ratio remains.
* **Ambiguity.** `ambiguity` is non-null whenever a supported rival hypothesis exists.
  * A rival is a pose hypothesis, other than the reported one, farther than 0.10 m or 5° from
    it. Hypotheses come from separate groups of reference keyframes, each
    solved on its own correspondences, as well as from subsets of one group, so that one biased
    solution meets a rival when another group of references disagrees.
  * A hypothesis's support is its inlier count over the best hypothesis's inlier count (at most
    1). A rival is supported when its support is at least 0.25, whatever else its inliers
    explain.
  * `pos_m` and `rot_deg` are the distance from the best-supported rival to the reported pose.
  * `rivals` lists every supported rival with its distance and support, strongest first;
    `ambiguity` repeats its first entry. Rivals within 0.10 m and 5° of each other are one
    rival: only the strongest of them is listed.
* **Reasons.**
  * `depth_inconsistent`: the frame's depth refused every hypothesis (Query depth).
  * `few_features`: the frame has fewer keypoints than a pose needs inliers, counted as
    registration extracts them (SIFT at registration's contrast threshold, outside the
    ignored pixels, `README.md`). That minimum is the registration minimum, an implementation
    constant recorded in `README.md`.
  * `no_overlap`: the frame has enough keypoints but gets no pose.
* **Provisional frames (required once `O3` is claimed).** Locate works against a map
  whose newest frames are still provisional, and uses them as references.
* **Suspect keyframes.** Locate never uses a keyframe the depth-consistency limit
  marked suspect (map.md §4) as a reference.
* **Frames the floor check did not judge.** A keyframe with `detail`
  `floor_not_judged` (map.md §2) stays a reference for image matching and pose, with its
  features used and its depth not (in locate; registration's rule is map.md §2): that depth lifts no located
  frame, gives it no keypoint depth, no depth confirmation of a candidate pose and no scale
  evidence. A frame whose only references that carry depth are such keyframes is located as one
  with no depth reference: from the images alone.
* **Nothing located** is a `200` response with every frame `rejected`, not an error.
* **Adding the frames to the map.** With `update_map: true` (default false) the request
  also starts an ordinary update (§4) of the map, with the same cameras and frames: each frame's
  camera height, depth and mask as sent.
  * The answer is the one locate gives without it, plus `job`: the queued [`Job`]. `job` is absent
    when `update_map` is false.
  * The job follows the update's rules alone. It takes every frame, those locate rejected
    included, and never uses a located pose. The status and the committed pose of each
    frame are in the job's `inputs[]`; the pose may differ from the located one.
  * The update's validation and its other refusals (`inference_unavailable`, `payload_too_large`
    for the free disk) also apply, before anything runs: the request then answers the error and
    locates nothing. A name the map already holds is no error: the job rejects that frame as
    `duplicate`.
  * The map must exist (`map_not_found`), and the job fails with `map_not_found` when, as it
    starts, the map the frames were located in was deleted, even if another one has its name.
    Making a map, `labels` and `accept_if` belong to the updates endpoint.
  * When locate answers an error, no job is queued.

## 7. Frame analysis (O7)

* **Request.** `POST /api/frames/analyse {image, camera + map? | camera_id + map, depth?,
  ignore_mask?, outputs[], labels?, labels_only?, z_band_m?, bearing_step_deg?, voxel_m?,
  min_score?}` analyses one frame and changes nothing. It is multipart, as an update: a JSON part
  `request` and the file parts it names. The frame's depth is read with its camera's
  `depth_scale_m`. A `map` gives the camera of a `camera_id` and its label vocabulary (Labels,
  below), nothing else: neither its frame, nor its scale, nor its objects. A camera whose height
  changes is sent inline, with its `height_above_floor_m` at this image: by `camera_id` it has the
  height stored with the map's camera.
* **Frame of the outputs.** Every output is in the **level camera frame** of the image, but for
  what is named in pixels or in the camera frame. Its origin is the camera's optical centre, z is
  up, and +x is the camera's heading (high_level_spec.md §3). Up is the gravity estimated from the
  image, refined by the floor plane of the frame's depth when it shows one (`README.md`); the
  depth is used as measured.
  * `T_level_cam` is the pose of the camera's optical frame in it; its translation is 0.
  * **On the map.** With the pose `T_map_cam` that locate gives for the same image (§6),
    T_map_cam · T_level_cam⁻¹ takes a point, an object's centre or a beam's direction into the map
    frame, whatever way the camera looks. The metres are the analysis's own (Scale, below).
  * **The error of up** is in no sigma of the answer. It cancels in a point or a centre taken into
    the map frame as above. It stays in the heights and box axes of the level camera frame, and in
    what a range scan takes for floor or obstacle and at what range.
* **Outputs.** `outputs` chooses any of:
  * `objects` — [`AnalysisObject`]: as map.md §5, plus `bbox_px` and `centre_cam_m`, without
    the map-only fields (`state`, `moved_from_m`, `region`, `supported_by`,
    `inside_of`, `label_scores`, `detection_votes`), which only [`MapObject`] carries;
  * `masks` — implies `objects`: each object also carries `mask`, its pixels in the
    image (`{size: [height, width], counts}`, COCO run-length encoding, column-major, compressed
    string form), ignored pixels removed;
  * `points` — the frame's 3-D points (`float32` xyz), their object ids (`uint32`, 0 = none) and
    `rgb` (`uint8`), each as a base64 array, thinned to the voxel size given;
  * `range_scan` — per bearing in the horizontal plane: `range_m` and `kind`:
    * `obstacle`: the nearest surface within `z_band_m`;
    * `floor_end`: the farthest floor seen, when no obstacle is;
    * `unseen`.

    `z_band_m` is `[bottom, top]` in metres above the floor under the camera, not above the camera.
    That floor is the floor plane the frame's depth shows, else the plane that lies the sent
    `height_above_floor_m` below the camera. With neither, the floor is unknown and every beam is
    `unseen`: a client that sends the camera height always has a floor.
  * `depth` — the frame's depth at the image's size, as a base64 `uint16` array (rows ×
    columns), metres = value × 0.001, 0 = no value (also for a non-finite value), 65 535 beyond
    65.535 m: the input depth when given, else the model's.
* **Labels.** `labels` are text prompts with the rules of an update's labels (§3): at
  most 64 entries, each 1–64 characters after trimming, compared as map.md §5 defines; an invalid
  label refuses the request with `invalid_request` (`details.field: "labels"`). Detection prompts
  with the default vocabulary (`README.md`), the map's vocabulary when `map` is given, and
  `labels`, duplicates removed; with `labels_only: true` (default false) it prompts with `labels`
  alone, and `labels_only` without `labels`, or with an empty list, is `invalid_request`. A detection's `label` is the
  prompt it was detected as, in the client's form when it equals one of the request's `labels`.
* **Matches.** When `labels` is given, the response carries `matches`, one entry per
  client label in request order: `{label, object_id, score}`, the returned object (score at
  least `min_score`) whose `label` equals that label with the highest `score`, ties broken by
  the lower `id`; `object_id` and `score` are null when no returned object has that label.
  `matches` refers to `objects`, so a request with `labels` returns `objects` even when
  `outputs` does not name it.
* **Camera-frame centre.** Every [`AnalysisObject`] carries `centre_cam_m`, its box
  centre in the camera's optical frame (x right, y down, z forward), in metres at the output's
  scale: `centre_m` is T_level_cam · `centre_cam_m`.
* **Object ids.** Every detection gets an id of that answer alone, from 1 000 000 up, in `objects`
  and in the points' `object_id`: it names no object of a map. `object_id` 0 means no object.
  Points carry non-zero ids only when the request also asks for objects (`objects`, `masks` or
  `labels`): `points` alone runs no detector.
* **Range-scan bearings.** The scan lists the whole circle, bearings k × `bearing_step_deg` in
  (−180°, 180°]; a bearing outside the camera's view is `unseen`. `bearing_step_deg` is at least
  0.1° (at most 3 600 beams), and `z_band_m`'s top must be above its bottom; otherwise
  `invalid_request`.
  * `bearing_deg` is counter-clockwise from the camera's heading, and `range_m` is measured from
    the camera's position projected on the floor.
* **Scale check.** When the camera gives `height_above_floor_m`, the response carries
  `scale_check`: `{sent_height_m, model_height_m, ratio, floor_inlier_share, depth_source,
  floor_tilt_deg}`. `model_height_m` is the camera's height above the frame's own floor plane in
  the raw depth (`depth_source` `sensor` with a depth image, else `monocular`, the model's own
  metres, before the sent height rescales it); `ratio` is `sent_height_m / model_height_m`;
  `floor_tilt_deg` is the angle between the frame's floor normal in the raw depth and the gravity
  estimated from the image alone, before the floor plane refines it: how far the depth and the image
  disagree on what is level, null without a floor plane; `floor_inlier_share` is the share of the
  frame's valid depth pixels on that plane. With no measurable floor plane, `model_height_m` and
  `ratio` are null and `floor_inlier_share` is 0. Absent without a sent height.
* **Depth sigma.** The output `depth_sigma` is σ(ln z) per pixel of `depth`, base64 `uint16`,
  value × 0.001, 0 where `depth` is 0: the scale's sigma combined with the frame's own spread.
* **Unsupported beams.** A range-scan beam's nearest return counts only when it is
  held by at least a minimum number of valid pixels (a constant in `README.md`), none of them
  the model's low-confidence pixels, depth edges or image-border pixels; a beam whose returns
  are all unsupported is `unseen`, never a short-range `obstacle`. Each beam carries `support`,
  the number of pixels holding its return (for `floor_end`, the beam's supported floor pixels; 0
  for `unseen`). The model's low-confidence pixels are those without depth and a margin around
  them (a constant in `README.md`). The ignored pixels' border (§3 `ignore_mask`) is a depth
  edge: the model saw the robot's body there unaltered (map.md §2, Ignored pixels), so the pixels
  next to it hold no return either.
* **Upload.** An analysis stores nothing: only the upload cap applies (`payload_too_large`), not
  the free-disk rule of an update.
* **Scale.** The response carries `scale_source` and `scale_sigma_rel`: `depth` with the frame's
  depth, else `camera_height` when the camera gives its height and the frame shows a measurable
  floor plane, else `monocular`.

## 8. Expected durations

* **Timings.** `GET /api/health` reports `timings`: the median and p90 seconds of the last 50
  measurements on this machine, as run:
  * per frame: registration, fusion, locate and frame analysis;
  * per request: grid and objects reads.

  Before any measurement, they report the values recorded in `README.md` for this machine,
  marked `source: default`.
* **Job estimates.** A [`Job`] fills `eta_s` from the moment it is queued: the queue ahead plus
  its own predicted registration and fusion.
* **Dry-run estimates.** A [`DryRun`] reports `predicted_s {registration, fusion}` for its frame
  set.

## 9. Errors

* **Error body.** Every error answers an [`Error`]:
  * `code`, from a fixed list;
  * `message`, which says what to do;
  * `retryable`;
  * `details`.
* **Error list.**

  | `code` | HTTP | Retryable | When |
  | --- | --- | --- | --- |
  | `invalid_request` | 400 | no | Body or parameter fails validation; `details.field` names it |
  | `invalid_request` | 404 | no | Unknown route |
  | `invalid_request` | 405 | no | Method not allowed on a known route |
  | `camera_conflict` | 409 | no | Camera redefined with other values |
  | `map_not_found`, `job_not_found` | 404 | no | Unknown name or id |
  | `place_not_found` | 404 | no | Delete of a place the map does not hold (§12 only) |
  | `map_replaced` | 409 | no | Write of a place meant for another map than the one that has the name now (§12 only); `details.created_at` is the present map's |
  | `map_unreadable` | 410 | no | The map is stored in a format the service no longer reads (map.md §1): delete it and send its images again |
  | `map_busy` | 409 | yes | Delete during a queued or running job (§5) |
  | `inference_unavailable` | 503 | yes | Inference server down or restarting |
  | `out_of_memory` | 503 | yes | Device memory exhausted; the server recovers |
  | `payload_too_large` | 413 | no | Upload over the cap or the free disk |
  | `internal` | 500 | no | A bug; `details` names the failing stage |

* **Inputs are not errors.** A frame that cannot be used is never an error: it is an input
  status. Exceptions, all `invalid_request`: an image that does not decode or is not its
  camera's size, in locate (§6) and frame analysis (§7), and a name repeated in a locate request.

## 10. Operator reads (O11)

Two reads exist for the operator console ([ui.md](ui.md)). They are reads
like the others: they never wait for an update, never need the inference server, and change
nothing. A service that serves them and the console lists `O11` in `capabilities`.

They are outside the pruning rule of high_level_spec.md §1: the skill reads none of them.
`SKILL.md` does not list them. It carries one line instead, the console's address and link
form (`http://HOST:9091/ui/#map=<name>`, ui.md §3), so the skill can tell its user
where to look at the map.

* **Map list.** `GET /api/maps` answers [`Maps`]: every map that has a commit,
  ascending by name, each as a [`MapEntry`]:

  | Field | Meaning |
  | --- | --- |
  | `name` | The map's name. |
  | `created_at`, `updated_at` | The instants of its first and last commits (map.md §2). |
  | `frames`, `objects` | The numbers of its keyframes and of its objects, `struck` records left out (map.md §5), as in the map summary. |
  | `running_job` | As the map summary's. |
  | `active_jobs` | The map's queued and running jobs. |

  * It is answered from the store's index: it reads no map's content, so its time does not
    grow with the maps' sizes.
  * A data folder without maps answers an empty list, not an error.
  * A map whose first job has not committed is not listed: its job is in the job list.
  * An entry carries no map-frame metres, so no scale; the map summary has it.
  * There is no paging.
* **Job list.** `GET /api/jobs?map=<name>&limit=<n>` answers [`Jobs`]: the jobs the service
  still keeps (§4), queued and running ones included, newest `created_at` first.
  * `map` keeps one map's jobs. A name that is not a valid map name is `invalid_request`; a
    valid name with no job, or of a map that does not exist, answers an empty list.
  * `limit` (default 50, at most 500) caps the list, and `truncated` says whether it did.
  * Each [`JobEntry`] is the job without its `inputs`, `quality`, `focal_warnings`,
    `scale_source`, `scale_sigma_rel` and `timings_s`: `job_id`, `map`, `state`, `progress`,
    `eta_s`, `created_at`, `ended_at`, `updated_at`, and:

    | Field | Meaning |
    | --- | --- |
    | `frames` | The number of frames the request sent. |
    | `statuses` | `{registered, provisional, rejected}`: how many of its inputs have each status. Null until the job has `inputs`. |
    | `accepted`, `failed_checks` | The job's `quality.accepted` and `quality.failed_checks`; null and empty until the job has `quality`. |
    | `error_code` | The job's `error.code`, or null. |

  * The whole job is `GET /api/jobs/{id}`.
  * The jobs of a deleted map stay listed until their time passes.

## 11. Examples

The rules are those of the sections named; the examples add none. They use the 13 photos of
`examples/office_sequence`, one camera, here called by their place in name order.
A white cup stands on the window sill in photos 1–4. Photos 12 and 13 show the same place without
it, and no other object was moved.

1. **Make a map, then update it** (§4; map.md §3, §5).
   * `POST /api/maps/office/updates` with photos 1–9 makes the map. Once the job has committed, the
     objects read holds the cup, `confirmed`.
   * The same request with photos 10–13 updates it. Once that job has committed:
     * the map has a later `updated_at` and 13 keyframes;
     * the cup is `struck`: no point of the map carries its id, the summary does not count it, and
       the next update that commits drops its record;
     * the other objects photos 1–9 showed keep their ids.
   * Photos 10–13 sent one per update remove the cup too, at the latest with photo 13: after photo
     12, it is the second that shows the cup's place empty. The cup is then no object of the map:
     its record is `struck`, or already dropped when an earlier of these updates struck it.
2. **The cameras of an update's images** (§4, Inputs). The second job's `inputs` holds four
   entries, one for each of photos 10–13 in the order sent, each with its `camera_id`, its `status`
   and, unless `rejected`, its `T_map_cam` and sigmas. No entry is about photos 1–9. An update of
   one image has one entry.
3. **The cameras of images, with the map left as it is** (§6). `POST /api/maps/office/locate` with
   photos 12 and 13, sent between the two updates, answers `frames` with two entries in the order
   sent, each `located` with its `T_map_cam` and sigmas. No job is made; `updated_at`, the
   keyframes and the objects stay as they were, so the cup is still in the map. With
   `update_map: true` the answer is the same plus `job`, an update as in 1 and 2.

## 12. Places (O12)

A **place** is a named spot that a client writes on a map for other clients to read: a
thing it confirmed, or a room. The service stores it and uses it for nothing; it never makes,
judges, changes or removes one by itself.

* **Read.** `GET /api/maps/{name}/places` answers [`Places`]: the map's `created_at`,
  `updated_at` and scale, and `places`, the map's [`Place`] records ascending by `id`.
  The places are those of the map its `created_at` names, also when that map is deleted or made
  again meanwhile.
* **Write.** `PUT /api/maps/{name}/places/{id}` with a [`PlaceWrite`] makes the place of that id,
  or replaces it whole: a field left out is empty afterwards, whatever it was. It answers `200` with
  the [`Place`] as written.
  * The client chooses the `id`; it has the form of a map name (1–64 letters, digits, `.`, `_`,
    `-`, starting with a letter or digit) and is matched exactly.
  * Of two writes of one id the later one wins. Writes of different ids never undo each other.
* **Delete.** `DELETE /api/maps/{name}/places/{id}` answers `204`, or `place_not_found` when the
  map holds no place of that id. It acts on the map that has the name when it arrives.
* **Fields.**

  | Field | In a write | Meaning |
  | --- | --- | --- |
  | `map_created_at` | required | The `created_at` of the map the place is meant for, as the service gave it (map summary, map list or `Places`). Only in a write. |
  | `name` | required | The place's name, 1–200 characters. |
  | `kind` | required | `thing` or `room`. |
  | `position_m` | required | `[x, y, z]`, map frame. |
  | `other_names` | optional, else `[]` | Other names for it, a list of texts. |
  | `size_m` | optional, else null | `[x, y, z]`, each above 0; refused for a `room`. |
  | `stand` | optional, else null | `{position_m: [x, y], yaw_deg}`: where a robot stood when it confirmed the place, and its heading, counter-clockwise from +x. It says where the robot was, not a camera: it is no camera pose (high_level_spec.md §5). |
  | `route_m` | optional, else null | `[[x, y], ...]`: the way it was reached, in order. |
  | `confirmed_by`, `robot` | optional, else null | Texts of the client's own. |
  | `id`, `created_at`, `updated_at` | refused | Only in a [`Place`]: its id, and the instants of its first and its last write, UTC to the millisecond. A replacement keeps `created_at`; only a write changes `updated_at`. |

  A [`Place`] has every field of the table but `map_created_at`. Its values are the client's own,
  as sent: the service gives them no uncertainty, and the answer to a write carries no scale. A
  position keeps its meaning, since neither the map frame nor the map's scale ever changes
  (map.md §1).
* **The map must be the one meant.** A place never creates a map (`map_not_found`). When
  `map_created_at` is not the present map's `created_at`, the write is refused with `map_replaced`,
  whose `details.created_at` is the present one. This holds up to the instant the place is stored:
  a write that meets a deletion of the map never lands on a map made again under the name. On a map
  in an earlier format the three requests answer `map_unreadable` (map.md §1).
* **Refused writes.** Any other fault of a write is `invalid_request`, its `details.field` the
  field at fault (e.g. `stand.yaw_deg`): an unknown field, a value outside the table, more route
  points than the limit (`route_m`), or a new place on a map that holds the most it may (`id`).
  The limits are constants in `README.md`, 1 000 route points a place and 1 000 places a map; so is
  the cap on the body of a write (`payload_too_large`). A refused write changes nothing.
* **Which error.** The first that applies, on a write and a delete alike: the form of the map name
  and then of the `id` (`invalid_request`, `details.field` `name` or `id`); the body
  (`payload_too_large`, `invalid_request`); the map (`map_not_found`, `map_unreadable`);
  `map_replaced`; then the limit of places, or `place_not_found`.
* **No job.** A write or a delete is no update (map.md §2, Places): it changes no frame, object or
  grid and not the map's `updated_at`, so two `Places` with the same `updated_at` may differ in
  their places. None of the three requests waits for a job, is refused because of one, or needs the
  inference server.
* **Time.** On the serving machine, on a map of 300 keyframes and 1 000 places, also while an update
  runs, a write, a delete or a read answers within 0.2 s (median) with routes of 10 points on average.
  Longer routes take longer to read.
