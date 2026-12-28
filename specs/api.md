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
  * Every JSON response carries `schema` (the schema version, e.g. `"oms/3.4"`), except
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
* **Console** (O11, oms/2.20). The same service serves the operator console at `/ui/`, and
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
  earlier job does not commit, the later job fails with `invalid_request`. A camera on a fixed
  mount may carry `body_mount` (oms/2.15, [`BodyMount`]), its pose in the robot's body frame
  (§4, Body links); it is one of the camera's values.
* **`frames[]`** — each [`FrameInput`] has:
  * `name`, unique within the map: a name the map or the request already holds is rejected
    `duplicate`, whatever the image;
  * `image`, a part name;
  * `camera_id`;
  * an optional `prior` [`Prior`]. A prior without sigmas takes fixed defaults: `metric`
    0.05 m / 2°, `drifting` 0.20 m / 5°. Clients should always send sigmas. A prior may also
    give `sigma_tilt_deg` (oms/2.4), the 1-σ uncertainty of its pitch and roll, known from
    gravity, independent of `sigma_rot_deg` (map.md §1, Prior rotation sigma), and
    `odometry_epoch` (oms/2.18), an integer (default 0) that the client increments whenever
    it re-anchors the odometry its priors come from: a reset, or a relocalisation that jumps
    its odometry frame (map.md §1, Odometry epochs);
  * an optional `height_above_floor_m` with `height_sigma_m`, overriding the camera's;
  * an optional `depth`, a part name: a 16-bit single-channel PNG of the colour image's size,
    pixel-aligned with it (registered depth); a value times the camera's `depth_scale_m` (default
    0.001) is metres along the optical axis (z-depth), 0 no value. Another size, or a part that
    is not a 16-bit PNG, refuses the request with `invalid_request` (`details.field`
    `frames[i].depth`). The ignore masks remove its pixels as they remove the image's. A locate
    frame may carry one too since oms/2.17 (§6, Query depth);
  * an optional `ignore_mask`, a part name, combined with the camera's mask: a pixel in the
    union of the two masks contributes nothing anywhere (map.md §2, Ignored pixels);
  * an optional `body` (oms/2.15, [`FrameBody`]): the camera's mount on the robot's body at the
    exposure and the body's motion since an earlier frame, a metric relative prior (§4, Body
    links).
* **`labels`** (update requests, optional, oms/2.3) — text prompts added to the map's label
  vocabulary (map.md §5): at most 64 entries, each 1–64 characters after trimming. Labels are
  compared as map.md §5 defines (case-folded, `_` as a space). An invalid label refuses the
  request with `invalid_request` (`details.field: "labels"`); it is never a frame status. The
  objects read reports the effect on each record's label as `label_scores` (oms/2.4, map.md §5).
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
    Stages are additive and a consumer ignores those it does not know. `stored_pairs` (oms/2.4)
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
  * `focal_warnings` (oms/2.23), optional on the job, including a rejected job. For each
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
    answer; the poses in its `inputs[]` are given only there.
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
  | `camera_id` | Optional (oms/3.2). The `camera_id` the request gave for the frame, whatever the frame's `status`. For a frame with a committed pose, the camera is the one of that id in the map summary's `cameras`. Absent in a job stored before oms/3.2. |
  | `status` | `registered`, `provisional` (registered, not yet fused: the O3 two-phase state), `kept_at_prior` or `rejected` (Kept at prior and Choosing a status, below). |
  | `reason` | Null for `registered` and `provisional`. Set for `rejected` and `kept_at_prior`: `no_overlap`, `few_features`, `plain`, `too_close`, `blur`, `prior_conflict`, `duplicate` or `unusable_image`; for `rejected` only, also `depth_inconsistent` (oms/2.16, Depth consistency, below) and `rotation_inconsistent` (oms/2.22, map.md §4, Repair). |
  | `inliers` | Number of inliers. |
  | `T_map_cam`, `sigma_pos_m`, `sigma_rot_deg` | The pose and its uncertainty. Null for a frame whose `status` is `rejected`. For the frames of a job the gate rejected (`accept_if`, map.md §4) the frames keep their own statuses, and these fields hold the pose and sigmas that would have been committed. |
  | `depth_scale` | Optional (oms/2.4). The factor applied to raw monocular depth for content in place of the map's k: the floor-check scale (map.md §2, including `stereo_scale.judged`), else the confident `stereo_scale.scale` when applied under map.md §1, Keyframe depth scale (`judged` stays false). Absent otherwise, including `detail` `floor_not_judged`. |
  | `body_link` | Optional (oms/2.15). Present when the frame sent `body.motion`: what became of its link to its `from` frame, `{from, state, reason, baseline_m, sigma_m, rotation_deg, rotation_residual_deg}` (Body links, below). |
  | `stereo_scale` | Optional (oms/2.14). Present when the frame's own depth scale was measured by motion stereo at the job's end (map.md §1, Keyframe depth scale): `{scale, sigma_rel, neighbours, judged}`, with `link_neighbours` (oms/2.15). `scale` is the factor from its raw depth to map metres (comparable to `depth_scale`), `sigma_rel` its relative sigma, `neighbours` the names of the keyframes whose pairs gave it, `link_neighbours` those of them whose pair's baseline was a body link path, and `judged` whether it decided the floor check (map.md §2, Floor check, About a measured scale: the frame then has `depth_scale` and its content instead of `detail` `floor_not_judged`). Absent when nothing was measured. It never changes the frame's registration or pose. |
  | `prior_residual_m`, `prior_residual_deg` | The residual between the committed pose and the frame's prior as placed (map.md §1, The prior as placed), for every status with a pose: registered, provisional and kept frames alike; null without a prior. On a job the gate rejected, against the pose that would have been committed. Their maximum over the registered frames is `quality.max_displacement_m` / `max_displacement_deg`, frames without a prior aside: those are measured against their image-only pose (map.md §1). |
  | `prior_residual_sent_m`, `prior_residual_sent_deg` | Optional (oms/2.13). The residual between the committed pose (on a job the gate rejected, the pose that would have been committed) and the frame's prior **as sent**, before any prior scale or drift estimate placed it, for every status with a pose (a kept frame's included: its distance from what it sent); null without a prior or a pose. With `prior_residual_*` (against the prior as placed) and `quality.drift_correction`, a client separates what the drift estimate moved from what the images moved. |
  | `inlier_floor_share` | Optional (oms/2.13). The share of the frame's image pose's inliers that are floor points (map.md §2, Texture-aliasing guards): near 1 when the pose rests on the floor's texture. Null when the frame has no points fit (no image pose, a rotation-only fit) or the map has no floor. |
  | `group_seed` | Optional (oms/2.26). On a `registered` or `provisional` frame: the name of the frame at whose prior alone the frame's group stands in the map (map.md §2, Match graph, step 2; the seed names itself; a seed dropped as a duplicate is replaced by the group's first frame; of two groups joined, the one with the larger seed sigma), null when images tie the frame to the map's origin. A group is no better placed than its seed's prior was: a pose in a group seeded in the same job says nothing about the client's drift, and one in an earlier group only how far the odometry drifted since that seed. As of this job: a later one can tie the group to the map. |
  | `min_distance_m`, `scene_distance_m` | With reason `too_close` only: the distance limit applied, and the frame's median scene depth. |
  | `duplicate_of` | With reason `duplicate` only: the name of the frame it duplicates. |
  | `depth_inconsistent_with` | With reason `depth_inconsistent` only (oms/2.16): the names of the frames whose sensor depth its committed view contradicts (failing pairs, map.md §4), or, for a frame rejected because its registration rested only on rejected frames, the names of those frames; in canonical order. |
  | `detail` | For a `kept_at_prior` frame kept for a failed check (`reason` `plain`, `blur`, `few_features` or `too_close`): `loose_image_pose` when its image pose fails a looseness test (that detail wins whatever else it fails, while `reason` stays the check's), else `conflict_unsupported` when its image-only pose conflicts with the prior beyond the conflict bound (it contributes nothing, free-by-rule cells included), and **null otherwise — including when the images give no pose at all**. For another `kept_at_prior` frame: `no_image_pose` (the images give no pose), `loose_image_pose` or `conflict_unsupported`, as its images showed. For a `registered` or `provisional` monocular frame the floor check did not judge (oms/2.5; map.md §2, Floor check): `floor_not_judged`; the frame has no `depth_scale`, keeps its pose, and its content is excluded. Null for every other frame. |

  **Kept at prior.** `kept_at_prior` is a frame with a prior that its images did not confirm.
  `reason` says why it is kept, and `detail` follows the table above and the rules below.
  * **Pose.**
    * With a `metric` prior, its pose is the prior as placed (the prior itself while no prior
      scale is in force; map.md §1, Prior scale) and its sigmas are the prior's.
    * With a `drifting` prior, its pose is the prior placed through the current drift estimate,
      with the drift-grown sigmas (map.md §1, Drift-grown sigma; a prior without sigmas takes
      the 0.20 m / 5° default of §3). This holds on every engine.
    * With a used body link to a confirmed frame (oms/2.15, Body links below), its pose is the
      linked pose with the composed sigmas, whatever its prior (map.md §1, Body links).
  * **Residuals.** Its `prior_residual_*` are 0, measured against the prior as placed; its
    `prior_residual_sent_*` are its distance from the prior as sent.
  * **References.** It is stored, but neither locate (§6) nor the registration of new frames
    (map.md §2) uses it as a reference.
  * **Content.** What it contributes to the map is defined in map.md §2 (What a frame
    contributes). A client reads it from the frame's `reason` and `detail`:
    * `detail` `conflict_unsupported` (the `reason` is `no_overlap`, or the failed check that
      won it): nothing, free-by-rule cells included;
    * **Too-close exception:** `reason` `too_close` with a null `detail` (kept for distance
      alone: neither loose nor conflicting), on a frame sent with a `metric` prior: its
      detections and its in-range depth, at the prior pose;
    * every other kept frame (including any `detail` `loose_image_pose`): free-by-rule cells
      only.

    A later job whose images confirm the frame lists it in `quality.reregistered` (map.md §2,
    Re-registration); from then on it counts normally.
  * A registered or provisional frame with `detail` `floor_not_judged` is not a `kept_at_prior`
    frame: its pose is trusted and its content is withheld (map.md §2, Floor check).

  **Choosing a status.** Registration runs over the job's match graph (map.md §2, Match graph),
  which gives each frame its fitted pose, or none. The outcome does not depend on frame order,
  and a dry run predicts the same statuses subject to the limits under Dry run below.
  A frame with no prior placed by a linked edge
  (oms/2.15, map.md §2) is `registered` like any frame its images place. These rules give the
  status:
  * A hypothesis's support is its inlier count over the best image hypothesis's inlier count;
    it is supported at 0.25 or more (the same definition as locate, §6).
  * **Conflict with the prior.** A hypothesis conflicts with the prior when its distance from
    the prior exceeds 3 × sqrt(σ_prior² + σ_hypothesis²), tested separately for position and
    rotation. σ_hypothesis is the hypothesis's own image-only calibrated sigma, before fusion
    with the prior and with no rival inflation. For a `drifting` prior, σ_prior is the
    drift-grown sigma. The same bound applies to locate (§6).
  * `rejected` with `prior_conflict` only when the images confirm a pose that conflicts with the
    prior, and no supported hypothesis lies within that bound. The images confirm a pose when its
    image-only pose meets the measurable-pair threshold (at least 100 inliers and 10 % overlap, both
    with the same confirmed or registered reference; map.md §1, Measurable pair). A frame that fails
    a looseness test is `kept_at_prior`, `detail` `loose_image_pose`, whatever else it fails (when it
    also fails a check, that check still supplies `reason`, while `detail` stays `loose_image_pose`);
    otherwise a frame beyond the conflict bound that does not meet the threshold is `kept_at_prior`,
    `detail` `conflict_unsupported` (on a non-check `no_overlap` frame; a failed check's `reason`
    again stays the check's, below).
  * A frame with a prior whose images merely fail to confirm it is `kept_at_prior`, not rejected.
  * `rotation_inconsistent`: in an update without priors, repair dropped the frame for
    contradictory rotation measurements or loss of connectivity during repair (map.md §4).
    Only failure of the update's combined repair or final check puts this reason in
    `quality.failed_checks`.
  * In updates, `few_features` is only the checks' verdict: fewer keypoints than the
    registration minimum (§6); one `README.md` constant serves both (currently 15). A frame
    with a prior that passed the checks but was not placed is `kept_at_prior` with
    `no_overlap`, `detail` `no_image_pose` or `loose_image_pose`.
  * Looseness tests: an image pose whose sigma is too wide to confirm the prior (`README.md`
    constants) and, since oms/2.19, a rotation-only fit more than twice a `metric` prior's
    rotation sigma from it whose depth confirmation agreed on too few points (map.md §2, Thin
    rotation-only fits).
  * A frame with a prior whose image fails a quality check, or that is too close, is
    `kept_at_prior`. Its reason is the first failing check in the order `plain`, `blur`,
    `few_features`, `too_close`, with `min_distance_m` and `scene_distance_m` when it is
    `too_close`. It is `rejected` only when the image is unusable (`unusable_image`: it does not
    decode, or its size is not the camera's). This wins over `prior_conflict`: a frame that
    fails a check, or is too close, and whose image also strongly conflicts with its prior, is
    `kept_at_prior` with that check's reason. Depth agreement alone never confirms a frame with
    a prior that failed a check: it stays `kept_at_prior`. The check's reason wins the `reason`,
    not the `detail`: when the frame's image-only pose conflicts with its prior (the conflict
    test above, which needs an image-only pose; no measurable-pair threshold is applied, since
    the frame is kept either way), the frame's `detail` is `conflict_unsupported` and it
    contributes nothing, free-by-rule cells included (Kept at prior, above). When its image
    pose fails a looseness test instead, `detail` is `loose_image_pose` (which wins whatever
    else it fails, above) and it has free-by-rule cells only. When its images give no image-only
    pose at all, or give one that is neither loose nor conflicting, `detail` is **null** —
    never `no_image_pose` on one of these four `reason` values. For `too_close` with a `metric`
    prior, that null `detail` keeps the too-close exception because the frame is kept for
    distance alone; `loose_image_pose` or `conflict_unsupported` withdraws it.
  * This holds for an origin frame too: a frame of a map's first update whose image fails a
    quality check is `kept_at_prior` and still defines the map frame (map.md §1).
  * `duplicate`: a name duplicate, or a pose duplicate whose image agrees. `duplicate_of` names
    the frame it duplicates. A duplicate is always `rejected`, never `kept_at_prior`.
    * A name duplicate holds a name the map or the request already holds (§3). It is always
      rejected.
    * A pose duplicate lies within 0.02 m and 2° of a stored confirmed keyframe of the same camera,
      or of another frame registered in the same job with the same camera. The one
      pose-duplicate pass, and the single re-run that may follow it, are defined in map.md §2
      (Match graph, step 6). The pose test uses the frame's registered pose: a frame that does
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
    * Stored `kept_at_prior` keyframes do not count for this test. 0.02 m and 2° are defaults;
      `README.md` may raise them up to, but not reaching, 0.05 m and 5°, so a frame 0.05 m or
      5° away is never a duplicate. A view the map already has, beyond those limits, is
      `registered`.
  * `too_close` is only the camera-to-scene distance limit, with `min_distance_m` and
    `scene_distance_m`. Depth never overrides it.
  * A frame with at least 300 image feature inliers to neighbouring keyframes is never rejected
    for distance alone. Depth correspondences never count toward these 300.

  **Pose sigmas** (`sigma_pos_m`, `sigma_rot_deg`) include the
  image-registration noise, calibrated so that the containment targets
  (`update.sigma_containment`, evaluation.md) are met. Since oms/2.18 a registered frame's
  sigmas on the prior-first engine (points fits, multi-view, linked and standpoint placements,
  map.md §2 Reference sigma) also carry its references' own: a frame resting on a loosely
  placed keyframe reports that looseness. All sigmas are 3-D RMS (§6) and mean the same for every engine.

  **Drift correction** (oms/2.5). `quality.drift_correction` reports what the drift estimate did
  to the job's `drifting` priors: `{translation_m, rotation_deg, odo_scale, held,
  agreeing_frames, restarted}`, defined in map.md §4; null when the job has no `drifting`
  prior.

  **Prior scale** (oms/2.18). `quality.prior_scale` `{value, sigma, applied, evidence_count}`
  reports the map's one scale for its priors, and `quality.replaced[]` `{name,
  displacement_m}` the keyframes that a change of the applied scale moved; both are defined in
  map.md §4 (the rules in map.md §1, Prior scale).

  **Scale check** (oms/2.8). `quality.scale_check` compares the camera heights the client sent
  with what the frames' own depth measures: `{median_ratio, spread, frames}`, over the job's
  frames that carry a sent height (`height_above_floor_m`, per frame or per camera) and show a
  measurable floor plane of their own (map.md §2), whether or not the floor check judged them:
  the frames the job added, registered, provisional or `kept_at_prior` (not stored keyframes
  it re-registers).
  A frame's ratio is H / h_f: its sent height over its own floor height in its raw depth (the
  sensor depth's metres, or the monocular model's own metres, before any map scale or per-frame
  `depth_scale`). `median_ratio` is their median, `spread` 1.4826 × their median absolute
  deviation over `median_ratio`, `frames` their count. Null when no frame qualifies. A ratio far
  from 1 means the sent height and the depth disagree: a wrong height, or a wrong depth scale.

* **Body links** (oms/2.15). A frame's `body` carries where its camera sits on the robot's
  body and how the body moved since an earlier frame. Composed, they give the camera-to-camera
  relative pose with a metric baseline, even for a turn in place. It is a relative camera
  prior; the frame's `prior` keeps its meaning and is still sent, and the two are never counted
  twice for one pair (map.md §1, Body links, One relative pose per pair).
  * **Frames.**
    * The **body frame** is fixed to the robot's body: z up (along gravity when the body stands
      level), x forward, y left; its origin any point fixed on the body (typically the point the
      client's odometry reports). The service relies on z up only: the yaw and its sigma are
      about z.
    * `T_body_cam` is the pose of the camera's optical frame (x right, y down, z forward) in the
      body frame, `T_a_b` as in high_level_spec.md §3. Its translation is the lever arm.
    * `T_from_body` is the pose of the body at this frame's image stamp in the body frame at the
      `from` frame's image stamp. Its translation is the body origin's motion, whatever axis the
      body physically turned about: a robot turning about a point other than its origin reports
      the origin's swing.
    * The link's camera relative pose is T_camF_cam = T_body_camF⁻¹ · T_from_body · T_body_cam,
      F the `from` frame, each mount the one at its frame's exposure.
  * **Fields.** `body` ([`FrameBody`]):

    | Field | Meaning |
    | --- | --- |
    | `image_stamp_s` | Required. The exposure time, seconds, on the client's clock. |
    | `standing` | Required. The body stood still at the exposure and the mount joints did not move between the joint reading and the exposure. |
    | `mount` | [`BodyMount`] `{T_body_cam, source, sigma_pos_m, sigma_rot_deg}`: this frame's mount, from its joint reading. Overrides the camera's `body_mount`; required when the camera has none. `source` `measured` (calibration, or joints read back) or `commanded` (joints commanded, no readback). |
    | `mount_stamp_s` | The time of the joint reading `mount` was computed from, same clock. Required with `mount`, and only with it. |
    | `motion` | [`BodyMotion`] `{from, T_from_body, yaw_source, sigma_yaw_deg, sigma_tilt_deg?, translation_source, sigma_pos_m}` (`sigma_tilt_deg` optional): the body's motion since the frame named `from`. Absent on the first frame of a chain (the robot's first view, or after its odometry was reset). |

  * **Units, sigmas and sources.** Metres, degrees, seconds. `sigma_pos_m` and `sigma_rot_deg`
    are 3-D RMS (§6); `sigma_yaw_deg` is the 1-σ of the yaw about body z, and optional
    `sigma_tilt_deg` that of pitch and roll, each axis. **`sigma_tilt_deg` defaults to 1°, or to
    0.1° for a `none` motion** (both `yaw_source` and `translation_source` `none`); a `none`
    motion's tilt sigma is also raised to a 0.1° floor (the floor is 0° for other motions). The
    motion's sigmas are the motion's alone, not accumulated since any start, and `sigma_yaw_deg`
    and `sigma_pos_m` are required: for a turn in place `sigma_pos_m` is the body origin's slip
    over the turn (a stepping robot's feet), never 0. A sent sigma below its floor is raised to
    it: the floors are `README.md` constants per mount source and per motion
    source (`imu`, `odometry`, `lidar_match`, `dead_reckoning`, `none`; `yaw_source` and
    `translation_source` are named separately):

    | Motion source | Yaw floor | Translation floor |
    | --- | --- | --- |
    | `imu` | 0.5° | 0.05 m |
    | `lidar_match` | 0.5° | 0.005 m |
    | `odometry` | 1.0° | hypot(0.005 m, 0.10 × \|t\|) |
    | `dead_reckoning` | 1.0° | max(0.010 m, 0.001 m per degree turned) |
    | `none` | 0.1° | 0.001 m |

    `none` means the body did not move (a head pan or tilt with the body still): both sources
    `none`, `T_from_body` the identity within 0.001 m and 0.1°, and both frames `standing`, else
    `invalid_request` (a stored `from` frame not standing: `body_link.reason` `from_moving`). Its
    baseline is the camera's lever arm about the head's axis, from the two mounts (different
    readings), with no body slip. Mount sigmas default by source:

    | Mount `source` | Default σ (position / rotation) | Floor |
    | --- | --- | --- |
    | `measured` | 0.002 m / 0.5° | `README.md` (0.001 m / 0.2°) |
    | `commanded` | 0.010 m / 3° | `README.md` (0.005 m / 1.5°) |

  * **Timestamps.** Δ = |`mount_stamp_s` − `image_stamp_s`|. The mount is **fresh** when
    Δ ≤ `MOUNT_STAMP_TOL_S` (`README.md`, 0.03 s), or when the frame is `standing` and
    Δ ≤ `MOUNT_STAMP_STANDING_MAX_S` (0.5 s): nothing moved between the reading and the
    exposure. Otherwise it is **stale**, and no sigma is inflated: the service does not know how
    fast the joints moved, so a stale mount has no honest sigma. A stale mount is never an
    error: no link ending at that frame is used (`body_link.reason` `stale_mount`, or
    `from_stale_mount` on a frame linking from it) and the frame registers as without a body;
    its motion still composes through it (map.md §1, Body links, paths), since the body's
    motion does not depend on its mount. A camera's `body_mount` has no stamp and is always
    fresh. `T_from_body` must hold between the two exposures (the client interpolates its
    odometry and IMU at the image stamps); the service cannot check that.
  * **`standing`** decides the stamp tolerance (and allows source `none`) only. A standing frame
    may carry `motion`: a stop-and-shoot turn in place sends each view `standing` with its motion
    since the previous view. A walking frame (its head swaying) with a joint reading within
    0.03 s of its exposure links like a standing one.
  * **Validation.** Refused with `invalid_request`, `details.field` naming the field (for
    example `frames[3].body.motion.from`), never a frame status:
    * the schema: a missing required field, an unknown source, a negative sigma, `mount`
      without `mount_stamp_s` or the reverse;
    * `T_body_cam` or `T_from_body` not a rigid transform, as for `prior.T_map_cam`;
    * a `body` without `mount` for a camera without `body_mount`;
    * `motion.from` naming the frame itself, a frame of another camera, a frame of the request
      without `body`, or a name that is neither in the request, nor stored in the map, nor a
      frame of a queued or running job of the map (as for cameras, §3); the links within one
      request forming a cycle;
    * a `none` motion that is not the identity within 0.001 m and 0.1°, whose other source is
      not `none`, or whose frame or `from` frame (in the request or a queued job) is not
      `standing`;
    * `body` on a locate or `analyse` frame (not in their schema).

    The bodies are validated after every other field of the request's frames, so an earlier
    error (a camera, an image, a depth or mask part) keeps its precedence. At run time a link
    may still be unusable; that is its `body_link` report, below.
  * **Report.** Every frame that sent `motion` has `inputs[].body_link` ([`BodyLink`]):
    `state` `used` (its linked edge took part in registration, map.md §2,
    or it gave the kept frame its pose, map.md §1,
    Body links, kept frames; a frame that ends `rejected`, `prior_conflict` against its linked
    pose or `too_close`, may carry `used` too, its link having taken part) or `unused` with
    `reason`: `from_unknown` (the
    `from` frame is neither in the request nor stored in the map: rejected,
    or its job did not commit), `from_unconfirmed` (the `from` frame is not image-confirmed: a
    stored `kept_at_prior` frame, or a job frame that ends unregistered; since oms/2.16 also a
    keyframe marked suspect, map.md §4), `from_no_mount` (a stored `from` frame without a mount),
    `stale_mount`, `from_stale_mount`, `from_moving` (a `none` motion from a stored frame that
    was not standing), `no_match` (fewer epipolar inliers between the two than
    the registration minimum), `inconsistent` (the images' relative rotation disagrees with the
    link's beyond its bound) or `engine` (reserved: every engine now uses links). `baseline_m`,
    `sigma_m` and `rotation_deg` are the link's camera translation length, its 1-σ and its
    rotation angle (null when a mount is missing or stale or `from` is unknown);
    `rotation_residual_deg` the angle between the images' relative rotation and the link's when
    the pair was matched, from which a client calibrates its yaw sigma. Path eligibility for
    keyframe scale is independent of `state`; choosing a path does not change it. `stereo_scale` names in
    `link_neighbours` the pairs whose baseline was a link path.
  * **What the mapper does** with body links is defined in map.md §1 (Body links; Keyframe
    depth scale; Scale, item 3) and §2 (Match graph, Linked edge): it places a frame by a linked
    edge, gives a kept frame its pose, is the baseline of the keyframe depth scale, and votes
    for the monocular depth scale k.
  * **Depth-image frames.** A frame with a depth image may send `body`: its links place frames
    (linked edges), and no keyframe scale is measured on depth images.

* **Gate.** `accept_if` ([`AcceptIf`]) gates the job. The quality report and the gate are
  defined in map.md §4.
* **Depth consistency** (oms/2.16). The rules are in map.md §4 (Depth consistency). A client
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
  waits behind fusion: it runs on the interactive lane (required once `O3` is claimed), or
  ahead of fusion on a single worker before `O3` (inference.md). It predicts with the
  procedure of map.md §2 (Match graph,
  steps 7 and 8), within the limit documented there for the frames a job places with the
  multi-view engine. On first and later updates it applies the input checks and predicts pose
  duplicates for frames predicted `registered` with a prior: use metric priors as sent and
  drifting priors as placed under map.md §4 `drift_correction`, testing against stored
  image-confirmed keyframes and earlier predictions in canonical name order with the same
  camera, pose and image-agreement rules as above.
  Per frame it gives:
  * `features`;
  * the predicted link to the map: `map_inliers`, `predicted_status` (`registered`,
    `kept_at_prior` or `rejected`), `predicted_reason`;
  * `prediction_uncertain: true` (oms/2.22) whenever the job may use the multi-view engine for
    this frame but the dry run uses geometry alone (map.md §2, Match graph steps 7–8).
    Omit otherwise. Even a predicted `registered` frame may be rejected and the update's
    predicted acceptance may change;
  * the predicted links to its neighbours in the request: `neighbour_inliers[]`;
  * the flags `plain` and `too_close`;
  * with `predicted_reason` `duplicate`: `duplicate_of`, as in `inputs[]`;
  * with `predicted_reason` `depth_inconsistent` (oms/2.16): `depth_inconsistent_with`, as in
    `inputs[]`;
  * with `predicted_reason` `too_close`: `min_distance_m` and `scene_distance_m`, as in
    `inputs[]`;
  * `stereo_scale` (oms/2.14): the keyframe depth scale the update would measure for the frame,
    as in `inputs[]`, absent when it would measure none;
  * `body_link` (oms/2.15): the frame's link as the update would use it, as in `inputs[]`, for
    every frame that sends `body.motion`. Its `baseline_m` and `sigma_m` follow from the request
    and the stored body records alone; `state`, `reason` and `rotation_residual_deg` come from
    the dry run's own matching, and its linked edges enter the predicted statuses (map.md §2,
    Match graph).

  It also gives a predicted `quality`, without fusion (`drift_correction` included, map.md §4),
  `scale_source` and `scale_sigma_rel`, and `updated_at` (null for a new map). It accepts `labels`
  and reports in `labels` the vocabulary it would use (map.md §5).

## 5. Deleting a map (O2)

`DELETE /api/maps/{name}` deletes the map and answers `204`.
* It is refused with `map_busy` while a job of that map is queued, registering or fusing: it never
  cancels a job.
* A read already running ends with its answer.
* An update sent later under the same name makes a new map, with its own `created_at`.

## 6. Locate (O5)

* **Request.** `POST /api/maps/{name}/locate {frames[], cameras?, update_map?}`
  registers each frame against the map's current state. The map does not change unless
  `update_map` is true (Adding the frames to the map, below). A locate frame takes no `body` (§4, Body
  links, Validation). It may carry a `depth` part (oms/2.17), with the conventions and
  validation of an update frame's (§3): see Query depth, below. Unlike an update, locate answers
  `invalid_request` for a frame whose image does not decode or is not its camera's size
  (`details.field` `frames[i].image`), and for a `name` repeated in the request
  (`frames[i].name`).
* **Response.** [`Locate`] gives `updated_at`, `scale_source`, `scale_sigma_rel`, and one entry
  per frame, in request order:

  | Field | Meaning |
  | --- | --- |
  | `name` | The frame's name. |
  | `status` | `located` or `rejected`. |
  | `reason` | When rejected: `no_overlap`, `few_features`, `plain`, `blur` or `prior_conflict`; since oms/2.17 also `depth_inconsistent`, for a frame that sent depth (Query depth, below); otherwise null. |
  | `T_map_cam`, `sigma_pos_m`, `sigma_rot_deg` | The pose and its uncertainty. The sigmas describe the chosen hypothesis only, not the spread of rivals; they include the image-registration noise, calibrated so that `locate.sigma_containment` (evaluation.md) is met. |
  | `inlier_ratio` | The share of inliers. |
  | `ambiguity` | `{pos_m, rot_deg}` of the strongest supported rival, or null; see below. |
  | `rivals` | `[{pos_m, rot_deg, support}]`, every supported rival; empty when none. Since oms/2.17 each entry of a frame sent with a prior also carries `outside_prior` (Ambiguity, below); `ambiguity` repeats it. |
  | `consistent_with_prior` | Null without a prior; always true for a located frame with a prior (see below). |
  | `height_consistent` | With a camera-height scale (see below): whether the located camera height agrees with the expected one within 3 sigma; null otherwise. |
  | `prior_residual_m`, `prior_residual_deg` | Optional (oms/2.13). The located pose against the frame's prior as sent; null without a prior or a pose. |
  | `prior_residual_placed_m`, `prior_residual_placed_deg` | Optional (oms/2.18). Present for a located frame sent with a prior: the located pose against the prior as placed (Prior placement, below). |
  | `inlier_floor_share` | Optional (oms/2.13). The share of the located pose's inliers that are floor points (Floor points, below); null for a turn fit, without a pose or without a map floor. |
  | `depth_check` | Optional (oms/2.17). Present only when the frame sent `depth`: `{pose, refused}` (Query depth, below). `pose` is `confirmed` or `untested` for the reported pose, null without a pose; `refused` counts the distinct hypotheses the depth refused, those within the rival tolerance (0.10 m and 5°) of each other counting once. Absent for a frame without depth. |

* **With a prior.** The reported pose is the hypothesis nearest the prior among those with
  support at least 0.25, nearest by hypot(dp / sqrt(σp² + σh,p²), dr / sqrt(σr² + σh,r²)): the
  position and rotation distances to the prior over the combined prior and hypothesis sigmas, the
  same normalisation as the conflict bound. Only hypotheses within
  the conflict bound of §4 qualify: 3 × sqrt(σ_prior² + σ_hypothesis²), tested separately for
  position and rotation. When none does, the frame is `rejected` with `prior_conflict`, not
  located with `consistent_with_prior: false`; so a located frame with a prior always has
  `consistent_with_prior: true`. A prior without sigmas takes the fixed defaults of §3.
* **Sigma convention.** `sigma_pos_m` and `sigma_rot_deg` are 3-D RMS, for update and locate
  alike: σ² is the trace of the position or rotation covariance.
* **Locate sigmas.** A located pose's image term comes from the images alone, with trust class
  `none` (the optional reference map-sigma term below is a deployment setting, never a prior).
  The prior only ranks and gates (`prior_conflict`); it never changes the sigmas, so a
  client that fuses the answer with its own prior does not count the prior twice.
  * σ_rel = hypot(scale × covariance σ, floor[depth kind / none]), for position and rotation
    separately: the registration covariance sigma in map metres, and the noise floor below.
  * **Reference scale** (oms/2.12). When the located pose rests on points lifted from stored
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
         `sigma_pos_m` / √3, from their registered pose sigmas. Only image-confirmed
         (registered) reference keyframes count; kept references are skipped, and if none
         remain step 4 applies;
      4. else the default recorded in `README.md`.
    * Such a hypothesis ranks below any height-consistent rival. `consistent_with_prior` does
      not change.
  * Noise floors, position / rotation. These are defaults, tunable in `README.md`:

    | Depth | `metric` | `drifting` | `none` |
    | --- | --- | --- | --- |
    | with depth | 8 mm / 1.25° | 8 mm / 1.25° | 12 mm / 1.25° |
    | without depth | 0.15 m / 2.1° | 0.15 m / 2.1° | 0.15 m / 2.1° |

    Locate uses the `none` column.
* **Prior placement** (oms/2.18). A locate frame's prior is placed in the map exactly as an
  update places it (map.md §1, Prior scale, Drift estimate, Odometry epochs), by that
  state's mapper map: a `metric` prior under the map's prior scale, a `drifting` prior through
  the map's drift estimate (its odometry scale, its epoch: a prior of another epoch as sent)
  with the drift-grown sigma of map.md §1. That placed prior and its sigmas are what the
  conflict bound (§4: for a `drifting` prior σ_prior is the drift-grown sigma), the rivals'
  `outside_prior`, `consistent_with_prior` and the hypotheses' prior choice use.
  `prior_residual_*` stay against the prior as sent; `prior_residual_placed_*` are against the
  prior as placed.
* **Query depth** (oms/2.17). A frame that sends `depth` (§3) has every pose hypothesis tested
  against its references' sensor depth images, with registration's depth confirmation (map.md
  §1, Measurable pair and Depth agreement: `SENSOR_DEPTH_TOL`, `MIN_AGREEING`,
  `DEPTH_CONFIRM_AGREEMENT`, the occlusion rule):
  * the references taken, in order, are those carrying a sensor depth image that hold at least
    the registration minimum of the hypothesis's inliers, most inliers first, as the
    registration gate takes them (map.md §2, Match graph, step 2). The query's depth points at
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
  * the query depth does not change the located pose, its sigmas (they keep the `none` column
    and the calibration of `locate.sigma_containment`), the floor points rule below or a turn
    fit (placed at its keyframes' own centre, reported `untested`): it only tests hypotheses;
  * `depth_check` reports it.
* **Floor points** (oms/2.13). The depth-consistency guard of registration (map.md §2,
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
    reported pose, or one on the floor that only confirms the frame's prior (its position within
    min(the prior's position sigma, 3 × its own position sigma) of the prior's); support and the
    conflict bound are as below, the support counted against the best such hypothesis;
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
    it. Hypotheses come from separate groups of reference keyframes (oms/2.12), each
    solved on its own correspondences, as well as from subsets of one group, so that one biased
    solution meets a rival when another group of references disagrees.
  * A hypothesis's support is its inlier count over the best hypothesis's inlier count (at most
    1). A rival is supported when its support is at least 0.25, whatever else its inliers
    explain.
  * `pos_m` and `rot_deg` are the distance from the best-supported rival to the reported pose.
  * `rivals` lists every supported rival with its distance and support, strongest first;
    `ambiguity` repeats its first entry. Rivals within 0.10 m and 5° of each other are one
    rival: only the strongest of them is listed.
  * **Outside the prior** (oms/2.17). For a frame sent with a prior, each `rivals` entry (and
    `ambiguity`) carries `outside_prior`: true when the rival lies outside the prior's conflict
    bound, the bound of a prior conflict in updates (§4, Choosing a status) and of the reported
    pose (With a prior, above): 3 × sqrt(σ_prior² + σ_rival²), position and rotation tested
    separately (pitch and roll against the prior's `sigma_tilt_deg` when it gives one), with the
    prior's sigmas (its trust's defaults when it sent none) and the rival's own calibrated
    sigmas (a turn fit's: its standpoint's position sigma and its own rotation sigma). The rival
    is listed all the same: the flag tells the client which rivals its prior already excludes.
    Absent without a prior.
* **Reasons.**
  * `depth_inconsistent` (oms/2.17): the frame's depth refused every hypothesis (Query depth).
  * `few_features`: the frame has fewer keypoints than a pose needs inliers, counted as
    registration extracts them (oms/2.13: SIFT at registration's contrast threshold, outside the
    ignored pixels, `README.md`). That minimum is the registration minimum, an implementation
    constant recorded in `README.md` (currently 15).
  * `no_overlap`: the frame has enough keypoints but gets no pose.
* **Provisional frames (required once `O3` is claimed).** Locate works against a map
  whose newest frames are still provisional, and uses them as references.
* **Frames kept at prior.** Locate never uses a `kept_at_prior` frame as a reference.
* **Suspect keyframes** (oms/2.16). Locate never uses a keyframe the depth-consistency limit
  marked suspect (map.md §4) as a reference.
* **Frames the floor check did not judge** (oms/2.6). A keyframe with `detail`
  `floor_not_judged` (map.md §2) stays a reference for image matching and pose, with its
  features used and its depth not (in locate; registration's rule is map.md §2): that depth lifts no located
  frame, gives it no keypoint depth, no depth confirmation of a candidate pose and no scale
  evidence. A frame whose only references that carry depth are such keyframes is located as one
  with no depth reference: from the images alone.
* **Nothing located** is a `200` response with every frame `rejected`, not an error.
* **Adding the frames to the map** (oms/2.25). With `update_map: true` (default false) the request
  also starts an ordinary update (§4) of the map, with the same cameras and frames: each frame's
  prior, camera height, depth and mask as sent.
  * The answer is the one locate gives without it, plus `job`: the queued [`Job`]. `job` is absent
    when `update_map` is false.
  * The job follows the update's rules alone. It takes every frame, those locate rejected
    included, and never uses a located pose as a prior. The status and the committed pose of each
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

* **Request.** `POST /api/frames/analyse {image, camera | camera_id + map, T_map_cam?, depth?,
  ignore_mask?, outputs[], labels?, labels_only?, z_band_m?, bearing_step_deg?, voxel_m?,
  min_score?}` analyses one frame and changes nothing. It is multipart, as an update: a JSON part
  `request` and the file parts it names. The frame's depth is read with its camera's
  `depth_scale_m`; with metric depth the outputs' scale is the depth's.
* **Outputs.** `outputs` chooses any of:
  * `objects` — [`AnalysisObject`]: as map.md §5, plus `bbox_px` and `centre_cam_m`, without
    the map-only fields (`state`, `moved_from_m`, `region`, `supported_by`,
    `inside_of`, `label_scores`, `detection_votes`), which only [`MapObject`] carries;
  * `masks` (oms/2.7) — implies `objects`: each object also carries `mask`, its pixels in the
    image (`{size: [height, width], counts}`, COCO run-length encoding, column-major, compressed
    string form), ignored pixels removed;
  * `points` — the frame's 3-D points (`float32` xyz), their object ids (`uint32`, 0 = none) and
    `rgb` (`uint8`), each as a base64 array, thinned to the voxel size given;
  * `range_scan` — per bearing in the horizontal plane: `range_m` and `kind`:
    * `obstacle`: the nearest surface within `z_band_m`;
    * `floor_end`: the farthest floor seen, when no obstacle is;
    * `unseen`.
  * `depth` — the frame's depth at the image's size, as a base64 `uint16` array (rows ×
    columns), metres = value × 0.001, 0 = no value (also for a non-finite value), 65 535 beyond
    65.535 m: the input depth when given, else the model's.
* **Labels** (oms/2.7). `labels` are text prompts with the rules of an update's labels (§3): at
  most 64 entries, each 1–64 characters after trimming, compared as map.md §5 defines; an invalid
  label refuses the request with `invalid_request` (`details.field: "labels"`). Detection prompts
  with the default vocabulary (`README.md`), the map's vocabulary when `map` is given, and
  `labels`, duplicates removed; with `labels_only: true` (default false) it prompts with `labels`
  alone, and `labels_only` without `labels`, or with an empty list, is `invalid_request`. A detection's `label` is the
  prompt it was detected as, in the client's form when it equals one of the request's `labels`.
* **Matches** (oms/2.7). When `labels` is given, the response carries `matches`, one entry per
  client label in request order: `{label, object_id, score}`, the returned object (score at
  least `min_score`) whose `label` equals that label with the highest `score`, ties broken by
  the lower `id`; `object_id` and `score` are null when no returned object has that label.
  `matches` refers to `objects`, so a request with `labels` returns `objects` even when
  `outputs` does not name it.
* **Camera-frame centre** (oms/2.7). Every [`AnalysisObject`] carries `centre_cam_m`, its box
  centre in the camera's optical frame (x right, y down, z forward), in metres at the output's
  scale, whatever the frame of the other outputs.
* **Object ids.** With `map` and `T_map_cam`, a detection matched to a map object carries that
  object's persistent `id`, in `objects` and in the points' `object_id`. So the client can pick
  one map object's points out of a close view. A detection that matches no map object, and every
  detection when there is no map or no pose, gets a local id from 1 000 000 up. `object_id` 0
  means no object. Points carry non-zero ids only when the request also asks for objects
  (`objects`, `masks` or `labels`): `points` alone runs no detector.
* **Range-scan bearings.** The scan lists the whole circle, bearings k × `bearing_step_deg` in
  (−180°, 180°]; a bearing outside the camera's view is `unseen`. `bearing_step_deg` is at least
  0.1° (at most 3 600 beams), and `z_band_m`'s top must be above its bottom; otherwise
  `invalid_request`.
  * With `T_map_cam`: `bearing_deg` is a direction in the output frame, counter-clockwise from
    its +x, and `range_m` is measured from the camera's position projected on the floor.
  * Without it: `bearing_deg` is counter-clockwise from the camera's viewing direction.
* **Frame of the outputs.**
  * With `map` and `T_map_cam`: every output is in the map frame and scale-corrected to the map;
    `frame` is `map`.
  * With `T_map_cam` and no `map` (oms/2.7): every output is in the frame `T_map_cam` is given
    in, taken as gravity-aligned with z up, at the scale given by **Scale** below; `frame` is
    `client`. No detection gets a map id.
  * Without `T_map_cam`: outputs are in a gravity-aligned camera frame: the camera at the
    origin, z up, yaw 0 along the viewing direction; `frame` is `gravity_camera`.
* **Scale check** (oms/2.8). Outside the map frame (`client` or `gravity_camera`), when the
  camera gives `height_above_floor_m`, the response carries `scale_check`: `{sent_height_m,
  model_height_m, ratio, floor_inlier_share, depth_source}`. `model_height_m` is the camera's
  height above the frame's own floor plane in the raw depth (`depth_source` `sensor` with a
  depth image, else `monocular`, the model's own metres, before the sent height rescales it);
  `ratio` is `sent_height_m / model_height_m`; `floor_tilt_deg` (oms/2.10) is the angle between
  the frame's floor normal in the raw depth and the up axis used (the pose's, or the estimated
  gravity), null without a floor plane; `floor_inlier_share` is the share of the frame's
  valid depth pixels on that plane. With no measurable floor plane, `model_height_m` and
  `ratio` are null and `floor_inlier_share` is 0. Absent in the map frame and without a sent
  height.
* **Motion stereo** (oms/2.11). A request may carry `frames[]`: other images of the same
  camera, each `{image, T_ref_frame, sigma_pos_m, sigma_rot_deg}`, `image` a part name and
  `T_ref_frame` the pose of that frame's optical frame in the reference frame's (the request's
  `image`), in metres. An entry may add `ignore_mask`, a part name: that frame's own mask, combined with
  the camera's, as the request's `ignore_mask` is for the reference. At most 4 entries (a constant in `README.md`); a part of another size is
  `invalid_request`. The service matches each frame to the reference and refines each relative
  pose on the images, with the sent pose and sigmas as a prior: the rotation and the
  translation's direction, never its length |t|, which stays the client's. It triangulates the
  matches and fits the reference frame's depth (the monocular model's shape) to them, then
  corrects it towards the triangulated points locally, so that every output of the request
  (`depth`, `points`, `objects`, `range_scan`) uses that depth. The response carries `motion`:
  `{frames: [{index, status, T_ref_frame_refined, sigma_rot_deg_post, rotation_change_deg,
  points}]}`, `status` one of `used`, `baseline_short`, `too_few_points`, `pose_inconsistent`,
  `no_overlap`. A frame that cannot be used is a status, never an error.
  * **A pair qualifies** for `baseline` scale when its `sigma_pos_m` along the translation over
    |t| is at most a bound, at least a minimum number of triangulated points have σ(ln z) below a
    bound, and its refined rotation lies within 3 × `sigma_rot_deg` of the sent one (constants
    in `README.md`); otherwise its status says why: the first that applies in the order
    `no_overlap`, `pose_inconsistent`, `baseline_short`, `too_few_points`.
  * **Baseline scale.** With at least one qualifying pair, `scale_source` is `baseline` and
    `scale_sigma_rel` is hypot(σ_t / |t|, the fit's standard error, the spread of the
    triangulated points about the fitted depth), as one sigma of the scale's natural logarithm.
    The triangulated points of all qualifying pairs are pooled into one fit; σ_t / |t| is then
    the pairs' values combined by their shares of the pooled points (`README.md`).
  * **Baseline check.** With `frames` and the camera's `height_above_floor_m`, the response
    carries `baseline_check: {baseline_scale_ratio, sigma, used}`: the camera-height scale over
    the baseline scale (null without a measurable floor, without a qualifying pair, or when the
    ratio lies outside the plausible scale range of `README.md`, the baseline then kept), its sigma, and
    the scale the outputs use: `baseline`, `camera_height`, or `monocular` when neither applies. When the two differ by more than 3 sigma, or no pair qualifies,
    the outputs take the camera-height scale with the motion-stereo shape, `scale_source`
    `camera_height`, `used` `camera_height`. That shape is the depth fitted to the qualifying
    pairs' triangulated points when the two scales differ (a wrong |t| or a wrong height
    changes the scale, not the shape); when no pair qualifies, the depth fitted to the points
    of the `baseline_short` pairs that hold the minimum number of points; without such a pair,
    the frame's own. The local correction and `depth_sigma` come from the same points as the
    shape.
  * Without a qualifying pair or a camera height, `scale_source` is `monocular`, as for one
    frame.
  * **Beside other depth.** With a depth image, the frames are matched and reported in
    `motion`, but the depth image is used as is, `scale_source` stays `depth` and there is no
    `baseline_check`. In the map frame (`map` and `T_map_cam`), the motion-stereo depth takes
    the map's scale rules like a monocular frame's, without `baseline_check`.
  * A frame's `points` counts its triangulated matches with σ(ln z) below the bound, whatever
    its status; 0 for a frame that was never triangulated (too few matches, or a translation too
    short to triangulate). An empty `frames` is the same as none.
* **Depth sigma** (oms/2.11). The output `depth_sigma` is σ(ln z) per pixel of `depth`, base64
  `uint16`, value × 0.001, 0 where `depth` is 0; also for a single frame (then the scale's sigma
  combined with the frame's own spread).
* **Horizontality from the pose** (oms/2.10). With `T_map_cam` (frame `map` or `client`), the
  pose's up axis (map +z) defines the horizontal, whatever the depth's own floor says. For
  monocular depth, the frame's floor plane (as the floor check chooses it, map.md §2) has its
  normal rotated onto the pose's up axis, about the camera centre, before any other use: the
  floor band, the scale (only the floor's height is fitted, along the pose's up axis), points,
  objects and the range scan. The request's optional `sigma_tilt_deg` (default 2°) is the pose's
  tilt sigma: when the depth's floor normal lies within 3 × `sigma_tilt_deg` of the pose's up
  axis, or the depth is a sensor's, the depth is used as measured; beyond it, the depth is
  rotated. Without a measurable floor plane the depth is used as measured. In the
  `gravity_camera` frame the estimated gravity is the up axis and nothing is rotated.
* **Unsupported beams** (oms/2.10). A range-scan beam's nearest return counts only when it is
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
* **Scale.** The response carries `scale_source` and `scale_sigma_rel`: `baseline` with `frames` as
  **Motion stereo** says; otherwise the map's with `map` and
  `T_map_cam` (a depth image is then taken in the map's metres; on a `camera_height` map a
  monocular frame takes its own sent-height scale, as an update gives its content (map.md §2),
  and the map's cloud scale when it sends no height, shows no floor plane, or its own scale lies
  beyond the monocular scale bound from the map's monocular depth scale), else `depth` with the frame's
  depth, else `camera_height` when the camera gives its height and the frame shows a measurable
  floor plane, else `monocular`. Without `T_map_cam`, a `map` gives the camera only, never the
  scale.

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

Two reads exist for the operator console ([ui.md](ui.md)), since oms/2.20. They are reads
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
    | `statuses` | `{registered, provisional, kept_at_prior, rejected}`: how many of its inputs have each status. Null until the job has `inputs`. |
    | `accepted`, `failed_checks` | The job's `quality.accepted` and `quality.failed_checks`; null and empty until the job has `quality`. |
    | `error_code` | The job's `error.code`, or null. |

  * The whole job is `GET /api/jobs/{id}`.
  * The jobs of a deleted map stay listed until their time passes.

## 11. Examples

The rules are those of the sections named; the examples add none. They use the 13 photos of
`examples/office_sequence`, one camera and no priors, here called by their place in name order.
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

A **place** (oms/3.3) is a named spot that a client writes on a map for other clients to read: a
thing it confirmed, or a room. The service stores it and moves it with the map; it never makes,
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
  as sent but for the movement below: the service gives them no uncertainty, and the answer to a
  write carries no scale.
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
* **Moving with the map.** A job may move stored keyframes (map.md §1, Re-placement; §2,
  Re-registration), and a place must then stay with what it marks.
  * A write ties `position_m`, `stand.position_m` and each point of `route_m`, each by itself, to
    the keyframes of the current state nearest to it, frames kept at their prior included: at most
    a number of them, and none farther than a bound, both horizontal and in `README.md`. A write
    during an update takes the state before that update's commit.
  * A read gives each point moved by the median, axis by axis, of how far the cameras of those of
    its keyframes still in the map have moved since the write. A point `[x, y]` moves
    horizontally. The points of one route may therefore move differently from one another.
  * A point with no keyframe near at the write, or with none of them left in the map, stays where
    it was written. `stand.yaw_deg` and `size_m` never change.
  * No answer names the keyframes or gives their positions (high_level_spec.md §5, Camera poses).
* **No job.** A write or a delete is no update (map.md §2, Places): it changes no frame, object or
  grid and not the map's `updated_at`, so two `Places` with the same `updated_at` may differ in
  their places. None of the three requests waits for a job, is refused because of one, or needs the
  inference server.
* **Time.** On the serving machine, on a map of 300 keyframes and 1 000 places, also while an update
  runs, a write, a delete or a read answers within 0.2 s (median) with routes of 10 points on average.
  Longer routes take longer to read.
