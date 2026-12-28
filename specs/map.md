# Map model

Part of the [high-level specification](../high_level_spec.md) (§5). Field names refer to
[api.schema.json](api.schema.json).

## 1. Anchored map frame (O1)

* **When the frame is fixed.** The map frame is fixed by the first committed update and never
  changes afterwards. No re-gauging.
* **How it is fixed.** By one frame of that update: the first, in canonical name order (§2, Match
  graph), of the largest group. A group is the frames that measurable pairs (below) join, directly
  or through each other, among those that pass the input checks and are not `too_close`
  (api.md §4); of groups of one size, the one with the first name. When Repair (§4) rejects that
  frame, the registration that then runs again judges the groups anew without it.
  * With a sent camera height (`height_above_floor_m`) for that frame, on a `camera_height` map
    (Scale, below), z = 0 is the floor and the origin is the floor point straight below its optical
    centre. Otherwise the origin is its optical centre.
  * +z is up, estimated from the gravity of all the frames that update registers and from the floor
    plane.
  * +x is that camera's heading (high_level_spec.md §3).
* **One connected map.** The images alone place a frame. A frame is in the map only when its images
  tie it, directly or through other registered frames, to the frame that fixed the map frame
  (§2, Match graph). Any other frame is `rejected` and nothing of it is stored; the service never
  guesses a place and never keeps two unconnected parts.
* **Two-view parallax.** The one parallax measure of this specification. For a pair of frames,
  it is the median, over their epipolar inliers, of the rotation-only residual divided by
  max(sin of the angle between the ray and the baseline, 0.3): the sine is floored at 0.3. It is
  measured in pixels of the image as sent. Below 1 px the pair is
  translation-unconstrained: one standpoint. Translation in front of a planar scene can read as
  a rotation: an accepted degenerate case.
  * **A turn on a repeating texture.** A turn in place satisfies every essential matrix, so on
    a repeating texture the largest epipolar consensus may be fixed by period-shifted matches,
    and its median then reads hundreds of pixels. When the median over all the epipolar
    inliers is 1 px or more, and the inliers that also fit the rotation-only model (a residual
    within twice the epipolar threshold) number at least the measurable-pair count (100) and
    at least 25 % of the epipolar inliers, and their own median is below 1 px, the pair's
    parallax is that median. One of the texture-aliasing guards (§2), on every engine that
    measures two-view parallax.
* **Overlap.** The one overlap measure of this specification is the 8 × 8 inlier-cell
  coverage of a reference image: the share of the reference image's 64 cells that hold at
  least one matched inlier. A check that names a reference uses that image; for a pair with no
  named reference, the overlap is the smaller of the two coverages, each image taken as the
  reference.
* **Standpoint groups.** Frames whose pairwise two-view parallax (above) is below 1 px, over
  measurable pairs (below), form one standpoint group, registered about a common centre. The group
  fixes only that centre: each frame keeps its own image-only rotation, which the group never
  overrides. The common centre is the overlapped stored keyframe with the most pair inliers (ties:
  the lowest keyframe id); when they overlap none, the optical centre of the frame that fixes the
  map frame if it is one of them, else the mean of their image-only centres. Its position sigma is
  their spread. A rotation-only hypothesis takes this position sigma. A first update may be one
  such group, a turn on the spot: the images give its rotations and its one centre, and Scale
  (below) its metres.
* **Measurable pair.** A pair of frames is measurable only with at least 100 epipolar inliers and an
  overlap (above) of at least 10 %. For a frame's image-only pose against its references, both must
  hold with the same registered reference. A pair is measured as a two-view fit of its own two
  images, never from a stored or committed pose. Standpoint grouping and the rotation check (§4) use
  measurable pairs only.
  * **Several readings.** The matches of a pair can fit several relative poses with distinct
    rotations: a turn in place also fits a larger or smaller turn with a movement, and the matches
    of one plane fit two poses. Each is a reading of the pair, and readings with the same rotation
    (within a constant in `README.md`) count as one. When there is more than one, the pair takes the
    one nearest to the chain of stronger pairs (Cycle consistency, below), and without such a chain
    it is not measurable. It can still place a frame (§2, Match graph).
  * **Cycle consistency.** A pair whose two-view rotation disagrees by more than 10° (a constant in
    `README.md`) with the chain of stronger measured pairs is not measurable. A chain composes the
    two-view rotations along a path of measurable pairs that each have strictly more inliers than
    the pair.
    * **Pairs without a chain.** Each frame of a measurable pair gives the pair a verdict: a frame
      with two or more measurable pairs, none of which has a chain of stronger pairs to be judged
      against, puts each of those pairs outside; a frame whose only measurable pair has no chain, or
      a frame with some chained and some unchained pairs, keeps its pairs. A pair is outside the
      rotation check (§4) only when **both** its frames put it outside; it then neither passes nor
      fails it. So a sequence measured by its adjacent pairs only stays judged.
    * **Stored-to-stored pairs.** When a pair that involves a stored keyframe needs a chain, a
      standpoint join of a new frame to stored keyframes included, the job measures the
      stored-to-stored pairs that chain needs, under the same rules as any pair. A measurement is
      cached with the map and reused across jobs while both stored frames, and the rules that
      measured it, are unchanged. The seconds spent are the job's `timings_s.stored_pairs`
      (api.md §4).
    * **What it cannot catch.** Repeated or symmetric content can give a pair a false geometry. In a
      pair without a stronger chain, or when it agrees with itself around a whole cycle, it is not
      detected: an accepted degenerate case. It can reject a correct update, or place a whole
      sequence wrong.
* **Every engine.** These apply to every engine: calibrated sigmas (their 3-D RMS meaning and
  containment calibration mean the same thing on every engine; the containment targets of
  evaluation.md apply), the `rotation_inconsistent` limit (§4), and object `state` and
  `moved_from_m` (§5, Movement and removal). MapAnything's placements are no points fit and are not
  tested by the guards of §2 (Texture-aliasing guards).
* **Maps in an earlier format.** A map whose format the service no longer reads is not opened,
  converted or rebuilt: every read, update, dry run, locate and frame analysis on it answers
  `map_unreadable` (api.md §9). It stays listed and can be deleted.
* **What is placed stays.** The map frame never moves, turns or changes scale, and no update moves a
  stored keyframe, also when its images close a loop: the new frames take their poses from what is
  stored. `quality.gauge_shift` and `quality.previous_residuals` compare every keyframe of the job's
  base state (§2) with its pose in the state that would be committed; `gauge_shift` is the median
  translation (m) and rotation (deg). Both therefore read about 0: they are the check that nothing
  moved the map.
* **Residuals against the base state.** `quality.previous_residuals` covers the earlier
  keyframes only: its `count` is at most the base state's keyframe count. A stored
  keyframe that moves beyond tolerance shows in `previous_residuals.max_m` / `max_deg` and is
  gated by `max_residual_m` (§4).
* **New-frame displacement.** `quality.max_displacement_m` and `max_displacement_deg` (§4) say how
  far the update's registered new frames were committed from their image-only poses (the pose a
  frame's images alone give against the map). A frame whose image-only pose is unconstrained in
  translation (two-view parallax, above, below 1 px against every reference it registers to) counts
  only its rotation. So the gates on `gauge_shift` and `max_residual_m` measure stored-map movement,
  and the gates on `max_displacement_m` and `max_displacement_deg` new-frame displacement.
* **Static image content.** Features whose image position stays within 2 px across at least 3
  frames of a job whose relative rotation exceeds 5° are excluded from matching. A job without
  such rotation keeps all its features.
* **Depth of a keyframe.** It is always the service's own estimate from the images: the monocular
  model's or, for a frame which the multi-view engine placed, that engine's, brought to the map's
  metres. Its **raw depth** is the monocular model's, in the model's own metres, or, for a frame
  which the multi-view engine placed, its depth divided by k (Scale, below).
* **Scale.** A map's first update fixes its scale for good, with `scale_source` and
  `scale_sigma_rel`: no later update changes any of them. The metres come from the first available,
  among the frames which that update registers, of:
  1. camera heights above the floor, sent per frame or per camera (`camera_height`). A frame gives
     this evidence when it has a sent height and its own depth shows the floor (Pooled heights,
     below), unless it ends `floor_not_judged` (§2, Floor check);
  2. the monocular model's own metres (`monocular`).

  * **k**, the map's depth scale (raw depth to map metres), is fixed with it: by the camera heights,
    or 1 on a `monocular` map.
  * **Pooled heights.** Each frame with a sent height whose depth shows the floor has one ratio: that
    height over its camera's height above the floor in its raw depth. Its floor is the large
    horizontal plane (§2, Floor check) below the camera whose ratio agrees, within a constant in
    `README.md`, with those of the most frames of the same camera; a frame without such a plane has
    no ratio.
    * A camera's height error counts as constant: the same in all its images, it does not average
      out. So each camera has one value, the median of its frames' ratios, and one relative sigma,
      the median of its sent `height_sigma_m` over the height.
    * k is the weighted mean of the cameras' values. A camera's weight is 1 / (σ² + s² / n): σ its
      relative sigma, n the number of its frames, s the spread of single frames' ratios. So the
      camera whose height is known best decides most, however many images the others send.
      `README.md` has the exact estimator.
    * k is first pooled from every frame that has a ratio. The floor check judges each frame once,
      against that k, and k is then pooled again without the frames it did not judge.
  * **Sent heights.** On a `camera_height` map a sent camera height is used as sent. On a
    `monocular` map, whose metres are the model's, no rule uses one, in the first update either:
    only `quality.scale_check` (api.md §4) compares it.
  * **`scale_sigma_rel`** is one sigma: the relative error of any horizontal distance, in every
    direction, stays within 3 × `scale_sigma_rel`.
    * For `camera_height` it never falls below the mean of the cameras' height sigmas, with the
      weights of k: so neither more images nor more cameras bring it below the sigma of the camera
      known best, since the residuals cannot reveal an error common to them all. The spread of the
      frames' ratios and their difference between viewing directions add to it (`README.md`).
    * For `monocular` it is a constant measured against truth and recorded in `README.md` with its
      evidence, one sigma of the scale's natural logarithm. It never shrinks with the number of
      frames, since a scene's frames share the model's error.

## 2. Map state (O2)

* **State.** A map has one current state, which each commit replaces as a whole. A job's **base
  state** is the current one when its registration starts. A state holds:
  * the frames as registered, each marked `provisional` (registered, not yet fused; only once
    `O3` itself is claimed, §3) or `fused`. Their camera poses are internal
    (high_level_spec.md §5, Camera poses);
  * the cloud and its free-space fusion;
  * **What a frame contributes.** Its **content** is its cloud points, its grid evidence (occupancy,
    free space from its depth, the `height_m` layer) and its objects. Content and scale evidence
    come only from registered frames.
    * **Content withheld, pose trusted.** The height gate and the floor check (below) can withhold a
      registered frame's content. Its status, pose and sigmas are unchanged, it stays a registration
      reference, and it still counts for free-by-rule cells (§6: its stand and near blind disc).
  * **Sent height in registration.** When a frame sends `height_above_floor_m` with
    `height_sigma_m` and the map has a floor (§6: `floor_z_m` from a camera height or the base
    state), the height is a z measurement in the pose refinement: the camera's z is the floor + the
    height, weighted by hypot(`height_sigma_m`, the floor's own sigma). On a first update whose frame
    is fixed with a camera height the floor is z = 0 with sigma 0; otherwise it is the base state's
    `floor_z_m`, whose sigma is the root sum of squares of `floor_sigma_m` and
    `scale_sigma_rel` × the height. The term adds to the frame's image evidence, and its effect
    shows in the committed pose and sigmas, which stay calibrated (api.md §4).
  * **Height gate.** A frame that sends `height_above_floor_m` and `height_sigma_m`, and whose
    camera height disagrees with it by more than 3 × sqrt(height_sigma² + σ_z²) (σ_z = `sigma_pos_m`
    / √3, its position sigma being 3-D RMS), gives no content, and `quality.height_inconsistent`
    lists it by name. The gate is evaluated on the frame's image-only pose, before the height term
    above, so that it still measures a disagreement; where the frame has no such term, on the
    committed pose.
  * **Floor check.** On a map with a floor, the floor that a frame's own depth shows judges the
    scale of that depth. h_f is the height of the camera, at its committed pose, above that floor,
    and H its sent `height_above_floor_m`.
    * **Which plane.** Of the large horizontal planes below the camera, the one nearest H within the
      monocular scale bound (below); when none is that near, the widest whose implied scale is
      plausible (a range in `README.md`). A plane is **large**, here and wherever this document uses
      the word, at map level too (§6), when it holds at least a minimum share of the depth points (a
      constant in `README.md`).
    * **Its own scale.** The frame gets the depth scale k · H / h_f, in place of k, for its content
      alone, and its input status reports it as `depth_scale`.
    * **Not judged.** When that scale differs from k by more than the monocular scale bound (a
      constant in `README.md`, relative), its depth has no scale it can be placed with. The frame
      keeps k, its content is withheld, and its input status has `detail` `floor_not_judged` and no
      `depth_scale`.
    * **Not checked.** A frame without a measurable floor plane or without a sent height keeps k.

    The check comes before the floor estimate (§6), which is made from the frames whose content is
    not withheld.
  * **References.** Only registered keyframes are registration references for new frames. Within a
    job, a job frame is one once it is registered (Match graph, below). A `floor_not_judged`
    keyframe is one for image matching and pose: its depth, at the map's k, lifts the matches of a
    later frame's points fit. Locate uses its features without its depth (api.md §6).
  * **Texture-aliasing guards.** Repeated texture (floor planks, tiles, carpet, a
    wood-grain panel) matches a frame to the wrong place with hundreds of inliers. Two guards
    apply to every points fit (PnP) of a frame against the map's lifted points, the registration of
    a new frame and its retries; a rotation-only fit is exempt. A frame that they leave without a
    fit gets no pose from the geometric engine.
    1. **Depth shape.** Each inlier's depth in the frame is compared with the depth the fitted pose
       predicts for its map point: r = ln(own / predicted), taken about its median over the inliers,
       so that the shape of the frame's depth is tested and not its scale, which the floor check
       judges. An inlier beyond 3 × sqrt(2 σ_depth² + σ_point²) is no inlier: σ_depth is the scale
       sigma of each of the two depths, the frame's and the reference keyframe's (the map's
       `scale_sigma_rel` once camera heights measured it, else the monocular registration sigma,
       `README.md`), σ_point a per-point floor (`README.md`). A fit with fewer than the registration
       minimum of inliers, before this guard or after it, is no pose.
    2. **Floor points.** With a map floor (`floor_z_m` from a camera height or the base state, §6;
       on a first update without one, none), a map point is a floor point when it lies within
       max(0.06 m, 3 × hypot(the floor's sigma, the point's height sigma)) of the floor as its
       reference keyframe's lifted depth places it. The point's height sigma is hypot(the map's
       `scale_sigma_rel` once camera heights measured it, σ_point) times that reference camera's
       height above the floor. The points of a reference whose floor check gave it its own depth
       scale are still lifted at k, so the floor height used for them is moved by the ratio of k to
       that scale (z = c_z + (floor − c_z) × ratio, c_z its camera height), and their height sigma
       grows by it too. A pose's support for acceptance counts its off-floor inliers only: a fit
       whose off-floor inliers are fewer than the registration minimum is no pose. The fit is then
       made again on the off-floor correspondences alone, and that fit, with the same guards, is the
       frame's candidate; when it has none the frame has no image pose. The input status's
       `inlier_floor_share` (api.md §4) is the share of the committed image pose's inliers that are
       floor points (null without a points fit or without a map floor).
  * **Reference sigma.** An image pose is measured relative to its references, so their own error is
    part of its error in the map frame: a pose resting on a reference of σ 0.4 m does not claim
    0.02 m. A registered frame's committed and reported sigmas are hypot(σ_fused, σ_refs), position
    and rotation separately: σ_fused the fusion's (image and sent height), σ_refs the root of the
    inlier-weighted mean of its references' committed variances. This holds for the geometric
    engine's points fits, and for multi-view and standpoint placements. The composed sigmas are the
    committed ones: the frame's reported `sigma_*`, a later frame's reference sigma and
    `low_confidence_share`. The frame's own sigmas (the image pose's calibrated ones and their
    fusion with the sent height) stay what weighs the frame against its own measurements: the fusion
    weights and the height gate.
  * **Match graph.** A job's registration is order-independent and runs over the job's match
    graph. Where an order is still needed, frames are taken in **canonical name order**, the natural
    order of their names: a run of digits compares as a number and comes before any other character,
    and other characters compare by their code, so `f2` comes before `f10`. Names alike in this
    order (`f2`, `f02`) go by the codes of all their characters.
    1. An edge joins two frames of the job, or a new frame and a stored keyframe.
       Each edge needs at least the registration minimum of inliers: the implementation
       constant in `README.md` behind `few_features` (api.md §6).
    2. The geometric engine places a frame by its matches to stored keyframes and to frames of the
       job already registered, in one of two ways:
       * by a points fit that passes the texture-aliasing guards (above) with at least the
         acceptance minimum of inliers and the acceptance share of the frame's matches (constants in
         `README.md`), and that has **support**: one strong pair of the frame and a reference agrees
         with it, or two pairs with different references do. Each pair is fitted alone, once lifted
         by the depth of the frame and once by the depth of the reference, each time with at least
         the registration minimum of inliers. A pair that lacks one of the two fits, or whose two
         fits differ in rotation by more than a constant in `README.md`, supports nothing. The fit
         lifted by the reference, as the points fit is, decides the rest: the pair agrees with the
         points fit when the two differ by at most 3 × their combined sigmas, in position and in
         rotation, and it is strong when that fit has at least as many inliers as a measurable pair
         needs (§1);
       * by a rotation-only fit, only against a reference with which the frame forms one standpoint
         group (§1), whose centre it takes.
    3. Registration repeats until no further frame can be placed: a frame that only another frame
       of the job ties to the map registers through it. What is left is `rejected`, reason
       `no_overlap`, whatever ties those frames to each other: on a first update every frame not
       tied to the one that fixes the map frame (§1), on a later one every group that shares
       nothing with the map.
    4. A removal (a pose duplicate, below; Repair, §4) leaves registered only what is still tied to
       the map without the removed frame: on a first update, to the frame that then fixes the map
       frame (§1).
    5. **Pose duplicates.** After the registration fixed point, one pose-duplicate pass covers
       every frame registered in the job, in canonical name order; of a pair, the later-named
       frame is the duplicate (api.md §4). If a frame the pass rejects served as a reference for
       other frames or as scale evidence, the job's registration fixed point runs
       once more without it, so none of its effects remain:
       * that second run happens at most once per job; a duplicate found in it is rejected
         without a further run;
       * a frame rejected as a duplicate keeps its first `duplicate_of`, even if its partner
         ends differently in the second run.
    6. The outcome does not depend on the order of frames in the request. A dry run applies the same
       procedure with the geometric engine alone. It predicts the job's statuses, but a frame which
       that engine leaves unplaced may be placed by the job (item 7): its status and pose, the
       `rotation_pairs` it enters and, through Repair (§4), other frames' statuses and the update's
       acceptance can then differ. Flag those predictions as uncertain (api.md §4).
    7. **Engine order in a job.** The geometric engine registers first, and the multi-view engine
       takes the frames it leaves unplaced. `README.md` specifies the default multi-view engine and
       the rule by which a frame it places is accepted. If a selected external engine is missing,
       fails verification or fails to answer after any retries, automatically use MapAnything for
       the remaining work, except on cancellation or shutdown. A rejected placement is an answer.
       Use the supplied camera calibration for lifting depth and checking poses throughout (api.md
       §4, `focal_warnings`).

       Calibrate position and rotation noise floors for the engine that supplied the pose.
       Separate unposed and posed calls and single-anchor cases: a single anchor gives no
       rotation residual. To lower a floor, measure 3-D RMS position and angular errors
       against ground truth in the call's reference frame on representative real and
       rendered captures, including turns and all accepted outliers. Use at least the larger
       of the real and rendered RMS values for each quantity. Keep the existing conservative
       floors where evidence is missing. Record samples, measurements and floors in `README.md`.
       Retain alignment, scale and reference uncertainty and verify `update.sigma_containment`
       (evaluation.md) on held-out captures for that engine;
  * the objects;
  * the grid inputs;
  * the scale;
  * the label vocabulary (§5);
  * each keyframe's colour image, for the mapper's own use. The image of a rejected frame is not
    kept;
  * the metadata.
* **Ignored pixels.** A pixel in the union of the camera's ignore mask and the frame's own mask
  contributes nothing anywhere, on every engine, in every use. The list is examples, not the
  whole set: no keypoints or matches, no depth points, no occupancy, free-space or floor
  evidence, no detections or votes, no cloud points, and also none to the frame quality checks
  (`plain`, `blur`), the `too_close` scene distance, scale evidence or the camera-height check. A
  detection is dropped when its share in the ignored region exceeds `IGNORED_DETECTION_MAX_SHARE`
  (`README.md`, 0.5): the share of its mask, or of its box when it has no mask. On every engine, a
  view where the object lies mostly in ignored pixels, by that same share, is not a view of it (§5,
  Ignored pixels). Every model (monocular depth, multi-view registration, detection, segmentation)
  gets the image unaltered on its ignored pixels, rectified only; their outputs on those pixels are
  dropped after inference, and so is any image-level comparison of them (thumbnails). The image is
  never filled or painted over before a model sees it. Only keypoint extraction may see them filled,
  so that no keypoint lies on the outline of the robot's body. The ignored region's border is
  an occlusion edge for the range scan's beam support (api.md §7, Unsupported beams).
* **Glass.** Apply normal depth and fusion rules without automatically masking windows.
  Depth may place the scene beyond a pane on the pane itself in the cloud and grid.
  Neither glass detection nor reliable geometry behind glass is guaranteed.
* **`updated_at`.** The instant of the map's last commit, in UTC to the millisecond. It strictly
  increases from commit to commit of a map, whatever the clock does: a commit whose clock reads no
  later than the last `updated_at` takes the millisecond after it. So two answers about a map with
  the same `updated_at` come from the same state, and another one tells that the map changed.
  Nothing else numbers or names a state. `created_at` is the instant of the map's first commit:
  another value tells that the map was deleted and made again.
* **Reads.** A read, a locate and a dry run answer from the state that is current when the request
  arrives, whole, however many commits happen meanwhile, and name it in `updated_at`.
* **Commits.** A commit is atomic: a service stopped or killed at any point of it restarts with the
  old state or the new one, never a mixture. A dry run, and a job that ends without a commit, leave
  the state exactly as it was.
* **Storage.** The store keeps the current state only. A state that a commit replaced stays while a
  running read or job uses it, and is then deleted, at the latest when the service next starts.
* **Places** (O12). What clients write on the map for each other (api.md §12) is stored with the
  map, as sent, and is no part of its state. Writing or deleting a place is no commit, and no commit
  changes, moves or drops one: places last, over restarts too, until a client deletes them or the
  map is deleted; a map made again under the name begins with none. A service stopped or killed at
  any point of a write restarts with the places as before it or as after it.
* **Ids.** Object ids and surface ids are unique over the map's life and never reused. A camera id,
  once defined by a commit, stays known with its values and is never freed.

## 3. Update jobs (O3)

The two phases, the provisional frames and their commit, `fusing` state and intermediate commits,
and cancellation during phase 2 apply only once `O3` itself is claimed (high_level_spec.md
§12). With `O3-jobs`, `registering` includes fusion and a successful job commits once,
at the end. The order and later-observation rules apply to every engine in either case.

An update request is validated synchronously and refused at once if it is invalid. Otherwise it
becomes a job with a `job_id`. A job goes through these states:

| State | Meaning |
| --- | --- |
| `queued` | Waiting for the map's earlier jobs. |
| `registering` | Phase 1: registers every new frame against the base state (§2), and computes the quality report. If the gate (§4) passes, it commits the new frames provisionally, and the reads answer with them from then on. |
| `fusing` | Phase 2: fuses depth into the cloud and the free space, then updates the objects. While it lasts longer than the interval in `README.md` (default 10 s), it commits at that interval, so the grid and objects grow during fusion. It commits again when fusion ends. |
| `committed` | Done: its last commit is made. |
| `rejected` | The gate or a hard limit failed (§4). Nothing was committed, and `quality` states why. |
| `cancelled` | Cancelled by `DELETE /api/jobs/{id}`, see below. |
| `failed` | Ended by an error. Whatever was committed stays as is; `error` says what happened. |

* **Cancel.**
  * A job cancelled before its registration commits (while `queued` or `registering`) commits
    nothing. A job that commits once (`O3-jobs`, high_level_spec.md §12) has no other
    case.
  * A job cancelled during fusion keeps what it has committed. Its frames stay provisional, and
    the next job fuses them.
* **Progress.** Each job reports `progress` (0–1) and `eta_s` for its current phase.
* **What ends a job.** A client disconnect never cancels a job. Only a cancel or a stop of the
  service ends it. A job still running when the service stops is `failed` on restart.
* **Order of addition.** A later job wins over an earlier one, and within one job a later frame
  wins over an earlier one, in request order. Capture timestamps are not used. An engine may
  register frames in any internal order, but the committed result equals request-order
  semantics: a later observation wins (C13).
* **What a later observation does.**
  * A later observation of a surface or object replaces the earlier one where it shows a change:
    an object seen gone is `struck` or `moved`, and its place is cleared by the tolerance of §5,
    not the one below; the surface behind it is refilled from the latest view, and samples and
    occupancy/free-space evidence that the later view contradicts (sees through as free space, or
    measures a different surface or obstacle position) are removed, carved or
    outvoted by the latest view under fusion's rules. A change means disagreement beyond the
    fusion's depth/agreement tolerance: on the geometric engine it accounts for depth and pose
    sigmas and the effect of `scale_sigma_rel` on the depth difference. A common map scale cancels in a same-scale
    visibility comparison; only differential scale uncertainty widens the tolerance.
    On the geometric engine a new surface beyond that tolerance clears earlier free
    evidence at its voxel. Within a contributing camera's full blind disc (at least one
    horizontal voxel in radius), retain that evidence and let surface votes compete by count. This
    fusion exception is independent of the requested `blind_disc`; §6 still governs free-by-rule
    cells and drops. Depth noise or voxel rounding alone is no change. Where later and earlier views
    agree within that tolerance on the same surface or object, cloud fusion **may and should
    combine or average the agreeing samples** and grid fusion **accumulate agreeing
    observations** to reduce noise; replacing the earlier observation does not mean discarding
    agreeing samples or averaging across a real change. Stale content at a place the latest observation shows to hold something else, or
    nothing, never survives because it was once fused.
* **Split updates.** Mapping one sequence in one job, or split across several in the same order,
  gives the same objects within the evaluator's targets: the objects of each split run are
  judged against the one-job run's (`objects.centre_error` and `objects.label_agreement`,
  after the similarity the evaluator fits on the camera centres the two runs answered for the
  same images), and each run's own map frame stays within `frame.shift` over each of its
  updates.

## 4. Quality report and gate (O9)

* **The quality report.** Every job that completes registration and every successful dry run
  reports `quality`. This includes a gate rejection even when input checks left no frame for
  the engine. If the job fails or is cancelled before a registration result is available,
  `quality` is null.
  * `gauge_shift` (§1), null on a map's first update;
  * `max_displacement_m` and `max_displacement_deg`: the largest translation and rotation, over
    the update's registered new frames, between the committed pose and the image-only pose, as §1
    (New-frame displacement) defines; null when there is no such frame. A frame unconstrained in
    translation contributes to `max_displacement_deg` only;
  * `height_inconsistent`: the names of the frames whose content the height gate (§2) withheld;
    empty when none;
  * `rotation_pairs`: every measurable pair (§1) the final rotation check evaluated, on dry runs as
    on jobs, each `{a, b, inliers, overlap, measured_deg, committed_deg, difference_deg}`: the
    frame names in canonical order, the pair's epipolar inliers, its 8 × 8 overlap, the
    image-measured and the committed relative rotation angles, and the angle between those two
    rotations. Empty unless the check ran on at least one measurable pair; it shows which pairs
    drove `rotation_inconsistent`;
  * `previous_residuals`: the residuals of the earlier keyframes against the base state (§1),
    median and max, in m and deg;
  * `rejected_share`: inputs rejected over inputs sent;
  * `low_confidence_share`: registered inputs whose pose sigma exceeds the threshold in
    `README.md`.
* **The gate.** The request option `accept_if {max_residual_m, max_gauge_shift_m,
  max_displacement_m, max_displacement_deg, max_rejected_share}` is evaluated
  on the registration phase's report, before anything is committed:
  * `max_residual_m` gates `previous_residuals.max_m` (stored keyframes) only, so a stored
    keyframe that moved fails the update. New-frame displacement is gated only by
    `max_displacement_*`;
  * `max_gauge_shift_m` gates the stored keyframes' median movement;
  * `max_displacement_m` and `max_displacement_deg` gate `quality.max_displacement_m` and
    `quality.max_displacement_deg`, so a single new frame that disagrees with its images fails
    the update, a frame unconstrained in translation through its rotation. A null value (no
    measurable frame) passes.
  * A failing job is `rejected` with `quality.accepted: false` and the failing checks listed.
  * `accept_if: {}`, or a field left out, applies no check for that field.
  * Without `accept_if`, the job is accepted. Hard limits in `README.md` still reject updates
    that would make the map inconsistent. An update that registers no frame is rejected,
    `failed_checks` holding `hard_limit`.
  * **Rotation consistency**: a hard limit rejects the update, `failed_checks` holding
    `rotation_inconsistent`, when the committed relative rotations of its registered frames, with
    each other and with stored keyframes, disagree with the image-measured ones by more than 3° in
    median over the measurable pairs (§1), or by more than 10° on any single one. With no measurable
    pair the limit passes.
    * **Repair.** The check covers all registered frames of the update, whatever engine placed
      them. A dry run predicts it with its geometric poses. A median over 3° rejects immediately.
      Start repair only if a measurable pair exceeds 10°.
      1. Among new registered frames touching a pair over 10°, drop the one with the
         largest fraction of its measurable pairs over 10°. Break ties by more such failing
         pairs, then the last canonical name. Remove its incident pairs and repeat with
         recomputed counts until no failing pair remains. Never drop stored keyframes.
      2. On the remaining measurable pairs within 10°, keep new frames connected by a path to a
         stored keyframe in the check. If there are none, keep the largest connected component
         (ties: the one containing the earliest canonical name). Drop the other new registered
         frames. Repeat this connectivity check on every subsequent round and on the final poses,
         even with no failing pair.
      3. Force all drops to `rejected`, reason `rotation_inconsistent`, and register again
         from the job's start. Allow at most three such re-runs.
         Cumulative drops from steps 1–2 including the proposed round may not exceed half the
         sum of currently registered new frames and previous drops from those steps. If either
         limit would be exceeded, reject the update without applying that round.
      The final committed poses must still pass both angular limits and, after repair,
      connectivity. Any unresolved failure rejects the update with `rotation_inconsistent`.
      These checks do not verify translation: a frame may commit with a correct rotation and a gross
      position error. Its reported position sigma estimates uncertainty; it does not bound the
      error.

## 5. Objects (O8)

Each object record [`MapObject`] has the fields below; frame analysis returns the subset
[`AnalysisObject`] (api.md §7). Every field is present in an objects read, except `label_scores`,
where its row allows omission.

| Field | Meaning |
| --- | --- |
| `id` | Positive integer (§2, Ids). |
| `label`, `detected_as[]`, `score` | Label chosen (Label choice, below), labels it was detected as, and confidence. |
| `label_scores[]` | Optional. Up to the 3 best label candidates of the record, `{label, score}`, in the order of the label choice (below): the first is `label` (whose score is always above 0, §5 Label choice), the rest follow by score, highest first. `score` is the label's `detection_votes[].share` (same count, same denominator, same ignored-pixel rule), in 0–1, so the scores sum to at most 1. Present whenever the map's label vocabulary holds client labels (§5, Label vocabulary); otherwise it may be omitted. A label with no share is no candidate: the list holds fewer than 3 entries when fewer labels got votes. Map objects only; frame analysis does not carry it. |
| `detection_votes[]` | `{label, share}`, highest share first: `share` is the number of frames that gave that label over the number of registered frames whose view frustum contains the object's box centre and that gives a view of it (Ignored pixels, below), detected or not, plus every registered frame that detected the object even with the box centre outside its frustum, so shares sum to at most 1 and may sum to less. Map objects only; frame analysis does not carry it. |
| `centre_m`, `size_m`, `yaw_deg` | Upright oriented box in the map frame: z is up, x is the longer horizontal side. |
| `sigma_centre_m` | One-sigma uncertainty of the centre. Its formula is in `README.md`. |
| `extent_seen {x, y, z}` | `full` or `partial` per box axis, from the views that bound it. A view of the object's top seen uncut (an elevation threshold, a constant in `README.md`), together with a support plane measured under its footprint, makes `z` `full`: the support plane bounds the bottom; the support may be measured from other views. The other rules per axis are unchanged. |
| `mean_rgb` | Observed colour: robust mean of the object's pixels in sRGB 0–255, from the views that saw it best. |
| `color` | Display colour only: a pure function of `id`. |
| `state` | `confirmed` (seen again where it was), `moved` (seen elsewhere: `moved_from_m` gives the earlier centre), or `struck` (seen gone). Applies on every engine (Movement and removal below). |
| `region` | The grid region (§6) of the object, or null. It is set when its centre or footprint lies in a region or on its boundary; the region chosen is the one its footprint overlaps most. An object on a wall, such as a door or a shelf, belongs to the region it was seen from. Null only when it touches no region. |
| `supported_by` | `{kind: surface \| object, id}` for the support surface or object it rests on, or null. |
| `inside_of` | `{id}` when its centre lies within another object's concave interior (a bowl, a drawer, a box), or null. |

**Movement and removal.** The engine reports the row's three states from its own object-tracking
evidence, never a hard-coded `confirmed` and never invented geometry. No move leaves
two records with one id.
* An object is seen gone when, of the images added after the last one that detected it, more show
  its place without it than still show it there, and at least two do. These images may belong to
  different updates. An object that depth sees through (glass, `README.md`) is judged by its
  detection alone. An object that is only out of view, or hidden, keeps its state.
* An object seen gone is `moved`, and keeps its id, when a like object (label, size and colour,
  `README.md`) is first detected in the update that would strike it. A like object that an earlier
  update detected keeps its own id, and the old record is `struck`.
* The commit that strikes an object also removes what those images see through inside its box, by
  the tolerance that judged it gone: the points of the cloud and the obstacle in the grid. The
  place a `moved` object left (`moved_from_m`) is cleared in the same way. What is removed stays
  out when a later update fuses the stored images again (a rebuilt grid), until a later image
  shows something there.
* A `struck` record says what the last update removed, and nothing else: the object is no longer
  in the map. No other record refers to it, no point carries its id, and `objects` in the map
  summary and the map list does not count it. The next update that commits drops the record.

api.md §11 has an example.

`Objects` also lists `surfaces[]`: the horizontal support planes estimated from the fused
points, such as the floor, table tops, counters and shelves. Each has `id`, `height_m`,
`polygon_m`, `area_m2`, `sigma_height_m` and `sigma_polygon_m`. A surface `id` is a positive integer
(§2, Ids). An arm descends to and places on these heights.
* `sigma_height_m` is the 1-σ standard deviation of `height_m` in map metres: it combines the
  plane points' robust height spread and sample size (median standard error) with the
  common-mode vertical terms from observing keyframes' committed position/height sigmas and the
  depth and map scale sigmas (`scale_sigma_rel`, and floor reference uncertainty where the
  height rests on it), never falling to zero merely because many correlated points were
  averaged. It is an uncertainty of the estimate, not the point-spread statistic `floor_sigma_m`.
* `sigma_polygon_m` is a horizontal position sigma in metres for `polygon_m` vertices: the
  largest over the vertices of each vertex's 2-D RMS (`sqrt(trace Σ_xy)`) position sigma,
  combining observing keyframe position sigmas, depth noise and map scale sigma over each
  vertex's horizontal offset from the map-frame origin (x = y = 0), with at least the contour cell
  discretisation floor (`SURFACE_CELL_M / √12` per axis, `README.md`). It bounds any vertex's
  horizontal localization error. `polygon_m` itself bounds the **observed** support footprint:
  `sigma_polygon_m` is not a claim about unseen tabletop beyond observation, and `area_m2` is
  derived from the polygon and carries no separate sigma. The exact estimators and constants are
  recorded in `README.md` (high_level_spec.md §1).

* **Label vocabulary.** An update request's `labels` (api.md §3) are added to the map's
  vocabulary, which is part of its state: the union of the labels of all its updates,
  equal labels kept once, in their first form.
  Detection on the map, in fusion and in any later re-detection, prompts with the default
  vocabulary (`README.md`, `default_labels.txt`) merged with the map's vocabulary, duplicates
  removed from the prompt list. Two labels are equal when their Unicode case-folded forms are
  equal after trimming, reading `_` as a space and collapsing whitespace runs to one space. A
  label equal to a default stays in the stored vocabulary and in `MapSummary.labels`: it is
  dropped only from the prompt list. The map summary reports the map's vocabulary
  read-only, and a dry run the vocabulary it would use.
* **Label choice.** A record's `label` is the engine's own choice among the labels of its
  `detection_votes` (its evidence rule, `README.md`; it need not be the highest `share`), with
  two exceptions. A label with no share (share 0 or no `detection_votes` entry) is never
  chosen: when the engine's choice has no share, the best-share label is chosen instead. A label
  the record cannot carry by Doorways (below: an opening, or `door` on a box that is not a leaf)
  never takes part in the choice, as a candidate or as the best-share label; when no voted label
  can be carried — `detection_votes` empty, or every vote barred — the record keeps the engine's
  own label. And a
  **client label** is a
  label equal (by the comparison above) to a label of the map's vocabulary, whether or not it
  also equals a default; every other label is a **default label**. A client label beats a default
  label whose share exceeds the client label's by no more than `CLIENT_LABEL_MARGIN`
  (`README.md`), an absolute difference of shares. Concretely, with the best-share label `L` and
  the engine's choice `E` (replaced by `L` when `E` has no share): if `E` is a client label it is
  chosen; else the client label of the highest share among those within the margin of `L`'s
  share is chosen, if there is one (so `L` itself when `L` is a client label); else `E`. The margin is applied
  once, against the best-share label, not chained. Candidates of equal share are ordered as
  `detection_votes` lists them. The same rule chooses the label of a merged object (`README.md`, Persistent
  identity) from the merged evidence. `label_scores` lists the candidates in this order. The
  rule changes the label only, not `detection_votes`, `detected_as[]` or `score`, and a map with
  no client label chooses `E`.
* **Ignored pixels.** Detections follow §2: masked pixels give no detection or vote. On every
  engine, a view where the object lies mostly in ignored pixels (§2) is not a view of it: the
  object's share of its projected box or mask in the ignored region exceeds
  `IGNORED_DETECTION_MAX_SHARE` (`README.md`, 0.5, the share of the dropped-detection rule).
  Such a view enters no view count, no extent evidence and no label vote share, numerator or
  denominator (`detection_votes[].share`).
* **Doorways.** A door opening is a passage of the grid (§6), not an object. A detected door
  leaf is an object: label `door`, with its `state` and `region`. The passage names it in
  `leaves[].object_id`. A door object is a leaf: thin (< 0.20 m), vertical and at least 0.6 m
  tall. Detections of a doorway, a gate or an opening are not objects; they may only hint a
  passage.
* **Floor height.** Objects use the grid's floor estimate: one estimate per state, with the
  same `floor_z_m` and `floor_sigma_m`, so boxes and grid agree.
* **Floor band.** A surface within max(0.06 m, 3 × `floor_sigma_m`) of `floor_z_m`, above or
  below it, is floor (§6): it never makes a floor-standing object. The minimum object height
  applies above the floor estimate only: an object resting on any other support surface keeps its
  detection whatever its height (a 16 mm plate or an egg on a worktop is still an object). A
  surface of `surfaces[]` is never itself raised to an object by this rule.

## 6. Navigation grid (O6)

`GET /api/maps/{name}/grid` returns a 2-D grid built from the free space the fusion keeps:
* cells seen through are **free**;
* cells holding surfaces within the height band are **occupied**, except floor;
* everything else is **unknown**.

**Ignored pixels** (§2) give no occupancy, free-space or floor evidence.

**Where the robot stood is free.** The cell the robot stood on at each image (the image's
**stand**: the cell below its camera) is free, whatever the image saw. So is the ring around it
that the image could not see: the near blind zone on the floor, from the camera's height and its
lower field-of-view edge.
* **Blind disc extent.** The request's `blind_disc` chooses the disc: `full` (default)
  as above; `footprint`, the disc limited to `footprint_radius_m` around the stand (a request
  with `footprint` and no `footprint_radius_m` is `invalid_request`); `none`, the stand's own
  cell only. Whatever the extent, a disc cell is free by rule only when the straight segment
  from the stand to it crosses no drop cell (Drops, below), and a drop cell is never free by
  rule.

**Which frames count.** Every registered frame makes these free-by-rule cells (stand and near
blind disc), one whose content is withheld included (§2, What a frame contributes).

**The band applies as asked.** `occupied` uses the requested `z_min`–`z_max`, whatever its
height. A request whose `z_max` is the robot's height plus a margin marks everything the robot
could hit.

A cell under an overhang that lies wholly above the band's `z_max`, such as a table top above
the band, is free if it was seen through below the overhang, and unknown otherwise. Only surfaces
inside the band make a cell occupied. `floor_observed` (below) says whether the floor itself was
seen there.

**Prepared answers.** The first grid request after a commit should not pay for the computation. The
default grid is computed before the commit takes effect. The last two distinct parameter sets
asked for on the map are computed again right after each commit: two, so that an operator's grid
does not displace the robot's. The job and the commit
never wait for them, and a request that arrives meanwhile waits for that computation instead of
starting a second one. What was asked is not kept across a service restart. Region, passage and
frontier ids are assigned when a state's grid is first computed, whoever asks for it.

**Parameters.**
* `cell_m`: the cell size.
* `z_min`, `z_max`: the height band in the map frame, relative to the floor estimate
  `floor_z_m` (default 0.05–1.8 m). `floor_z_m` is the surface the robot stands on:
  * when a camera height fixed z = 0 (§1), it is the floor plane that height defines (about 0),
    refined by the observed large horizontal plane nearest it, accepted when within 3 × that
    plane's own point spread; `floor_sigma_m` is a robust standard deviation of the plane's
    points' heights (below);
  * otherwise it is the lowest of the large horizontal planes seen below every camera that lies at
    most the **furniture step** (a constant in `README.md`) below the nearest of them. So under a
    table or a worktop that the cameras look at, the room floor is the floor when it is seen; a
    river below a square, a street below a balcony or a lower storey is not, while a large plane is
    seen nearer the cameras. Planes are looked for again among the points more than the step above
    the nearest one, until there is none; a plane found so must stand out, its layer denser by a
    factor (`README.md`) than the layers just above and below it, as a slice of a wall is not.
    Without a large plane, it is the lowest dense layer below the cameras. This estimate reads the
    map's content alone, whatever the order of the updates; the map's floor also depends on the one
    before it (Floor across updates, below).

  **Floor across updates.** On every map, whatever fixed its frame, an update keeps
  the base state's `floor_z_m` unless the new estimate (by whichever of the rules above
  applies) differs from it by more than max(0.06 m, 3 × the new estimate's `floor_sigma_m`).

  Other planes, such as the room floor seen past a worktop's edge, are support surfaces
  (`surfaces[]`), not the floor.

  **Drops.** A cell whose floor was not observed and that holds a surface below the
  floor band (lower than `floor_z_m` − max(0.06 m, 3 × `floor_sigma_m`)), with the evidence an
  occupied cell needs, is a **drop**: a worktop's edge, a stair down, a hole. Its `state` is
  occupied (2), whatever the band, its `floor_observed` is 3 and its `height_m` is that
  highest such surface's height, negative. A cell where the floor was observed is never a drop.
  Drops come from the same content as occupancy, never from free-by-rule cells.
  So that a sagging or noisy floor makes no drop:
  * a candidate whose surface is reached from observed floor through neighbouring cells by
    height steps no larger than a step limit is floor continuing, not a drop;
  * a connected set of candidates smaller than a minimum area is not a drop;
  * a candidate where an obstacle of the requested band stands is that obstacle.

  The step limit and the minimum area are constants in `README.md`. A coarser grid (`cell_m`
  above the fused resolution) marks a cell that covers a drop as a drop, even when it also
  covers observed floor. A drop whose lower surface no camera saw, such as the strip just past a
  raised top's edge that is only seen through, holds no surface and is not a drop: it stays
  free or unknown with `floor_observed` 0, and only `blind_disc` `footprint` or `none` keeps
  free-by-rule cells off it.

  **Floor band.** A surface within max(0.06 m, 3 × `floor_sigma_m`) of `floor_z_m`, on either
  side of it, is floor: it never makes an occupied cell or defines a passage, whatever `z_min`
  is. The band classifies by the height of the surface, the height of the points that make it,
  never by the centre of the voxel that holds them: the result does not depend on where the
  floor falls in the grid's voxels.

  **Floor sigma.** `floor_sigma_m` is a robust standard deviation of the heights of
  the points under the robot at the floor's level (within a tolerance in `README.md`), for example
  1.4826 × the median absolute deviation, not a half-width of a histogram peak. The points are those
  of the registered frames whose content is not withheld (§2).
* Optional `footprint_radius_m`: the robot's radius.
* Optional `blind_disc`: `full` (default), `footprint` or `none` (Blind disc extent
  above). Echoed in the header.
* `height_cap_m`: the ceiling of the `height_m` layer, relative to `floor_z_m`. Default 2.0 m,
  or the band's `z_max` when the request gives one. Echoed in the header.

**Header.**
* `updated_at`, `origin_m` (the corner of cell [0, 0]), `cell_m`, `shape [rows (y), cols (x)]`,
  `z_band_m`, `floor_z_m`, `floor_sigma_m` and `height_cap_m`. `z_band_m` and `height_cap_m`
  are relative to `floor_z_m`, as the request's `z_min` and `z_max` are. `floor_z_m` is the
  floor's absolute map-frame z, and `floor_sigma_m` the robust standard deviation of the floor
  points' heights (Floor sigma above), not the uncertainty of their mean;
* `scale_source` and `scale_sigma_rel`.

**Layers.** Each layer is a little-endian array, base64, row-major:
* `state`: uint8, 0 unknown, 1 free, 2 occupied;
* `observations`: uint16, the number of distinct frames that observed the native fused cell.
  For coarser cells take the maximum count among native cells whose centres fall in the
  output cell; for finer cells copy the nearest native cell's count. Resampled counts
  describe native evidence, not distinct frames at the requested resolution;
* `height_m`: float32, the highest surface in the cell at or below `height_cap_m`, relative to
  `floor_z_m`, NaN if none; in a drop cell, the drop's surface, negative. Surfaces
  above the cap, such as a ceiling, are left out;
* `floor_observed`: uint8:
  * 1 — a floor surface was observed in the cell at the floor height;
  * 2 — not observed, but free by rule: the robot stood here, or the cell lies in the near blind
    disc around a stand (Which frames count, above);
  * 3 — a drop (Drops above): no floor observed, a surface below the floor band;
    `state` is occupied;
  * 0 — not observed.
  A cell that is free but whose floor was not observed means the camera saw through it above a
  floor nobody saw: there may be a low obstacle or a step, so the planner looks first.

**Features.**
* `regions[]` — the free space split into regions at passages. Each region has `id`,
  `area_m2`, `polygon_m`, and `coverage_share`, the observed share of its floor, counting
  unknown cells enclosed by its boundary as unobserved.
* `passages[]` — narrowings between two regions, or between a region and a never-observed far
  side, that a robot can drive through. A chord counts as a passage only when it cuts the free
  space: a chord with free space connecting its two sides beside it (around an isolated speck or
  a blob grown on a jamb) neither is a passage nor hides another chord of the same gap that
  does cut it; nor does a chord that only cuts off a pocket, a part smaller than a place of its
  own (README), which stays part of its neighbour. **Doorways:** a door object's chord is the
  best-ranked chord near it that cuts the free space; else the shortest one of a door's width,
  or in a wall, that cuts it; else its best chord by the rules alone, judged with the other
  chords that cut nothing alone. A door object needs no chord of its own when a chord already
  found passes within 0.6 m of it: one that cuts, one that cuts off a pocket, or an earlier door
  object's fallback. Each has:
  * `jambs_m`, the two end points of the free gap at floor level;
  * `centre_m`, the midpoint of the free gap between the jambs. It is not the midpoint of the
    door frame, nor of the open leaves' free ends;
  * `width_m`, the clear width between the jambs: the free width at the narrowest point within
    the height band, with open leaves counted as obstacles. An isolated speck of occupied cells
    on the chord (a chair leg perhaps) does not end the chord, but it narrows the width: the
    width is the longest free run along the chord;
  * `normal_deg`, the crossing direction: perpendicular to the jamb line, from `regions[0]` to
    `regions[1]` (or toward the unobserved side);
  * `regions [a, b]`, or `[a, null]` for a doorway whose far side was never observed;
  * `frontier`: when `regions[1]` is null, the id of the frontier (below) on the unobserved
    side; otherwise null;
  * `leaves[]`: the door leaves found at the passage, each `{polygon_m, intrudes, object_id}`:
    the leaf's footprint, whether it intrudes into the gap, and its object id (§5). Empty when
    none;
  * `leaf`: `leaves[0]`, or null when there is none;
  * `kind`: `door` when a leaf (a door object) is found, so `leaves` is not empty; else
    `opening`;
  * `narrow`: true when `width_m` is below 2 × `footprint_radius_m`, false when not, null when
    that parameter is not given.
  * `sigma_centre_m`, `sigma_width_m` and `sigma_jambs_m`:
    * `sigma_centre_m` is the 1-σ horizontal position uncertainty of `centre_m` as a 2-D RMS
      (`sqrt(trace Σ_xy)`, metres).
    * `sigma_jambs_m` is the larger of the two `jambs_m` points' horizontal 2-D RMS position
      sigmas, in metres, so it bounds either jamb point.
    * `sigma_width_m` is the 1-σ standard deviation of `width_m` in metres, from the jamb
      position errors **along the free-gap direction** (common-mode along-jamb shifts move both
      jambs together and cancel in width, while shifts across the gap change it).
    These combine the grid's jamb-cell boundary discretisation (floor `cell_m / √12` per
    coordinate), the observation support of the jamb cells (occupied observation evidence in
    the grid layers), observing poses' and depth's position errors and the map's
    `scale_sigma_rel` over horizontal offsets from the map-frame origin (x = y = 0), with the covariance
    between `centre_m` and the jambs respected (centre is their midpoint, so its variance is a
    quarter of the sum including covariance). Exact estimators and constants live in
    `README.md` (high_level_spec.md §1). They are uncertainties of the reported estimates, not
    only the relative scale term.
* `frontiers[]` — boundaries between free and unknown cells, longer than a minimum length. Each
  has `id`, `centre_m`, `length_m` and `region`. `region` is set whenever the frontier borders a
  region, and is null only for a frontier that touches none.

**Identifiers.** Region and passage ids are stable across updates where the geometry did not
change, so the skill can refer to "the kitchen" across updates.

## 7. Points near a place (O6)

`GET /api/maps/{name}/points?min=x,y,z&max=x,y,z&voxel_m=&max_points=` returns the fused points
inside an axis-aligned box of the map frame [`Points`]:
* `xyz`, `object_id` and `rgb` as base64 arrays, as in frame analysis;
* thinned to `voxel_m` (default 0.01);
* capped at `max_points` (default 200 000), with `truncated` stating whether the cap applied.

There is no whole-map cloud read.

## 8. Bird's-eye image (O1)

`GET /api/maps/{name}/birdseye.png` draws the map seen from above:
* the cloud, and the footprints of the present objects (`confirmed` or `moved`) with their ids.
  `struck` objects are not drawn;
* no camera. The image covers the cloud and those footprints, nothing else (the origin when there
  are none), and a ceiling is left out (`README.md`);
* the PNG's text metadata (`tEXt` entries of these names) records `updated_at`, and
  `pixel_to_map` as the JSON of the same field of [`Birdseye`], an affine map from pixel to
  map x, y: (u, v) are integer column and row indices, and `pixel_to_map` maps them to the
  centre of pixel (u, v).

`GET /api/maps/{name}/birdseye` returns the same metadata as JSON, with the map's
`scale_source` and `scale_sigma_rel`.
