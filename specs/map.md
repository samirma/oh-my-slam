# Map model

Part of the [high-level specification](../high_level_spec.md) (§5). Field names refer to
[api.schema.json](api.schema.json).

## 1. Anchored map frame (O1)

* **When the frame is fixed.** The map frame is fixed by the first committed update and never
  changes afterwards. No re-gauging.
* **How it is fixed.** By one frame of that update: the first, in canonical name order (§2, Match
  graph), of the largest group. A group is the frames that measurable pairs (below) join, directly
  or through each other, among those that pass the input checks and are not `too_close`
  (api.md §4); of groups of one size, the one with the first name. When a later step of the job
  (Depth consistency or Repair, §4) rejects that frame, the registration that then runs again
  judges the groups anew without it.
  * With a sent camera height (`height_above_floor_m`) for that frame, on a map whose `scale_source`
    is not `monocular` (Scale, below), z = 0 is the floor and the origin is the floor point straight
    below its optical centre. Otherwise the origin is its optical centre.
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
* **Measurable pair.** A pair of frames is measurable only with at least 100 epipolar
  inliers and an overlap (§1, Overlap) of at least 10 %. For a frame's image-only pose against
  its references, both must hold with the same registered reference. Otherwise
  it counts as no measurable pair. Standpoint grouping and image-based pair limits (§4)
  use this threshold. Depth consistency (§4) selects its pairs independently.
  * The epipolar inliers are those of a relative pose that the pair's own depth images confirm when
    both frames carry depth; repetitive or symmetric content can make the largest consensus a false
    geometry, and a pair with no confirmed pose counts as no measurable pair. This depth
    confirmation is the same test that registration applies to candidate poses (§2, Match graph), so
    a lattice pose can be neither measured nor registered. Its agreement threshold is a constant in
    `README.md`. It never uses the depth of a `floor_not_judged` keyframe (§2, the references
    bullet): against such a reference it is the case of a reference without depth.
  * When exactly one frame of the pair carries a depth image, the pair's relative pose is the points
    fit of that frame's depth-lifted matches in the other image, with at least the registration
    minimum of inliers (§2, Match graph). The epipolar inliers and the overlap are counted for that
    pose. Without such a fit the pair is not measurable.
  * **Depth agreement.** Points of one view's depth image are mapped into the other view under
    the candidate pose. A point is a contradiction only if the other view would see through
    it: it lies in front of the surface that view measures along that ray. A point behind
    that surface (occluded) is no contradiction. A point outside the other view's image or
    depth range counts neither way. The agreement is measured over the points that count.
    Locate applies the same test to each pose hypothesis of a frame that sends a depth image,
    against its references' sensor depth (api.md §6, Query depth).
  * **Symmetric scenes.** When the scene itself is symmetric, depth cannot reject a lattice
    pose: both poses agree with the depths. When two distinct pose hypotheses of a pair,
    with rotations at least 10° apart (a constant in `README.md`), both pass the depth
    confirmation, the pair takes the one whose predicted two-view parallax (above) matches
    the measured parallax of the pair's matches, over their largest consensus, as for
    translational twins (below), but only when that measured parallax is plausible for the
    pair: not above the largest two-view parallax that the hypotheses predict, each from its
    own baseline and the depths, times a margin (the parallax plausibility margin, a constant
    in `README.md`). A measurement far above what the baselines and depths allow is a false
    consensus, not evidence. When the parallax cannot separate them, within its noise (a
    model in `README.md`, as below), or is implausible, the pair is ambiguous and counts as no
    measurable pair, and registration must not choose between them on that pair alone. This
    applies to measurement and, the same way, to the registration gate (§2, Match graph,
    step 2).
  * **Translational twins.** On a plain wall and floor, a pose with the true rotation and a
    shifted position can agree with both depth images as well as the true one. When two
    depth-confirmed hypotheses share the rotation (differ by less than 10°) but their
    positions are at least 0.3 m apart (a constant in `README.md`), the pair takes the one
    whose predicted two-view parallax (above) matches the measured parallax of the pair's
    matches: a turn in place predicts about 1 px, a shifted pose hundreds. Only when the
    parallax cannot separate them, within its noise (a model in `README.md`), is the pair
    ambiguous: it counts as no measurable pair, and registration must not choose a pose on
    it alone. This applies to measurement and, the same way, to the registration gate (§2,
    Match graph, step 2), alongside the rule above.
  * **Several readings.** The matches of one pose hypothesis can fit several relative poses with
    distinct rotations: a turn in place also fits a larger or smaller turn with a movement, and the
    matches of one plane fit two poses. Each is a reading of the pair, and readings with the same
    rotation (within a constant in `README.md`) count as one. When both frames carry depth, every
    reading takes the depth confirmation, and one that fails it is dropped. A slide along a plain
    wall can pass it as well as the true turn, so passing it does not choose between readings: a
    confirmed one is dropped only when it explains clearly fewer of that hypothesis's matches,
    lifted by their depth, than its confirmed reading that explains the most (a share, a constant in
    `README.md`). When more than one reading is left, the pair takes the one nearest to the chain of
    stronger pairs (Cycle consistency, below), and without such a chain it counts as no measurable
    pair. No stored or committed pose chooses a reading. Symmetric scenes and Translational
    twins compare hypotheses, each at its reading that explains the most matches; they do not choose
    between the readings of one hypothesis. A pair left with several readings is not ambiguous in
    their sense: that alone does not keep its reference from placing a frame. Where the registration
    gate (§2, Match graph, step 2) compares a candidate pose with the pair's own pose, that is the
    reading that explains the most, by the same two rules.
  * **Cycle consistency.** The cycle-consistency rule applies to every pair: a pair whose
    two-view rotation disagrees by more than 10° (a constant in `README.md`) with the chain
    of stronger measured pairs is not measurable. Where both frames carry depth it applies
    after the depth confirmation, because a scene can be symmetric for depth too. A chain composes the
    two-view rotations along a path of measurable pairs that each have strictly more inliers
    than the pair. The rule is independent of the committed poses. It cannot catch a lattice
    geometry that stays consistent around a whole cycle, or a pair with no stronger chain:
    an accepted degenerate case, as above. Each frame of a measurable pair gives the pair a
    verdict: a frame with two or more measurable pairs, none of which has a chain of stronger
    pairs to be judged against, puts each of those pairs outside; a frame whose only
    measurable pair has no chain (for example either frame of a two-frame job, or a frame
    joined by one pair), or a frame with some chained and some unchained pairs, keeps its
    pairs. A pair is outside the image-based pair limits (§4) only when **both** its frames put it
    outside; it then neither passes nor fails the rotation check, and it never rejects the
    job on its own. Otherwise the pair stays measurable and is judged against the committed
    rotations, so a sequence measured by its adjacent pairs only stays judged. Depth
    confirmation does not change this. A false lattice pair kept this way can cause a
    rejection. A whole sequence registered through a lattice pose, which every measured pair
    agrees with, is left to the depth-consistency limit (§4).
    * **Stored-to-stored pairs.** When the rule needs a chain for a pair that involves a stored
      keyframe, including a standpoint join of a new frame to stored keyframes, the job measures the
      stored-to-stored pairs that chain needs. Each is measured from the two stored keyframes' own
      images as a two-view fit, with the depth confirmation where both carry depth, under the same
      rules as any measured pair (this rule included, which ends because a chain uses only strictly
      stronger pairs). The measurement never uses the stored or committed poses, and the chain never
      falls back to committed rotations: a pair whose chain still cannot be measured is the
      degenerate case above. A measurement is cached with the map and reused across jobs while both
      stored frames, and the rules that measured it, are unchanged. The seconds spent are reported
      as the job's `timings_s.stored_pairs` (api.md §4).
* **Rotations.** The committed relative rotations of overlapping neighbours must agree with their
  image-measured relative rotations: a hard limit (§4, `rotation_inconsistent`).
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
* **Scale.** A map's first update fixes its scale for good, with `scale_source` and
  `scale_sigma_rel`: no later update changes any of them. The scale comes from the first available,
  among the frames which that update registers, of:
  1. depth images (`scale_source: depth`);
  2. camera heights above the floor, per frame or per camera (`camera_height`). A frame the
     floor check did not judge (`floor_not_judged`) gives no such evidence from its own depth
     or floor plane (§2, Floor check);
  3. monocular depth (`monocular`).

  The map's monocular depth scale k (raw monocular depth to map metres) is fixed for good by the
  first update that registers a frame without a depth image, from the first available, among the
  frames which that update registers, of:
  1. camera heights;
  2. on a `depth` map, the map's own metres: the median, over the matches of the frames without a
     depth image to map points that a depth image lifted, each an inlier of its frame's pose
     whatever engine gave it, of the depth the pose predicts for the point over the frame's raw
     monocular depth. It needs at least the registration minimum (§2, Match graph) of such matches;
  3. the monocular model's own metres: k is 1.

  **Later metres.** What a later update measures is brought to the map's metres, never the map to
  it:
  * A depth image, on a map whose `scale_source` is not `depth`, is multiplied by its frame's
    measured ratio wherever it is used with the map, locate's query depth (api.md §6) included. The
    ratio is the median, over the inliers of the frame's image pose that carry both depths, of the
    depth the pose predicts for the map point over the image's own. With fewer such inliers than the
    registration minimum (§2, Match graph) the depth image is not used, and the frame is one without
    depth.
  * A sent camera height is used as sent on a `depth` or `camera_height` map. On a `monocular` map,
    whose metres are the model's, no rule uses one, in the first update either: only
    `quality.scale_check` (api.md §4) compares it.

  `scale_sigma_rel` is estimated from the residuals of the source, from registered frames
  only (§2), and never from the depth of a `floor_not_judged` keyframe, whether as the frame's
  own evidence or as a reference's for a later frame (§2). For `camera_height`, it never falls
  below the median of the sent heights' relative sigmas over the frames that anchor it, since
  residuals cannot reveal an error common to them all. For `monocular`, it is
  a constant measured against truth and recorded in `README.md` with its evidence, one sigma of the
  scale's natural logarithm, that never shrinks with the number of frames, since a scene's frames
  share the model's error; the monocular scale bound of the floor check is a separate constant. A
  `monocular` scale stored with another sigma reads with that constant too, in every response.
  It is one sigma: the relative error of any horizontal distance, in every
  direction, stays within 3 × `scale_sigma_rel`.

## 2. Map state (O2)

* **State.** A map has one current state, which each commit replaces as a whole. A job's **base
  state** is the current one when its registration starts. A state holds:
  * the frames as registered, each marked `provisional` (registered, not yet fused; only once
    `O3` itself is claimed, §3) or `fused`. Their camera poses are internal
    (high_level_spec.md §5, Camera poses);
  * the cloud and its free-space fusion;
  * **What a frame contributes.** Occupancy, heights (the `height_m` layer and object
    heights), the cloud, object records and all scale evidence (depth, camera height) come only
    from registered frames.
    * **Content withheld, pose trusted.** A registered frame whose content is withheld still counts
      for free-by-rule cells (§6: its stand and near blind disc), and its pose counts like any
      registered frame's for everything that uses poses. These are a sensor-depth frame excluded by
      the floor check or the height gate, and a monocular frame the floor check did not judge
      (`floor_not_judged`); what each withholds is stated with its rule, below.
  * **Height gate.** When frames carry `height_above_floor_m` and `height_sigma_m`, a frame
    whose committed camera height disagrees with it by more than
    3 × sqrt(height_sigma² + σ_z²) (σ_z = `sigma_pos_m` / √3, its committed position sigma
    being 3-D RMS) contributes
    nothing to occupancy, heights or objects. Its registration status is unchanged (its pose
    is trusted: What a frame contributes, above), and
    `quality.height_inconsistent` lists it by name. The gate is evaluated on the frame's
    image-only pose, before the height term of the registration below, so that it still
    measures a disagreement; where the frame has no such term, on the committed pose.
  * **Sent height in registration.** When a frame sends `height_above_floor_m` with
    `height_sigma_m` and the map has a floor (§6: `floor_z_m` from a camera height or the base
    state), the height is a z measurement in the pose refinement: the camera's z is the floor + the
    height, weighted by hypot(`height_sigma_m`, the floor's own sigma). On a first update whose frame
    is fixed with a camera height the floor is z = 0 with sigma 0; otherwise it is the base state's
    `floor_z_m` with `floor_sigma_m`, which, when that plane is measured on monocular depth,
    also carries `scale_sigma_rel` × the height (root sum of squares). The term adds to the frame's
    image evidence, and its effect shows in the committed pose and sigmas, which stay calibrated
    (api.md §4).
  * **Floor check.** A frame with a sent `height_above_floor_m` whose own depth,
    at its committed pose, holds a measurable floor plane (among the large horizontal planes below the camera holding
    at least a minimum share of the frame's depth points, a constant in `README.md`, the one
    nearest the expected height within the floor check's bound, the monocular scale bound for a
    monocular frame; when none is that near, the widest whose implied scale is plausible, a range
    in `README.md`). The same rule, with the same minimum share, defines a "large" plane
    wherever this document uses the word, at map level too (§6) has its own camera height h_f above that plane.
    With H the sent height and `height_sigma_m` its sigma:
    * a frame with a sensor depth image whose |h_f − H| exceeds
      3 × sqrt(height_sigma² + (σ_depth · H)² + σ_z²) contributes no content: no cloud points, no
      grid evidence (no occupancy, no free space from its depth, no heights) and no objects.
      Its pose is trusted (What a frame contributes, above). σ_z is the gate's; σ_depth, the
      relative depth sigma, is a constant in `README.md`;
    * a monocular frame gets its own depth scale, k · H / h_f, with k the map's monocular depth
      scale, in place of k for its cloud points, its grid evidence and its objects. If that
      scale differs from k by more than the monocular scale bound (a constant in `README.md`,
      the relative bound on one monocular frame's depth scale), the frame is not judged for
      registration and pose: it keeps k, is never rejected for it and is not listed in
      `quality.floor_inconsistent`. Its content is excluded all the same: no cloud
      points, no grid evidence (no occupancy, no free space from its depth, no `height_m`) and
      no objects, since its depth has no scale it can be placed with. Its input status carries
      no `depth_scale` and has `detail` `floor_not_judged`. Its pose is trusted (What a frame
      contributes, above). Its depth gives no scale evidence: it does not enter the monocular
      depth scale k. Its sent height constrains only its own camera pose (the height term of
      the registration above and the height gate): it is never combined with the frame's own
      depth or floor plane into a scale estimate, neither camera-height evidence (§1) nor k,
      because that depth is the out-of-bound part. The height may still count where
      camera-height evidence is formed from poses and other frames' floor. What its depth gives
      a later frame is in the references bullet below (A `floor_not_judged` keyframe as a
      reference).

    A frame excluded by the floor check (sensor depth) is listed in `quality.floor_inconsistent`,
    by name. A monocular frame is never listed: one whose own scale was applied reports that
    scale as `depth_scale` in its input status. A frame without a measurable floor plane,
    without a sent height, or without a map floor is not checked; a monocular one keeps k.
    Excluded frames are still registered: their status, pose and sigmas are unchanged, and only
    their content is withheld. The check comes before the floor estimate (§6), which is made
    from the frames it did not exclude.
  * Only registered keyframes are registration references for new frames. Within a job, a job frame
    counts as an edge once it is registered (match graph, below). A keyframe marked suspect by the
    depth-consistency limit (§4) is no reference either, from the round of the job that marks it on:
    not for new frames, the pose-duplicate pass, the multi-view engine's anchors, the standpoint
    joins or the rotation check's stored pairs (§1, §4). Its pose and content stay (§4).
  * **A `floor_not_judged` keyframe as a reference.** A keyframe whose
    `detail` is `floor_not_judged` (its own depth scale lay beyond the monocular scale bound,
    above) stays a registration reference for image matching and pose. Its pose is trusted, its
    depth is the out-of-bound part. That depth, at the map's scale k as any
    monocular keyframe's, lifts the matches of a later frame's points fit (its pose only: the
    texture-aliasing guards and the reference depth scale of the refinement bound what a wrong
    scale can do). It gives nothing else:
    * no alignment of a frame registered against it (its lifted points are no alignment residual);
    * no depth confirmation (§1, Measurable pair; step 2 of the match graph below) of a
      candidate pose against it;
    * no scale evidence for any later frame: not the alignment residual, not camera-height
      evidence, not the monocular depth scale k (§1, Scale).

    A frame whose only references that carry depth are `floor_not_judged` ones gets no depth
    confirmation and no scale evidence from those references, and a first update's scale source is
    chosen from the evidence that remains (§1, Scale). Locate uses such a keyframe's features
    without its depth (api.md §6).
  * **Texture-aliasing guards.** Repeated texture (floor planks, tiles, carpet, a
    wood-grain panel) matches a frame to the wrong place with hundreds of inliers. Two guards
    apply to every points fit (PnP) of a frame against the map's lifted points, the registration of
    a new frame and its retries; a rotation-only fit is exempt. A pose that a guard leaves without a
    fit is no image pose: the frame is `rejected` `no_overlap`.
    1. **Depth consistency.** When the frame has its own depth (a depth image; else its
       monocular depth at the map's scale k: every update keyframe has one), each inlier is
       compared with the depth the fitted pose predicts for its map point: r = ln(own /
       predicted). Its bound is 3 × sqrt(σ_own² + σ_ref² + σ_point²): σ_own and σ_ref the scale
       sigmas of the frame's and of the inlier's reference keyframe's depth (a depth image's
       `SENSOR_SCALE_SIGMA_REL`; a monocular depth's: the map's `scale_sigma_rel` once a source
       other than `monocular` measured it, else the monocular registration sigma, `README.md`),
       σ_point a per-point floor (`README.md`). An inlier beyond its bound is no inlier. When at
       least the registration minimum of inliers carry both depths and |median r| exceeds the
       median of their bounds, the whole fit is inconsistent and is no pose. A fit with fewer
       than the registration minimum of inliers, before this guard or after it, is no pose
       either. A monocular frame's own depth scale is not tested here: the floor check judges it (a
       frame beyond the monocular scale bound keeps its pose, `floor_not_judged`), nor is a depth
       image's on a map whose `scale_source` is not `depth` (§1, Later metres): r is then taken
       about its median (the depth's shape is tested, not its scale) and the median test does not
       apply. A locate query is not tested
       here, even one that sends a depth image: its depth tests whole pose hypotheses instead
       (api.md §6, Query depth).
    2. **Floor points.** With a map floor (`floor_z_m` from a camera height or the base state, §6;
       on a first update without one, none), a map point is a floor point when it lies within
       max(0.06 m, 3 × hypot(the floor's sigma, the point's height sigma)) of the floor as its
       reference keyframe's lifted depth places it. The point's height sigma is its depth's relative
       sigma (its scale sigma, as in guard 1, once a source other than `monocular` measured the
       scale, since an unmeasured scale places no floor, and a per-point noise: the per-point floor
       σ_point for monocular depth, the depth noise of `README.md` for a depth image) times that
       reference camera's height above the floor. A monocular reference whose floor check gave it
       its own depth scale (Floor check, above) has its points lifted at the map's scale k
       (registration keeps k), so its floor lies lower or higher by the ratio of the two scales: the
       floor height used for its points is moved by that ratio (z = c_z + (floor − c_z) × ratio, c_z
       its camera height, ratio the lifting scale over its own scale), and its point height sigma
       grows by it too. A pose's support for acceptance counts its off-floor inliers only: a fit
       whose off-floor inliers are fewer than the registration minimum is no pose. The fit is then
       made again on the off-floor correspondences alone (the floor points left out), and that fit,
       with the same guards, is the frame's candidate; when it has none the frame has no image pose.
       A translational twin picked over a fit by the depth confirmation (§1) is a candidate only
       when it passes both guards itself; it is not refitted. A map without a floor has no floor
       points, and this guard does not apply. The input status's `inlier_floor_share` (api.md §4) is
       the share of the committed image pose's inliers that are floor points (null without a points
       fit or without a map floor).
  * **Reference sigma.** An image pose is measured relative to its references, so their own error is
    part of its error in the map frame: a pose resting on a reference of σ 0.4 m does not claim
    0.02 m. A registered frame's committed and reported sigmas are hypot(σ_fused, σ_refs), position
    and rotation separately: σ_fused the fusion's (image and sent height), σ_refs the root of the
    inlier-weighted mean of its references' committed variances. This holds for the geometric
    engine's points fits, and for multi-view and standpoint placements. The composed sigmas are the
    committed ones: the frame's reported `sigma_*`, a later frame's reference sigma, the
    depth-consistency margin (§4), `low_confidence_share`. The frame's own sigmas (the image
    pose's calibrated ones and their fusion with the sent height) stay what weighs the frame against
    its own measurements: the fusion weights, the height gate and the floor check.
  * **Match graph.** A job's registration is order-independent and runs over the job's match
    graph. Where an order is still needed, frames are taken in **canonical name order**, the natural
    order of their names: a run of digits compares as a number and comes before any other character,
    and other characters compare by their code, so `f2` comes before `f10`. Names alike in this
    order (`f2`, `f02`) go by the codes of all their characters.
    1. An edge joins two frames of the job, or a new frame and a stored keyframe.
       Each edge needs at least the registration minimum of inliers: the implementation
       constant in `README.md` behind `few_features` (api.md §6). The 100-inlier
       measurable-pair threshold (§1) stays for the rotation check and the other pair
       limits.
    2. A frame is placed by its matches to stored keyframes and to frames of the job already
       registered. A points fit is a placement only with at least the acceptance minimum of inliers
       and the acceptance share of the frame's matches (constants in `README.md`). A candidate pose
       of a frame that carries depth images, against a reference that carries them (not a
       `floor_not_judged` one, whose depth is not used: above), is placed only if it passes the
       depth confirmation of §1 (Measurable pair); a candidate failing it is not a placement. A
       points fit is a candidate only once it passes the texture-aliasing guards (above). It is a
       placement only with **support**: one pair of the frame and a reference with at least the
       measurable-pair count of inliers (§1) agrees with it, or two pairs with different references
       do. Each pair is fitted alone, lifted by the depth image of the frame or of the reference; with
       depth images on both sides it passes the depth confirmation, and with none the fits lifted
       from either side agree within a constant in `README.md`. A pair agrees when the two poses
       differ by at most 3 × their combined sigmas. A rotation-only fit is a placement only against a
       reference with which the frame forms one standpoint group (§1), whose centre it takes. The
       geometric engine leaves a frame without a placement to the multi-view engine (item 7). When two
       distinct candidate poses of a frame against one reference both pass it (§1, Symmetric
       scenes), the pair is ambiguous and that reference alone places the frame in neither, unless
       the parallax separates them. Two that share the rotation but lie far apart (§1, Translational
       twins), and two whose rotations are at least 10° apart (§1, Symmetric scenes), are separated
       by their parallax first: the one whose predicted parallax matches the measured parallax of
       the pair's matches is placed, the second case only when that measured parallax is plausible
       for the pair (§1, Symmetric scenes). The pair is ambiguous only when the parallax cannot
       separate them or, for rotations at least 10° apart, is implausible.
    3. Registration repeats until no further frame can be placed: a frame that only another frame
       of the job ties to the map registers through it. What is left is `rejected`, reason
       `no_overlap`, whatever ties those frames to each other: on a first update every frame not
       tied to the one that fixes the map frame (§1), on a later one every group that shares
       nothing with the map.
    4. A removal (a pose duplicate, below; Depth consistency and Repair, §4) leaves registered
       only what is still tied to the map without the removed frame: on a first update, to the
       frame that then fixes the map frame (§1).
    5. **Pose duplicates.** After the registration fixed point, one pose-duplicate pass covers
       every frame registered in the job, in canonical name order; of a pair, the later-named
       frame is the duplicate (api.md §4). If a frame the pass rejects served as a reference for
       other frames or as scale evidence, the job's registration fixed point runs
       once more without it, so none of its effects remain:
       * that second run happens at most once per job; a duplicate found in it is rejected
         without a further run;
       * a frame rejected as a duplicate keeps its first `duplicate_of`, even if its partner
         ends differently in the second run.
    6. The outcome does not depend on the order of frames in the request. A dry run applies
       the same procedure and predicts the same statuses, except for monocular frames and frames
       the geometric engine leaves unplaced (item 7), which a job may place with the multi-view
       engine: it predicts them with geometric registration, so their statuses and poses, and the
       `rotation_pairs` they enter, can differ. Flag those predictions as uncertain
       (api.md §4): even the update's acceptance can change.
    7. **Engine order in a job.** Frames carrying depth images register with the geometric engine
       first, as a dry run does. The multi-view engine takes monocular frames and those the
       geometric engine leaves unplaced. `README.md` specifies the default engine. If a selected
       external engine is missing, fails verification or fails to answer after any retries,
       automatically use MapAnything for the remaining work, except on cancellation or shutdown. A
       rejected placement is an answer. Use the supplied camera calibration for lifting depth and
       checking poses throughout (api.md §4, `focal_warnings`).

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
  (`plain`, `blur`), the `too_close` scene distance, scale evidence (depth residuals, monocular
  depth) or the camera-height check. A detection is dropped when its share in the
  ignored region exceeds `IGNORED_DETECTION_MAX_SHARE` (`README.md`, 0.5): the share of its
  mask, or of its box when it has no mask. On every engine, a view where the object lies mostly
  in ignored pixels, by that same share, is not a view of it (§5, Ignored pixels).
  Every model (monocular depth, multi-view registration, detection, segmentation) gets the image unaltered
  on its ignored pixels, rectified only; their outputs on those pixels are dropped after
  inference, and so is any image-level comparison of them (thumbnails). The image is never
  filled or painted over before a model sees it. Only keypoint extraction may see them filled,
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
    evidence at its voxel, including for monocular depth. Within a contributing camera's
    full blind disc (at least one horizontal voxel in radius), retain that evidence and
    let surface votes compete by count. This fusion exception is independent of the
    requested `blind_disc`; §6 still governs free-by-rule cells and drops.
    Sensor noise or voxel rounding alone is no change. Where later and earlier views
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
  * `height_inconsistent`: the names of the frames the height gate (§2) excluded from content;
    empty when none;
  * `floor_inconsistent`: the names of the frames the floor check (§2) excluded from
    content, by the sent height against the frame's own floor (frames with a sensor depth image
    only; a monocular frame is rescaled or not judged, never listed here, though a frame not
    judged gives no content too); empty when none. A frame may be in both lists;
  * `rotation_pairs`: every measurable pair (§1) the final rotation check evaluated, on dry runs as
    on jobs, each `{a, b, inliers, overlap, measured_deg, committed_deg, difference_deg}`: the
    frame names in canonical order, the pair's epipolar inliers, its 8 × 8 overlap, the
    image-measured and the committed relative rotation angles, and the angle between those two
    rotations. Empty unless the check ran on at least one measurable pair; it shows which pairs
    drove `rotation_inconsistent`;
  * `depth_pairs`: every pair the depth-consistency limit (below) evaluated, on dry
    runs as on jobs, each `{a, b, agree_ratio_ab, agree_ratio_ba, fails}`: the frame names in
    canonical order; the share of points that agree among those that agree or contradict, in
    each direction (a's depth points mapped into b, then b's into a), null for a direction with
    fewer than the depth confirmation's minimum count of such points; and whether the pair
    failed the limit. Empty when the limit evaluated no pair (no sensor depth). On a
    `depth_inconsistent` rejection it shows which frames contradict each other, so a client can drop
    or retake them. It lists every pair of every round of the resolution (below; a
    pair evaluated in several rounds as last evaluated), the pairs of frames rejected
    `depth_inconsistent` included, and each row carries `outcome`: null for a pair that passes;
    `frame_rejected` (a frame of it was rejected `depth_inconsistent`, or no longer registered after
    a re-run), `keyframe_suspect` (it involves a keyframe this job marked suspect) or
    `update_rejected` (the hard limit rejected the update) for a failing pair; `applied: false`
    (optional) on the rows of a round that was not applied (below, Resolution step 6);
  * `suspect_keyframes`: one `{name, contradicted_by}` per stored keyframe the job
    marked suspect (below, Depth consistency), `contradicted_by` the frames that supported the
    mark, each `{name, agree_ratio_keyframe, agree_ratio_frame}`: the agreeing share of the
    keyframe's depth points seen by the frame and of the frame's seen by the keyframe (as
    `depth_pairs`' ratios, null below the minimum count), and `applied: false` (optional) for
    a mark decided by a round that was not applied (the update is then rejected). Empty when
    none; a dry run predicts it;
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
    `rotation_inconsistent`, when the committed relative rotations between overlapping neighbours
    disagree with their image-measured relative rotations by more than 3° in median over the pairs,
    or by more than 10° on any single pair.
    * Overlapping neighbours: pairs whose overlap (§1, Overlap) is at least 10 %.
    * Image-measured: each pair's own two-view relative rotation: the measurement is never seeded
      from, nor refined toward, the committed poses. It uses the pair's images, its depth images, of both frames or of the one that carries one,
      and the cycle-consistency rule (§1, Measurable pair), nothing else.
    * **Repair.** After depth resolution, unless it rejects the whole update,
      the geometric and multi-view engines together check all registered frames of the
      update, whatever engine placed them. A dry run predicts this with its geometric poses.
      A median over 3° rejects immediately.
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
         from the job's start, including depth resolution. Allow at most three such re-runs.
         Cumulative drops from steps 1–2 including the proposed round may not exceed half the
         sum of currently registered new frames and previous drops from those steps. If either
         limit would be exceeded, reject the update without applying that round.
      The final committed poses must still pass both angular limits and, after repair,
      connectivity. Any unresolved failure rejects the update with `rotation_inconsistent`.
      These checks do not verify translation. A multi-view placement may
      commit with correct rotation and a gross position error. Its reported position sigma
      estimates uncertainty; it does not bound the error.
  * **Depth consistency** (every update whose frames carry sensor depth images): two committed
    views must not contradict each other's depth images. A contradiction rejects the new
    frames that cause it (`rejected`, reason `depth_inconsistent`, api.md §4), or marks a
    stored keyframe suspect, and the rest of the update commits; the hard limit rejects the
    whole update, `failed_checks` holding `depth_inconsistent`, only where no consistent part
    of it remains (Resolution, below). A dry run predicts all of it, as it does the other
    limits.
    * The pairs: the update's registered frames with each other and with the
      stored keyframes, where both carry sensor depth images and the two can
      share a view under their committed poses (the test is in `README.md`). A stored keyframe
      marked suspect by an earlier update (below) is not paired.
    * Each view's depth points are mapped into the other under the pair's **committed**
      relative pose (§1, Depth agreement). A point is a contradiction only when the other view
      would see through it by more than the depth tolerance of the depth confirmation (a
      constant in `README.md`) plus three times the two frames' combined committed position
      sigma (with their references' sigma composed in, §2 Reference sigma).
    * A pair fails under the depth confirmation's minimum count and agreement threshold (§1,
      Measurable pair), in either direction: at least that minimum of points agree or contradict,
      and fewer than that threshold of them agree. The contradiction must also be supported: fewer
      than a clear share of them agree (a constant in `README.md`, below the agreement threshold),
      or at least a minimum number of points contradict (a constant in `README.md`). The depth
      tolerance and the committed poses are fixed: there is no pose search and no window lookup.
    * It uses the committed poses and the depth images only, never the pairs' image
      measurements, so it catches a sequence registered through a lattice pose, which agrees
      pair by pair but contradicts the frames it was never measured against.
    * Sensor depth only: a pair with a monocular frame is not tested, as its depth scale is
      estimated, not measured.
    * A scene that is symmetric as a whole, where the committed depths agree everywhere,
      remains the accepted degenerate case.
    * It applies to every engine.
    * **Resolution.** The pairs are evaluated at the job's registration fixed point
      (both engines' frames placed, before the job's fusion), in rounds; a pair that involves
      a keyframe marked suspect in this job (below) counts for no rejection. One round:
      1. The suspect test (below) runs on every stored keyframe.
      2. A failing pair of a new frame with a stored keyframe rejects that new frame. Only in a
         round with no such pair, every failing pair of two new frames rejects both: a
         lattice-registered sequence must not survive by discarding its only anchor.
      3. A new frame of any depth kind (a monocular one too, which is never paired) whose
         registration references (the keyframes its image pose rests on) are all frames
         rejected in this step or step 2 depends on them: it is rejected too, repeatedly until
         none is left.
      4. Each frame rejected in steps 2-3 is `rejected`, reason `depth_inconsistent`, naming in
         `depth_inconsistent_with` the frames it contradicts or depends on (api.md §4).
      5. When a round rejected a frame or changed a mark, the job's registration runs again
         from the job's start (as a pose-duplicate re-run does, §2 Match graph step 5), the
         rejected frames forced to their rejection and the keyframes marked suspect left out of
         the references, and the next round evaluates its result: removing frames can change
         the others' poses. A round that changes nothing ends the resolution.
      Every decision is a function of the set of pairs and of each frame's references, frames
      named in canonical order, so the outcome does not depend on the request's order. At most
      `DEPTH_RESOLVE_RUNS` re-runs (`README.md`) follow the first registration.
      6. A round whose decision would leave no consistent part (below: the share crossed, or a
         decision pending when the run limit is reached) is not applied: the update is rejected
         whole, and the report shows what that round decided, flagged `applied: false` on its
         `depth_pairs` rows (`outcome` `frame_rejected` or `keyframe_suspect`) and on its
         `suspect_keyframes` entries; the frames it would have rejected keep their status.
    * **Whole-update rejection.** No consistent part of the update remains, and the hard limit
      rejects it (`failed_checks` `depth_inconsistent`, nothing committed, every frame keeping
      its status as resolved), when:
      * the frames rejected `depth_inconsistent` (over all rounds, in step 2 for a
        contradiction and in step 3 as dependents, of any depth kind) are more than
        `DEPTH_REJECT_MAX_SHARE` (`README.md`: half) of the update's frames registered in its
        first registration, of any depth kind (one population, top and bottom): a sequence
        registered through a lattice pose is most of its update, the frames contradicting the
        first view and those registered through them, and what remains of it would be the
        lattice pose's own frames; or
      * the run limit is reached with a decision still pending (a contradiction remains), or a
        failing pair that involves no suspect keyframe remains on the committed poses at the
        job's end.
      A one-frame update whose frame fails is rejected whole: the empty set is its only
      consistent part. Frames rejected in an update that commits are not stored.
    * **Suspect stored keyframes.** A stored keyframe with a sensor depth image is marked **suspect**
      instead of rejecting the new frames that contradict it when at least
      `SUSPECT_MIN_FRAMES` (`README.md`: 3) of the update's frames each:
      * fail their pair with it;
      * are anchored in the stored map: one of their registration references is another stored
        keyframe (not suspect) whose pair with the frame agrees;
      * agree with a stored keyframe they were never measured against: another stored keyframe
        (not suspect) that is not among their registration references, whose pair with the
        frame agrees. A sequence registered through a lattice pose agrees with the references
        it was measured against and contradicts the frames it was not (above): this is the
        agreement it cannot give, so floating or lattice-registered frames cannot outvote a
        true keyframe;
      * fail no pair with any other stored keyframe that is not suspect;
      and no two of those frames fail their pair with each other. A pair *agrees* when it does
      not fail and at least the minimum count of points agree or contradict in one direction.
      Several stored keyframes may be marked in one round; a frame that fails pairs with two of
      them supports neither. A keyframe marked in an earlier round of the job whose test no
      longer holds is unmarked and is not marked again in that job, so the rounds end.
      * Its pairs in this job reject nothing (`quality.depth_pairs` `outcome`
        `keyframe_suspect`); the job reports it in `quality.suspect_keyframes` with the
        frames that contradicted it (api.md §4).
      * The mark is part of the job's commit. It is never removed by a later update, and the
        keyframe is never deleted.
      * From then on the keyframe is not paired by the depth-consistency limit, and it is no
        registration reference: not for new frames, the pose-duplicate pass, the multi-view engine's
        anchors, the standpoint joins and the rotation check's stored pairs (§1), nor locate
        (api.md §6).
      * Its pose, sigmas and content stay: its cloud points, grid evidence, heights, objects
        and detection votes. The new frames that contradicted it commit, and their newer
        content enters the fusion beside it under the usual rules (free space seen through,
        objects moved or struck, §5, §6). A retaken view is never a pose duplicate of a suspect
        keyframe.
  * Image-based pair limits, including rotation consistency, are measured on registered
    frames only, over measurable pairs (§1, Measurable pair). With no measurable pair these
    limits pass. Depth consistency still runs on its own pairs as defined above.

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
  its place without it than still show it there: at least two, or one with a depth image. These
  images may belong to different updates. An object that depth sees through (glass, `README.md`) is
  judged by its detection alone, and always needs two. An object that is only out of view, or
  hidden, keeps its state.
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
`polygon_m` and `area_m2`, and, on every new estimate, `sigma_height_m` and
`sigma_polygon_m`. A stored estimate that lacks these two is read without them: its uncertainty is unknown
and a discretisation floor cannot replace it. A surface `id` is a positive integer (§2, Ids). An
arm descends to and places on these heights.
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
  floor falls in the grid's voxels. Existing volumes stored without surface
  heights retain their voxel-centre approximation on reads. Rebuild from frames
  before extending such a volume for a new update.

  **Floor sigma.** `floor_sigma_m` is a robust standard deviation of the heights of
  the points under the robot at the floor's level (within a tolerance in `README.md`), for example
  1.4826 × the median absolute deviation, not a half-width of a histogram peak. The points are those
  of the registered frames, after the floor check (§2): a frame the check excluded, or did not judge
  (`floor_not_judged`), adds none.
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
  * `leaf`: deprecated, `leaves[0]` or null;
  * `kind`: `door` when a leaf (a door object) is found, so `leaves` is not empty; else
    `opening`. (`narrow` is a field, not a kind: see below.)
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
