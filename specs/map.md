# Map model

Part of the [high-level specification](../high_level_spec.md) (§5). Field names refer to
[api.schema.json](api.schema.json).

## 1. Anchored map frame (O1)

* **When the frame is fixed.** The map frame is fixed by the first committed update and never
  changes afterwards. No re-gauging.
* **With priors** (`metric` or `drifting` on at least one frame of the first update). This is
  the normal case: on a cold start every robot, camera-only included, sends its first frames with
  `metric` priors, with the start pose on the floor as origin. Frames after walking without
  odometry come as `drifting` or `none`.
  * the map frame is the priors' frame, always: whenever priors are sent, the rule without
    priors below never applies;
  * the priors must be gravity-aligned with z up;
  * the first update reports the angle between the priors' up axis and the gravity it
    estimates (`quality.prior_gravity_deg`);
  * if every prior-carrying frame of the first update is `rejected`, the update is rejected:
    job state `rejected`, `quality.failed_checks` holding `prior_frames_rejected`, no version
    committed and no map created. A frame `kept_at_prior` is not rejected. An engine that cannot
    tie kept frames to the priors' frame, on a first update where no prior-carrying frame
    registers, may reject the update the same way (`prior_frames_rejected`).
* **Two-view parallax.** The one parallax measure of this specification. For a pair of frames,
  it is the median, over their epipolar inliers, of the rotation-only residual divided by
  max(sin of the angle between the ray and the baseline, 0.3): the sine is floored at 0.3. It is
  measured in pixels of the image as sent. Below 1 px the pair is
  translation-unconstrained: one standpoint. Translation in front of a planar scene can read as
  a rotation: an accepted degenerate case, since priors are expected whenever odometry exists.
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
* **Without priors:**
  * the origin is the optical centre of the first registered frame, in canonical name order
    (§2, match graph);
  * +x is that camera's viewing direction projected onto the horizontal plane;
  * +z is up, estimated from gravity and the floor plane;
  * frames whose pairwise two-view parallax (above) is below 1 px, over measurable pairs
    (below), form one standpoint group,
    registered about a common centre. The group fixes only that centre: each frame keeps its
    own image-only rotation, which the group never overrides. The common centre is the
    overlapped stored keyframe with the most pair inliers (ties: the lowest keyframe id), or,
    when they overlap none, the mean of their image-only centres; its position sigma is their
    spread;
  * **Measurable pair.** A pair of frames is measurable only with at least 100 epipolar
    inliers and an overlap (§1, Overlap) of at least 10 %. For a frame's image-only pose against
    its references, both must hold with the same confirmed or registered reference. Otherwise
    it counts as no measurable pair. Standpoint grouping and image-based pair limits (§4)
    use this threshold. Depth consistency (§4) selects its pairs independently.
    * The epipolar inliers are those of a relative pose that the pair's own depth images
      confirm when both frames carry depth; repetitive or symmetric content can make the
      largest consensus a false geometry, and a pair with no confirmed pose counts as no
      measurable pair. This depth confirmation is the same test that registration applies to
      candidate poses on every engine but the older mapper (§2, Match graph), so a lattice pose
      can be neither measured nor registered. Its agreement threshold is a constant in
      `README.md`. It never uses the depth of a `floor_not_judged` keyframe (§2, the references
      bullet): against such a reference it is the case of a reference without depth.
    * **Depth agreement.** Points of one view's depth image are mapped into the other view under
      the candidate pose. A point is a contradiction only if the other view would see through
      it: it lies in front of the surface that view measures along that ray. A point behind
      that surface (occluded) is no contradiction. A point outside the other view's image or
      depth range counts neither way. The agreement is measured over the points that count.
      Locate applies the same test to each pose hypothesis of a frame that sends a depth image,
      against its references' sensor depth (api.md §6, Query depth, oms/2.17).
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
    * **Cycle consistency.** The cycle-consistency rule applies to every pair: a pair whose
      two-view rotation disagrees by more than 10° (a constant in `README.md`) with the chain
      of stronger measured pairs is not measurable. Where both frames carry depth it applies
      after the depth confirmation, because a scene can be symmetric for depth too. A chain composes the
      two-view rotations along a path of measurable pairs that each have strictly more inliers
      than the pair. The rule is independent of the joint solve (§4). It cannot catch a lattice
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
      * **Stored-to-stored pairs.** When the rule needs a chain for a pair that involves a
        stored keyframe, including a standpoint join of a new frame to stored keyframes, the job
        measures the stored-to-stored pairs that chain needs. Each is measured from the two
        stored keyframes' own images as a two-view fit, with the depth confirmation where both
        carry depth, under the same rules as any measured pair (this rule included, which ends
        because a chain uses only strictly stronger pairs). The measurement never uses the
        stored or committed poses, and the chain never falls back to committed rotations: a
        pair whose chain still cannot be measured is the degenerate case above. A measurement
        is cached per version and reused across jobs while both stored frames are unchanged.
        The seconds spent are reported as the job's `timings_s.stored_pairs` (api.md §4);
  * a rotation-only hypothesis takes the standpoint's position sigma, and the position test
    (api.md §4) uses it;
  * the committed relative rotations of overlapping neighbours must agree with their
    image-measured relative rotations: a hard limit (§4, `rotation_inconsistent`). With priors
    this limit does not apply; the prior-rotation correction below covers it;
  * sigmas stay honest: the containment targets (evaluation.md) apply.
* **Every engine.** These apply to every engine, the older mapper included: calibrated sigmas
  (their 3-D RMS meaning and containment calibration mean the same thing on every engine; the
  fixed-reference variance formula of §2 Reference sigma is the separate item exempted below),
  the `rotation_inconsistent` limit (§4), the robust drift estimate across versions (its fit,
  its support rule and drift-grown sigmas, not the one-view rule of oms/2.13), drift-grown sigmas
  for kept frames, object `state` and `moved_from_m` (§5, Movement and removal), acceptance of an
  update whose frames are all `kept_at_prior` (§4; on a map's first update, within the allowance
  of With priors above: such an engine rejects it with `prior_frames_rejected` alone, never with
  `hard_limit`: kept frames are content), and the too-close content exception (§2, What a frame
  contributes; on the older mapper for depth only).
  The older mapper is exempt from exactly these, all documented limits that `README.md`
  records: static-content exclusion, standpoint grouping, the match graph (§2) and the
  dry-run registration and drift refit (§4; status prediction limits in api.md §4),
  the texture-aliasing guards (§2, oms/2.13) and the one-view
  drift rule (Drift estimate below,
  No correction from one view, oms/2.13), the oms/2.18 fixed-reference Reference sigma
  composition (§2, Reference sigma: its frames are solved jointly in COLMAP bundle adjustment
  and stored frames re-estimated with them, so reference variances are neither fixed nor
  independent of its own pose errors and there is no fixed-reference prior share; its
  alignment term stays in its sigmas, which remain calibrated to containment and 3-D RMS),
  the unconstrained-translation omission of New-frame displacement below (on it a prior-less
  frame's committed pose is its aligned image-only pose, so the residual is 0 by construction
  and no parallax test is needed), body links (oms/2.15: it accepts them and uses none,
  api.md §4), Keyframe depth scale below (it fits its own scales, casts no motion-stereo
  scale votes and reports no `stereo_scale` in jobs or dry runs), the detections of the
  too-close exception (§2: its objects and their votes come
  from its own keyframes only), the support surfaces and relations of §5 (it estimates none:
  `surfaces[]` is empty and every `supported_by` and `inside_of` is null, which there means
  not estimated, never that nothing supports the object; this exemption covers surfaces and
  relations only, never §5 `state` or `moved_from_m`), the floor rules that reach into its own
  process (Its floor, below), and the parts of the sent-height rules (§2) that reach into its
  own solve, cloud and objects:
  * the height gate and the floor check withhold a frame from the grid's evidence only
    (occupancy, free space from its depth, `height_m`): its cloud and its objects, which that
    engine builds in its own process, still hold the frame. The frame is listed as §2 says
    (`quality.height_inconsistent`, `quality.floor_inconsistent`), and a monocular frame the
    check does not judge has `detail` `floor_not_judged` and is withheld from the grid's
    evidence likewise;
  * its poses carry no sent-height term (Sent height in registration): the height gate is
    evaluated on the committed pose;
  * a monocular frame gets no own depth scale from the floor check: that engine fits each
    keyframe's depth scale itself, and no `depth_scale` is reported.

  Its floor. That engine fits its objects in its own process, against its own floor and floor
  band: the lowest well-supported horizontal surface of the update's confidently placed
  keyframes, the band from the spread of their points. So its boxes may rest on a floor and a
  band other than the version's `floor_z_m` and `floor_sigma_m` (§5, Floor height). The
  version's `floor_z_m`, which its grid uses, is that engine's lowest well-supported surface
  on every map, with priors or without: the with-priors rule of §6 (the plane nearest z = 0
  under the robot, z = 0 within the band, never a surface seen past the support's edge) does
  not apply to it. z = 0 is taken only on a camera-height map, and a version whose engine
  finds no such surface records no floor. Floor across versions, the floor band and
  `floor_sigma_m` (§6) apply to it as to every engine.

  Its registrations come from its own internal solve and are not depth-gated (the depth
  confirmation of §1, Measurable pair, and §2, Match graph, step 2). MapAnything's placements
  are no points fit and are not tested by the guards.
* **Without priors, with a camera height** (`height_above_floor_m`): z = 0 is the floor plane,
  the same convention as with priors. The origin is straight below the first registered
  frame's optical centre; +z is up, gravity-aligned; +x is from the first camera, as above.
* **Re-estimating poses.** An update may re-estimate the poses of stored frames, for example in
  a rebuild after a loop closes. Its result is then aligned back to the previous version before
  commit, by a similarity transform fitted on the frames both versions hold. The update reports:
  * that transform's size as `quality.gauge_shift` (translation in m, rotation in deg, scale
    ratio);
  * the residuals of the anchors, which are the metric priors and the previous version's poses.
* **Never re-posing.** An engine that never re-estimates stored poses has no such transform.
  Its `quality.gauge_shift` is the movement of the stored keyframes: over the previous
  version's keyframes, the median translation (m) and rotation (deg) between their pose in the
  previous version and the pose that would be committed; `scale_ratio` 1. It is about 0 when
  no stored keyframe moved. Stored `kept_at_prior` keyframes are stored keyframes: their
  movement counts here and in `previous_residuals`, except the movement of their confirmation
  when a job re-registers them (§2), which is reported only in `quality.reregistered`, and
  (oms/2.18) the movement of a re-placement under a changed prior scale (Prior scale, below),
  reported only in `quality.replaced`. A re-placement keeps the map frame: it is no gauge
  change and no rebuild.
* **Residuals against the previous version.** `quality.previous_residuals` covers the earlier
  keyframes only: its `count` is at most the previous version's keyframe count. A stored
  keyframe that moves beyond tolerance shows in `previous_residuals.max_m` / `max_deg` and is
  gated by `max_residual_m` (§4).
* **New-frame displacement.** How far the service moves the update's new frames from what was
  sent is in `quality.max_displacement_m` and `max_displacement_deg` (§4), not in
  `gauge_shift`. A client setting `max_displacement_*` asks exactly that.
  * A frame with a prior: its committed pose against the prior as placed (oms/2.18: through
    the prior scale, Prior scale below, and a `drifting` prior through the drift estimate);
    the prior as sent when nothing places it otherwise.
  * A frame without a prior: its committed pose against its image-only pose (the pose its
    images alone give against the map). Such a frame whose image-only pose is unconstrained in
    translation (two-view parallax, above, below 1 px against every reference it registers to)
    counts only its rotation. The older mapper is exempt from this omission (Every engine,
    above): its prior-less committed pose is its aligned image-only pose, so the translation
    residual is 0 exactly and is reported as 0 without a parallax test.
  * Frames `kept_at_prior` or `rejected` are left out.
  * `prior_conflict` is unchanged (api.md §4).

  So the gates on `gauge_shift` and `max_residual_m` measure stored-map movement, and the gates
  on `max_displacement_m` / `max_displacement_deg` measure new-frame displacement. Prior
  corrections show in `prior_disagreement_deg` and `prior_residual_*` only.
* **Priors against images.** A prior is weighed by its sigmas against the relative pose the
  images give between overlapping frames. Where two frames overlap (§1, Overlap) by at least
  50 % and their image relative rotation disagrees with their priors' relative rotation by more
  than 3 × hypot(σ_rot,a, σ_rot,b) of the two frames' prior rotation sigmas (`metric` and
  `drifting` priors alike), the rotation is corrected from the images: the committed and the
  image-derived rotation are combined per axis by inverse variance, and the reported sigma
  never decreases. The prior weighs nothing only when a strict majority of the frame's tested
  pairs disagree beyond 3 σ of the priors and images combined; those pairs then give the
  rotation. `quality` always reports `prior_disagreement_deg`: the largest such disagreement
  over the update's frames, 0 when none.
* **Prior rotation sigma.** A prior's rotation is weighed by `sigma_rot_deg`, for all three
  axes. When the prior also gives `sigma_tilt_deg` (oms/2.4), pitch and roll are weighted by it
  and yaw by `sigma_rot_deg`: a robot knows pitch and roll from gravity whatever its yaw
  drift. This holds on every engine, wherever the prior's rotation is used: the conflict bound
  (api.md §4), the pose refinement, the drift estimate and the rotation check above. The
  reported `sigma_rot_deg` stays 3-D RMS (api.md §4).
* **Drift estimate.** The drift estimate that places `drifting` priors is robust. Here an
  **independent image-only pose** is a frame's own points-fit or rotation-only pose against the
  map's references, with its calibrated image-only sigmas before fusion with the prior and
  before Reference sigma composition (a rotation-only fit weighs its rotation only). It is
  never a pose copied from a prior or composed only through a linked edge: the origin placed at
  its prior, a component seed placed at its prior and a linked-only pose have none for drift
  (Body links below states when an independent points fit still enters). Priors of another
  `odometry_epoch` than the estimate's give nothing (Odometry epochs below). The map gauge is
  fixed by With priors above and the committed poses, never by putting a prior-placed frame
  into this fit with minimum sigmas. Its rules:
  * The fit's candidate pool is the job's current-epoch `drifting`-prior frames that are
    `registered` with an independent image-only pose (image-confirmed by their fit, not placed
    at a prior), together with every non-`registered` frame that can support it below. Each
    observation is weighed by its calibrated image sigma against the prior as sent by the
    prior's own sigma, so a correction the priors' sigmas do not allow is not made.
  * A frame whose residual against a trial estimate exceeds 3 × sqrt(σ_prior² + σ_hyp²)
    (σ_prior the prior's drift-grown sigma under that estimate, σ_hyp the image-only calibrated
    sigma; position untested for a rotation-only fit; pitch and roll by Prior rotation sigma) is
    not an inlier of that trial's refined fit. Such a residual outlier stays in the fit's
    candidate pool (and so in every trial evaluated over that pool) and, if it can support, in
    n: it is excluded from one fit's inlier set, not erased from later trial evaluations (a
    frame the one-view rule below holds is the separate case named there). Statuses and details
    follow api.md §4 Choosing a status.
  * **Can support.** A frame can support a first estimate or a change only when all of these
    hold: its `drifting` prior is of the estimate's current epoch; its outcome is `registered`,
    `rejected` with `reason` `prior_conflict`, or `kept_at_prior` with `reason` `no_overlap` and
    `detail` `conflict_unsupported`; it is not kept for `plain`, `blur`, `few_features` or
    `too_close` and its `detail` is not `loose_image_pose`; its image-only pose is an independent
    one as defined above; and that pose, per frame and across all its references, has at least
    100 inliers against confirmed keyframes and an 8 × 8 overlap of at least 10 % with at least
    one of them, even if it conflicts under the current estimate. Only such a frame can support,
    and then it can support **whatever its final status among those three outcomes**. A frame
    kept for a failed check or `too_close` — even one with `detail` `conflict_unsupported` and a
    pose meeting the numeric counts — and a loose image pose **cannot support**: a failed check
    or looseness failure is evidence against the image pose itself, whereas a prior conflict is
    evidence against the prior. Such frames are not in this fit's candidate pool and not in n.
  * A first estimate, when the map has none yet, and a change of the estimate between versions
    larger than 3 × its own sigma, both need the same robust support: min(3, n) supporting
    inliers and at least 50 % of n, where n counts every `drifting`-prior frame of the job that
    can support it, whatever its final status among the three outcomes above (plus the
    agreeing earlier held views that No correction from one view below adds to n). Every such
    job frame is in the candidate pool; for job frames, the supporting inliers counted are the
    n job frames among that fit's inliers (never an `absent` count of poses missing from the
    fit), and the agreeing earlier held views add to the supporting count as stated below. One
    strong frame alone is never enough.
  * **Across reruns, older mapper included.** When registration is re-run without frames set
    aside (prior conflicts or other exclusions), every set-aside frame that can support keeps
    its last measured image-only pose and calibrated image sigma in the rerun's candidate pool
    and in n, once per job frame in canonical name order. On the older mapper this is the
    frame's aligned image-only pose in the map frame, its calibrated image sigma and its
    inlier/overlap measurements from the attempt that measured it, kept before that attempt's
    mapper placement or internal frame record is discarded. Such a retained pose can be a fit inlier and count among
    the supporting inliers; adding a bare `absent` number to n while withholding its pose from
    the fit is non-conforming. Conversely, a `too_close` or failed-check frame set aside after
    registration is not counted in n at all. Using a set-aside frame's pose in the drift fit
    never changes its final status or content rules, or registers it into the map.
  * A refused change keeps the previous estimate, and each candidate-pool frame left out by it
    is rejected with `prior_conflict` (when its image-only pose meets the measurable-pair
    threshold; otherwise `kept_at_prior` with `reason` `no_overlap`, `detail`
    `conflict_unsupported`), subject to api.md §4 Choosing a status.
  * A refused first estimate leaves the drift at the identity: priors are used as sent, with
    their sigmas. Only candidate-pool frames that conflict with their priors under the identity
    are rejected with `prior_conflict`; other frames keep their normal status (a failed-check,
    `too_close` or loose frame's status, reason and detail are always Choosing a status's);
  * **No correction from one view** (oms/2.13). A frame's image-only pose may move its
    `drifting` prior's position by more than the prior's own position sigma (as sent) away from
    the prior as placed by the estimate in force only when at least `DRIFT_AGREE_MIN` (`README.md`, 3) independent views agree on that
    correction. Repeated texture aliases where a camera is, so only the position is tested: a
    rotation the images measure (a robot's yaw off its odometry by more than its sigma) is the
    conflict bound's and the fit's, as before, and a rotation-only pose (its centre the prior's)
    is never held. The move is the image-only pose's position residual against the prior as placed, weighed
    as registration fuses the two (the image's share σ_placed² / (σ_placed² + σ_image²),
    σ_placed the drift-grown sigma): an image pose looser than its prior moves it little. The
    views are the job's fit candidate-pool frames with an image-only pose (above) and the
    frames held by this rule in earlier jobs (kept with the map, at most `DRIFT_PENDING_MAX` of them, the
    newest). A view agrees when the estimate referenced at that frame (its image-only pose at
    its prior as sent, the odometry scale in force) predicts the view's image-only pose within
    3 × hypot(σ_image of both, the drift-grown rate of this section over their priors'
    distance), position and rotation separately. Views count as independent when their priors
    lie at least `DRIFT_INDEPENDENT_M` apart or look at least `DRIFT_INDEPENDENT_DEG` apart
    (`README.md`); the frame itself counts as one. One view suffices when its image-only pose
    rests on at least the measurable-pair count (100) of off-floor inliers (§2, Texture-aliasing
    guards) and its matches hold no rival: the lifted matches it leaves unexplained give no
    second fit with at least 0.25 of its inliers (and the registration minimum) farther than
    0.10 m or 5° from it (locate's rival distances, api.md §6). A frame whose correction does not reach
    that agreement is **held**: it is left out of this fit pass's candidate pool and treated as
    a prior conflict (rejected `prior_conflict` when its image-only pose meets the
    measurable-pair threshold, else `kept_at_prior` with `reason` `no_overlap`, `detail`
    `conflict_unsupported`), its view kept for later jobs in the one-view pool above; the estimate
    in force places its prior. A held view whose correction later reaches the agreement is
    consumed (dropped from the kept views); the kept views that agreed count as supporting
    frames (and among the n) of the robust support below, so a robot sending one frame per job is
    not refused for being alone.
    `quality.drift_correction` reports whether the rule held a frame (`held`) and the views
    that agreed (`agreeing_frames`, §4);
  * after a change is accepted, the job's frames are re-tested under the new estimate;
  * **Drift-grown sigma.** A frame placed through the drift estimate has the root sum of
    squares of its prior's sigma and the drift estimate's own sigma at that pose. The drift
    estimate's sigma includes its extrapolation away from the frames that supported it: it
    grows with the distance from the frame's prior position to the nearest supporting frame's
    prior position, at the rate recorded in `README.md`, and is never only the fit residual at
    those frames. Travel since the client's last fix is the client's part: `drifting` priors
    already carry sigmas grown with travel. This holds on every engine.
  * **Supporting frames.** The supporting frames are the inliers of the fit that produced the
    current drift estimate, plus every `drifting`-prior frame that images confirmed under that
    same estimate, the job's own registered and image-confirmed `drifting` frames that were not
    fit inliers included. Here "images confirmed" and "image-confirmed" exclude every frame
    placed at its prior without an independent image-only pose (the origin or a component seed
    placed at its prior, and a linked-only pose): such a prior-placed pose is in no fit's
    candidate pool and never a fit inlier, gives no odometry-scale or reference-pose
    confirmation input, is no source of the estimate's reference pose and is no supporting
    frame (a linked frame's independent points fit, where Body links allows one, counts by that
    fit only). The inliers of a fit that this job changes support at once, because they define
    the estimate. The job's other confirmed `drifting` frames, the non-inliers, join the
    support only from the commit of the version that registered them, never within the job that
    registered them, so no frame loosens its own bound; this holds on every engine, also when
    the job's drift change was refused. The fit's outliers never join the support. The set has
    no count bound, and resets to the new fit's inliers whenever the estimate changes. The
    no-count-bound rule applies only to the supporting frames: odometry-scale evidence stays
    capped by a constant recorded in `README.md`.
* **Prior scale** (oms/2.18). A robot's odometry may count its travel with a scale error (a
  wheel radius a few per cent off): every prior it sends, `metric` and `drifting` alike, then
  carries that error, growing with the distance travelled from where the odometry started. The
  map keeps **one prior scale** *s* for its priors, map metres per metre of the priors' travel,
  shared by both trusts, as it keeps one drift estimate: a map's priors come from one client
  and its odometry. It is estimated, applied and reported as follows; it holds on every engine
  but the older mapper, which applies none (`quality.prior_scale.applied` false).
  * **Evidence.** A frame registered by a points fit (not a rotation-only, linked or other
    engine's placement) gives one baseline per reference that holds at least the registration
    minimum of its inliers and carries a sensor depth image and a prior of the same trust and
    odometry epoch as the frame's: the distance between the two priors as sent, and the
    distance between the reference's committed centre and the frame's centre fitted on that
    reference's own points alone (a pose on several references mixes their placements, which
    priors pulled). The image baseline is the
    reference depth image's metres, which the priors did not set. A monocular reference gives none: its
    keyframe's own depth scale spreads about k by up to 2 × (Keyframe depth scale, below), more
    than the error to be measured. Baselines whose prior distance is shorter than
    `SCALE_EVIDENCE_MIN_M` (`README.md`, 0.1 m) tell nothing and are left out. A baseline is
    recorded only when its frame's job keeps it registered, the newest `MAX_EVIDENCE`
    (`README.md`, 500) kept with the map.
  * **Estimate.** With r = ln(image baseline / prior baseline) per baseline, the baselines
    agree that lie within 3 × max(1.4826 × MAD(r), `PRIOR_SCALE_NOISE_REL`) of the median of
    r (`README.md`). An estimate exists only when at least `PRIOR_SCALE_MIN` (`README.md`, 5)
    baselines agree, more than half of them, from at least `DRIFT_AGREE_MIN` (3) frames, and the priors of the map's image-confirmed
    keyframes span at least `PRIOR_SCALE_SPAN_M` (`README.md`, 0.5 m) in one trust: never from
    one sample, never from one place. Its value is the least-squares ratio of the agreeing
    image baselines on their prior baselines (long baselines weigh most), its relative sigma
    their 1.4826 × MAD in r over the root of their count, floored at
    `PRIOR_SCALE_NOISE_REL` over the same root.
  * **Applied.** The estimate is significant when |ln s| exceeds 2 × hypot(its sigma, a depth
    image's own scale sigma, `SENSOR_SCALE_SIGMA_REL` in `README.md`). The scale in force is
    the significant estimate, else 1; it changes only when it would move by more than 2 × the
    estimate's sigma in ln scale, so small fluctuations of the evidence never move the map.
    When the scale stops being applied, the drift estimate's odometry scale returns to its own
    evidence's fit (the least squares of its map on odometry baselines), 1
    without evidence; keyframes placed through it re-place back accordingly (Re-placement).
    It is decided at each job's end, once the job's statuses are final (after the
    pose-duplicate pass), never within a job: every frame of a job is placed with the scale in
    force at its start, so the outcome does not depend on frame order, and a job's own
    baselines take effect from its commit on, as supporting frames do (Drift estimate).
  * **The prior as placed.** Under a scale *s* in force, a `metric` prior as placed is the
    prior with its horizontal position (x, y) scaled by *s* about the origin's prior centre;
    its height, rotation and sigmas stay as sent. The map frame stays the priors' frame, fixed
    by the first update and never re-gauged: its origin and axes do not move, only distances
    from the origin do. A `drifting` prior is placed through the drift estimate, whose odometry
    scale is *s* while a scale is in force (`quality.drift_correction.odo_scale`): its own
    odometry-scale evidence is then not used. Without a drift estimate (the identity) a
    `drifting` prior is placed as a `metric` one. The prior as placed is what every use of the
    prior takes: the conflict bound and looseness tests, the fusion, the drift estimate's
    supporting frames, a kept frame's pose, `prior_residual_*` (api.md §4) and
    `max_displacement_*`.
  * **Trust.** A `metric` prior keeps its trust under a scale in force: its sigmas weigh it,
    its frame is the map's, and it is never demoted to `drifting`. Only the scale source
    changes (Scale, item 1). A prior that the images still contradict beyond its placed bound
    is a prior conflict.
  * **Re-placement.** When the scale in force changes, a keyframe whose committed position
    rests on its prior moves with its prior as placed: its correction is Δ = a × λ × (*s* −
    *s*₀) + (1 − a) × Δ_ref, where *s*₀ is the scale its prior was placed with, λ the prior's
    lever (the offset that the scale multiplies: a `metric` prior's horizontal offset from the
    origin's prior centre, a `drifting` prior's odometry offset from the drift estimate's
    reference, turned into the map frame), a the prior's share of the committed position (its
    weight in the fusion, 1 / σ_prior² over 1 / σ_prior² + 1 / σ_image²: 1 for a frame kept or
    seeded at its prior, 0 without a prior) and Δ_ref the correction of its main reference (a
    stored or linked frame's partner), 0 without one. It is the first-order response of each
    committed fusion to its prior's change, every image constraint kept: a frame registered on
    a moved keyframe moves with it as far as its image weighed. Positions only: the scale turns
    nothing. The corrections are computed once per change, in the order of the references,
    deterministically; one below `REPLACE_MIN_M` (`README.md`, 0.01 m) is not applied, and a
    keyframe left in place passes Δ_ref = 0 to the keyframes that rest on it. The
    drift estimate's reference moves with the keyframe that defines it, and the cloud is fused
    again from the keyframes at their new poses. Versions are immutable: the re-placement is
    part of the version the job commits. The job lists every moved keyframe, stored or its own,
    in `quality.replaced` (§4); a stored keyframe's movement is excluded from
    `previous_residuals` and `gauge_shift`. A job's own frames report their re-placed poses
    with their residuals against their priors as placed under the new scale. A keyframe stored
    before oms/2.18 carries no placement record: it never moves, and its reference corrections
    end there.
  * **Report.** `quality.prior_scale` (§4).
* **Odometry epochs** (oms/2.18). A client may re-anchor its odometry (a reset, a
  relocalisation): its priors then jump, and odometry differences across the jump mean
  nothing. A prior's `odometry_epoch` (api.md §3, default 0) names the odometry it comes from.
  * A job whose `drifting` priors name a newer epoch than the drift estimate's restarts the
    estimate: the identity of the newest epoch (priors as sent, with their sigmas), its
    odometry scale the prior scale in force (else 1), no support, no odometry-scale evidence,
    no held views; the job's fit may then make a first estimate under the usual support rule.
    A map's first job starts its estimate in that job's newest epoch: no restart is reported.
  * **Stale epochs.** A `drifting` prior of another epoch than the estimate's is placed as sent,
    with its sigmas, and gives no drift evidence: it is never a fit observation, a reference,
    a supporting frame, one of the n frames that can support an estimate, a view of the one-view
    rule, nor a hit or non-hit of the unsignalled test below.
  * No baseline straddles two epochs: the prior scale's baselines, the drift estimate's
    odometry-scale evidence (restarted with it) and the keyframe depth scale's prior pairs take
    two priors of one epoch only. The prior scale itself is pooled over epochs: each baseline
    is a ratio within one epoch, and the error it measures is the odometry's way of counting
    travel, which a re-anchor does not change. A `metric` prior is scaled only in the origin
    prior's epoch (the scale's pivot is where that odometry started); in another epoch it is
    placed as sent.
  * **Unsignalled re-anchor.** Under a drift estimate, when at least `DRIFT_MIN_SUPPORT` (3)
    of a job's frames that can support an estimate (Drift estimate), and more than half of
    them, have points-fit image poses within the conflict bound of their priors as sent and
    beyond it of their priors as placed, the odometry was re-anchored without a signal: the
    estimate restarts as for a new epoch (its epoch number unchanged; its odometry scale the
    prior scale in force, else 1) instead of fitting a change, and the job is registered again
    under it.
  * `quality.drift_correction.restarted` reports `signalled` or `detected` (§4).
* **Static image content.** Features whose image position stays within 2 px across at least 3
  frames of a job whose relative rotation exceeds 5° are excluded from matching. A job without
  such rotation keeps all its features.
* **Scale.** The scale comes from the first available of:
  1. `metric` priors (`scale_source: priors`), while no prior scale is applied (Prior scale,
     above, oms/2.18): once one is, the priors did not give the map's scale, the images
     corrected it, and the source is the next available one;
  2. depth images (`depth`);
  3. body-link baselines (`baseline`, oms/2.15): the link-measured scales (Keyframe depth
     scale, below: a measurement whose agreeing pairs are all body-link pairs) of the map's
     image-confirmed monocular keyframes are one vote for the map's monocular depth scale k (raw
     monocular depth to map metres) once at least `LINK_SCALE_MIN` (`README.md`, 3) of them
     agree, more than half by the rule of its Combined bullet: their inverse-variance mean in ln
     scale, its sigma the larger of their weighted spread over the root of their count and the
     median of their sigmas (a mount's calibration error is common to every baseline of the
     camera). The vote is pooled with camera heights (item 4) by inverse variance, never an
     override: k is the weighted mean in ln scale of the two, its `scale_sigma_rel` one over the
     root of their summed weights. The scale source is `baseline` exactly when the link vote
     qualifies and either no camera height qualifies (item 4) or the link vote's weight exceeds
     the camera heights'; otherwise, with camera heights, it is `camera_height`. Link-measured
     scales never change the scale of a map whose scale comes from `metric` priors or depth
     images (items 1 and 2): they then enter neither k nor the source, from the moment the map's
     scale becomes theirs, also within a job (every estimate of k tests it anew);
  4. camera heights above the floor, per frame or per camera (`camera_height`). A frame the
     floor check did not judge (`floor_not_judged`) gives no such evidence from its own depth
     or floor plane (§2, Floor check);
  5. monocular depth (`monocular`).

  **The order of k's evidence** (the monocular depth scale, oms/2.15): camera heights pooled with
  the link vote (item 3; the link vote alone without camera heights), then the baselines of
  `metric` priors once they span `PRIOR_SPAN_M`, then those of `drifting` priors (the
  odometry's, within its drift; reported as `priors`), then the monocular model's metres. Body
  links outrank `drifting` priors: their baselines are metric, not the odometry's.

  `scale_sigma_rel` is estimated from the residuals of that source, from image-confirmed frames
  only (§2), and never from the depth of a `floor_not_judged` keyframe, whether as the frame's
  own evidence or as a reference's for a later frame (§2). For `camera_height`, it never falls
  below the median of the sent heights' relative sigmas over the frames that anchor it, since
  residuals cannot reveal an error common to them all. For `monocular` (oms/2.12), it is
  a constant measured against truth and recorded in `README.md` with its evidence, one sigma of the
  scale's natural logarithm, that never shrinks with the number of frames, since a scene's frames
  share the model's error; the monocular scale bound of the floor check is a separate constant. A version committed before oms/2.12
  with a `monocular` scale reads with that constant too, in every response.
  It is one sigma: the relative error of any horizontal distance, in every
  direction, stays within 3 × `scale_sigma_rel`. A later update may refine the scale:
  `quality.scale_ratio_vs_prev` reports the change.
* **Keyframe depth scale** (oms/2.14). A monocular keyframe's own depth scale (raw depth to map
  metres) spreads about the map's k by up to 2 × either way, most where the floor check is least
  reliable. It is measured by motion stereo against neighbour keyframes whose relative
  translation is known independently of the images and of any keyframe's depth:
  * **When.** At the end of every job, once its statuses are final, for every image-confirmed
    monocular keyframe with a `metric` or `drifting` prior, or (oms/2.15) with a body link path to
    a possible neighbour (Body links, below), that the job added or re-registered,
    and for every stored one with any such job keyframe within the order gap of it (below,
    whether or not that keyframe then qualifies as a pair), measured again over all its
    neighbours (a measurement that no longer holds is cleared). The
    measurement uses the two priors as sent, the keyframes' features and the measured keyframe's
    own raw depth only, never a committed pose, so it cannot measure back the scale a pose was
    lifted with, and a job's outcome does not depend on its frames' order.
  * **Neighbours.** The other image-confirmed keyframes of its camera with a prior of the same
    trust, at most `KEYFRAME_PAIR_MAX_GAP` (`README.md`, 4) positions apart in the map's order of
    addition of that camera's keyframes (every keyframe of the camera counts, kept or confirmed) (the odometry's error between two priors grows with the travel
    between them, which that order bounds and their distance does not), whose priors' optical
    axes lie at most `KEYFRAME_PAIR_MAX_DEG` (60°) apart. The relative pose is the two priors' as
    sent; a `drifting` pair's translation is taken in map metres (times the drift estimate's
    odometry scale, §4 `drift_correction.odo_scale`), and since oms/2.18 a `metric` pair's
    times the prior scale in force (Prior scale, above). Its translation sigma σ_t is, for a
    `drifting` pair, hypot(hypot(`DRIFT_POS_REL`, σ_odo) × |t|, `KEYFRAME_BASELINE_SIGMA_MIN_M`
    (0.03 m), sqrt(|σ_a² − σ_b²|)): the drift both priors share since the client's last fix
    cancels; the odometry's error over the move (the drift-grown rate of this section) and its
    scale's error σ_odo remain (0 while there is no drift estimate at all: the priors' frame is
    then the map's; once there is one, `DRIFT_POS_REL` with fewer than 3 odometry-scale
    baselines; else
    their robust spread in ln ratio over the root of their count), a walking robot's short-move
    noise is the floor, and a change of the sent sigmas between the two (a client fix between
    them, or travel the client grew them with) is part of the error. For a `metric` pair it is
    the root sum of squares of the two position sigmas (independent fixes). Its rotation sigma is
    the root sum of squares of the two rotation sigmas. A pair takes part only when σ_t / |t| is
    at most `KEYFRAME_BASELINE_REL_MAX` (0.20); at most `KEYFRAME_SCALE_PAIRS` (4) of them, the
    nearest in viewing direction first.
    **Body-link pairs** (oms/2.15). A keyframe of the same camera joined to the measured one by a
    body link path (Body links, below; both mounts fresh) is a neighbour whatever the trust of
    the two priors, or without priors: its relative pose, σ_t and rotation sigma are the path's,
    and the two priors' difference is not used for that pair. The order gap is the path's length
    (at most `LINK_PATH_MAX`, 4 links), the 60° limit applies to the angle between the optical
    axes given by the path's relative camera rotation R (`acos(R[2,2])`, zero-based indices),
    and the pair takes part when σ_t / |t| is at most `KEYFRAME_BASELINE_REL_MAX`, as above.
    Body-link pairs are chosen before prior pairs among the `KEYFRAME_SCALE_PAIRS`.
  * **Each pair** is the motion stereo of frame analysis (api.md §7, oms/2.11): matches, the
    relative rotation and translation direction refined on the images with the priors' relative
    pose as the prior (its length kept), triangulation with per-point σ(ln z); it qualifies with
    at least `BASELINE_MIN_POINTS` points below `BASELINE_POINT_SIGMA_MAX` and a refined rotation
    consistent with the priors'. The keyframe's raw depth fitted to its points gives the pair's
    scale, with σ = hypot(σ_t / |t|, the fit's standard error, its spread).
  * **Combined.** Pairs whose scale lies beyond `KEYFRAME_SCALE_RANGE` (⅓ to 3 × k: beyond any
    monocular frame's spread) are false pairs and dropped. Of the rest, those within 3 of their
    own sigmas of the pairs' lower weighted median in ln scale (inverse-variance weights) agree; more than half must agree (two
    pairs: both), else the pairs contradict each other and there is no measurement. The scale is
    the agreeing pairs' inverse-variance mean in ln scale; its sigma the larger of the smallest
    pair sigma among the agreeing pairs and their weighted spread in ln scale, never less than
    the best agreeing pair's (the pairs share the keyframe's depth and the odometry's scale). It is **confident** when that sigma lies below
    the monocular scale bound of the floor check (§2).
  * **What it decides.** A confident measured scale decides the floor check of a job keyframe
    that the check did not judge about k (§2, Floor check): it is judged about the measured scale
    instead. A floor-check scale takes precedence, including one accepted this way. When
    the floor check is inapplicable and the height gate has not failed, use the confident
    measurement in place of k for that job keyframe's cloud points, grid evidence and
    objects together. Use its `sigma_rel` for this content's scale uncertainty; retain
    map-scale uncertainty wherever required. No exclusion is lifted by this fallback.
    Only when this fallback scale s differs from k beyond the monocular scale bound
    (|ln(s/k)| > 0.30), restrict content to locally supported cells. Divide the depth grid
    into 40 columns and max(1, round(40 × height / width)) rows. The nearest triangulated
    point of the agreeing pairs to a cell's centre must be within 5 % of the grid width
    and its own scale must be strictly closer to s than to k in ln scale. Other cells give
    no cloud points, grid evidence, object sightings or evidence of absence.
    When the fallback does not qualify, retain the existing scale or exclusion. Persist
    the applied fallback factor, sigma and excluded cells separately from later
    remeasurements: only adding or re-registering the frame selects them, for the new version.
    This substitution affects neither registration nor locate: the keyframe's depth lifts
    later frames' points fits at k (§2), never at its measured scale. Applying it gives no
    vote for k and changes neither `scale_source` nor `scale_sigma_rel`. Independently
    (oms/2.15), a measurement whose agreeing pairs are all body-link pairs (a
    **link-measured scale**) is a vote for k (Scale, above, item 3: pooled with camera heights,
    never on a map whose scale comes from `metric` priors or depth images): its baselines
    depend neither on k nor on the drift estimate. A measurement with a prior pair among its
    agreeing pairs stays no evidence.
  * **Persistence and report.** The scale, its sigma and its neighbours are kept with the
    keyframe in the mapper's store; a keyframe stored before oms/2.14 has none. A job's input
    status reports it as `stereo_scale` (api.md §4), a dry run as its frame's predicted
    `stereo_scale`; `link_neighbours` names the body-link pairs.
* **Body links** (oms/2.15). A frame's `body` (api.md §4, Body links) holds the camera's mount on
  the robot's body at the exposure (`T_body_cam`, its own or its camera's `body_mount`) and,
  optionally, the body's motion since an earlier frame (`motion`, `T_from_body`). A link joins
  the frame to its `from` frame.
  * **Mounts.** A mount's sigmas are the sent ones (or its source's defaults) raised to its
    source's floor; it is fresh or stale by its stamps (api.md §4, Timestamps). The motion's
    sigmas are raised to the floors of their sources the same way (api.md §4, Units, sigmas
    and sources). A motion with source `none` (the body did not move: a head pan or tilt with
    the body still) has a tilt default of 0.1°; its baseline is the change of the mount alone,
    the two mounts taken as independent readings unless they are the same reading (baseline
    about 0; Camera relative pose, below).
  * **Kept frames** (oms/2.15). Whatever the path that keeps it (a failed check, the distance
    limit, no image pose, a loose or unsupported image pose, kept before the job's origin, a
    drift outlier), a frame that ends `kept_at_prior` with a usable link to a
    confirmed `from` frame (both mounts fresh, not `inconsistent`) is kept at the linked pose (the
    `from` keyframe's pose composed with the link, refined on the images when they matched), with
    its composed sigmas (the `from` keyframe's and the link's, root sum of squares), in place of
    its prior as placed; its prior residuals are 0 against that pose, and its `body_link` is
    `used`. A `from` frame must be confirmed: a link is never chained from a kept frame, so
    errors do not compound. Otherwise its pose is its prior as placed.
  * **Paths.** Links form trees: each frame has at most one `from`. Two frames of the same
    camera joined through at most `LINK_PATH_MAX` (`README.md`, 4) links have a path, through
    frames of the job and stored frames with a body record, whatever their status, stale mounts
    included (a body's motion does not depend on its mount); a link walked from its frame to its
    `from` is inverted. The path's body motion T_bodyA_bodyB composes the links' `T_from_body`.
    Its sigmas propagate linearly: yaw variances add, tilt variances add, and the translation's
    variance is the links' own plus, for each link, its yaw and tilt sigmas acting on the
    translation of the rest of the path (the lever of that rotation). A path reads body records
    only, never a pose, so it depends neither on registration nor on frame order.
  * **Camera relative pose.** For a path between frames A and B, both mounts fresh, T_camA_camB =
    T_body_camA⁻¹ · T_bodyA_bodyB · T_body_camB. Its translation sigma is σ_t² = Σ_links (σ_pos²
    + σ_yaw² · |z × l|² + σ_tilt² · (|x × l|² + |y × l|²)) + σ_mount² + (|t| · σ_rot,A)², angles
    in radians: per link of the path its own sigmas, x, y, z the axes of that link's child body
    and l the lever from the child body's origin (where its rotation error pivots) to camera B's
    centre, all in body A (for one link: l is camera B's lever arm, |z × l| the length r_B of its
    horizontal part, and the tilt term the two tilt axes' lever lengths); σ_mount the mounts'
    position error on the baseline, 2 sin(ψ / 2) ·
    σ_pos,mount when the two mounts are the same reading (both the camera's `body_mount`, or equal
    within 1 mm and 0.1° with the same source: their common error cancels but for the turn ψ),
    else hypot(σ_pos,A, σ_pos,B); σ_rot,A mount A's rotation sigma, which turns the baseline as
    camera A sees it. Its rotation sigma is hypot(σ_yaw, √2 · σ_tilt, the mounts' rotation term:
    2 sin(ψ / 2) · σ_rot,mount for the same reading, else hypot(σ_rot,A, σ_rot,B)), the yaw and
    tilt variances summed over the path's links. `README.md` records the implementation's exact
    Jacobians. A `none` motion between two frames whose mounts are the same reading (a head that
    did not move either) has a baseline of about 0 and a σ_mount of about 0: no usable pair.
  * **One relative pose per pair.** Where two frames have a path, the path is their relative
    pose wherever the mapper takes a relative pose from data other than images: the keyframe
    depth scale's baseline (above) and the linked edge (§2, Match graph). The two priors'
    difference is then not used for that pair as well: the priors and the links usually share
    the client's odometry, and counting both would count it twice. The priors keep every
    absolute use: placing a frame (its prior as placed), seeding a component, the conflict bound
    and the looseness tests, the drift estimate.
  * **Drift estimate.** A pose placed through a linked edge is not an image-only pose: its
    position is its partner's plus the link. It is no fit point, no supporting frame and no
    agreeing view of the drift estimate (Drift estimate, No correction from one view, above):
    counting it would count its partner twice. Its own image-only points fit, when that fit is a
    placement (§2, Match graph), enters as before.
  * **Persistence.** The body record (mount, stamps, `standing`, motion) is kept with the frame
    in the mapper's store, as its prior is, also for a frame that ends the job `kept_at_prior`.
    Within its job every frame of the request has its record, a frame the checks reject
    (`duplicate` name aside, `unusable_image` or any other check) and one of the other engine
    included: a frame linking `from` it in the same job has `from_unconfirmed`, and paths
    compose through it. A frame the job rejects is not stored, so a later job's frame linking
    `from` it has `from_unknown` (api.md §4). A revert
    restores the records with the frames. A frame stored before oms/2.15 has none
    (`from_no_mount`).

## 2. Versions (O2)

* **Versions.** Every commit creates version *n + 1*: integers from 1, never reused, immutable
  once written. A version holds:
  * the frames and their poses, each pose marked `provisional` (registered, not yet fused;
    only once `O3` itself is claimed, §3),
    `fused`, or `kept_at_prior` (the prior, unconfirmed by the images);
  * the cloud and its free-space fusion;
  * **What a frame contributes.** Occupancy, heights (the `height_m` layer and object
    heights), the cloud, object records and all scale evidence (depth, camera height) come only
    from image-confirmed frames, with these rules for the other frames:
    * **Kept frames.** A `kept_at_prior` frame counts only for free-by-rule cells (§6: its
      camera stand and near blind disc) until a later job's images confirm it
      (Re-registration, below); from then on it counts normally.
    * **Conflicting prior.** A `kept_at_prior` frame whose images show a conflict with its
      prior beyond the conflict bound (api.md §4, Choosing a status; `detail`
      `conflict_unsupported`) counts for nothing until a later job's images confirm it: no
      detections, no depth (no cloud points, no occupancy, no `height_m`, no free space from
      its depth), no objects, and no free-by-rule cells either (no camera stand, no near blind
      disc, so no `floor_observed` 2 from it). The prior is exactly what is in doubt: content
      never enters the map at a pose the images contradict. This holds whatever the frame's
      `reason`: `no_overlap`, or a failed check (`plain`, `blur`, `few_features`, `too_close`)
      that won the reason. A conflict is evaluated only when an image-only pose exists for the
      frame: nothing is withheld on this ground from a frame the images give no pose (on one
      kept for placement failure `detail` is `no_image_pose`; on one kept for a failed check
      `detail` is then null).
    * **Too close** (every engine; on the older mapper for depth only). A frame that is
      `kept_at_prior` only because it is `too_close`, has a `metric` prior and shows neither
      conflict nor looseness (`detail` null; on a failed check `no_image_pose` is never set)
      still contributes at its prior pose: its detections, to object
      records and `detection_votes`; its depth points, to the cloud, occupancy and heights. On
      the older mapper engine its depth reaches occupancy and heights only: not the cloud,
      which is that engine's own fused cloud, and its detections reach neither object records
      nor `detection_votes`, which that engine builds from its own keyframes (§5,
      `detection_votes`). Depth points count only from a depth image, inside its
      valid range (`README.md`). Without a depth image, its detections and `detection_votes`
      still count at the prior pose, placed like any monocular detection. It never contributes
      scale evidence. A `too_close` frame with a `drifting` prior, a frame kept for any other
      failed check, and a frame with `detail` `conflict_unsupported` or `loose_image_pose` have
      no such exception (a `loose_image_pose` frame still has free-by-rule cells as a kept
      frame above, nothing more).
    * **Content withheld, pose trusted.** A registered or provisional frame whose content is
      withheld still counts for free-by-rule cells, and its pose counts like any registered
      frame's for everything that uses poses. These are a sensor-depth frame excluded by the
      floor check or the height gate, and a monocular frame the floor check did not judge
      (`floor_not_judged`); what each withholds is stated with its rule, below.
  * **Height gate.** When frames carry `height_above_floor_m` and `height_sigma_m`, a frame
    whose committed camera height disagrees with it by more than
    3 × sqrt(height_sigma² + σ_z²) (σ_z = `sigma_pos_m` / √3, its committed position sigma
    being 3-D RMS) contributes
    nothing to occupancy, heights or objects. Its registration status is unchanged (its pose
    is trusted: What a frame contributes, above), and
    `quality.height_inconsistent` lists it by name. The gate is evaluated on the frame's
    image-only pose, before the height term of the registration below, so that it still
    measures a disagreement; where the frame has no such term, on the committed pose. On the
    older mapper the gate covers occupancy and heights only (§1, Every engine).
  * **Sent height in registration** (oms/2.4). When a frame sends `height_above_floor_m` with
    `height_sigma_m` and the map has a floor (§6: `floor_z_m` from priors or a camera height,
    the base version's, or on a first update the floor those define), the height is a
    z measurement in the pose refinement: the camera's z is the floor + the height, weighted by
    hypot(`height_sigma_m`, the floor's own sigma). The floor is z = 0 when priors fixed the map
    frame, unless the observed plane nearest it lies beyond max(0.06 m, 3 × `floor_sigma_m`)
    (§6); else it is `floor_z_m`. Under the z = 0 convention the floor's own sigma is 0, so only
    `height_sigma_m` counts. With `floor_z_m` (the observed plane beyond the band, or no priors
    fixing the frame) it is `floor_sigma_m`, and when that plane is measured on monocular depth
    it also carries `scale_sigma_rel` × the height (root sum of squares). The
    `scale_sigma_rel` term never applies to the z = 0 convention. The term adds to the frame's
    image evidence and its prior, and its effect shows in the committed pose and sigmas, which
    stay calibrated (api.md §4). The older mapper has no such term (§1, Every engine).
  * **Floor check** (oms/2.4). A frame with a sent `height_above_floor_m` whose own depth,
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
      `quality.floor_inconsistent`. Its content is excluded all the same (oms/2.5): no cloud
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
    * **About a measured scale** (oms/2.14). A frame the check did not judge about k whose own
      depth scale was confidently measured by motion stereo at its job's end (§1, Keyframe
      depth scale) is judged about that measured scale instead: when its own scale k · H / h_f
      lies within the monocular scale bound of the measured scale, the out-of-bound scale is
      real, not a bad floor plane, and the frame is judged: it gets its own scale (`depth_scale`)
      and its content (cloud points, grid evidence, objects) at that scale, and no `detail`
      `floor_not_judged`; its `stereo_scale.judged` is true. Two independent measurements, the
      sent camera height over its floor and the triangulation over the odometry's baseline,
      agree; its content's scale sigma is its floor-check scale's (the sent height's relative
      sigma), the same as any judged frame's. When they disagree it stays not judged. Its
      registration role does not change: its depth keeps lifting later frames' points fits at k
      for their pose only, and gives no alignment, depth confirmation or scale evidence (the
      references bullet below), locate takes its features without its depth (api.md §6), and it
      is no camera-height evidence (it was withheld from k at
      registration, before the measurement). Nor does it register later frames with a floor
      ratio (its floor-check scale is its content's only): the texture-aliasing guards classify
      its lifted points as an unjudged keyframe's. The verdict is its job's: a stored keyframe
      measured again in a later job keeps the content verdict it was committed with, also when
      that later measurement fails and is cleared: it then keeps `stereo_judged` and its content
      without a measured scale, which a client never sees in `inputs[]` (only the job that
      judged it reported `stereo_scale`); its committed `depth_scale` stays its floor-check
      scale.

    A frame excluded by the floor check (sensor depth) is listed in `quality.floor_inconsistent`,
    by name. A monocular frame is never listed: one whose own scale was applied reports that
    scale as `depth_scale` in its input status. A frame without a measurable floor plane,
    without a sent height, or without a map floor is not checked; a monocular keyframe
    then uses the content rule in §1, Keyframe depth scale. Excluded frames are still
    registered: their status, pose and sigmas are unchanged, and only their content is
    withheld. The check comes before the floor estimate (§6), which is made from the kept
    frames only. On the older mapper the check withholds grid evidence only and gives no own
    depth scale (§1, Every engine).
  * Only image-confirmed keyframes are registration references for new
    frames; `kept_at_prior` frames of earlier versions are not, nor are frames that end the job
    kept. Within a job, a job frame counts as an edge once it is registered (match graph,
    below). A keyframe marked suspect by the depth-consistency limit (oms/2.16, §4) is no
    reference either, from the round of the job that marks it on: not for new frames,
    re-registration, the pose-duplicate pass, a body link's `from` frame, the multi-view engine's
    anchors, the standpoint joins or the rotation check's stored pairs (§1, §4). Its pose and
    content stay (§4).
  * **A `floor_not_judged` keyframe as a reference** (oms/2.6). An image-confirmed keyframe whose
    `detail` is `floor_not_judged` (its own depth scale lay beyond the monocular scale bound,
    above) stays a registration reference for image matching and pose. Its pose is trusted, its
    depth is the out-of-bound part. That depth (oms/2.13), at the map's scale k as any
    monocular keyframe's, lifts the matches of a later frame's points fit (its pose only: the
    texture-aliasing guards and the reference depth scale of the refinement bound what a wrong
    scale can do). It gives nothing else:
    * no alignment of a frame registered against it (its lifted points are no alignment residual);
    * no depth confirmation (§1, Measurable pair; step 2 of the match graph below) of a
      candidate pose against it;
    * no scale evidence for any later frame: not the alignment residual, not camera-height
      evidence, not the monocular depth scale k (§1, Scale).

    A frame whose only references that carry depth are `floor_not_judged` ones gets no depth
    confirmation and no scale evidence from those references, and the update's scale source is
    chosen from the evidence that remains (§1, Scale). Locate uses such a keyframe's features
    without its depth (api.md §6).
  * **Thin rotation-only fits** (oms/2.19). A rotation-only fit (its centre the prior's) of a
    frame with a `metric` prior that lies more than `ROTATION_PRIOR_K` (`README.md`, 2) times the
    prior's rotation sigma from the prior, and whose depth confirmation (§1, Measurable pair)
    agreed on fewer than `ROTATION_CONFIRM_MIN` (`README.md`) points in one of its directions,
    fails a looseness test (api.md §4): the frame is `kept_at_prior`, `detail`
    `loose_image_pose`, and is no registration reference. A fit without a depth confirmation
    (no depth image on either side) is unchanged.
  * **Texture-aliasing guards** (oms/2.13). Repeated texture (floor planks, tiles, carpet, a
    wood-grain panel) matches a frame to the wrong place with hundreds of inliers. Two guards
    apply to every points fit (PnP) of a frame against the map's lifted points, on every engine
    but the older mapper (§1, Every engine): the registration of a new frame, its retries, the
    candidate poses near its prior, and re-registration (below); a rotation-only fit (its centre
    is the prior's) is exempt. A pose that a guard leaves without a fit is no image pose: the
    frame takes its usual fallback (with a prior `kept_at_prior`, `no_overlap`, `detail`
    `no_image_pose`; without, `rejected` `no_overlap`).
    1. **Depth consistency.** When the frame has its own depth (a depth image; else its
       monocular depth at the map's scale k: every update keyframe has one; a stored keyframe
       placed again, its stored depth, which never confirms it), each inlier is
       compared with the depth the fitted pose predicts for its map point: r = ln(own /
       predicted). Its bound is 3 × sqrt(σ_own² + σ_ref² + σ_point²): σ_own and σ_ref the scale
       sigmas of the frame's and of the inlier's reference keyframe's depth (a depth image's
       `SENSOR_SCALE_SIGMA_REL`; a monocular depth's: the map's `scale_sigma_rel` once a source
       other than `monocular` measured it, else the monocular registration sigma, `README.md`),
       σ_point a per-point floor (`README.md`). An inlier beyond its bound is no inlier. When at
       least the registration minimum of inliers carry both depths and |median r| exceeds the
       median of their bounds, the whole fit is inconsistent and is no pose. A fit with fewer
       than the registration minimum of inliers after its refinement is no pose either, before
       any guard. A monocular frame's
       own depth scale is not tested here: the floor check judges it (a frame beyond the
       monocular scale bound keeps its pose, `floor_not_judged`), so for monocular depth r is
       taken about its median (the depth's shape is tested, not its scale) and the median test
       does not apply. A fit left below the registration minimum is no pose either. A locate query is not tested here,
       even one that sends a depth image (oms/2.17): its depth tests whole pose hypotheses
       instead (api.md §6, Query depth).
    2. **Floor points.** With a map floor (`floor_z_m` from priors, a camera height or the base
       version, §6; on a first update without one, none), a map point is a floor point when it
       lies within max(0.06 m, 3 × hypot(the floor's sigma, the point's height sigma)) of the
       floor as its reference keyframe's lifted depth places it. The point's height sigma is
       its depth's relative sigma (its scale sigma, as in guard 1, once a source other than
       `monocular` measured the scale, since an unmeasured scale places no floor, and a per-point noise: the
       per-point floor σ_point for monocular depth, the depth noise of `README.md` for a depth
       image) times that reference camera's height above the floor. A monocular reference
       whose floor check gave it its own depth scale (map.md §2, Floor check) has its points
       lifted at the map's scale k (registration keeps k), so its floor lies lower or higher
       by the ratio of the two scales: the floor height used for its points is moved by that
       ratio (z = c_z + (floor − c_z) × ratio, c_z its camera height, ratio the lifting scale
       over its own scale), and its point height sigma grows by it too. A pose's
       support for acceptance counts its off-floor inliers only: a fit whose off-floor inliers
       are fewer than the registration minimum is not a pose by itself, unless it only
       confirms the frame's prior: its position within min(the prior's position sigma as
       placed, 3 × its own calibrated image-only position sigma) of the prior as placed (a
       floor matched where the prior already puts the camera, within the images' own noise:
       a robot's own start look, its camera low over the floor). A floor fit may refine a
       pose, never relocate it; its rotation is the conflict bound's. Otherwise the fit is made
       again on the off-floor correspondences alone (the floor points left out), and that fit,
       with the same guards, is the frame's candidate; when it has none the frame has no image
       pose, unless the frame has a prior: the fit is then made once more on the correspondences
       consistent with the prior as placed (those reprojecting at it within 3 × its sigmas'
       reach), where a floor fit stands only by confirming the prior (above). Repeated texture
       elsewhere (the start spot's floor matched from the lap) may outvote the frame's own
       surroundings in the first fit; it cannot outvote them there. A candidate pose near the prior (api.md §4, Choosing a status) is refitted the same
       way. A translational twin picked over a fit by the depth confirmation (§1) is a
       candidate only when it passes both guards itself; it is not refitted. A map without a
       floor has no floor points, and this guard does not apply.
    The input status's `inlier_floor_share` (api.md §4) is the share of the committed image
    pose's inliers that are floor points (null without a points fit or without a map floor).
  * **Reference sigma** (oms/2.18; prior-first engine, older mapper exempt by §1 Every engine).
    This fixed-reference composition applies on the prior-first engine to its points-fit,
    multi-view, linked and standpoint placements as stated below. The older mapper does not
    apply it: its frames are solved jointly in COLMAP bundle adjustment with stored frames
    re-estimated alongside them, it has no fixed reference set with independent committed
    variances and no fixed-reference prior share `a` for the frame, and its sigmas already
    carry its alignment term and the calibration required by §1 and `update.sigma_containment`.
    On the prior-first engine, an image pose is measured relative to its references, so
    their own error is part of its error in the map frame: a pose resting on a reference of
    σ 0.4 m does not claim 0.02 m. A registered frame's committed and reported sigmas are
    hypot(σ_fused, (1 − a) × σ_refs), position and rotation separately: σ_fused the fusion's
    (image, prior and sent height), σ_refs the root of the inlier-weighted mean of its
    references' committed variances, a the prior's share of the fused pose (Prior scale,
    Re-placement, in §1; 0 without a prior). A pose whose references all lie in a seeded
    component takes the seed floor instead (Match graph, step 2), which composes the same
    error; a linked pose composes its partner's already (§1, Body links). The composed sigmas
    are the committed ones: the frame's reported `sigma_*`, a later frame's reference sigma, the
    depth-consistency margin (§4), `low_confidence_share`. The frame's own sigmas (the image
    pose's calibrated ones and their fusion with the prior) stay what weighs the frame against
    its own measurements: the prior checks and looseness tests, the fusion weights, the drift
    estimate, the height gate and the floor check.
  * **Re-registration.** A stored `kept_at_prior` frame is eligible when a new registered frame of
    the job covers at least 10 % of its image (the overlap of §1, with the kept frame as the
    reference) and matches it with at least the registration minimum of inliers (the `README.md`
    constant, currently 15). The service then re-runs that stored frame's registration against the
    confirmed map. A frame kept for a failed check is eligible too. It is confirmed by its images
    only, never by depth, and only when its fitted pose passes the prior checks (api.md §4);
    otherwise it stays `kept_at_prior` and is not listed in `quality.reregistered`. If its images
    confirm it, its pose leaves `kept_at_prior` in that version (it becomes a registered pose,
    `provisional` then `fused` with `O3`, directly `fused` with a single commit), and from
    then on it counts normally: it feeds occupancy,
    heights, the cloud, objects and free-by-rule cells (a frame kept with `detail`
    `conflict_unsupported`, whatever its reason, counted for none of them until then). The job lists each such frame in `quality.reregistered` (§4); the movement of that
    confirmation is excluded from `previous_residuals` and `gauge_shift`. A dry run predicts
    `reregistered` with the same test, without committing; the prediction is approximate. An engine
    that cannot re-register (the older mapper) reports `reregistered` as an empty list; this is
    allowed. Re-registration never rejects or merges keyframes, even within the duplicate limits.
    Nothing re-registers a frame outside a job: there is no automatic background refinement;
  * **Match graph.** A job's registration is order-independent and runs over the job's match
    graph:
    1. An edge joins two frames of the job, or a new frame and a confirmed stored keyframe.
       Each edge needs at least the registration minimum of inliers: the implementation
       constant in `README.md` (currently 15) behind `few_features` (api.md §6). An edge counts
       only if the frame's fitted pose then passes the prior checks (step 3). The 100-inlier
       measurable-pair threshold (§1) stays for the rotation check and the other pair
       limits.
       **Linked edge** (oms/2.15). Two frames joined by a body link (§1, Body links: the frame
       and its `from` frame, both mounts fresh, the `from` frame in the job or a confirmed
       stored keyframe; a `from` frame that is a stored `kept_at_prior` frame, or a job frame
       that ends unregistered, gives none: `from_unconfirmed`) are also joined by an edge when they share at least the registration
       minimum of epipolar inliers. Their relative pose is the motion stereo refinement of
       api.md §7 on those matches with the link's camera relative pose as the prior and its
       translation length kept: the images measure the relative rotation and the translation
       direction, the link the metric offset. The edge holds only when the refined rotation lies
       within 3 × hypot(the link's rotation sigma, the refinement's) of the link's; otherwise
       the link is `inconsistent` (api.md §4) and gives no edge, so a false match set that the
       body's own yaw contradicts places nothing. A linked edge needs no depth (no points fit, no
       lifted depth, no monocular scale), so the texture-aliasing guards and the depth
       confirmation do not apply to it; it is exempt as a rotation-only fit is. It is an image
       edge: its frames are image-confirmed through it. Only the link itself is an edge, not a
       longer path.
    2. Each connected component of new frames registers as a whole. Relative poses come from
       the images. The component is placed by its matches to confirmed keyframes, by the
       priors of all its frames together, or both. On every engine but the older mapper (§1,
       Every engine), a candidate pose of a frame that carries depth images, against a
       reference that carries them (not a `floor_not_judged` one, whose depth is not used:
       above), is placed only if it passes the depth confirmation of §1
       (Measurable pair); a candidate failing it is not a placement. A points fit is a
       candidate only once it passes the texture-aliasing guards (above, oms/2.13). When two distinct candidate
       poses of a frame against one reference both pass it (§1, Symmetric scenes), the pair is
       ambiguous and that reference alone places the frame in neither, unless the parallax
       separates them. Two that share the rotation but lie far apart (§1, Translational
       twins), and two whose rotations are at least 10° apart (§1, Symmetric scenes), are
       separated by their parallax first: the one whose predicted parallax matches the measured
       parallax of the pair's matches is placed, the second case only when that measured
       parallax is plausible for the pair (§1, Symmetric scenes). The pair is ambiguous only
       when the parallax cannot separate them or, for rotations at least 10° apart, is
       implausible; a prior sent for the frame still decides first, within 3 × its position
       sigma. A component that reaches
       no confirmed keyframe is seeded at one frame's prior. Its frames' reported sigmas cover
       the seed prior's sigma combined with each frame's fusion, and are never tighter than the
       seed prior's. This floor applies to every frame whose placement depends on the component,
       whatever the engine or pass (multi-view registration, a retry, re-registration), until the
       component links to a confirmed keyframe.
       **A linked pose** (oms/2.15): a frame with a linked edge to a placed frame has a candidate
       pose there, the partner's pose composed with the edge's relative pose. Its sigmas are
       relative to the partner, as an image pose's are to its references: the link's σ_t and the
       refinement's rotation sigma, floored as an image pose's; they are its hypothesis sigmas in
       the prior checks and its weight against the prior. Without a prior it reports them with
       the partner's own composed in (root sum of squares). A points fit of the frame farther from that linked pose than 3 ×
       sqrt(σ_fit² + σ_linked²), position or rotation, is not a placement, and neither is a
       rotation-only fit: two measurements, the body's own motion and the images' relative
       rotation, agree against one fit lifted at a monocular scale (a camera turning in place on a
       reference whose depth scale is off slides along its view). A points fit within that bound
       stands, the linked edge having confirmed it: without a prior it is registered whatever
       the no-prior minimums of inliers and inlier share; with a prior, when the prior checks
       would find it loose or in a conflict below the measurable-pair threshold
       (`conflict_unsupported`), the linked pose takes its place in those checks, as for a fit
       outside the bound. Multi-view placements are not tested against
       a linked pose (documented limit, as for the guards: they are no points fit).
    3. The prior checks (`prior_conflict` with the combined bound, and the looseness tests)
       apply frame by frame to the component's fitted poses, a linked pose with its own sigmas
       (above) as the frame's hypothesis. They give each frame its status as api.md §4
       (Choosing a status) defines. The rest of the component stays registered if it is still
       connected and placed without a frame they remove. Removals iterate to a fixed point,
       re-checking connectivity after each removal, and the final statuses do not depend on
       the order in which frames are removed.
    4. A frame is kept with `no_overlap` only if its component cannot be placed at all. A lone
       frame, with no edge at the registration minimum, cannot be placed: with a prior it is
       `kept_at_prior`, reason `no_overlap`, `detail` `no_image_pose`.
    5. `kept_at_prior` frames of earlier versions are not references, and a job frame counts
       as an edge only once it is registered. An earlier kept frame that qualifies goes through
       re-registration (above), so the same job can confirm it.
    6. **Pose duplicates.** After the registration fixed point, one pose-duplicate pass covers
       every frame registered in the job, in canonical name order; of a pair, the later-named
       frame is the duplicate (api.md §4). A stored kept keyframe re-registered in this job
       counts as a frame of this job for the pass, not as a stored confirmed keyframe. If a
       frame the pass rejects served as a reference for other frames, as the drift reference,
       as scale evidence, or for a re-registration, the job's registration fixed point runs
       once more without it, so none of its effects remain:
       * that second run happens at most once per job; a duplicate found in it is rejected
         without a further run;
       * a frame rejected as a duplicate keeps its first `duplicate_of`, even if its partner
         ends differently in the second run;
       * if the later member of the pair is a stored kept keyframe that the job re-registered,
         its re-registration is undone (it stays kept as stored) and the second run skips
         it.
    7. The outcome does not depend on the order of frames in the request. Where any order is
       still needed (the origin frame, the seed frame, the pose-duplicate pass), frames are
       taken in canonical name order. A dry run applies the same procedure and predicts the
       same statuses, except for monocular frames and frames the geometric engine leaves
       unplaced (item 8), which a job may place with the multi-view engine: it predicts
       them with geometric registration, so their statuses and poses, and the
       `rotation_pairs` they enter, can differ. Flag those predictions as uncertain
       (api.md §4): even the update's acceptance can change.
    8. **Engine order in a job.** Of frames without priors, those carrying depth images
       register with the geometric engine first, as a dry run does. The multi-view engine
       takes monocular frames and those the geometric engine leaves unplaced. `README.md`
       specifies the default engine. If a selected external engine is missing, fails
       verification or fails to answer after any retries, automatically use MapAnything
       for the remaining work, except on cancellation or shutdown. A rejected placement
       is an answer. Use the supplied camera calibration for lifting depth and checking
       poses throughout (api.md §4, `focal_warnings`).

       Calibrate position and rotation noise floors for the engine that supplied the pose.
       Separate unposed and posed calls and single-anchor cases: a single anchor gives no
       rotation residual. To lower a floor, measure 3-D RMS position and angular errors
       against ground truth in the call's reference frame on representative real and
       rendered captures, including turns and all accepted outliers. Use at least the larger
       of the real and rendered RMS values for each quantity. Keep the existing conservative
       floors where evidence is missing. Record samples, measurements and floors in `README.md`.
       Retain alignment, scale, seed and reference uncertainty and verify `update.sigma_containment`
       (evaluation.md) on held-out captures for that engine;
  * the objects;
  * the grid inputs;
  * the scale;
  * the label vocabulary (§5);
  * each keyframe's colour image, as stored (oms/2.20): the frame image read answers it
    (api.md §10). The image of a rejected frame is not kept;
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
* **Reads.**
  * A read without `?version=` answers from the latest committed version at the moment the
    request arrives.
  * Each answer comes from one version and names it in `map_version`, even while later
    versions are committed.
  * A version that is no longer kept answers `version_gone`.
* **Revert.** `revert {to_version}` commits a new version whose content equals `to_version`.
  History stays linear and readers never see a version change in place.
  * It does not roll back the map's camera registry: a camera id, once defined, stays known
    with its values, and camera ids are never freed. The map summary's `cameras` lists the
    registry as of that version's commit, so a revert version lists every camera defined so
    far, including those defined after `to_version`.
  * Object ids and surface ids are unique across the map's whole version history and never
    reused, even after a revert: an object or surface created later never takes an id held in a
    version that was reverted away. When a revert's target has no stored mapper map, the map
    records an id high-water mark for objects and surfaces, and the next mapper map numbers from
    it, so ids never repeat. `first_seen_version` and `last_seen_version` are version numbers of
    that history.
  * It reuses the target's derived reads (grid, cloud, locate index) instead of re-deriving
    them, so `revert.latency` (evaluation.md) holds.
* **Retention (`--keep-versions`).** The service keeps at least the last *N* versions of each
  map (default 20, recorded in `README.md`). Older ones are deleted, except a held one.
  * **Holds.** A job holds its base version, the version its registration ran against. A read
    holds the version it answers from, a dry run or a locate with `version` included, until it
    ends. A held version does not count toward *N*: a held version older than the newest *N* is
    kept in addition. It is deleted at the first commit after its last hold ends.
  * **Sharing.** Kept versions share the parts a version does not change: the mapper's map and
    the derived reads (grid, cloud, locate index). A version costs only what changed.

## 3. Update jobs (O3)

The two phases, provisional poses and commit, `fusing` state and intermediate commits,
and cancellation during phase 2 apply only once `O3` itself is claimed (high_level_spec.md
§12). With `O3-jobs`, `registering` includes fusion and a successful job commits once,
at the end. The order and later-observation rules apply to every engine in either case.

An update request is validated synchronously and refused at once if it is invalid. Otherwise it
becomes a job with a `job_id`. A job goes through these states:

| State | Meaning |
| --- | --- |
| `queued` | Waiting for the map's earlier jobs. |
| `registering` | Phase 1: registers every new frame against the version current when the phase starts, and computes the quality report. If the gate (§4) passes, it commits a version with the new frames at provisional poses, and the new frames are readable from then on. |
| `fusing` | Phase 2: fuses depth into the cloud and the free space, then updates the objects, refined poses and the scale. While it lasts longer than the interval in `README.md` (default 10 s), it commits an intermediate version (`kind: fusing`) at that interval, so the grid and objects grow during fusion. It commits the final version. |
| `committed` | Done. `result_version` is the final version. |
| `rejected` | The gate failed, or every prior-carrying frame of a map's first update was rejected (§1). No version was committed, and `quality` states why. |
| `cancelled` | Cancelled by `DELETE /api/jobs/{id}`, see below. |
| `failed` | Ended by an error. Whatever was committed stays as is; `error` says what happened. |

* **Cancel.**
  * A job cancelled before its registration commits (while `queued` or `registering`) commits
    nothing. A job that commits one version (`O3-jobs`, high_level_spec.md §12) has no other
    case.
  * A job cancelled during fusion keeps its provisional version as the map's latest. The
    frames stay provisional, and the next job fuses them.
* **Progress.** Each job reports `progress` (0–1) and `eta_s` for its current phase.
* **What ends a job.** A client disconnect never cancels a job. Only a cancel or a stop of the
  service ends it. A job still running when the service stops is `failed` on restart.
* **Order of addition.** A later job wins over an earlier one, and within one job a later frame
  wins over an earlier one, in request order. Capture timestamps are not used. An engine may
  register frames in any internal order, but the committed result equals request-order
  semantics: a later observation wins (C13).
* **What a later observation does.**
  * A later observation of a surface or object replaces the earlier one where it shows a change:
    an object seen gone is `struck` (§5), the surface behind it is refilled from the latest view,
    and samples and occupancy/free-space evidence that the later view contradicts (sees through
    as free space, or measures a different surface or obstacle position) are removed, carved or
    outvoted by the latest view under fusion's rules. A change means disagreement beyond the
    fusion's depth/agreement tolerance: on the prior-first engine it accounts for depth and pose
    sigmas and the effect of `scale_sigma_rel` on the depth difference; on the older mapper it
    is that fusion's fixed agreement margin and its strong-vote multiple, recorded in `README.md`
    — never a per-pair composition of the keyframes' sigmas. A common map scale cancels in a same-scale
    visibility comparison; only differential scale uncertainty widens the tolerance.
    On the prior-first engine a new surface beyond that tolerance clears earlier free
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
  * An object id or surface id persists for the lifetime of the map and is never reused, not
    even after a revert (§2).
* **Split updates.** Mapping one sequence in one job, or split across several in the same order,
  gives the same objects within the evaluator's targets: the objects of each split run are
  judged against the one-job run's (`objects.centre_error` and `objects.label_agreement`,
  after the similarity the evaluator fits on the shared keyframes' centres, so the shared
  keyframes' poses may differ only by what that alignment absorbs), and each run's own
  stored-keyframe movement stays within `frame.shift` between its consecutive versions. There
  is no separate cross-run pose metric.

## 4. Quality report and gate (O9)

* **The quality report.** Every job that completes registration and every successful dry run
  reports `quality`. This includes a gate rejection even when input checks left no frame for
  the engine. If the job fails or is cancelled before a registration result is available,
  `quality` is null.
  * `scale_ratio_vs_prev` and `gauge_shift` (§1). `scale_ratio_vs_prev` is null on a map's
    first update only. In every later report it is a number, on every engine, whatever the
    job's state: a job that changes no scale reports 1, as its dry run does;
  * `max_displacement_m` and `max_displacement_deg`: the largest translation and rotation, over
    the update's new frames, between the committed pose and the prior as placed (frames with a
    prior) or the image-only pose (frames without), as §1 (New-frame displacement) defines;
    null when there is no such frame. A frame without a prior that is unconstrained in
    translation contributes to `max_displacement_deg` only — except on the older mapper, which
    is exempt from that omission (§1 New-frame displacement and Every engine) and whose zero
    translation residual counts in `max_displacement_m` like any prior-less one;
  * `prior_disagreement_deg` (§1), 0 when no image relative rotation disagrees with the priors;
  * `height_inconsistent`: the names of the frames the height gate (§2) excluded from content;
    empty when none;
  * `floor_inconsistent` (oms/2.4): the names of the frames the floor check (§2) excluded from
    content, by the sent height against the frame's own floor (frames with a sensor depth image
    only; a monocular frame is rescaled or not judged, never listed here, though a frame not
    judged gives no content too); empty when none. A frame may be in both lists;
  * `drift_correction` (oms/2.5): `{translation_m, rotation_deg, odo_scale}`, the drift
    estimate's correction at the job's frames, from the prior as sent to the prior as placed (§1,
    Drift estimate): the largest translation and the largest rotation, over the job's frames
    with a `drifting` prior, between a frame's prior as sent and as placed, and the estimate's
    odometry scale (map metres per odometry metre, 1 without scale evidence; since oms/2.18 the
    prior scale while one is in force, §1 Prior scale). The estimate is
    the one the job's frames were placed with, after any change the job accepted. On a dry run,
    the estimate it would place them with. The older mapper's dry run skips registration
    and applies the previous version's estimate to the submitted priors, using identity
    if there is no estimate or the odometry epoch restarts. Null when no frame of the job has a `drifting`
    prior; the identity estimate gives `{0, 0, 1}`. It tells a client how much of a frame's
    `prior_residual_*` (api.md §4) is the estimate moving the prior and how much is the images.
    It also carries (oms/2.13) `held`, whether the one-view rule of §1 (No correction from one
    view) held at least one of the job's frames, and `agreeing_frames`, the names of the views
    (this job's frames and earlier jobs' held ones) that agreed on the largest correction the
    rule tested, that frame included, sorted; empty when no frame's correction exceeded its
    prior's sigma (the older mapper: `held` false, `agreeing_frames` empty); and (oms/2.18)
    `restarted`, `signalled` or `detected` when the job restarted the estimate (§1, Odometry
    epochs), else null;
  * `rotation_pairs`: every measurable pair (§1) the final rotation check evaluated, on dry runs as
    on jobs, each `{a, b, inliers, overlap, measured_deg, committed_deg, difference_deg}`: the
    frame names in canonical order, the pair's epipolar inliers, its 8 × 8 overlap, the
    image-measured and the committed relative rotation angles, and the angle between those two
    rotations. Empty unless the check ran on at least one measurable pair; it shows which pairs
    drove `rotation_inconsistent`;
  * `depth_pairs` (oms/2.6): every pair the depth-consistency limit (below) evaluated, on dry
    runs as on jobs, each `{a, b, agree_ratio_ab, agree_ratio_ba, fails}`: the frame names in
    canonical order; the share of points that agree among those that agree or contradict, in
    each direction (a's depth points mapped into b, then b's into a), null for a direction with
    fewer than the depth confirmation's minimum count of such points; and whether the pair
    failed the limit. Empty when the limit evaluated no pair (no sensor depth, or the older
    mapper). On a `depth_inconsistent` rejection it shows which frames contradict each other,
    so a client can drop or retake them. Since oms/2.16 it lists every pair of every round of
    the resolution (below; a pair evaluated in several rounds as last evaluated), the pairs of
    frames rejected `depth_inconsistent` included, and each row carries `outcome`: null for a
    pair that passes; `frame_rejected` (a frame of it was rejected `depth_inconsistent`, or no
    longer registered after a re-run),
    `keyframe_suspect` (it involves a keyframe this job marked suspect) or `update_rejected`
    (the hard limit rejected the update) for a failing pair; `applied: false` (optional) on the
    rows of a round that was not applied (below, Resolution step 6);
  * `suspect_keyframes` (oms/2.16): one `{name, contradicted_by}` per stored keyframe the job
    marked suspect (below, Depth consistency), `contradicted_by` the frames that supported the
    mark, each `{name, agree_ratio_keyframe, agree_ratio_frame}`: the agreeing share of the
    keyframe's depth points seen by the frame and of the frame's seen by the keyframe (as
    `depth_pairs`' ratios, null below the minimum count), and `applied: false` (optional) for
    a mark decided by a round that was not applied (the update is then rejected). Empty when
    none; a dry run predicts it;
  * `reregistered`: one `{name, displacement_m, displacement_deg}` per stored `kept_at_prior`
    frame this job's images confirmed (§2): how far confirmation moved the frame from its
    prior-placed pose. Empty when there are none; a dry run predicts it. This movement is not
    in `previous_residuals` or `gauge_shift`;
  * `prior_scale` (oms/2.18): `{value, sigma, applied, evidence_count}`, the map's prior scale
    after the job (§1, Prior scale): `value` the scale in force when `applied`, else the latest
    estimate, 1 without one; `sigma` its relative sigma, null without an estimate; `applied`
    whether the priors are placed with it; `evidence_count` the baselines recorded (at least
    the minimum prior distance). On a dry run, what the job would leave; on the older mapper
    `{1, null, false, 0}`;
  * `replaced` (oms/2.18): one `{name, displacement_m}` per keyframe the job re-placed under a
    changed prior scale (§1, Prior scale, Re-placement), stored or the job's own, in canonical
    order: how far its position moved. Empty when none; a dry run predicts it. A stored
    keyframe's movement here is not in `previous_residuals` or `gauge_shift`;
  * the anchor residuals (median and max, in m and deg, against metric priors and, over earlier
    keyframes only, against the previous version);
  * `rejected_share`: inputs rejected over inputs sent;
  * `low_confidence_share`: registered inputs whose pose sigma exceeds the threshold in
    `README.md`;
  * `rebuilt`: whether stored poses were re-estimated;
  * `prior_gravity_deg`, on a map's first update.
* **The gate.** The request option `accept_if {max_residual_m, max_gauge_shift_m,
  max_displacement_m, max_displacement_deg, max_prior_disagreement_deg, max_rejected_share}` is
  evaluated on the registration phase's report, before anything is committed:
  * `max_residual_m` gates `previous_residuals.max_m` (stored keyframes) only, so a stored
    keyframe that moved fails the update. New-frame displacement is gated only by
    `max_displacement_*`. Prior corrections, shown in `prior_disagreement_deg` and
    `prior_residual_*`, never fail it;
  * `max_gauge_shift_m` gates the stored keyframes' median movement;
  * `max_displacement_m` and `max_displacement_deg` gate `quality.max_displacement_m` and
    `quality.max_displacement_deg`, so a single new frame that disagrees with its images fails
    the update, a frame unconstrained in translation through its rotation. A null value (no
    measurable frame) passes;
  * `max_prior_disagreement_deg` gates `quality.prior_disagreement_deg`, so a client can refuse
    an update that bends its priors. Without it there is no such gate.
  * A failing job is `rejected` with `quality.accepted: false` and the failing checks listed.
  * `accept_if: {}`, or a field left out, applies no check for that field.
  * Without `accept_if`, the job is accepted. Hard limits in `README.md` still reject updates
    that would make the map inconsistent. An update fails the hard limit on content only when
    it registers nothing and keeps nothing: an update whose frames are all `kept_at_prior` is
    accepted and stores them.
  * **Rotation consistency** (updates without priors only): a hard limit rejects the update,
    `failed_checks` holding `rotation_inconsistent`, when the committed relative rotations
    between overlapping neighbours disagree with their image-measured relative rotations by
    more than 3° in median over the pairs, or by more than 10° on any single pair.
    * Overlapping neighbours: pairs whose overlap (§1, Overlap) is at least 10 %.
    * Without priors: the update's frames carry no priors.
    * Image-measured: each pair's own two-view relative rotation, independent of the joint
      solve: the measurement is never seeded from, nor refined toward, the committed or the
      joint solve. It uses the pair's images, its depth images when both frames carry them,
      and the cycle-consistency rule (§1, Measurable pair), nothing else.
    * **Repair** (oms/2.22). After depth resolution, unless it rejects the whole update,
      the prior-first and multi-view engines together check all registered frames of the
      update, whatever engine placed them. A dry run predicts this with its geometric poses.
      The older mapper applies the hard limit directly. A median over 3° rejects immediately.
      Start repair only if a measurable pair exceeds 10°.
      1. Among new registered frames touching a pair over 10°, drop the one with the
         largest fraction of its measurable pairs over 10°. Break ties by more such failing
         pairs, then the last canonical name. Remove its incident pairs and repeat with
         recomputed counts until no failing pair remains. Never drop stored keyframes.
      2. On the remaining measurable pairs within 10°, keep new frames connected by a
         path to a stored confirmed reference in the check. If there are no such references,
         keep the largest connected component (ties: the one containing the earliest
         canonical name). Drop the other new registered frames. Repeat this connectivity
         check on every subsequent round and on the final poses, even with no failing pair.
      3. Force all drops to `rejected`, reason `rotation_inconsistent`, and register again
         from the job's start, including depth resolution. Allow at most three such re-runs.
         Cumulative drops from steps 1–2 including the proposed round may not exceed half the
         sum of currently registered new frames and previous drops from those steps. If either
         limit would be exceeded, reject the update without applying that round.
      The final committed poses must still pass both angular limits and, after repair,
      connectivity. Any unresolved failure rejects the update with `rotation_inconsistent`.
      These checks do not verify translation. Without priors, a multi-view placement may
      commit with correct rotation and a gross position error. Its reported position sigma
      estimates uncertainty; it does not bound the error.
  * **Depth consistency** (every update whose frames carry sensor depth images, with or without
    priors: wide drifting priors do not exclude a 90° lattice pose): two committed views must
    not contradict each other's depth images. Since oms/2.16 a contradiction rejects the new
    frames that cause it (`rejected`, reason `depth_inconsistent`, api.md §4), or marks a
    stored keyframe suspect, and the rest of the update commits; the hard limit rejects the
    whole update, `failed_checks` holding `depth_inconsistent`, only where no consistent part
    of it remains (Resolution, below). A dry run predicts all of it, as it does the other
    limits.
    * The pairs: the update's registered (image-confirmed) frames with each other and with the
      stored image-confirmed keyframes, where both carry sensor depth images and the two can
      share a view under their committed poses (the test is in `README.md`). A frame kept at
      its prior without image confirmation is not paired, nor is a stored keyframe marked
      suspect by an earlier version (below).
    * Each view's depth points are mapped into the other under the pair's **committed**
      relative pose (§1, Depth agreement). A point is a contradiction only when the other view
      would see through it by more than the depth tolerance of the depth confirmation (a
      constant in `README.md`) plus three times the two frames' combined committed position
      sigma (since oms/2.18 with their references' sigma composed in, §2 Reference sigma).
    * A prior scale that changes at the job's end (§1, Prior scale) re-places keyframes after
      the resolution's rounds (below): the rounds pair the poses of the registration fixed
      point, and the final check of the committed poses (Whole-update rejection) pairs the
      re-placed ones. A frame registered on a re-placed keyframe moves with it, so their pair
      keeps its relative pose.
    * A pair fails under the depth confirmation's minimum count and agreement threshold (§1,
      Measurable pair), in either direction: at least that minimum of points agree or
      contradict, and fewer than that threshold of them agree. The contradiction must also be
      supported (oms/2.19): fewer than a clear share of them agree (a constant in `README.md`,
      below the agreement threshold), or at least a minimum number of points contradict (a
      constant in `README.md`). Keep the depth tolerance and committed pose fixed. Only
      between two new frames with `metric` priors, omit a would-be contradiction at a
      silhouette from both counts: one of the eight adjacent target depth pixels must
      have valid depth nearer than the sampled depth by more than the sampled pixel's
      tolerance including margin, and agree with the projected point under that neighbour's
      tolerance including margin. Never count that neighbour as an agreement. There is
      no pose search or other window lookup.
    * It uses the committed poses and the depth images only, never the pairs' image
      measurements, so it catches a sequence registered through a lattice pose, which agrees
      pair by pair but contradicts the frames it was never measured against.
    * Sensor depth only: a pair with a monocular frame is not tested, as its depth scale is
      estimated, not measured.
    * A scene that is symmetric as a whole, where the committed depths agree everywhere,
      remains the accepted degenerate case.
    * Every engine but the older mapper (§1, Every engine), whose registrations are not
      depth-gated.
    * **Resolution** (oms/2.16). The pairs are evaluated at the job's registration fixed point
      (both engines' frames placed, before the job's fusion), in rounds; a pair that involves
      a keyframe marked suspect in this job (below) counts for no rejection. One round:
      1. The suspect test (below) runs on every stored keyframe.
      2. A failing pair of a new frame with a stored keyframe rejects that new frame. Only in a
         round with no such pair, resolve all failing new–new pairs together. Reject both
         endpoints if either frame of a failing pair lacks a `metric` prior: a
         lattice-registered sequence must not survive by discarding its only anchor.
         For the pairs still uncovered, independently in each connected component reject
         every frame belonging to at least one minimum vertex cover (a smallest set
         touching every pair). Thus an isolated metric pair loses both frames; a star
         with two or more leaves loses only its centre.
         Apply step 3 afterwards. A stored keyframe the job re-registered (§2) counts as
         stored here: a failing pair with
         it rejects the new frame. It is never marked suspect nor a witness of the suspect test
         (below), and a failing pair with it does not disqualify a frame of that test: its pose
         is this job's, not the stored map's.
      3. A new frame of any depth kind (a monocular one too, which is never paired) whose
         registration references (the keyframes its image pose rests on) are all frames
         rejected in this step or step 2 depends on them: it is rejected too, repeatedly until
         none is left.
      4. Each frame rejected in steps 2-3 is `rejected`, reason `depth_inconsistent`, naming in
         `depth_inconsistent_with` the frames it contradicts or depends on (api.md §4).
      5. When a round rejected a frame or changed a mark, the job's registration runs again
         from the job's start (as a pose-duplicate re-run does, §2 Match graph step 6), the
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
      consistent part. Frames rejected in an update that commits are not part of the version.
    * **Suspect stored keyframes** (oms/2.16). A stored keyframe (image-confirmed in the base
      version, with a sensor depth image, not re-registered in this job) is marked **suspect**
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
      * The mark is part of the version the job commits (versions are immutable: the base
        version keeps the keyframe unmarked) and of the mapper's store; a revert to an earlier
        version returns to that version's marks. It is never removed by a later update, and the
        keyframe is never deleted.
      * From then on the keyframe is not paired by the depth-consistency limit, and it is no
        registration reference: not for new frames, re-registration, the pose-duplicate pass,
        a body link's `from` frame (`body_link.reason` `from_unconfirmed`), the multi-view engine's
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
| `id` | Positive integer, unique across the map's whole version history and never reused, even after a revert (§2). |
| `label`, `detected_as[]`, `score` | Label chosen (Label choice, below), labels it was detected as, and confidence. |
| `label_scores[]` | Optional (oms/2.4). Up to the 3 best label candidates of the record, `{label, score}`, in the order of the label choice (below): the first is `label` (whose score is always above 0, §5 Label choice), the rest follow by score, highest first. `score` is the label's `detection_votes[].share` (same count, same denominator, same ignored-pixel rule), in 0–1, so the scores sum to at most 1. Present whenever the version's label vocabulary holds client labels (§5, Label vocabulary); otherwise it may be omitted. A label with no share is no candidate: the list holds fewer than 3 entries when fewer labels got votes. Map objects only; frame analysis does not carry it. |
| `detection_votes[]` | `{label, share}`, highest share first: `share` is the number of frames that gave that label over the number of image-confirmed frames whose view frustum contains the object's box centre and that gives a view of it (Ignored pixels, below), detected or not, plus every confirmed frame that detected the object even with the box centre outside its frustum (`kept_at_prior` frames excluded, except a frame kept only for `too_close` with a `metric` prior, which counts as a confirmed frame here, §2 What a frame contributes), so shares sum to at most 1 and may sum to less. For a map built by the older mapper, shares come from that mapper's per-label vote counts over its observing frames. Map objects only; frame analysis does not carry it. |
| `centre_m`, `size_m`, `yaw_deg` | Upright oriented box in the map frame: z is up, x is the longer horizontal side. |
| `sigma_centre_m` | One-sigma uncertainty of the centre. When the map's builder never recorded which views bound the box, it comes from the formula documented in `README.md`. |
| `extent_seen {x, y, z}` | `full` or `partial` per box axis, from the views that bound it. A view of the object's top seen uncut (an elevation threshold, a constant in `README.md`), together with a support plane measured under its footprint, makes `z` `full`: the support plane bounds the bottom; the support may be measured from other views. The other rules per axis are unchanged. When the map's builder never recorded those views, `partial` on every axis. |
| `mean_rgb` | Observed colour: robust mean of the object's pixels in sRGB 0–255, from the views that saw it best. For older-mapper objects with only legacy sightings lacking pixel colours, use the median RGB of their cloud points. |
| `color` | Display colour only: a pure function of `id`. |
| `state` | `confirmed` (seen again where it was), `moved` (seen elsewhere: `moved_from_m` gives the earlier centre), or `struck` (seen gone; kept for one version, then removed). Applies on every engine (Movement and removal below). |
| `first_seen_version`, `last_seen_version` | Real version numbers of the map's history where it first and last appeared; a revert version carries the values of `to_version`. |
| `region` | The grid region (§6) of the object, or null. It is set when its centre or footprint lies in a region or on its boundary; the region chosen is the one its footprint overlaps most. An object on a wall, such as a door or a shelf, belongs to the region it was seen from. Null only when it touches no region. |
| `supported_by` | `{kind: surface \| object, id, verified_version}` for the support surface or object it rests on, or null. |
| `inside_of` | `{id, verified_version}` when its centre lies within another object's concave interior (a bowl, a drawer, a box), or null. |

**Movement and removal on every engine.** `state` and `moved_from_m` are not exempt on the older
mapper: §1 Every engine exempts its surfaces and relations only. Both engines report the row's
three states from their own object-tracking evidence, never a hard-coded `confirmed` and never
invented geometry.
* On the prior-first engine the sighting, strike and move rules above and below apply unchanged.
* On the older mapper they come from its own `_moves` and `_absence` records and the committed
  records of earlier versions. An object published in the base version whose identity `_moves`
  moved (its source id survives at the new place) has `state` `moved` and `moved_from_m` equal to
  its source object's map-frame `centre_m` in the base version's committed object record, from
  the version that commits the move; it returns to `confirmed` with `moved_from_m` null when a
  later update detects it in place at that new position, and a later move sets `moved_from_m` to
  its centre before that move. A base-version published object removed by `_absence` (seen gone,
  not an unpublished candidate withdrawn, not a merge, and not the departed half of a move whose
  id survives) is `struck` in the version that commits that removal. Its record is the base
  version's committed record (re-labelled by the version's vocabulary and given the version's
  `region` like any record), with `state` `struck` and `moved_from_m` null, and its
  `last_seen_version` not advanced by absence; it is therefore reported with real committed
  values even when its old cloud points were retired. A `struck` object is omitted from every
  later version except a revert version whose target version holds it (revert copies its
  target's records, map.md §2). No move leaves two records with one id, and no removed or moved
  id is reused. The `state`, `moved_from_m` and `struck` bookkeeping is committed with each
  version's object data (or its immutable mapper snapshot) so older-version reads and reverts
  never read a later mutable object state.

`Objects` also lists `surfaces[]`: the horizontal support planes estimated from the fused
points, such as the floor, table tops, counters and shelves. Each has `id`, `height_m`,
`polygon_m` and `area_m2`, and from oms/2.20 also `sigma_height_m` and `sigma_polygon_m` (these
two are optional in `api.schema.json` so earlier minors' bodies validate, and are present on
every surface estimated from oms/2.20 onward). Reads and reverts preserve their absence on
older stored estimates: the uncertainty is unknown and a discretisation floor cannot replace
it. A surface `id` is a positive integer, unique across the map's whole
version history and never reused, even after a revert (§2). An arm descends to and places on
these heights. A map of the older mapper lists none (§1, Every engine).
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
  vocabulary, which is stored with the version: the union of the labels of all its updates,
  equal labels kept once, in their first form.
  Detection on the map, in fusion and in any later re-detection, prompts with the default
  vocabulary (`README.md`, `default_labels.txt`) merged with the map's vocabulary, duplicates
  removed from the prompt list. Two labels are equal when their Unicode case-folded forms are
  equal after trimming, reading `_` as a space and collapsing whitespace runs to one space. A
  label equal to a default stays in the stored vocabulary and in `MapSummary.labels`: it is
  dropped only from the prompt list. The map summary reports the version's vocabulary
  read-only, and a dry run the vocabulary it would use.
* **Label choice.** A record's `label` is the engine's own choice among the labels of its
  `detection_votes` (its evidence rule, `README.md`; it need not be the highest `share`), with
  two exceptions (oms/2.4). A label with no share (share 0 or no `detection_votes` entry) is never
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
  before this rule. The same rule chooses the label of a merged object (`README.md`, Persistent
  identity) from the merged evidence. `label_scores` lists the candidates in this order. The
  rule changes the label only, not `detection_votes`, `detected_as[]` or `score`, and a map with
  no client label chooses as before.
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
* **Floor height.** Objects use the grid's floor estimate: one estimate per version, with the
  same `floor_z_m` and `floor_sigma_m`, so boxes and grid agree (the older mapper: §1, Its
  floor).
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

**Where cameras stood is free.** The cells under each keyframe's camera position are free,
whatever the camera saw, because the robot stood there. So is the ring around that position
that the camera could not see: its near blind zone on the floor, from the camera's height and
its lower field-of-view edge.
* **Blind disc extent** (oms/2.9). The request's `blind_disc` chooses the disc: `full` (default)
  as above; `footprint`, the disc limited to `footprint_radius_m` around the stand (a request
  with `footprint` and no `footprint_radius_m` is `invalid_request`); `none`, the stand's own
  cell only. Whatever the extent, a disc cell is free by rule only when the straight segment
  from the stand to it crosses no drop cell (Drops, below), and a drop cell is never free by
  rule.

**Unconfirmed frames.** Whose cameras make these free-by-rule cells (camera stand and near
blind disc), and whose content makes occupancy, the `height_m` layer and the cloud, is defined
in §2 (What a frame contributes): a `kept_at_prior` keyframe counts only for these cells, one
kept with `detail` `conflict_unsupported` for nothing (no `floor_observed` = 2 from it), and a
registered frame whose content is withheld still counts for these cells.

**The band applies as asked.** `occupied` uses the requested `z_min`–`z_max`, whatever its
height. A request whose `z_max` is the robot's height plus a margin marks everything the robot
could hit.

A cell under an overhang that lies wholly above the band's `z_max`, such as a table top above
the band, is free if it was seen through below the overhang, and unknown otherwise. Only surfaces
inside the band make a cell occupied. `floor_observed` (below) says whether the floor itself was
seen there.

**Parameters.**
* `cell_m`: the cell size.
* `z_min`, `z_max`: the height band in the map frame, relative to the floor estimate
  `floor_z_m` (default 0.05–1.8 m). `floor_z_m` is the surface the robot stands on:
  * when priors fixed the map frame, it is the large horizontal plane nearest the priors'
    origin height (z = 0) among those seen under the robot (within a distance of its
    image-confirmed cameras recorded in `README.md`), and z = 0 itself when there is none or
    it lies within max(0.06 m, 3 × `floor_sigma_m`) of z = 0 (with no plane there, the lowest
    dense layer of the points under the robot, else z = 0); a surface seen only past the
    support's edge — one whose points lie beyond that distance of every image-confirmed camera,
    so a support never seen changes nothing — is a support surface, never the floor. Robots put that origin where they stand: on the
    floor for a base or a humanoid, at the base link on the worktop for an arm;
  * without priors but with a camera height (`height_above_floor_m`), it is the floor plane the
    height defines (about 0, §1), refined by the observed large horizontal plane nearest it,
    accepted when within 3 × that plane's own point spread; `floor_sigma_m` is a robust
    standard deviation of the plane's points' heights (below). The
    height used is the first registered frame's `height_above_floor_m`;
  * with neither priors nor a camera height, it is the lowest large horizontal plane seen below
    the cameras.

  **Floor across versions** (oms/2.5). On every map, whatever fixed its frame, a version keeps
  the previous version's `floor_z_m` unless the new estimate (by whichever of the rules above
  applies) differs from it by more than max(0.06 m, 3 × the new estimate's `floor_sigma_m`).

  Other planes, such as the room floor seen past a worktop's edge, are support surfaces
  (`surfaces[]`), not the floor.

  **Drops** (oms/2.9). A cell whose floor was not observed and that holds a surface below the
  floor band (lower than `floor_z_m` − max(0.06 m, 3 × `floor_sigma_m`)), with the evidence an
  occupied cell needs, is a **drop**: a worktop's edge, a stair down, a hole. Its `state` is
  occupied (2), whatever the band, its `floor_observed` is 3 and its `height_m` is that
  highest such surface's height, negative. A cell where the floor was observed is never a drop.
  Drops come from the same image-confirmed content as occupancy, never from free-by-rule cells.
  So that a sagging or noisy floor makes no drop:
  * a candidate whose surface is reached from observed floor through neighbouring cells by
    height steps no larger than a step limit is floor continuing, not a drop;
  * a connected set of candidates smaller than a minimum area is not a drop;
  * a candidate where an obstacle of the requested band stands is that obstacle, as before.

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
  floor falls in the grid's voxels. Existing volumes derived before oms/2.4 without surface
  heights retain their voxel-centre approximation on reads and reverts. Rebuild from frames
  before extending such a volume for a new update.

  **Floor sigma** (oms/2.4). `floor_sigma_m` is a robust standard deviation of the heights of
  the points under the robot at the floor's level (within a tolerance in `README.md`), for example 1.4826 × the median absolute deviation, not a half-width of a
  histogram peak. The points are those of the kept frames, after the floor check (§2): a frame
  the check excluded, or did not judge (`floor_not_judged`), adds none.
* Optional `footprint_radius_m`: the robot's radius.
* Optional `blind_disc` (oms/2.9): `full` (default), `footprint` or `none` (Blind disc extent
  above). Echoed in the header.
* `height_cap_m`: the ceiling of the `height_m` layer, relative to `floor_z_m`. Default 2.0 m,
  or the band's `z_max` when the request gives one. Echoed in the header.

**Header.**
* `map_version`, `origin_m` (the corner of cell [0, 0]), `cell_m`, `shape [rows (y), cols (x)]`,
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
  `floor_z_m`, NaN if none; in a drop cell, the drop's surface, negative (oms/2.9). Surfaces
  above the cap, such as a ceiling, are left out;
* `floor_observed`: uint8:
  * 1 — a floor surface was observed in the cell at the floor height;
  * 2 — not observed, but free by rule: a camera stood here, or the cell lies inside a camera's
    near blind disc (Unconfirmed frames, above, says whose cameras count);
  * 3 — a drop (oms/2.9, Drops above): no floor observed, a surface below the floor band;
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
    `opening`. (`narrow` is no longer a kind: see below.)
  * `narrow`: true when `width_m` is below 2 × `footprint_radius_m`, false when not, null when
    that parameter is not given.
  * From oms/2.20 each passage also carries `sigma_centre_m`, `sigma_width_m` and `sigma_jambs_m`
    (optional in `api.schema.json` so earlier minors' bodies validate, and present on every
    passage from oms/2.20):
    * `sigma_centre_m` is the 1-σ horizontal position uncertainty of `centre_m` as a 2-D RMS
      (`sqrt(trace Σ_xy)`, metres).
    * `sigma_jambs_m` is the larger of the two `jambs_m` points' horizontal 2-D RMS position
      sigmas, in metres, so it bounds either jamb point.
    * `sigma_width_m` is the 1-σ standard deviation of `width_m` in metres, from the jamb
      position errors **along the free-gap direction** (common-mode along-jamb shifts move both
      jambs together and cancel in width, while shifts across the gap change it).
    These combine the grid's jamb-cell boundary discretisation (floor `cell_m / √12` per
    coordinate), the observation support of the jamb cells (occupied observation evidence in
    the grid layers), observing poses' and depth's position errors and the version's
    `scale_sigma_rel` over horizontal offsets from the map-frame origin (x = y = 0), with the covariance
    between `centre_m` and the jambs respected (centre is their midpoint, so its variance is a
    quarter of the sum including covariance). Exact estimators and constants live in
    `README.md` (high_level_spec.md §1). They are uncertainties of the reported estimates, not
    only the relative scale term.
* `frontiers[]` — boundaries between free and unknown cells, longer than a minimum length. Each
  has `id`, `centre_m`, `length_m` and `region`. `region` is set whenever the frontier borders a
  region, and is null only for a frontier that touches none.

**Identifiers.** Region and passage ids are stable between versions where the geometry did not
change, so the skill can refer to "the kitchen" across updates.

## 7. Points near a place (O6)

`GET /api/maps/{name}/points?min=x,y,z&max=x,y,z&voxel_m=&max_points=` returns the fused points
inside an axis-aligned box of the map frame [`Points`]:
* `xyz`, `object_id` and `rgb` as base64 arrays, as in frame analysis;
* thinned to `voxel_m` (default 0.01);
* capped at `max_points` (default 200 000), with `truncated` stating whether the cap applied.

There is no whole-map cloud read.

## 8. Bird's-eye image (O1)

`GET /api/maps/{name}/birdseye.png` draws the version seen from above:
* the cloud, the footprints of the present objects (`confirmed` or `moved`) with their ids,
  and the keyframe cameras. `struck` objects are not drawn;
* the PNG's text metadata records `map_version` and `pixel_to_map`, an affine map from pixel to
  map x, y: (u, v) are integer column and row indices, and `pixel_to_map` maps them to the
  centre of pixel (u, v).

`GET /api/maps/{name}/birdseye` returns the same metadata as JSON, with the version's
`scale_source` and `scale_sigma_rel`.
