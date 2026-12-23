# Operator console

Part of the [high-level specification](../high_level_spec.md) (§2 operator contract, §6). The
console and the three reads it needs (api.md §10) are group **O11**, added in oms/2.20.

## 1. Purpose and limits

The console is a web page, served by `server.sh`, on which the **operator** (the person who runs
the robot) checks the map the robot acts on: what a version holds, how far its numbers can be
trusted, what each update did to it, and what the service is doing. The operator also makes,
extends and deletes maps on it (§12).

* **Not a second client.** The console adds no map feature. Everything it shows comes from the
  public API of api.md, through the reads the skill's scripts use and the three operator reads
  (api.md §10). It has no private route. A number on the screen is a number of a response body,
  with its unit; the few values the console computes itself are defined here (§4, §6).
* **Changes only on request.** The console changes a map only by the actions of §12, each
  started by the operator; viewing changes nothing. It sends no locate, frame analysis or revert.
* **Not needed by the robot.** The service behaves the same whether the console is open or
  not, within the load bound of §9, until the operator uses an action of §12.
* **Units.** Metres, degrees and seconds, with the unit written beside every number. Frames
  and angle conventions are those of high_level_spec.md §3.

## 2. Serving

* **Routes.**
  * `GET /ui/` answers the page, and `GET /ui/<path>` one of its files.
  * `GET /` answers `307` with `Location: /ui/`, so the URL `server.sh` prints when it starts
    opens the console.
  * An unknown file answers 404, another method 405, both as api.md §2 says. A path that
    leaves the console's folder (`..`, encoded or not) answers 404.
* **Files.** The console is static files inside the package, under `service/ui/`: HTML, CSS,
  JavaScript modules, images, and its texts as JSON (§7). The `service` module owns and serves
  them (high_level_spec.md §10). There is no build step: the files served are the files of the
  repository, with no transpiler, bundler or package manager at build time or at run time.
* **Self-contained.** The page loads nothing from another origin: no script, style, font,
  image or map tile. A robot's LAN may have no internet. Third-party code is vendored under
  `service/ui/vendor/` and listed with its version and licence in `THIRD_PARTY_LICENSES.md`.
* **Size.** All the console's files together are at most 2 MiB, uncompressed.
* **Headers.** Every `/ui/` response carries:
  * `Content-Security-Policy: default-src 'self'; img-src 'self' blob: data:; object-src
    'none'; base-uri 'none'`, so a browser refuses another origin and inline scripts or styles;
  * an `ETag`, and `Cache-Control: no-cache`: a conditional request answers 304, and a reload
    after the service was upgraded shows the new console.
* **Availability.** The console needs the service only. With the inference server down it
  still works: reads of committed versions never need it (inference.md).
* **Capability.** `GET /api/health` lists `O11` when `/ui/` and the operator reads are served.
  The console reads `capabilities` and disables, with the reason, a part whose group is
  missing: versions (O2), last pose (O5), grid and points (O6), objects (O8), and the actions of
  §12.
* **Access.** As the API: the LAN is trusted, there is no authentication (api.md §1). The
  console gives no right the API does not: whoever can open it can already change a map through
  the API.
* **Browsers.** The current Safari, Chrome, Edge and Firefox, on a desktop or a tablet, from
  768 px of width. The 3-D view needs WebGL 2; without it that view says so and the others
  work.

## 3. Page: selection, status bar, links

* **Map picker.** Lists the maps of `GET /api/maps`: name, latest version, keyframes, objects,
  the age of the last commit, and whether a job is active. Newest commit first, with a text
  filter. A service with one map shows it selected.
* **Version picker.** Lists the kept versions of `GET …/versions`. Two modes:
  * **follow** (the default): the console shows the latest version and moves to each new one;
  * **pinned**: it stays on the chosen version. When that version is no longer kept
    (`version_gone`) the console says so and offers the latest; it never changes version
    silently.
* **One version per screen.** The console takes the version number from the map summary and
  sends it as `?version=<n>` on every versioned read of the screen. It never relies on the
  default "latest", so everything on a screen comes from one version (C3). Each panel names the
  `map_version` of its body. While a new version loads, panels still showing the previous one
  are marked stale.
* **Status bar.** Always visible once a map is selected. It shows, from the map summary and
  health:
  * the map, the version shown, whether it is the latest, its kind and age;
  * `scale_source` and `scale_sigma_rel` (as a percentage), as prominent as the map's name. The
    scale is marked **weak** when `scale_source` is `monocular` or `scale_sigma_rel` is above
    0.10;
  * a warning that the map may be tilted, with the angle, when the summary's `prior_gravity`
    exceeds its limit;
  * `floor_z_m`, the keyframe count with the provisional ones apart, and the object count;
  * the map's active job, with its state and progress;
  * the service and inference states. When the service does not answer, a banner says since
    when, and what is on the screen stays, marked stale.
* **Views.** Plan (§4), 3-D (§5), jobs (§7), versions and service (§8). The plan and 3-D views
  have side lists of the version's keyframes, objects, passages, regions and frontiers; an item
  chosen in a list or in a view is highlighted in both and opens its detail panel (§6).
* **Links.** The selection is the URL's fragment:
  `#map=<name>&version=<n|latest>&view=<plan|3d|jobs|versions|service>&select=<kind>:<id>&job=<id>`,
  each value percent-encoded. Opening such a URL restores the selection, so the skill or a
  person can hand over a link to exactly what should be looked at. Unknown keys are ignored.
* **Raw body.** Every panel can show the JSON body it was drawn from, `schema` included. The
  base64 text of a binary array (`data`, api.schema.json `Binary`) may be cut to its first
  characters, with its full length stated beside it; no other value is shortened.
* **Later minors.** A field the console does not know is shown in its panel by name with its
  raw value, and an enum value it does not know as that value; neither is dropped. Removing a
  field from a body never breaks the console: the row that showed it is absent.

## 4. Plan view

The version seen from above: map +x to the right, +y up, as the bird's-eye image.

* **Base layer**, one of:
  * `image`: the bird's-eye PNG, placed by its `pixel_to_map` (map.md §8);
  * `state`: the grid's `state` layer: unknown, free, occupied. A drop (`floor_observed` 3) is
    drawn apart from other occupied cells. A free cell is drawn differently for floor observed
    (1), free by rule (2) and floor not observed (0);
  * `height`: the `height_m` layer on a colour scale with its legend from 0 to `height_cap_m`;
    NaN cells are empty and drop cells (negative) have their own colour;
  * `observations`: the `observations` layer on a colour scale with its legend.

  Grid cells are drawn unsmoothed. Cell `[row, col]` covers map x from
  `origin_m[0] + col × cell_m` and y from `origin_m[1] + row × cell_m`, one cell wide.
* **Overlays**, each switched on or off, each with a legend entry:
  * **keyframes**: a mark at each camera position with a tick along its heading (§6). Colour
    by `pose_state` (default), by `camera_id` or by `added_version`. A `kept_at_prior` keyframe
    is drawn hollow and a depth-suspect one (`depth_suspect_version`) is flagged. An optional
    circle of radius `sigma_pos_m`;
  * **order**: per camera, a line through its keyframes in the order of the frames read, the
    order of addition (api.md §10). It is labelled as an order, not a trajectory: frames carry
    no time;
  * **last pose**: the recorded pose of `GET …/pose`, with its name, age, sigmas and the
    version it was located in; marked stale when that is not the version shown. A map with no
    recorded pose (`no_pose`) is told in a neutral note, not as an error;
  * **objects**: each record's footprint, the rectangle of `size_m` x and y about `centre_m`
    turned by `yaw_deg`, outlined in its `color`, with its label and id. An axis whose
    `extent_seen` is `partial` has its two end sides dashed, those the axis crosses (for `x`,
    the sides at ± half of `size_m` x): the box may reach farther past them. `struck` records
    are hidden unless asked for. A `moved` record has an arrow from `moved_from_m`;
  * **surfaces**: each support surface's `polygon_m` with its `height_m`;
  * **regions**: each `polygon_m` with its id, `area_m2` and `coverage_share`;
  * **passages**: the segment between `jambs_m`, `centre_m`, `width_m` as a label, and an
    arrow along `normal_deg`. `door` and `opening` differ, a `narrow` passage is highlighted, a
    passage to an unobserved side is marked, and each leaf's `polygon_m` is drawn, an intruding
    one highlighted;
  * **frontiers**: `centre_m` with `length_m`;
  * the map origin with its axes, a scale bar, and optional 1 m lines.
* **Labels.** A label that would overlap another is left out, and the legend says so. Passages
  keep theirs first, then regions, objects, surfaces and frontiers. The label of the selected
  item and of the one under the pointer is always drawn.
* **Accuracy.** An overlay is drawn within one screen pixel of its map position at every zoom.
  On the `image` base layer the overlays therefore lie on the footprints and cameras the
  bird's-eye image already draws.
* **Reading values.** The pointer's map x and y are shown in metres, with the number format of
  §10 (two decimals, three below 0.1 m). With a grid loaded, so are the cell under it:
  `[row, col]`, its state, observation count, `height_m` and `floor_observed`, in words.
* **Measuring.** Two points give their distance in metres and the bearing from the first to
  the second in degrees (counter-clockwise from +x), with `± distance × scale_sigma_rel`
  beside the distance.
* **Grid parameters.** The console loads the grid with no parameter: the default grid, which
  the service prepares at commit. A form (`cell_m`, `z_min`, `z_max`, `footprint_radius_m`,
  `blind_disc`, `height_cap_m`) sends one custom read when the operator applies it, never
  while a value is being typed or dragged. The header's echo (`cell_m`, `z_band_m`,
  `floor_z_m`, `floor_sigma_m`, `height_cap_m`, `blind_disc`) is shown beside the layer.
* **Comparing versions.** The operator may choose a second kept version. Its keyframes and
  objects are drawn as ghosts. For the keyframes both versions hold, by name, the console
  shows how many moved by more than 0.01 m or 0.1°, and the median and maximum position and
  rotation change; a moved keyframe has a line between its two positions. The position change
  is the distance between the two translations, and the rotation change the angle of the
  relative rotation. This is how the operator sees that the map frame did not jump (C1).
* **Moving about.** Pan, zoom by wheel or pinch, and a reset that fits `bounds_m`.

## 5. 3-D view

The version in three dimensions, z up.

* **Points.** One read of `GET …/points` over the summary's `bounds_m`, with `max_points`
  200 000 and `voxel_m` = L / 250 rounded to the centimetre and limited to 0.01–0.10 m, L being
  the longest side of the bounds. The view states the number of points, `voxel_m` and
  `truncated`. Points are coloured by their `rgb` (default), by object (the display `color` of
  the objects read's record with that `object_id`; mid-grey for the others) or by height above
  `floor_z_m`.
* **Closer look.** On request, one more read at `voxel_m` 0.01 inside a 1 m cube centred on
  the selected object or keyframe, or on the view's centre, drawn with the overview. One such
  box at a time. This is how an object to be grasped is checked.
* **Cameras.** Each keyframe as a frustum from its camera's `fx`, `fy`, `cx`, `cy`, `width`
  and `height` (the summary's `cameras`; distortion is not drawn) and its `T_map_cam`, coloured
  as in the plan view.
* **Objects.** Each record as a box of `size_m` about `centre_m`, turned by `yaw_deg` about
  z, in its `color`, with its label. `struck` records are hidden unless asked for.
* **Layers.** The cameras, the object boxes and the object labels are each switched on or off (on
  by default); what is hidden cannot be picked and has no legend entry. The size of the points on
  the screen can be set, from 1 to 8 px.
* **References.** The floor at `floor_z_m` as 1 m squares, and the map axes at the origin:
  x red, y green, z blue.
* **Clip.** A height above which points are hidden, set in the browser with no request. By
  default, and with the slider fully raised, no point is hidden: the view shows the map's full
  height, a taller later version included.
* **Moving about.** Orbit with z kept up, pan, zoom, a top view and a fit to the bounds. A
  click selects a camera or an object.
* **Another map.** Selecting another map clears everything of the previous one at once, in this
  view and in the plan, and fits the view to the new map's bounds when they are read. A new
  version of the same map keeps the view.

## 6. Detail panels

* **Keyframe.** `name`, `camera_id`, `pose_state`, `added_version`, `depth_suspect_version`,
  `sigma_pos_m` and `sigma_rot_deg`, and from `T_map_cam`, with f, r and d the camera's z, x
  and y axes in the map frame:
  * position x, y, z, and height above the floor, z − `floor_z_m`;
  * heading: atan2(f_y, f_x), counter-clockwise from +x; not given when f is within 5° of
    vertical;
  * pitch: asin(f_z), positive upward;
  * roll: atan2(r_z, −d_z), 0 when the image's horizontal is level.

  Its image, from the frame image read (api.md §10), is loaded when the panel opens and not
  before. When the job that added the frame is still kept (the `job_id` of version
  `added_version`, api.md §4), the panel shows the frame's input status from it, as in §7;
  otherwise it says that the job is no longer kept.
* **Object.** Every field of the record (map.md §5): `id`, `label`, `label_scores`,
  `detected_as`, `score`, `detection_votes`, `state`, `centre_m`, `size_m`, `yaw_deg`,
  `sigma_centre_m`, `extent_seen` per axis, `mean_rgb` as a swatch beside the display `color`,
  `moved_from_m`, `first_seen_version`, `last_seen_version`, `region`, `supported_by` and
  `inside_of`, the last three as links to what they name.
* **Surface, region, passage, frontier.** Every field of the record, with ids as links. For a
  support surface and a passage, each uncertainty is shown beside the estimate it belongs to,
  never the estimate alone (high_level_spec.md §9): `height_m` with `sigma_height_m`, `polygon_m`
  with `sigma_polygon_m`, `centre_m` with `sigma_centre_m`, `width_m` with `sigma_width_m`, and
  `jambs_m` with `sigma_jambs_m` (when those sigma fields are present).
* **Camera.** The summary's record: intrinsics, image size, `distortion`, `depth_scale_m`,
  `height_above_floor_m` with `height_sigma_m`, and `body_mount`.

## 7. Jobs view

* **List.** The jobs of `GET /api/jobs?limit=50`, of every map or of the selected one
  (`?map=`): state, map, start, duration, frames sent, status counts, `accepted`,
  `failed_checks`, `error_code` and versions. Active jobs first, then the newest.
* **A job.** From `GET /api/jobs/{id}`:
  * state, `progress`, `eta_s`, `created_at`, `ended_at`;
  * `base_version`, `provisional_version`, `result_version` and `latest_version`, each a link
    that shows that version when non-null (`provisional_version` stays null with `O3-jobs`);
  * `scale_source`, `scale_sigma_rel`, and `timings_s` as a table of every stage it holds;
  * `error`: `code`, `message`, `retryable`, `details`.
* **Inputs.** One row per frame sent, in request order, with every field of its input status
  (api.md §4): `name`, `status`, `reason`, `detail`, `inliers`, the sigmas, the prior
  residuals (as placed and as sent), `inlier_floor_share`, `depth_scale`, `stereo_scale`,
  `body_link`, and the fields a reason brings (`min_distance_m`, `scene_distance_m`,
  `duplicate_of`, `depth_inconsistent_with`).
  * A row that is not `registered` is highlighted, and the rows can be filtered by status.
  * `status`, `reason` and `detail` are followed by one line of plain words saying what
    happened to the frame and what it contributes to the map.
  * A row whose frame is a keyframe of the version shown links to it. A rejected frame's image
    is not kept by the service, so none is shown.
* **Quality report.** `accepted` and `failed_checks` first, then every field of `quality`
  (map.md §4), numbers with their units, and its lists (`rotation_pairs`, `depth_pairs`,
  `suspect_keyframes`, `reregistered`, `replaced`, `height_inconsistent`,
  `floor_inconsistent`) as tables. A `prior_gravity` beyond its limit is told in plain words at
  the top of the job, with the angle and the limit.
* **Texts.** The plain words for each value of a job's state, an input's `status`, `reason`
  and `detail`, `failed_checks`, `prior_gravity`'s `state`, a body link's `state` and `reason`,
  `pose_state`, an object's `state` and a passage's `kind` are data, one JSON file of the
  console. Every value the schema lists has an entry (§11).
* **Active jobs.** A queued or running job is polled (§9). When it commits a version and the
  console follows, the views move to it. It can be cancelled (§12).
* **No version.** A job that ended without a commit is followed by what to try, in plain words
  chosen from its inputs' reasons and `failed_checks`; one that was to make a new map says that
  no map was created.

## 8. Versions and service views

* **Versions.** A table of `GET …/versions`: `version`, `kind`, `created_at`, `job_id` (a link
  to the job when it is kept), `reverted_to`, `frames`, `objects`, with the latest marked. Two
  actions per row: show it, and compare it with the version shown (§4). There is no revert:
  undoing an update is the skill's own decision (C5).
* **Service.** From `GET /api/health`:
  * the service state and its build `version`;
  * the inference server's state, device, memory in use against its cap, and error;
  * each reported lane's state, queue length and oldest item's age (`worker` alone suffices
    before `O3` is claimed, inference.md);
  * `capabilities`;
  * `timings`: per kind, median, p90, count and source.

## 9. Load on the service

The console must never slow the robot's client. These limits hold per open page.

* **Viewing only reads.** Apart from the actions of §12, every request is a `GET` of a route of
  api.md §2. So viewing never enters a lane, never needs the inference server and never waits
  for an update (high_level_spec.md §8).
* **No held requests.** The console never sends `wait_s`.
* **Light reads** are the only ones polled: health, the map list, the selected map's summary,
  the job list, the watched job and the last pose.
  * Each is sent at most once every 2 s, and only while the part that shows it is open.
  * Nothing is polled while the page is hidden.
  * After a failed poll the period doubles, up to 30 s, and returns to 2 s at the first
    success.
* **Heavy reads** are those of a version's content: versions, frames, objects, grid,
  bird's-eye image and metadata, points, and a frame image.
  * They are sent only for the part that is open, one at a time.
  * A version is immutable, so a heavy read's answer is kept in the page for the version shown
    and the one compared, and never asked twice while it is kept.
  * A keyframe's image is the same in every version that holds the keyframe (api.md §10). It
    is read only when the keyframe's panel opens (§6), and never again because the version
    shown changed.
  * When the console follows and the latest version changes, the open part's heavy reads are
    sent again no more often than once every 5 s, and the points read no more often than once
    every 30 s. Until then the part shows the earlier version, marked stale.
  * The grid is read with the default parameters and at most one custom set at a time (§4).
* **In flight.** At most 4 requests at once. When the selection changes, the reads of the
  previous selection are cancelled or their answers dropped. A write (§12) is not counted: one
  update or dry run at a time.
* **Reference session.** The most one page asks while it follows a map, with an operator who
  opens a keyframe's panel every 10 s. The evaluator replays it to measure
  `operator.console_load` (evaluation.md). The periods of the first three lines are limits the
  page keeps; the last line is the operator's assumed pace, not a delay the page adds:
  * every 2 s: health, the map list, the map summary, the job list with `limit=50`, and the
    last pose. The page may substitute a watched job for the job list or the last pose
    when that read is absent, with at most five light polls in total per 2 s;
  * at each new version, at most every 5 s, one after another: versions, frames, objects, the
    default grid, the bird's-eye metadata and its PNG;
  * at each new version, at most every 30 s: points over the bounds with `max_points`
    200 000;
  * every 10 s: one frame image.

## 10. Legibility

* **Theme.** A dark page on the background `#1d2027`, the one the objects' display colours are
  defined against (`README.md`, Display colours). The page's text has a contrast of at least
  4.5:1 with its background, and its controls and legend marks at least 3:1. The console's own
  palette (grid states, pose states, the two colour scales) is recorded in `README.md`.
* **Grid states.** The colours of unknown, free and occupied cells differ pairwise by a
  contrast of at least 3:1.
* **Over a base layer.** A base layer has light and dark places. Every mark, line and label
  drawn over one has an edge of the opposite lightness, so it reads on both.
* **Never by hue alone.** In every view that draws them, states that matter are also told
  apart by shape, fill or dash:
  `kept_at_prior` and provisional keyframes, partial extents, `struck` and `moved` objects,
  drops, free cells whose floor was not observed, narrow passages.
* **Legends.** Every layer and overlay that is on has its legend on the screen, with units.
* **Numbers.** Lengths in metres with two decimals, three below 0.1 m; angles in degrees with
  one decimal; relative sigmas and shares as percentages with one decimal; durations in
  seconds; instants in the browser's local time with an age. A null is shown as "—", never as
  0.
* **Feedback.** A read in progress shows in its panel within 0.1 s. A failed read shows its
  error `code` and `message` in its panel. An empty list says that it is empty.
* **Text is text.** Names, labels and messages come from clients: the console inserts them as
  text, never as markup.
* **Layout.** From 1280 px of width a view and its detail panel are visible together; below,
  the panel is stacked under the view.
* **Keyboard.** Every control and list is reachable and usable with the keyboard, with a
  visible focus.
* **Time to a first view.** From opening a link to a house-sized map (evaluation.md) until its
  plan view is drawn with keyframes and objects: at most 3 s on the LAN.

## 11. Tests

The console's scripts are not part of the Python coverage measure (high_level_spec.md §10).
They are tested in three ways.

* **Served files** (offline unit tests of the package, no browser):
  * the routes, media types and headers of §2, the redirect, 404, 405 and the escaping path;
  * no file of the console names another origin (a `src`, `href`, `url(` or address with a
    scheme or `//`), XML namespace names and vendored files' comments apart;
  * the console's own scripts send requests through two functions of one module: one issues a
    `GET`, the other only the writes of §12; nothing else calls `fetch`, `XMLHttpRequest`, `WebSocket`, `EventSource` or
    `sendBeacon`, the page has no form, and no script names `wait_s`;
  * the size limit, and every vendored file listed in `THIRD_PARTY_LICENSES.md`;
  * the texts file has an entry for every value the schema lists for the fields of §7;
  * the limits of §12 the page applies itself (request size, map name, rotation tolerance) are
    the service's;
  * `O11` in `capabilities`, the operator reads in `/api/openapi.json`, the console's line in
    `SKILL.md` (api.md §10).
* **Logic** (Node's built-in test runner, version 20 or later, with no package installed;
  started by a test of the offline suite, skipped when `node` is not installed). Everything
  the console computes from a body lives in modules that touch no page element, and is tested
  there:
  * decoding a binary array of every `dtype`, with its shape, NaN included;
  * grid cell to map and back; `pixel_to_map` and its inverse; map to screen and back at
    several zooms, within the accuracy of §4;
  * heading, pitch, roll and height of §6, the near-vertical case included;
  * an object's footprint and box corners, and a camera's frustum corners;
  * the labels left out where they would overlap (§4), the layers of §5, and that nothing of a map
    stays when another is selected, their versions and object counts equal;
  * the comparison of two versions and the measured distance with its sigma (§4);
  * the `voxel_m` of §5 and the number formats of §10;
  * the fragment of §3, written and read back, with names that hold `&`, `#`, `/`, spaces and
    non-ASCII letters;
  * the limits of §9 against a fake clock and a fake `fetch`: periods, the hidden page, the
    back-off, one heavy read at a time, 4 in flight, the 5 s and 30 s spacings, no second
    request for a kept answer, the cancelled selection, every path within api.md §2 and
    `?version=` on every versioned read;
  * an unknown field and an unknown enum value are shown, not dropped;
  * of §12: the size, focal length and orientation read from JPEG and PNG headers; the cameras
    proposed, one per image size, and a map's own reused; the order of the names; the checks of
    a map name, a priors file, labels and a height; the request built, valid against the
    schema; the split, its order and its stop at a failure; what disables each write; the
    dialogs' confirmations, a single submission, and the content kept after an error.
* **In a browser** (the `browser` marker, through Playwright, skipped when it or the browser is
  missing), against the service with its offline mapper double:
  * every view draws with no script error and no refused load;
  * on the `image` base layer an object's overlay lies on the footprint the bird's-eye image
    draws, within 2 pixels of the image (measured with one image pixel drawn as one screen
    pixel: the image's own outline is no finer than its pixels);
  * a frame name and a label that hold markup are shown as text;
  * a link restores its selection; follow moves to a new version and pinned stays;
    `version_gone` is told;
  * the requests of a session that only views are all `GET` and within the reference session of §9;
  * every control is reached with the keyboard;
  * a map is created from files, extended and deleted through the dialogs of §12, a dialog keeps
    the focus and gives it back, and a queued job is cancelled;
  * the first view of §10: a link to a map of 500 keyframes (a synthetic one, committed
    through the mapper double) has its plan view drawn with keyframes and objects within 3 s
    of the navigation's start.
* **Measured from a client** (evaluation.md): `operator.lists_latency`,
  `operator.frame_image_latency` and `operator.console_load`.

## 12. Changing maps

The operator can create a map, add images to one, delete one and cancel a job (U7, U8). Each is
a request of the public API, sent only when the operator uses the control that names it.

* **Requests.** An update, on a new name or an existing map; the same with `dry_run=1`; the
  deletes of a map and of a job (api.md §4, §5). Nothing is sent when a dialog opens or while
  a field changes, and nothing is sent again by itself.
* **The robot's jobs.** Operator jobs take their turn with the robot's (high_level_spec.md §8).
  Before an update the console lists the active jobs of every map, and when the target map has
  one the operator must confirm. A map with an active job cannot be deleted (`map_busy`): the
  dialog says so and lists the jobs.
* **Unavailable.** An action whose group is missing, or that needs an inference server that is
  not ready, is disabled with the reason. The form can still be filled in.
* **Errors.** A refusal shows its `code` and `message`. The form keeps its content after any
  error, rejection or closing, until the operator clears it or a job has committed it. A write
  that got no answer is told as such: it may have been received.

**Update form.** One form serves a new map and an existing one.

* **Name.** Checked by the service's rule. A name already taken is refused, one that differs only
  by case included, and adding to that map is offered.
* **Images.** Chosen or dropped, JPEG or PNG, listed with a thumbnail, size and a control to
  remove each. They are sent in the natural order of their file names or its reverse, since a
  later frame wins (api.md §3). A name the map already holds is told, and can be replaced.
* **Orientation.** The service ignores a photo's EXIF orientation. The console turns such a photo
  upright before sending it, unless the operator declines; never one with a pose, which is the
  pose of the stored pixels.
* **Cameras.** One per image size and lens. Proposed in this order: a camera the map holds for
  that size, the photo's EXIF focal length, a horizontal field of view labelled as a guess. The
  operator may type calibrated values with distortion, and a camera height with its sigma. A new
  camera gets an id of its own values, so it never conflicts with one the map holds.
* **Priors.** An optional JSON file, an object of image file name to `Prior` (api.md §3), checked
  before sending. The form says in plain words that images from a camera turning on the spot are
  usually rejected without poses.
* **Labels.** Optional, as api.md §3.
* **Check first.** The dry run shows each image's prediction in one short plain line,
  whether the update would be accepted, and what to try. Mark each `prediction_uncertain`
  image and warn beside the overall prediction that the full pose check may change acceptance.
  The check is marked outdated once the form
  changes.
* **Always in sight.** What the form is doing, the result of a check, an error and why a button
  is disabled are told beside the buttons, whatever is scrolled; the details are brought into
  view when they arrive.
* **Sending.** One update at a time, with its upload progress, then its job in the jobs view. The
  map is selected when it commits; a pinned version stays.
* **Large sets.** Images beyond the service's request limit are sent as several updates, in
  order, each after the one before has committed, telling which is under way. The first that
  fails stops the rest, which stay in the form. The dry run covers the first part only.

**No map.** Where a view would show a map and there is none, or none is chosen, it says so and
offers a new one.

**Deleting a map.** A dialog names the map, its kept versions, keyframes and objects, and says
that it cannot be undone. The delete is enabled once the map's name is typed. Afterwards no map
is selected and nothing read from the deleted one is kept.

**Cancelling a job.** Confirmed in a dialog that says the job may be the robot's.

**Dialogs.** Modal: the focus stays inside, Escape closes, and the focus returns to the control
that opened the dialog.
