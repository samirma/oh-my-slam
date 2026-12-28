# Operator console

Part of the [high-level specification](../high_level_spec.md) (§2 operator contract, §6). The
console and the two reads it needs (api.md §10) are group **O11**, added in oms/2.20.

## 1. Purpose and limits

The console is a web page, served by `server.sh`, on which the **operator** (the person who runs
the robot) checks the map the robot acts on: what it holds, how far its numbers can be
trusted, what each update did to it and where the images of the last one were taken from (§14), and
what the service is doing. The operator also makes, extends and deletes maps on it (§12), and
locates images in one (§13).

* **Not a second client.** The console adds no map feature. Everything it shows comes from the
  public API of api.md: the reads the skill's scripts use, the two operator reads (api.md §10)
  and locate. It has no private route. A number on the screen is a number of a response body,
  with its unit; the few values the console computes itself are defined here (§4, §6).
* **Changes only on request.** The console changes a map only by the actions of §12 and by
  the update option of §13, each started by the operator; viewing changes nothing. It sends no
  frame analysis.
* **Cameras.** The only camera poses the console shows are those of the images the operator gives
  (§13) and of the images of the map's last update (§14; high_level_spec.md §5, Camera poses). Of
  that update the views draw the **last cameras** only: each of its cameras, at its newest placed
  image (not `rejected`). The map's keyframes appear only as counts and by name.
* **Not needed by the robot.** The service behaves the same whether the console is open or
  not, within the load bound of §9, until the operator uses an action of §12 or §13.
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
  still works: reads of a map never need it (inference.md).
* **Capability.** `GET /api/health` lists `O11` when `/ui/` and the operator reads are served.
  The console reads `capabilities` and disables, with the reason, a part whose group is
  missing: the last cameras (O3 or O3-jobs), locating images (O5), grid and points (O6), objects
  (O8), the actions of §12 and the update option of §13.
* **Access.** As the API: the LAN is trusted, there is no authentication (api.md §1). The
  console gives no right the API does not: whoever can open it can already change a map through
  the API.
* **Browsers.** The current Safari, Chrome, Edge and Firefox, on a desktop or a tablet, from
  768 px of width. The 3-D view needs WebGL 2; without it that view says so and the others
  work.

## 3. Page: selection, status bar, links

* **Map picker.** Lists the maps of `GET /api/maps`: name, keyframes, objects, the age
  of its last commit (`updated_at`), and whether a job is active. Newest commit first, with a text
  filter. A service with one map shows it selected.
* **Current state.** The console shows the map's current state and moves on by itself after each
  commit, within the limits of §9. The latest `updated_at` that any answer about the map gave,
  a job's included, is the current one. Whatever is drawn from a read of the map with an earlier
  `updated_at` is marked **stale** until its new read arrives. Each panel gives the `updated_at` of
  its body.
* **Status bar.** Always visible once a map is selected. It shows, from the map summary and
  health:
  * the map and the age of its last commit;
  * `scale_source` and `scale_sigma_rel` (as a percentage), as prominent as the map's name. The
    scale is marked **weak** when `scale_source` is `monocular` or `scale_sigma_rel` is above
    0.10;
  * a warning that the map may be tilted, with the angle, when the summary's `prior_gravity`
    exceeds its limit;
  * `floor_z_m`, the keyframe count with the provisional ones apart, and the object count;
  * the map's active job, with its state and progress;
  * the service and inference states. When the service does not answer, a banner says since
    when, and what is on the screen stays, marked stale.
* **Views.** Plan (§4), 3-D (§5), jobs (§7) and service (§8). The plan and 3-D views
  have side lists of the map's objects, passages, regions and frontiers; an item chosen in a
  list or in a view is highlighted in both and opens its detail panel (§6).
* **Links.** The selection is the URL's fragment:
  `#map=<name>&view=<plan|3d|jobs|service>&select=<kind>:<id>&job=<id>&last_camera=off`,
  each value percent-encoded. Opening such a URL restores the selection, so the skill or a
  person can hand over a link to exactly what should be looked at. Unknown keys and kinds are
  ignored. `last_camera=off` is there while the switch of §14 is off; without the key, or with
  another value, the switch is on.
* **Raw body.** Every panel can show the JSON body it was drawn from, `schema` included. The
  base64 text of a binary array (`data`, api.schema.json `Binary`) may be cut to its first
  characters, with its full length stated beside it. The `T_map_cam` of a job's `inputs[]` is left
  out, and the panel says so, but for the input images' own (§7, §13) and, in the last cameras'
  panel, those of that update (§14). No other value is shortened or left out.
* **Later minors.** A field the console does not know is shown in its panel by name with its
  raw value, and an enum value it does not know as that value; neither is dropped. Removing a
  field from a body never breaks the console: the row that showed it is absent.

## 4. Plan view

The map seen from above: map +x to the right, +y up, as the bird's-eye image.

* **Base layer**, one of:
  * `image`: the bird's-eye PNG, placed by the `pixel_to_map` and dated (§3) by the `updated_at`
    of its own text metadata (map.md §8). The metadata read serves its panel only: a commit
    between the two reads can make them differ;
  * `state`: the grid's `state` layer: unknown, free, occupied. A drop (`floor_observed` 3) is
    drawn apart from other occupied cells. A free cell is drawn differently for floor observed
    (1), free by rule (2) and floor not observed (0);
  * `height`: the `height_m` layer on a colour scale with its legend from 0 to `height_cap_m`;
    NaN cells are empty and drop cells (negative) have their own colour;
  * `observations`: the `observations` layer on a colour scale with its legend.

  Grid cells are drawn unsmoothed. Cell `[row, col]` covers map x from
  `origin_m[0] + col × cell_m` and y from `origin_m[1] + row × cell_m`, one cell wide.
* **Overlays**, each switched on or off, each with a legend entry:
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
  * **input images**: the camera of each image located (§13), as its frustum (§15), with its
    name and an optional circle of radius `sigma_pos_m`;
  * **last cameras**: those of the map's last update (§14), with the same parts, their names by
    §14, Names; their switch is that of §14;
  * the map origin with its axes, a scale bar, and optional 1 m lines.
* **Labels.** A label that would overlap another is left out, and the legend says so. The input
  images' cameras keep theirs first, in the order sent, then a last camera that is alone (§14,
  Names), passages, regions, objects, surfaces and frontiers. The label of the selected item and of
  the one under the pointer is always drawn.
* **Accuracy.** An overlay is drawn within one screen pixel of its map position at every zoom. On
  the `image` base layer the overlays therefore lie on the footprints the bird's-eye image
  already draws.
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
* **Moving about.** Pan, zoom by wheel or pinch, and a reset that fits `bounds_m`.

## 5. 3-D view

The map in three dimensions, z up.

* **Points.** One read of `GET …/points` over the summary's `bounds_m`, with `max_points`
  200 000 and `voxel_m` = L / 250 rounded to the centimetre and limited to 0.01–0.10 m, L being
  the longest side of the bounds. The view states the number of points, `voxel_m` and
  `truncated`. Points are coloured by their `rgb` (default), by object (the display `color` of
  the objects read's record with that `object_id`; mid-grey for the others) or by height above
  `floor_z_m`.
* **Closer look.** On request, one more read at `voxel_m` 0.01 inside a 1 m cube centred on the
  selected object, or on the view's centre, drawn with the overview. One such box at a time. This
  is how an object to be grasped is checked.
* **Cameras.** Those of the images located (§13) and the last cameras (§14), as their frustums
  (§15), in the colours of the plan view, with their names (a last camera's by §14, Names).
* **Objects.** Each record as a box of `size_m` about `centre_m`, turned by `yaw_deg` about
  z, in its `color`, with its label. `struck` records are hidden unless asked for.
* **Layers.** The input images' cameras, the object boxes and the object labels are each switched
  on or off (on by default), and the last cameras by the switch of §14; what is switched off
  cannot be picked and has no legend entry. The size of the points on the screen can be set, from
  1 to 8 px.
* **References.** The floor at `floor_z_m` as 1 m squares, and the map axes at the origin:
  x red, y green, z blue.
* **Clip.** A height above which points are hidden, set in the browser with no request. By
  default, and with the slider fully raised, no point is hidden: the view shows the map's full
  height, also after it has grown taller.
* **Moving about.** Orbit with z kept up, pan, zoom, a top view and a fit to the bounds. A
  click selects an object or a camera (§15, Selecting).
* **Another map.** Selecting another map clears everything of the previous one at once, in this
  view and in the plan, the cameras included, and fits the view to the new map's bounds when
  they are read. A commit of the same map leaves pan, zoom and orbit as they are, in both views.

## 6. Detail panels

* **Camera pose**, of an input image (§13) and of an image of the last update (§14). `sigma_pos_m`
  and `sigma_rot_deg`, and from `T_map_cam`, with f, r and d the camera's z, x and y axes in the
  map frame:
  * position x, y, z, and height above the floor, z − the summary's `floor_z_m`;
  * heading: atan2(f_y, f_x), counter-clockwise from +x; not given when f is within 5° of
    vertical;
  * pitch: asin(f_z), positive upward;
  * roll: atan2(r_z, −d_z), 0 when the image's horizontal is level.
* **Object.** Every field of the record (map.md §5): `id`, `label`, `label_scores`,
  `detected_as`, `score`, `detection_votes`, `state`, `centre_m`, `size_m`, `yaw_deg`,
  `sigma_centre_m`, `extent_seen` per axis, `mean_rgb` as a swatch beside the display `color`,
  `moved_from_m`, `region`, `supported_by` and
  `inside_of`, the last three as links to what they name.
* **Surface, region, passage, frontier.** Every field of the record, with ids as links. For a
  support surface and a passage, each uncertainty is shown beside the estimate it belongs to,
  never the estimate alone (high_level_spec.md §9): `height_m` with `sigma_height_m`, `polygon_m`
  with `sigma_polygon_m`, `centre_m` with `sigma_centre_m`, `width_m` with `sigma_width_m`, and
  `jambs_m` with `sigma_jambs_m` (when those sigma fields are present).
* **Camera model.** The summary's record of a camera, which has no position: intrinsics, image
  size, `distortion`, `depth_scale_m`, `height_above_floor_m` with `height_sigma_m`, and
  `body_mount`.

## 7. Jobs view

* **List.** The jobs of `GET /api/jobs?limit=50`, of every map or of the selected one
  (`?map=`): state, map, start, duration, frames sent, status counts, `accepted`,
  `failed_checks`, `error_code` and `updated_at`. Active jobs first, then the newest.
* **A job.** From `GET /api/jobs/{id}`:
  * state, `progress`, `eta_s`, `created_at`, `ended_at`, `updated_at`;
  * `scale_source`, `scale_sigma_rel`, and `timings_s` as a table of every stage it holds;
  * `focal_warnings` (oms/2.23), when present, as a table with a warning in plain words;
  * `error`: `code`, `message`, `retryable`, `details`.
* **Inputs.** One row per frame sent, in request order, with every field of its input status
  (api.md §4): `name`, `camera_id`, `status`, `reason`, `detail`, `inliers`, the sigmas, the prior
  residuals (as placed and as sent), `inlier_floor_share`, `depth_scale`, `stereo_scale`,
  `body_link`, and the fields a reason brings (`min_distance_m`, `scene_distance_m`,
  `duplicate_of`, `depth_inconsistent_with`), and `group_seed` (oms/2.26), a null one with what
  it means. Its `T_map_cam` is not shown, in the row or in the raw body, but for the input
  images' (§13): those of the last update are in the last cameras' panel (§14).
  * A row that is not `registered` is highlighted, and the rows can be filtered by status.
  * `status`, `reason` and `detail` are followed by one line of plain words saying what
    happened to the frame and what it contributes to the map.
* **Quality report.** `accepted` and `failed_checks` first, then every field of `quality`
  (map.md §4), numbers with their units, and its lists (`rotation_pairs`, `depth_pairs`,
  `suspect_keyframes`, `reregistered`, `replaced`, `height_inconsistent`,
  `floor_inconsistent`) as tables. A `prior_gravity` beyond its limit is told in plain words at
  the top of the job, with the angle and the limit.
* **Texts.** The plain words for each value of a job's state, an input's `status`, `reason`
  and `detail`, `failed_checks`, `prior_gravity`'s `state`, a body link's `state` and `reason`,
  a locate's `reason`, an object's `state` and a passage's `kind` are data, one JSON file of the
  console. Every value the schema lists has an entry (§11).
* **Active jobs.** A queued or running job is polled (§9). It can be cancelled (§12).
* **No commit.** A job that ended without a commit is followed by what to try, in plain words
  chosen from its inputs' reasons and `failed_checks`; one that was to make a new map says that
  no map was created.

## 8. Service view

From `GET /api/health`:
* the service state and its build `version`;
* the inference server's state, device, memory in use against its cap, and error;
* each reported lane's state, queue length and oldest item's age (`worker` alone suffices
  before `O3` is claimed, inference.md);
* `capabilities`;
* `timings`: per kind, median, p90, count and source.

## 9. Load on the service

The console must never slow the robot's client. These limits hold per open page.

* **Viewing only reads.** Apart from the actions of §12 and §13, every request is a `GET` of a
  route of api.md §2. So viewing never enters a lane, never needs the inference server and never
  waits for an update (high_level_spec.md §8).
* **No held requests.** The console never sends `wait_s`.
* **Light reads** are the only ones polled: health, the map list, the selected map's summary,
  the job list and the watched job.
  * Each is sent at most once every 2 s, and only while the part that shows it is open.
  * For the last cameras (§14), the open plan or 3-D view needs the job list of the selected map
    (`?map=<name>&limit=50`). One job list is polled at a time: that of an open dialog (§12) comes
    first.
  * Nothing is polled while the page is hidden.
  * After a failed poll the period doubles, up to 30 s, and returns to 2 s at the first
    success.
* **The last cameras' job** (§14) has ended, so it is read once: its answer is kept while its map
  is selected. A failed read is sent again with the periods of a failed poll.
* **Heavy reads** are those of a map's content: objects, grid, bird's-eye image and metadata, and
  points.
  * They are sent only for the part that is open, one at a time.
  * An answer is kept in the page, and the same read is not sent again while its `updated_at` is
    the map's current one (§3).
  * A map whose `created_at` changed was deleted and made again by another client. Nothing read
    from the earlier one is kept, its input images (§13) and last cameras (§14) included: the
    console says so and shows the new one.
  * After a commit the open part's heavy reads are sent again no more often than once every 5 s,
    and the points read no more often than once every 30 s. Until then the part is stale (§3).
  * The grid is read with the default parameters and at most one custom set at a time (§4).
* **In flight.** At most 4 requests at once. When the selection changes, the reads of the
  previous selection are cancelled or their answers dropped. A write (§12) or a locate (§13) is
  not counted: one update, dry run or locate at a time.
* **Reference session.** The most one page asks while it only views and follows a map, with a job
  watched. The evaluator replays it to measure `operator.console_load` (evaluation.md):
  * every 2 s: health, the map list, the map summary, the job list with `limit=50`, and the
    watched job;
  * at each commit, at most every 5 s, one after another: objects, the default grid, the
    bird's-eye metadata and its PNG;
  * at each commit, once: the job that made it;
  * at each commit, at most every 30 s: points over the bounds with `max_points`
    200 000.

## 10. Legibility

* **Theme.** A dark page on the background `#1d2027`, the one the objects' display colours are
  defined against (`README.md`, Display colours). The page's text has a contrast of at least
  4.5:1 with its background, and its controls and legend marks at least 3:1. The console's own
  palette (grid states, the input images' cameras, the last cameras, the two colour scales) is
  recorded in `README.md`.
* **Grid states.** The colours of unknown, free and occupied cells differ pairwise by a
  contrast of at least 3:1.
* **Over a base layer.** A base layer has light and dark places. Every mark, line and label
  drawn over one has an edge of the opposite lightness, so it reads on both.
* **Never by hue alone.** In every view that draws them, states that matter are also told
  apart by shape, fill or dash: an input image's camera and a last one, whether each is stale and
  whether its pose is `kept_at_prior` (§15), partial extents, `struck` and `moved` objects, drops,
  free cells whose floor was not observed, narrow passages.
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
  plan view is drawn with its objects: at most 3 s on the LAN.

## 11. Tests

The console's scripts are not part of the Python coverage measure (high_level_spec.md §10).
They are tested in three ways.

* **Served files** (offline unit tests of the package, no browser):
  * the routes, media types and headers of §2, the redirect, 404, 405 and the escaping path;
  * no file of the console names another origin (a `src`, `href`, `url(` or address with a
    scheme or `//`), XML namespace names and vendored files' comments apart;
  * the console's own scripts send requests through two functions of one module: one issues a
    `GET`, the other only the writes of §12 and the locate of §13; nothing else calls `fetch`,
    `XMLHttpRequest`, `WebSocket`, `EventSource` or `sendBeacon`, the page has no form, and no
    script names `wait_s`;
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
  * the grid cell under a map point; map to screen and back, and a grid layer and the bird's-eye
    image placed on the screen, at several zooms, within the accuracy of §4;
  * the bird's-eye image's place and `updated_at` read from the PNG's own text metadata, also when
    a commit between the two reads gave the metadata read another `pixel_to_map` and `updated_at`;
  * heading, pitch, roll and height of §6, the near-vertical case included;
  * an object's footprint and box corners;
  * of §15: a frustum's apex and corners in the map from a pose and a lens, for a camera that looks
    level, straight down, straight up and one that is rolled; the same corners whatever the pan,
    zoom or orbit of the view; its edges in the plan, their length in step with the plan's scale;
    each source of the lens, with a map of one camera and of several, with and without `camera_id`;
    what a click selects inside one frustum, on its edge, beside it, and where several lie; the dash of
    a camera that is stale, `kept_at_prior`, both and neither, and the fill of each kind;
  * the labels left out where they would overlap (§4), the layers of §5, and that nothing of a map
    stays when another is selected, their `updated_at` and object counts equal, or when it is made
    again under its name (§9);
  * the measured distance with its sigma (§4);
  * the `voxel_m` of §5 and the number formats of §10;
  * the fragment of §3, written and read back, with names that hold `&`, `#`, `/`, spaces and
    non-ASCII letters, and the switch of §14 on, off, absent and with an unknown value;
  * what is current and what is stale (§3), from answers whose `updated_at` differ and arrive in
    any order;
  * the limits of §9 against a fake clock and a fake `fetch`: periods, the hidden page, the
    back-off, one heavy read at a time, 4 in flight, the 5 s and 30 s spacings, no second
    request for a kept answer, the cancelled selection, and every path within api.md §2;
  * an unknown field and an unknown enum value are shown, not dropped, and the console knows every
    field the schema gives a job and an input status;
  * of §12: the size, focal length and orientation read from JPEG and PNG headers; the cameras
    proposed, one per image size, and a map's own reused; the order of the names; the checks of
    a map name, a priors file, labels and a height; the request built, valid against the
    schema; the split, its order and its stop at a failure; what disables each write; the
    dialogs' confirmations, a single submission, and the content kept after an error;
  * of §13: the request built for one image and for several, with the option off and on, valid
    against the schema; images over the request limit; for one image and for several with
    different outcomes, the list, the part shown and the pose drawn after each outcome of the
    locate and of the job, a job the gate rejected with a pose in its input included; an error
    and a missing answer, which draw nothing new; what clears them, all together, and what marks
    each stale, one that the job did not place beside others that it did included; the form emptied
    by the job's commit whatever is drawn by then, and kept when changed since;
  * of §14: the job chosen from a job list, with rejected, failed, cancelled and active jobs, a
    newest job that placed no image, and a job of a deleted map of the same name; the image drawn
    for each camera, with one camera and with several whose images alternate, a camera's newest
    image rejected, all of a camera's rejected, inputs without `camera_id`, and a rejected image
    with the name of another; all of them replaced by a newer job's; the panel's list with the
    images it says are drawn, its choice of a drawn one, with and without newer rejected images of
    its camera, of a placed one that is not drawn, the newer one named and no frustum selected, and
    of a rejected one, and what it shows after a newer update; the names written for one camera and
    for several; the line beside the switch, with as many images as cameras and with more; each
    reason there is none, with the list or the chosen job's read pending and failed, an empty list,
    and only jobs that did not commit; when they are stale and when one is `kept_at_prior`; the
    poses in the raw body of their panel and of the jobs view; with the switch off no request for
    them, with it on one read of each job and one job list polled at a time.
* **In a browser** (the `browser` marker, through Playwright, skipped when it or the browser is
  missing), against the service with its offline mapper double:
  * every view draws with no script error and no refused load;
  * on the `image` base layer an object's overlay lies on the footprint the bird's-eye image
    draws, within 2 pixels of the image (measured with one image pixel drawn as one screen
    pixel: the image's own outline is no finer than its pixels);
  * a map with neither an input image nor a last camera shows no camera in the plan, in 3-D or in
    a list; two images located together without the option show both cameras in both views and
    leave the map's `updated_at` as it was; with the option their job is in the jobs view, and
    after the commit both poses drawn are the job's, with a last camera at the place of each
    camera's newest one and the panels of all within reach; a rejected image shows its reason and no
    camera;
  * after an update of twelve images, six of each of two cameras, sent by another client, two last
    cameras are drawn in both views, each at its camera's last image, with their legend entry and
    panel, each selectable in both, and the views show the new state; the panel lists the twelve,
    and choosing one that is not drawn draws nothing more; a second update, with the newest image of
    one camera rejected, replaces both, that camera at its newest placed image, with no action of
    the operator. Switched off in one view, the cameras are gone from both, also after a reload,
    until they are switched on;
  * panning and zooming the plan, and orbiting, panning and zooming in 3-D, leave every frustum on
    the map points it had, those points projected as any other of the map;
  * in 3-D a camera behind a wall is seen through it, fainter;
  * a frame name and a label that hold markup are shown as text;
  * a link restores its selection;
  * the requests of a session that only views are all `GET` and within the reference session of §9;
  * every control is reached with the keyboard;
  * a map is created from files, extended and deleted through the dialogs of §12, a dialog keeps
    the focus and gives it back, and a queued job is cancelled;
  * the first view of §10: a link to a map of 500 keyframes (a synthetic one, committed through
    the mapper double) has its plan view drawn with its objects within 3 s of the navigation's
    start.
* **Measured from a client** (evaluation.md): `operator.lists_latency` and
  `operator.console_load`.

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
  later frame wins (api.md §3). A name can be changed: the check and the job tell one the map
  already holds as `duplicate` (api.md §4).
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
  map is selected when it commits.
* **Large sets.** Images beyond the service's request limit are sent as several updates, in
  order, each after the one before has committed, telling which is under way. The first that
  fails stops the rest, which stay in the form. The dry run covers the first part only.

**No map.** Where a view would show a map and there is none, or none is chosen, it says so and
offers a new one.

**Deleting a map.** A dialog names the map, its keyframes and objects, and says
that it cannot be undone. The delete is enabled once the map's name is typed. Afterwards no map
is selected and nothing read from the deleted one is kept.

**Cancelling a job.** Confirmed in a dialog that says the job may be the robot's.

**Dialogs.** Modal: the focus stays inside, Escape closes, and the focus returns to the control
that opened the dialog.

## 13. Locating images

"Locate images" shows where the camera of each image given stands in the chosen map (U9), by the
locate of api.md §6.

* **Input.** One or more JPEG or PNG files, with their cameras and optional priors, all as in the
  update form (§12: Images, Orientation, Cameras, Priors), without its warning about a camera
  turning on the spot. They go in one request: when they exceed the service's request limit nothing
  is sent, and the form says so.
* **Add these images to the map.** A control, off by default: it is the request's `update_map`.
  * Off, the images are only located, and the map does not change.
  * On, they are located and also sent as one update. The rules of §12 for an update then apply: the
    active jobs and their confirmation, and an unavailable action.
* **Sending.** Only when the operator presses the control, once.
* **Errors.** The Errors rule of §12 applies to every locate, with the option on or off, and
  nothing new is drawn. With the option on, a request that got no answer is told as one that may
  have started a job.
* **Located.** The camera of every located image is drawn in the plan (§4) and in 3-D (§5), all in
  one colour that no other mark has, each with its name.
* **Rejected.** The `reason` is told in plain words and nothing is drawn for that image.
* **Panel.** With several images, a list gives every image of the request, in the order sent, with
  what came of it, and says how many were located. Choosing one in the list, or its camera in a
  view, shows that image's part. Until one is chosen, the part shown is that of the first located
  image, or of the first image when none was located. An image alone is shown without a list. An
  image's part gives its name, the `updated_at` it was located at, the camera pose with its sigmas
  (§6) and `ambiguity`. A non-null `ambiguity` is a warning in plain words, with the distance and
  angle to the other place that fits.
* **With the update.** The job is shown in the jobs view (§7).
  * Once it commits with a pose for an image, the pose drawn for it is the job's: its `T_map_cam`
    and sigmas, as of the job's `updated_at`, with the input's `status` in plain words. This holds
    for an image that locate rejected too. The job gives no `ambiguity`: the locate's stays, marked
    as the locate's.
  * When the job ends without committing a pose for an image (the job rejected, failed or
    cancelled, or the image rejected), the panel says why, and that the image was not added. The
    pose a rejected job would have committed (api.md §4) is not drawn. A located pose stays drawn.
  * The job is followed to its end, also once the images are cleared or replaced or another map is
    chosen: its commit empties the form (§12, Errors), unless the operator has changed the form
    since. Outside the jobs view, the console tells what the job did only for images not yet
    cleared, the rejected ones included.
* **Stale.** A camera is marked stale once the map's `updated_at` is later than that of its pose:
  the image is not located again by itself.
* **Cleared**, all of them together, by the operator, by the answer to the next locate, whatever
  its images' status, or by choosing another map. An error or a missing answer clears nothing.
  They are not part of the URL's fragment (§3).

## 14. Last cameras

The console shows where each camera of the selected map's last update stood at its newest placed
image (U10), whoever sent the update; normally it is the robot's.

* **Switch.** One control for all of them, in the plan and in 3-D, on by default, for every map. It
  is kept in the URL's fragment (§3), so it survives a reload and goes with a shared link. Off, the
  cameras are not drawn and have no legend entry and no panel, and no request is sent for them.
* **The update.** From the map's job list (api.md §10), the job with the latest `updated_at` among
  those that:
  * are `committed`: a rejected, failed or cancelled job gives no pose, and a dry run is no job;
  * placed an image: `statuses` counts at least one that is not `rejected`;
  * are of this map, not of a deleted one of the same name: their `updated_at` is not before the
    map's `created_at`.
* **One frustum per camera** (§15), that of its newest placed image: among that job's `inputs`
  (`GET /api/jobs/{id}`), the last one of the camera, in request order (api.md §3), that is not
  `rejected`. The camera is the input's `camera_id`; inputs without one (a job before oms/3.2) count
  as one camera. An update of six images of each of two cameras thus shows two frustums, and none
  shows more than it had cameras. A camera whose images were all rejected has none.
* **Replaced together.** The cameras of a newer update replace all those drawn, at once, with no
  action of the operator. None of an earlier update stays among them, and there is no trail or
  list of earlier ones.
* **Names.** A last camera's name in a view is that of the image drawn. One camera alone has it
  written. Of several, only the selected one and the one under the pointer have, so that they do not
  cover the other labels.
* **At an input image's place.** This is the normal result of adding located images to the map
  (§13): their job is then the last update. At each camera's newest placed image both are drawn, the
  input image's camera and the last one, each with its legend entry.
* **Panel.** Opened by selecting a camera in either view, or by the line beside the switch; the
  selection is not part of the URL's fragment.
  * It gives the update's age since `updated_at` and a link to the job.
  * When the update had several images, it lists them all in request order, each with its `status`,
    a rejected one with its `reason` too, and says in words which are drawn. Choosing one shows its
    part and selects its frustum; when it is not drawn, no frustum is selected and none is added.
    Until one is chosen, no part is shown. An image alone is shown without a list.
  * An image's part gives its name; its `status`, `reason` and `detail` in plain words, and for
    `kept_at_prior` that the images did not confirm the pose; and, unless it is `rejected`, the
    camera pose with its sigmas (§6) and, where it applies, that the lens is not known (§15). The
    part of a placed image that is not drawn says that a newer image of its camera is, and names it;
    that of a drawn one says when newer images of its camera were rejected.
  * When a newer update replaces the cameras, an open panel moves on to it, with no image chosen.
* **Stale.** The cameras are marked stale while the map's current `updated_at` (§3) is later than
  that of every job in the list theirs was chosen from, or while the newly chosen job is still being
  read.
* **Beside the switch**, while it is on, one line gives the number of cameras drawn, the number of
  images the update had when it is larger, and the update's age, and opens the panel. When
  there is no last camera it says why, in plain words, by the first that holds:
  * the map has no committed update yet (the map list does not name it);
  * the job list, or the chosen job, is not read yet or could not be;
  * the list is `truncated`, and no update among the map's 50 newest jobs placed an image;
  * the list holds committed jobs of this map, but none placed an image;
  * no update was committed in the last 24 hours, the time a job is kept (api.md §4). This is also
    the reason when the list is empty or holds only jobs that did not commit. The cameras go away
    when their job leaves the list.

## 15. Camera frustums

Every camera the console draws, an input image's (§13) or a last one (§14), is drawn as its
frustum, the same one in the plan (§4) and in 3-D (§5).

* **Shape.** It is given in map coordinates. Its apex is the position in `T_map_cam` and its axes
  are that pose's rotation; its opening is that of the lens (distortion is not drawn); its depth
  along the optical axis is one length in metres, the same for every camera and every map.
* **Lens.** The `fx`, `fy`, `cx`, `cy`, `width` and `height` of the camera that took the image:
  * for an input image, the camera it was sent with;
  * for a last camera, the record in the map summary's `cameras` that the input's `camera_id` names
    (api.md §4). A job without `camera_id` (before oms/3.2) takes the map's camera when the map has
    exactly one;
  * when these give none, a nominal lens, and the panel and the legend say that the lens is not
    known.
* **Fixed in the map.** Moving, turning or zooming a view changes neither the pose of a frustum nor
  its size in metres: it looks larger or smaller only as the map around it does. It has no least
  size on the screen, and no part of it turns towards the viewer. Only the width of its lines, their
  dashes and its label may be set in pixels.
* **In the plan** it is seen from above: all its edges, projected on map x and y. A camera that
  looks straight down or up thus shows the rectangle of its image around its position.
* **In 3-D** it is drawn in perspective. What other things hide of it is drawn too, fainter, so a
  camera behind a wall is still found.
* **Told apart.** A last camera and an input image's differ in colour and in fill, so that both are
  seen where they coincide. A stale camera and one whose pose is `kept_at_prior` each have a dash of
  their own, and one that is both a third.
* **Selecting.** A click anywhere on a frustum as drawn, its inside and its hidden part included,
  selects that camera. Where several lie, an input image's comes before a last one, then the one
  whose centre, the mean of its apex and four corners as drawn, is nearest to the click; the lists
  of the panels (§13, §14) and the line beside the switch (§14) reach every one.
