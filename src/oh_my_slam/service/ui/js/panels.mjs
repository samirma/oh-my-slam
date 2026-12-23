// The side lists and detail panels (ui.md §6), the jobs view (§7), and the versions and
// service views (§8). Every panel names the map_version of its body, shows its raw body, and
// shows unknown fields by name with their raw value.

import * as g from './geom.mjs';
import * as fmt from './format.mjs';
import { INPUT_LINE, MAP_ENTRY_KNOWN, columns, frameLine, has, inputColumns, inputTableColumns, inputText, inputsWith, jobDuration, joinPresent, levelWarning, orderJobs, qualityReport, rawValue, rows, words } from './fields.mjs';
import { jobOutcome, say, writeOff } from './compose.mjs';
import { adviceList } from './update_form.mjs';
import { button, fieldList, fill, h, keptDetails, rawBody, recordTable, table } from './dom.mjs';

const imageUrls = new Map(); // a keyframe image's body (Blob) -> its object URL

function panel(title, version, ...body) {
  return h('section', { class: 'panel' },
    h('h2', {}, h('span', {}, title), version !== null && version !== undefined ? h('span', { class: 'version' }, `map_version ${version}`) : null),
    body);
}

function state(r, what) {
  if (!r || r.state === 'none') return h('p', { class: 'empty' }, `No ${what}: choose a map.`);
  if (r.state === 'off') return h('p', { class: 'muted' }, `${what}: not served by this service (capabilities).`);
  if (r.state === 'error' && !r.body) return h('p', { class: 'error' }, `${r.error.code}: ${r.error.message}`);
  if (r.state === 'loading' && !r.body) return h('p', { class: 'loading' }, `${what}: loading…`);
  return null;
}

function link(text, onclick, key) {
  return h('a', { href: '#', 'data-key': key, onclick: (e) => { e.preventDefault(); onclick(); } }, text);
}

function swatch(rgb) {
  const s = h('span', { class: 'swatch', 'aria-hidden': 'true' });
  if (Array.isArray(rgb)) s.style.background = `rgb(${rgb.join(',')})`;
  return s;
}

// The top-level fields of a body that the console knows (api.schema.json), per body drawn as a
// list: every other one is shown by name with its raw value (ui.md §3 "Later minors").
const FRAMES_KNOWN = ['schema', 'map', 'map_version', 'frames'];
const OBJECTS_KNOWN = ['schema', 'map', 'map_version', 'objects', 'surfaces'];
const VERSIONS_KNOWN = ['schema', 'map', 'latest_version', 'versions'];
const JOBS_KNOWN = ['schema', 'jobs', 'truncated'];
const MAPS_KNOWN = ['schema', 'maps'];
export { MAP_ENTRY_KNOWN };

// The fields of `body` the console does not know, by name with their raw value; none: nothing.
export function unknownFields(body, known) {
  const out = rows(body, [], known);
  return out.length ? fieldList(out) : null;
}

function staleNote(r) {
  return r && r.stale ? h('p', { class: 'stale-mark' }, `Showing version ${r.version} while version loads (stale).`) : null;
}

// A panel's title with the map_version of its body, and "(stale)" while a newer one loads.
function versionTitle(title, r) {
  const body = r && r.body;
  return `${title}${has(body, 'map_version') ? ` · map_version ${body.map_version}` : ''}${r && r.stale ? ' (stale)' : ''}`;
}

// The map summary as a read of the version shown: stale while it is another version's (the
// views moved to a new version and its summary has not answered yet).
export function summaryRead(app) {
  const s = app.summary && app.summary.map === app.state.map ? app.summary : null;
  if (!s) return null;
  const stale = has(s, 'map_version') && Boolean(app.state.shown) && s.map_version !== app.state.shown;
  return { state: 'ok', body: s, version: s.map_version, stale };
}

// -- side lists and details for the plan and 3-D views ---------------------------------------

export function renderSide(app, side) {
  const frames = app.shown('frames');
  const objects = app.has('O8') ? app.shown('objects') : { state: 'off' };
  const grid = app.has('O6') ? app.shown('grid', app.planOptions.gridParams) : { state: 'off' };
  const sel = app.state.select;
  const item = (kind, id, text) => {
    const selected = sel && sel.kind === kind && sel.id === String(id);
    return h('li', {}, h('button', { type: 'button', class: selected ? 'selected' : '', 'aria-pressed': String(Boolean(selected)), 'data-key': `item-${kind}-${id}`, onclick: () => app.select(kind, id) }, text));
  };
  // a list of the version's items, with the body it was drawn from (ui.md §3); `known` the
  // body's top-level fields the console knows: any other is shown by name with its raw value
  // (one list per body does so; the grid's are in its header's panel)
  const list = (title, r, what, items, known = null) => {
    const inner = state(r, what) || (items.length ? h('ul', { class: 'list' }, items) : h('p', { class: 'empty' }, `No ${what} in this version.`));
    const summary = versionTitle(`${title}${r && r.body ? ` (${items.length})` : ''}`, r);
    return keptDetails(`list-${what}`, true, { class: 'panel' }, summary, staleNote(r), inner,
      r && r.body && known ? unknownFields(r.body, known) : null, r && r.body ? rawBody(r.body, { key: `list-${what}` }) : null);
  };
  const listOf = (r, name) => (r && r.body && Array.isArray(r.body[name]) ? r.body[name] : []);
  const showStruck = app.plan ? app.plan.overlays.struck : false;
  const behind = app.staleText();
  fill(side,
    behind ? h('p', { class: 'stale-mark' }, behind) : null,
    detail(app, frames, objects, grid),
    list('Keyframes', frames, 'keyframes', listOf(frames, 'frames').map((f) => item('keyframe', f.name, joinPresent(f.name, f.camera_id, f.pose_state))), FRAMES_KNOWN),
    list('Objects', objects, 'objects', listOf(objects, 'objects').filter((o) => showStruck || o.state !== 'struck')
      .map((o) => item('object', o.id, joinPresent(`#${o.id}${o.label !== undefined ? ` ${o.label}` : ''}`, o.state))), OBJECTS_KNOWN),
    list('Surfaces', objects, 'surfaces', listOf(objects, 'surfaces').map((x) => item('surface', x.id, joinPresent(`surface ${x.id}`, has(x, 'height_m') ? fmt.metres(x.height_m) : null)))),
    list('Passages', grid, 'passages', listOf(grid, 'passages').map((p) => item('passage', p.id,
      joinPresent(`${p.kind ?? 'passage'} ${p.id}`, has(p, 'width_m') ? fmt.metres(p.width_m) : null, p.narrow ? 'narrow' : null)))),
    list('Regions', grid, 'regions', listOf(grid, 'regions').map((x) => item('region', x.id, joinPresent(`region ${x.id}`, has(x, 'area_m2') ? fmt.squareMetres(x.area_m2) : null)))),
    list('Frontiers', grid, 'frontiers', listOf(grid, 'frontiers').map((x) => item('frontier', x.id, joinPresent(`frontier ${x.id}`, has(x, 'length_m') ? fmt.metres(x.length_m) : null)))),
    sources(app));
}

// The other bodies the view is drawn from (ui.md §3 "Raw body", "Later minors"): the map
// summary, the last pose, the grid's header, the bird's-eye metadata, the keyframes and objects
// of the version compared (its ghosts) and the points reads; each with every field, the unknown
// ones by name, and its raw body.
const SUMMARY_KNOWN = ['map', 'map_version', 'latest_version', 'created_at', 'scale_source', 'scale_sigma_rel', 'frames', 'provisional_frames', 'objects', 'floor_z_m', 'bounds_m', 'running_job', 'labels'];
const GRID_KNOWN = ['map_version', 'origin_m', 'cell_m', 'shape', 'z_band_m', 'floor_z_m', 'floor_sigma_m', 'height_cap_m', 'blind_disc', 'scale_source', 'scale_sigma_rel'];
const GRID_LISTS = ['schema', 'map', 'layers', 'regions', 'passages', 'frontiers'];
const POINTS_KNOWN = ['map_version', 'box_min_m', 'box_max_m', 'voxel_m', 'truncated'];
const POINTS_SKIP = ['map', 'xyz', 'rgb', 'object_id'];

// `r` a read {body, stale, version}: a panel drawn from a body of the previous version while
// the version shown loads is marked stale (ui.md §3 "One version per screen").
function source(app, title, key, r, known, skip, over = {}) {
  const body = r && r.body;
  if (!body || body instanceof Blob) return null;
  const when = (v) => fmt.instant(v);
  return keptDetails(`src-${key}`, false, { class: 'panel' }, versionTitle(title, r), staleNote(r),
    fieldList(rows(body, known, ['schema', ...skip], { created_at: when, recorded_at: when, updated_at: when, ...over })),
    rawBody(body, { key: `src-${key}` }));
}

function sources(app) {
  const sr = summaryRead(app);
  const s = sr && sr.body;
  const widget = app.state.view === '3d' ? app.view3d : app.plan;
  const d = (widget && widget.d) || {};
  return h('div', { class: 'sources' },
    source(app, 'Map summary', 'summary', sr, SUMMARY_KNOWN, ['cameras']),
    s && s.cameras ? h('p', {}, 'Cameras: ', Object.keys(s.cameras).map((c) => [link(c, () => app.select('camera', c), `l-cam-${c}`), ' '])) : null,
    app.state.view === 'plan' && app.pose ? source(app, 'Last pose', 'pose', { body: app.pose }, ['name', 'map', 'map_version', 'recorded_at', 'sigma_pos_m', 'sigma_rot_deg'], ['T_map_cam']) : null,
    source(app, 'Grid header', 'grid', d.grid, GRID_KNOWN, GRID_LISTS),
    source(app, "Bird's-eye metadata", 'birdseye', d.birdseye, ['map_version', 'width', 'height', 'pixel_to_map', 'scale_source', 'scale_sigma_rel'], ['map']),
    source(app, 'Keyframes compared (ghosts)', 'cframes', d.cframes, ['map_version'], ['map', 'frames']),
    source(app, 'Objects compared (ghosts)', 'cobjects', d.cobjects, ['map_version'], ['map', 'objects', 'surfaces']),
    source(app, 'Points read', 'points', d.points, POINTS_KNOWN, POINTS_SKIP),
    source(app, 'Closer look points read', 'closer', d.closer, POINTS_KNOWN, POINTS_SKIP));
}

function detail(app, frames, objects, grid) {
  const sel = app.state.select;
  if (!sel) return panel('Details', null, h('p', { class: 'empty' }, 'Choose an item in a list or a view.'));
  const id = sel.id;
  const find = (r, name, match) => (r && r.body && Array.isArray(r.body[name]) ? r.body[name].find(match) : undefined);
  if (sel.kind === 'keyframe') {
    const f = find(frames, 'frames', (x) => x.name === id);
    return f ? keyframeDetail(app, f, frames) : missing(sel, frames);
  }
  if (sel.kind === 'object') {
    const o = find(objects, 'objects', (x) => String(x.id) === id);
    return o ? objectDetail(app, o, objects) : missing(sel, objects);
  }
  if (sel.kind === 'camera') {
    const sr = summaryRead(app);
    const s = sr && sr.body;
    const cam = s && s.cameras && s.cameras[id];
    return cam ? panel(`Camera ${id}`, s.map_version, staleNote(sr), fieldList(rows(cam, ['fx', 'fy', 'cx', 'cy', 'width', 'height', 'distortion', 'depth_scale_m', 'height_above_floor_m', 'height_sigma_m', 'body_mount', 'ignore_mask'])), rawBody(s, { key: 'detail', record: cam }))
      : panel(`Camera ${id}`, null, h('p', { class: 'empty' }, 'Not in this version.'));
  }
  const src = sel.kind === 'surface' ? objects : grid;
  const listName = { surface: 'surfaces', passage: 'passages', region: 'regions', frontier: 'frontiers' }[sel.kind];
  const rec = listName && find(src, listName, (x) => String(x.id) === id);
  if (!rec) return missing(sel, src);
  const out = fieldList(rows(rec, Object.keys(rec), [], { kind: (v) => `${v} — ${words(app.texts, 'passage_kind', v)}` }));
  const links = [];
  const to = (kind, x, text = `${kind} ${x}`) => links.push(link(text, () => app.select(kind, x), `l-${kind}-${x}`), ' ');
  if (sel.kind === 'passage') {
    for (const r of Array.isArray(rec.regions) ? rec.regions : []) if (r !== null && r !== undefined) to('region', r);
    if (rec.frontier !== null && rec.frontier !== undefined) to('frontier', rec.frontier);
    for (const l of Array.isArray(rec.leaves) ? rec.leaves : []) if (l && l.object_id !== null && l.object_id !== undefined) to('object', l.object_id);
  }
  if (sel.kind === 'frontier' && rec.region !== null && rec.region !== undefined) to('region', rec.region);
  if (sel.kind === 'region' && Array.isArray(rec.passages)) for (const x of rec.passages) to('passage', x);
  return panel(`${sel.kind} ${id}`, src.body.map_version, staleNote(src), out, links.length ? h('p', {}, 'Links: ', links) : null, rawBody(src.body, { key: 'detail', record: rec }));
}

function missing(sel, r) {
  return panel(`${sel.kind} ${sel.id}`, r && r.body ? r.body.map_version : null,
    state(r, `${sel.kind}s`) || h('p', { class: 'empty' }, `Version ${r && r.body ? r.body.map_version : ''} holds no ${sel.kind} ${sel.id}.`));
}

function keyframeDetail(app, f, frames) {
  const s = app.summary;
  const known = ['name', 'camera_id', 'pose_state', 'added_version', 'depth_suspect_version', 'sigma_pos_m', 'sigma_rot_deg'];
  const fields = rows(f, known, ['T_map_cam'], { pose_state: (v) => `${v} — ${words(app.texts, 'pose_state', v)}` });
  // each pose value with its sigma beside it (ui.md §6; high_level_spec.md §9)
  const pose = [];
  if (Array.isArray(f.T_map_cam)) {
    const a = g.poseAngles(f.T_map_cam, s ? s.floor_z_m : null);
    const pos = has(f, 'sigma_pos_m') ? ` ± ${fmt.metres(f.sigma_pos_m)}` : '';
    const rot = has(f, 'sigma_rot_deg') ? ` ± ${fmt.degrees(f.sigma_rot_deg)}` : '';
    pose.push(
      { key: 'position x, y, z', text: `${fmt.metres(a.x)}, ${fmt.metres(a.y)}, ${fmt.metres(a.z)}${pos}`, known: true },
      { key: 'height above floor', text: `${fmt.metres(a.height)}${a.height === null ? '' : pos}`, known: true },
      { key: 'heading', text: a.heading === null ? '— (looking within 5° of vertical)' : `${fmt.degrees(a.heading)}${rot} counter-clockwise from +x`, known: true },
      { key: 'pitch', text: `${fmt.degrees(a.pitch)}${rot} (positive upward)`, known: true },
      { key: 'roll', text: `${fmt.degrees(a.roll)}${rot} (0: image horizontal level)`, known: true });
  }
  return panel(`Keyframe ${f.name}`, frames.body.map_version, staleNote(frames),
    fieldList([...fields, ...pose]),
    has(f, 'camera_id') ? h('p', {}, link(`camera ${f.camera_id}`, () => app.select('camera', f.camera_id), `l-camera-${f.camera_id}`)) : null,
    frameImage(app, f), frameStatus(app, f), rawBody(frames.body, { key: 'detail', record: f }));
}

function frameImage(app, f) {
  // kept per keyframe, not per version: the same image in every version that holds it (ui.md §9)
  const r = app.frameImage(f.name);
  if (r.state !== 'ok') return state(r, 'image') || h('p', { class: 'error' }, `image: ${r.error.code}: ${r.error.message}`);
  let url = imageUrls.get(r.body);
  if (!url) {
    if (imageUrls.size > 20) {
      for (const u of imageUrls.values()) URL.revokeObjectURL(u);
      imageUrls.clear();
    }
    url = URL.createObjectURL(r.body);
    imageUrls.set(r.body, url);
  }
  return h('img', { class: 'frame-image', src: url, alt: `stored image of keyframe ${f.name}` });
}

// The frame's input status from the job that added it, when that job is still kept (ui.md §6).
function frameStatus(app, f) {
  if (!app.has('O2')) return h('p', { class: 'muted' }, 'Input status: versions (O2) are not served, so its job is unknown.');
  const versions = app.want('versions', app.versionsVersion());
  if (versions.state !== 'ok') return state(versions, 'versions') || h('p', { class: 'muted' }, 'Input status: the versions read failed.');
  const info = (versions.body.versions || []).find((v) => v.version === f.added_version);
  if (!info || !info.job_id) return h('p', { class: 'muted' }, `Input status: the job that added it (version ${f.added_version}) is no longer kept.`);
  const job = app.jobOnce(info.job_id);
  if (!job) return h('p', { class: 'loading' }, 'Input status: loading…');
  if (job.error && !job.state) {
    // only a job no longer kept is told so; any other failed read shows its code and message
    // (ui.md §10 "Feedback")
    if (job.error.code === 'job_not_found') return h('p', { class: 'muted' }, `Input status: the job that added it (${info.job_id}) is no longer kept.`);
    return h('p', { class: 'error' }, `Input status: job ${info.job_id}: ${job.error.code}: ${job.error.message}`);
  }
  const input = (job.inputs || []).find((i) => i.name === f.name);
  if (!input) return h('p', { class: 'muted' }, `Input status: job ${info.job_id} has no input named ${f.name}.`);
  const over = Object.fromEntries(INPUT_KNOWN.map((k) => [k, (v) => inputText(app.texts, k, v)]));
  // as in the jobs view (ui.md §7): status, reason and detail, followed by the line of plain
  // words, then the other fields; the job's body below
  const head = ['status', 'reason', 'detail'];
  return h('div', {}, h('p', {}, 'From job ', link(info.job_id, () => app.showJob(info.job_id), `l-job-${info.job_id}`), ':'),
    fieldList(rows(input, head, [], over).filter((r) => r.known)),
    h('p', { class: 'words' }, frameLine(app.texts, input, job.quality)),
    fieldList(rows(input, INPUT_KNOWN.filter((k) => !head.includes(k)), ['name', ...head], over)),
    rawBody(job, { key: 'detail-job', record: input, title: `Raw body of job ${info.job_id}` }));
}

// An input status's fields (api.schema.json InputStatus) but its name.
const INPUT_KNOWN = ['status', 'reason', 'detail', 'inliers', 'sigma_pos_m', 'sigma_rot_deg', 'duplicate_of', 'depth_inconsistent_with',
  'depth_scale', 'stereo_scale', 'inlier_floor_share', 'min_distance_m', 'scene_distance_m', 'prior_residual_m', 'prior_residual_deg',
  'prior_residual_sent_m', 'prior_residual_sent_deg', 'body_link', 'T_map_cam'];

function objectDetail(app, o, objects) {
  const known = ['id', 'label', 'label_scores', 'detected_as', 'score', 'detection_votes', 'state', 'centre_m', 'size_m', 'yaw_deg',
    'sigma_centre_m', 'extent_seen', 'mean_rgb', 'color', 'moved_from_m', 'first_seen_version', 'last_seen_version', 'region', 'supported_by', 'inside_of'];
  const out = rows(o, known, [], {
    state: (v) => `${v} — ${words(app.texts, 'object_state', v)}`,
    extent_seen: (v) => (v ? Object.entries(v).map(([k, x]) => `${k} ${x ?? '—'}`).join(', ') : '—'),
  });
  const links = [];
  if (o.region !== null && o.region !== undefined) links.push(link(`region ${o.region}`, () => app.select('region', o.region), `l-region-${o.region}`), ' ');
  if (o.supported_by) links.push(link(`supported by ${o.supported_by.kind} ${o.supported_by.id}`, () => app.select(o.supported_by.kind, o.supported_by.id), `l-sup-${o.supported_by.id}`), ' ');
  if (o.inside_of) links.push(link(`inside object ${o.inside_of.id}`, () => app.select('object', o.inside_of.id), `l-in-${o.inside_of.id}`));
  const swatches = [has(o, 'mean_rgb') ? [swatch(o.mean_rgb), 'mean_rgb (observed) '] : null, has(o, 'color') ? [swatch(o.color), 'color (display)'] : null];
  return panel(joinPresent(`Object #${o.id}`, o.label), objects.body.map_version, staleNote(objects),
    swatches.some(Boolean) ? h('p', {}, swatches) : null,
    fieldList(out), links.length ? h('p', {}, 'Links: ', links) : null, rawBody(objects.body, { key: 'detail', record: o }));
}

// -- jobs view ---------------------------------------------------------------------------------

export function renderJobs(app, view, side) {
  const jobs = app.jobs;
  const head = h('div', { class: 'toolbar' },
    h('label', {}, h('input', { type: 'checkbox', checked: !app.jobsAll, disabled: !app.state.map, 'data-key': 'jobs-mine', onchange: (e) => { app.jobsAll = !e.target.checked; app.jobs = null; app.syncPollers(); app.changed(); } }),
      ` only map ${app.state.map ?? '—'}`));
  let body;
  // a failed read shows its code and message (ui.md §10); after an earlier answer, above the
  // list last read
  const failed = app.jobsError ? h('p', { class: 'error' }, `job list: ${app.jobsError.code}: ${app.jobsError.message}${jobs ? ' (the list below is the last one read)' : ''}`) : null;
  if (app.jobsError && !jobs) body = failed;
  else if (!jobs) body = h('p', { class: 'loading' }, 'jobs: loading…');
  else if (!Array.isArray(jobs.jobs) || !jobs.jobs.length) body = h('p', { class: 'empty' }, 'No kept job.');
  else {
    const now = Date.now();
    const list = orderJobs(jobs.jobs);
    const cols = columns(list, [
      { key: 'job_id', head: 'job', cell: (j) => link(j.job_id, () => app.showJob(j.job_id), `job-${j.job_id}`) },
      { key: 'state', head: 'state', cell: (j) => j.state },
      { key: 'map', head: 'map', cell: (j) => j.map },
      { key: 'created_at', head: 'started', cell: (j) => fmt.instant(j.created_at, now) },
      { head: 'duration', cell: (j) => fmt.seconds(jobDuration(j, now)) },
      { key: 'frames', head: 'frames' },
      { key: 'statuses', head: 'statuses', cell: (j) => (j.statuses ? Object.entries(j.statuses).map(([k, v]) => `${k} ${v}`).join(', ') : '—') },
      { key: 'accepted', head: 'accepted', cell: (j) => (j.accepted === null ? '—' : String(j.accepted)) },
      { key: 'failed_checks', head: 'failed_checks', cell: (j) => (j.failed_checks && j.failed_checks.length ? j.failed_checks.join(', ') : '—') },
      { key: 'error_code', head: 'error_code', cell: (j) => j.error_code ?? '—' },
      { key: 'base_version', head: 'base', cell: (j) => fmt.count(j.base_version) },
      { key: 'provisional_version', head: 'provisional', cell: (j) => fmt.count(j.provisional_version) },
      { key: 'result_version', head: 'result', cell: (j) => fmt.count(j.result_version) },
      { key: 'latest_version', head: 'latest', cell: (j) => fmt.count(j.latest_version) },
    ], ['progress', 'eta_s', 'ended_at']);
    body = h('div', { class: 'scroll' }, recordTable(list, cols, { rowProps: (j) => ({ class: j.job_id === app.state.job ? 'flag' : '' }) }),
      jobs.truncated ? h('p', { class: 'muted' }, 'Only the newest 50 jobs are listed.') : null);
  }
  fill(view, panel('Jobs', null, head, jobs ? failed : null, jobs ? unknownFields(jobs, JOBS_KNOWN) : null, body, jobs ? rawBody(jobs, { key: 'jobs' }) : null));
  fill(side, jobDetail(app));
}

// A job's version: a link that shows that version of the job's map (ui.md §7), whatever map
// is selected.
function versionLink(app, map, n) {
  if (n === null || n === undefined) return '—';
  return link(`v${n}`, () => app.showVersion(map, n), `v-${n}`);
}

function jobDetail(app) {
  const id = app.state.job;
  if (!id) return panel('Job', null, h('p', { class: 'empty' }, 'Choose a job in the list.'));
  const j = app.watched.get(id);
  if (!j) return panel(`Job ${id}`, null, h('p', { class: 'loading' }, 'loading…'));
  if (j.error && !j.state) return panel(`Job ${id}`, null, h('p', { class: 'error' }, `${j.error.code}: ${j.error.message}`));
  // a failed poll of a job already read: its code and message above the last answer (§10)
  const readError = app.jobErrors ? app.jobErrors.get(id) : null;
  const now = Date.now();
  const when = (v) => fmt.instant(v, now);
  const head = rows(j, ['state', 'map', 'progress', 'eta_s', 'created_at', 'ended_at', 'scale_source', 'scale_sigma_rel'],
    ['schema', 'job_id', 'base_version', 'provisional_version', 'result_version', 'latest_version', 'timings_s', 'error', 'inputs', 'quality'], {
      state: (v) => `${v} — ${words(app.texts, 'job_state', v)}`, progress: (v) => fmt.percent(v), created_at: when, ended_at: when,
    });
  const vlinks = [['base', 'base_version'], ['provisional', 'provisional_version'], ['result', 'result_version'], ['latest', 'latest_version']]
    .filter(([, k]) => has(j, k)).map(([t, k], i) => [i ? ' · ' : '', `${t} `, versionLink(app, j.map, j[k])]);
  const timings = Object.entries(j.timings_s || {});
  const level = levelWarning(app.texts, j.quality);
  const parts = [level ? h('p', { class: level.tone }, level.text) : null, jobActions(app, j), readError ? h('p', { class: 'error' }, `job read: ${readError.code}: ${readError.message} (below: the last answer)`) : null,
    fieldList(head), vlinks.length ? h('p', {}, vlinks) : null,
    timings.length ? table(['stage', 'seconds'], timings.map(([k, v]) => ({ cells: [k, fmt.seconds(v)] }))) : h('p', { class: 'empty' }, 'No timings yet.')];
  if (j.error) {
    parts.push(h('p', { class: 'error' }, `error ${j.error.code} (retryable: ${j.error.retryable}): ${j.error.message}`),
      fieldList(rows(j.error, ['details'], ['code', 'retryable', 'message'], { details: (v) => JSON.stringify(v, null, 2) })));
  }
  parts.push(quality(app, j.quality), inputs(app, j));
  return panel(`Job ${id}`, null, parts, rawBody(j, { key: 'job' }));
}

// A job's cancel while it is active, and what one that ended without a commit left: whether a
// map was made, and what to try (ui.md §12).
function jobActions(app, j) {
  if (['queued', 'registering', 'fusing'].includes(j.state)) {
    const off = writeOff('cancel', app);
    const asked = app.cancelled.has(j.job_id);
    return h('p', {}, button(say(app.texts, 'cancel_job'), () => app.openCancel(j), { 'data-key': 'job-cancel', disabled: Boolean(off) || asked }),
      off || asked ? h('span', { class: 'muted' }, ` ${off ? say(app.texts, off.key, off.vars) : say(app.texts, 'cancel_asked')}`) : null);
  }
  const run = app.run && app.run.job && app.run.job.job_id === j.job_id ? app.run : null;
  const out = jobOutcome(j, app.maps, run ? run.priors : null);
  if (!out) return null;
  return h('div', {}, out.noMap ? h('p', { class: 'error' }, say(app.texts, 'no_map_created', { map: j.map })) : null, adviceList(app.texts, out.advice));
}

function quality(app, q) {
  if (!q) return h('p', { class: 'empty' }, 'No quality report yet.');
  const report = qualityReport(q, app.texts);
  return h('div', {}, h('h3', {}, 'Quality report'), fieldList([...report.head, ...report.fields]),
    report.tables.map((t) => (t.rows.length ? [h('h4', {}, t.name), table(t.head, t.rows.map((cells) => ({ cells })))]
      : h('p', { class: 'muted' }, `${t.name}: empty`))));
}

function inputs(app, j) {
  if (!Array.isArray(j.inputs)) return h('p', { class: 'empty' }, 'No input statuses yet.');
  const filter = app.inputFilter || '';
  // the keyframes of the version shown (one heavy read, kept per version): a row whose frame
  // is one of them links to it (ui.md §7)
  const frames = j.map === app.state.map ? app.want('frames') : null;
  const keyframes = new Set(frames && frames.state === 'ok' && Array.isArray(frames.body.frames) ? frames.body.frames.map((f) => f.name) : []);
  const select = h('select', { 'data-key': 'input-filter', 'aria-label': 'Filter inputs by status', onchange: (e) => { app.inputFilter = e.target.value; app.changed(); } },
    ['', 'registered', 'provisional', 'kept_at_prior', 'rejected'].map((s) => h('option', { value: s }, s || 'every status')));
  select.value = filter;
  const list = inputsWith(j.inputs, filter);
  // every field of an input status, its pose included; status, reason and detail followed by
  // the line of plain words (ui.md §7)
  const keys = inputTableColumns(inputColumns(j.inputs));
  const known = new Set(['name', INPUT_LINE, ...INPUT_KNOWN]);
  const out = list.map((i) => ({
    i,
    // a link opens the keyframe's panel, whatever was chosen before (never closes it)
    cells: keys.map((k) => (k === 'name' && i.status !== 'rejected' && keyframes.has(i.name) ? link(i.name, () => { app.setView('plan'); app.select('keyframe', i.name, { toggle: false }); }, `in-${i.name}`)
      : k === INPUT_LINE ? h('span', { class: 'words' }, frameLine(app.texts, i, j.quality))
        : known.has(k) ? inputText(app.texts, k, i[k]) : rawValue(i[k]))),
  }));
  return h('div', {}, h('h3', {}, `Inputs (${j.inputs.length}, in request order)`), h('label', {}, 'Status ', select),
    frames && frames.state === 'loading' ? h('p', { class: 'loading' }, `keyframes of version ${app.state.shown}: loading…`) : null,
    frames && frames.state === 'error' ? h('p', { class: 'error' }, `keyframes of version ${app.state.shown}: ${frames.error.code}: ${frames.error.message}`) : null,
    frames && frames.state === 'ok' ? h('p', { class: 'muted' }, `A name links to its keyframe in version ${app.state.shown}, the version shown.`) : null,
    list.length ? h('div', { class: 'scroll' }, table(keys.map((k) => (known.has(k) ? k : h('span', { class: 'unknown', title: 'a field this console does not know' }, k))), out, { rowProps: (r) => ({ class: r.i.status !== 'registered' ? 'flag' : '' }) }))
      : h('p', { class: 'empty' }, 'No input with this status.'),
    h('p', { class: 'muted' }, "A rejected frame's image is not kept by the service, so none is shown."));
}

// -- versions and service views ----------------------------------------------------------------

export function renderVersions(app, view, side) {
  const r = !app.state.map ? { state: 'none' } : app.has('O2') ? app.want('versions', app.versionsVersion()) : { state: 'off' };
  const now = Date.now();
  let body = state(r, 'versions');
  if (!body) {
    const vs = [...(r.body.versions || [])].reverse();
    const cols = columns(vs, [
      { key: 'version', head: 'version', cell: (v) => `v${v.version}${v.version === r.body.latest_version ? ' (latest)' : ''}${v.version === app.state.shown ? ' (shown)' : ''}` },
      { key: 'kind', head: 'kind', cell: (v) => v.kind },
      { key: 'created_at', head: 'created_at', cell: (v) => fmt.instant(v.created_at, now) },
      { key: 'job_id', head: 'job_id', cell: (v) => (v.job_id ? link(v.job_id, () => app.showJob(v.job_id), `vj-${v.job_id}`) : '—') },
      { key: 'reverted_to', head: 'reverted_to', cell: (v) => fmt.count(v.reverted_to) },
      { key: 'frames', head: 'frames' },
      { key: 'objects', head: 'objects' },
      { head: '', cell: (v) => h('span', {}, button('Show', () => app.pin(v.version), { 'data-key': `show-${v.version}` }), ' ',
        button('Compare', () => { app.compare(v.version); app.setView('plan'); }, { 'data-key': `cmp-${v.version}`, disabled: v.version === app.state.shown })) },
    ]);
    body = [unknownFields(r.body, VERSIONS_KNOWN), vs.length ? recordTable(vs, cols) : h('p', { class: 'empty' }, 'No kept version.')];
  }
  fill(view, panel(`Versions of ${app.state.map ?? '—'}`, null, body, r.body ? rawBody(r.body, { key: 'versions' }) : null,
    h('p', { class: 'muted' }, 'There is no revert here: undoing an update is the robot skill\'s own decision (ui.md §8).')));
  fill(side, panel('Versions', null, h('p', { class: 'muted' }, 'Show a version to pin the console to it; follow latest is in the version picker.')));
}

export function renderService(app, view, side) {
  const hb = app.health;
  const failed = app.healthError ? h('p', { class: 'error' }, `health: ${app.healthError.code}: ${app.healthError.message}${hb ? ' (below: the last answer)' : ''}`) : null;
  if (!hb) {
    fill(view, panel('Service', null, failed || h('p', { class: 'loading' }, 'health: loading…')));
    fill(side, '');
    return;
  }
  const inf = hb.inference || {};
  const lanes = Object.entries(hb.lanes || {}).map(([k, l]) => ({ lane: k, ...l }));
  const timings = Object.entries(hb.timings || {}).map(([k, t]) => ({ kind: k, ...t }));
  const memory = (v, b) => `${v ?? '—'} GB used${has(b, 'memory_cap_gb') ? ` of ${b.memory_cap_gb ?? '—'} GB (cap)` : ''}`;
  fill(view, panel('Service', null, failed,
    fieldList(rows(hb, ['service', 'version', 'capabilities'], ['schema', 'inference', 'lanes', 'timings'], { capabilities: (v) => v.join(', ') })),
    h('h3', {}, 'Inference server'),
    fieldList(rows(inf, ['state', 'device', 'memory_used_gb', 'error'], ['memory_cap_gb'], { memory_used_gb: memory, error: (v) => v ?? '—' })),
    h('h3', {}, 'Lanes'),
    lanes.length ? recordTable(lanes, columns(lanes, [{ key: 'lane', head: 'lane' }, { key: 'state', head: 'state' }, { key: 'queued', head: 'queued' },
      { key: 'oldest_s', head: 'oldest item', cell: (l) => fmt.seconds(l.oldest_s) }])) : h('p', { class: 'empty' }, 'No lane.'),
    h('h3', {}, 'Timings'),
    timings.length ? recordTable(timings, columns(timings, [{ key: 'kind', head: 'kind' }, { key: 'median_s', head: 'median' }, { key: 'p90_s', head: 'p90' },
      { key: 'count', head: 'count' }, { key: 'source', head: 'source' }])) : h('p', { class: 'empty' }, 'No timings.'),
    rawBody(hb, { key: 'health' }),
    // the map list the map picker is drawn from: its own fields the console does not know, and
    // its raw body (ui.md §3 "Raw body")
    app.mapsBody ? [h('h3', {}, 'Map list'), unknownFields(app.mapsBody, MAPS_KNOWN), rawBody(app.mapsBody, { key: 'maps', title: 'Raw body of the map list' })] : null));
  fill(side, '');
}
