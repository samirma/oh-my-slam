// Rows of a body for a panel (ui.md §3 "Later minors"): the known fields in their order, then
// every field the console does not know, by name with its raw value; a removed field is simply
// absent. Enum values are told in plain words from the texts file (ui.md §7), an unknown value
// as that value.

import { NONE, byName, degrees, instant, metres, nested } from './format.mjs';

// The uncertainty of an estimate in the same body (ui.md §3-§6, high_level_spec.md §9): the
// console writes it beside the estimate, never the estimate alone.
export const SIGMA_OF = {
  centre_m: 'sigma_centre_m',
  floor_z_m: 'floor_sigma_m',
  height_above_floor_m: 'height_sigma_m',
  scale_source: 'scale_sigma_rel',
  // oms/2.20: a support surface's and a passage's (ui.md §6)
  height_m: 'sigma_height_m',
  polygon_m: 'sigma_polygon_m',
  width_m: 'sigma_width_m',
  jambs_m: 'sigma_jambs_m',
};

// The text of `body[key]`, followed by `± <its sigma>` when the body holds that sigma.
export function withSigma(body, key) {
  // a record or a list of records written field by field, each number by its own unit
  const text = nested(key, body[key]);
  const sk = SIGMA_OF[key];
  if (!sk || body[key] === null || body[key] === undefined || !Object.prototype.hasOwnProperty.call(body, sk)) return text;
  return `${text} ± ${nested(sk, body[sk])}`;
}

export function has(body, key) {
  return Boolean(body) && typeof body === 'object' && Object.prototype.hasOwnProperty.call(body, key);
}

// The list `body[key]`, or none when the body no longer holds it: a view iterates what is there
// and draws the rest (ui.md §3 "Later minors").
export function listOf(body, key) {
  const v = body && typeof body === 'object' ? body[key] : undefined;
  return Array.isArray(v) ? v : [];
}

// A summary's bounds_m as [min, max], or null when it holds no usable bounds.
export function boundsOf(summary) {
  const b = summary && typeof summary === 'object' ? summary.bounds_m : null;
  const ok = (p) => Array.isArray(p) && p.length >= 3 && p.every((v) => typeof v === 'number');
  return b && ok(b.min) && ok(b.max) ? [b.min, b.max] : null;
}

// An object record's display color as [r, g, b] (0-255), or null when it holds none.
export function colourOf(obj) {
  const c = obj && typeof obj === 'object' ? obj.color : null;
  return Array.isArray(c) && c.length >= 3 && c.slice(0, 3).every((v) => typeof v === 'number') ? c.slice(0, 3) : null;
}

// The raw value of a field the console does not know (ui.md §3 "Later minors"): a string as it
// is, anything else as its JSON, never rounded or given a unit by its name.
export function rawValue(v) {
  if (v === undefined) return '—';
  return typeof v === 'string' ? v : JSON.stringify(v);
}

// [{key, value, text, known}] of `body`: `known` first, in order, when present; then the rest,
// each with its raw value. `over` gives the text of a known key its own way (value, body) ->
// text. A field removed from the body has no row. With no `known`, the rows are the fields of
// the body neither known nor skipped: what a panel drawn from its lists adds by name.
export function rows(body, known = [], skip = [], over = {}) {
  const out = [];
  const text = (key) => {
    if (!Object.prototype.hasOwnProperty.call(over, key)) return withSigma(body, key);
    try {
      return over[key](body[key], body);
    } catch {
      return byName(key, body[key]);
    }
  };
  for (const key of known) {
    if (has(body, key)) out.push({ key, value: body[key], text: text(key), known: true });
  }
  for (const key of Object.keys(body || {})) {
    if (known.includes(key) || skip.includes(key)) continue;
    out.push({ key, value: body[key], text: rawValue(body[key]), known: false });
  }
  return out;
}

// The columns of a table of `records` (ui.md §3 "Later minors"): each known column
// {key, head, cell} that at least one record holds, in order (a column with no `key` is
// computed and always kept); then a column for every field the console does not know, by
// name, with its raw value. A field removed from every record has no column.
export function columns(records, known, skip = []) {
  const present = new Set();
  for (const r of records || []) if (r && typeof r === 'object') for (const k of Object.keys(r)) present.add(k);
  const out = known.filter((c) => !c.key || present.has(c.key));
  const named = new Set(known.map((c) => c.key).concat(skip));
  for (const k of present) if (!named.has(k)) out.push({ key: k, head: k, unknown: true });
  return out;
}

// The text (or element) of column `col` for `record`: its own cell, else the value by name;
// "—" when the record lacks the field or its cell cannot be drawn from what it holds.
export function cellOf(col, record) {
  if (col.key && !has(record, col.key)) return '—';
  if (col.unknown) return rawValue(record[col.key]);
  if (!col.cell) return byName(col.key, record[col.key]);
  try {
    return col.cell(record);
  } catch {
    return col.key ? byName(col.key, record[col.key]) : '—';
  }
}

// The present values of `parts` joined by " · " (a list item's text): a removed field leaves
// no "undefined" behind.
export function joinPresent(...parts) {
  return parts.filter((p) => p !== null && p !== undefined && p !== '' && !(typeof p === 'number' && Number.isNaN(p))).join(' · ');
}

// A binary array of the API (api.schema.json Binary): dtype, shape and its base64 `data`.
function isBinary(o) {
  return o !== null && typeof o === 'object' && !Array.isArray(o) && typeof o.dtype === 'string'
    && Array.isArray(o.shape) && typeof o.data === 'string';
}

// The text of a raw body (ui.md §3 "Raw body"): the JSON as it came, `schema` included. Only
// the base64 `data` of a binary array longer than `limit` is written as its first characters
// and its full length; no other value (a message, a name, a label) is ever shortened.
export function rawText(body, limit = 400) {
  return JSON.stringify(body, function (k, v) {
    return k === 'data' && isBinary(this) && v.length > limit
      ? `${v.slice(0, 64)}… <${v.length} characters>` : v;
  }, 2);
}

// The status bar's scale is weak when scale_source is monocular or scale_sigma_rel is above
// 0.10 (ui.md §3).
export const WEAK_SCALE = 0.10;
export function weakScale(body) {
  return Boolean(body) && (body.scale_source === 'monocular' || (typeof body.scale_sigma_rel === 'number' && body.scale_sigma_rel > WEAK_SCALE));
}

// Whether a new map's priors were level (map.md §1), from a quality report or a map summary: the
// warning to show, {tone: 'error' | 'warn', angle, text}, for priors the check refused or an
// angle over its limit that nothing refused; null otherwise.
export function levelWarning(texts, body) {
  const g = body && body.prior_gravity;
  if (!g || !(g.angle_deg > g.limit_deg)) return null;
  const vars = { angle: degrees(g.angle_deg), limit: degrees(g.limit_deg), agreeing: g.agreeing, frames: g.frames };
  return { tone: g.state === 'tilted' ? 'error' : 'warn', angle: vars.angle,
    text: words(texts, 'prior_gravity_state', g.state).replace(/\{(\w+)\}/g, (all, k) => String(vars[k] ?? all)) };
}

// The banner shown while the service does not answer (ui.md §3), since `sinceMs`; null while
// it answers.
export function downBanner(sinceMs, now = Date.now()) {
  if (sinceMs === null || sinceMs === undefined) return null;
  return `The service does not answer since ${instant(new Date(sinceMs).toISOString(), now)}. ` +
    'What is on the screen stays, marked stale, until it answers again.';
}

// The plain words of `value` of enum `field` (texts.json), else the value itself.
export function words(texts, field, value) {
  if (value === null || value === undefined) return '—';
  const table = texts && texts[field];
  if (table && Object.prototype.hasOwnProperty.call(table, value)) return table[value];
  return String(value);
}

// One line saying what happened to a frame of an update and what it contributes to the map
// (ui.md §7): its status, reason and detail in plain words, then its contribution. `quality` the
// job's quality report, when it has one (contribution).
export function frameLine(texts, input, quality = null) {
  const parts = [words(texts, 'status', input.status)];
  if (input.reason) parts.push(words(texts, 'reason', input.reason));
  if (input.detail) parts.push(words(texts, 'detail', input.detail));
  const c = contribution(input, quality);
  if (c) parts.push(words(texts, 'contribution', c));
  return parts.join(' ');
}

// What a frame contributes to the map (map.md §3 "What a frame contributes", api.md §4), as a
// key of the texts file's `contribution`; null for a status the console does not know.
// * registered or provisional: its content, unless the floor check did not judge it or the job's
//   quality report lists it as excluded from content (height_inconsistent, floor_inconsistent,
//   map.md §4);
// * kept_at_prior: free-by-rule cells only; nothing with a conflicting prior; kept only for
//   too_close with no conflict nor looseness: the too-close exception, which holds with a metric
//   prior only (the input status does not say which prior it had: its text tells both cases);
// * rejected: nothing.
export function contribution(input, quality = null) {
  const { name, status, reason, detail } = input || {};
  if (status === 'registered' || status === 'provisional') {
    const excluded = ['height_inconsistent', 'floor_inconsistent'].some((k) => listOf(quality, k).includes(name));
    return detail === 'floor_not_judged' || excluded ? 'content_withheld' : status;
  }
  if (status === 'rejected') return 'rejected';
  if (status !== 'kept_at_prior') return null;
  if (detail === 'conflict_unsupported') return 'conflict_unsupported';
  if (reason === 'too_close' && (detail === null || detail === undefined)) return 'too_close';
  return 'kept_at_prior';
}

// The text of field `key` of an input status (api.md §4) in a panel: a body link in plain
// words, a null group seed with what it means, every other value field by field, each number by
// its unit.
export function inputText(texts, key, value) {
  if (key === 'body_link' && value && typeof value === 'object') return bodyLinkText(texts, value);
  if (key === 'group_seed' && value === null) return `${NONE} (tied to the map by its images)`;
  return nested(key, value);
}

// The columns of a job's inputs table (ui.md §7): every field any input holds, in the order
// first seen; and the inputs with status `filter` (every
// input when it is empty), in request order.
export function inputColumns(inputs) {
  return [...new Set(listOf({ inputs }, 'inputs').flatMap((i) => (i && typeof i === 'object' ? Object.keys(i) : [])))];
}
// The inputs table's columns (ui.md §7): the fields of inputColumns with status, reason and
// detail together after the name, followed by INPUT_LINE, the column of the plain-words line
// (frameLine) saying what happened to the frame and what it contributes. A pose is left to the
// input image's panel (ui.md §13).
export const INPUT_LINE = 'what happened';
const INPUT_HEAD = ['status', 'reason', 'detail'];
export function inputTableColumns(keys) {
  const head = INPUT_HEAD.filter((k) => keys.includes(k));
  const rest = keys.filter((k) => !INPUT_HEAD.includes(k) && k !== 'T_map_cam');
  const at = rest.includes('name') ? rest.indexOf('name') + 1 : 0;
  return [...rest.slice(0, at), ...head, INPUT_LINE, ...rest.slice(at)];
}

// A job as its raw body shows it (ui.md §7): without the T_map_cam of its inputs, but for the
// input named `keep` (the input image's, ui.md §13); the job itself when there is none to leave out.
export function withoutPoses(job, keep = null) {
  const posed = (i) => has(i, 'T_map_cam') && i.name !== keep;
  if (!listOf(job, 'inputs').some(posed)) return job;
  return { ...job, inputs: job.inputs.map((i) => (posed(i) ? Object.fromEntries(Object.entries(i).filter(([k]) => k !== 'T_map_cam')) : i)) };
}

export function inputsWith(inputs, filter) {
  return listOf({ inputs }, 'inputs').filter((i) => !filter || (i && i.status === filter));
}

// The job list in the order of ui.md §7: active jobs first, then the newest.
export function orderJobs(jobs) {
  const created = (j) => Date.parse(j.created_at) || 0;
  const active = (j) => (JOB_ACTIVE.includes(j.state) ? 1 : 0);
  return [...(jobs || [])].sort((x, y) => (active(y) - active(x)) || created(y) - created(x));
}

// A job's duration in seconds: from created_at to ended_at, or to `now` while it runs.
export function jobDuration(job, now = Date.now()) {
  return ((job.ended_at ? Date.parse(job.ended_at) : now) - Date.parse(job.created_at)) / 1000;
}

// -- text colours over the page (ui.md §10: text at least 4.5:1 on its background)

// A colour as [r, g, b] (0-255): '#rrggbb', 'rgb(r, g, b)' or a list; null otherwise.
export function parseColour(c) {
  if (Array.isArray(c)) return c.length >= 3 && c.slice(0, 3).every((v) => typeof v === 'number') ? c.slice(0, 3) : null;
  if (typeof c !== 'string') return null;
  let m = c.match(/^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i);
  if (m) return m.slice(1, 4).map((x) => parseInt(x, 16));
  m = c.match(/^rgb\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)$/i);
  return m ? m.slice(1, 4).map(Number) : null;
}

export function luminance(rgb) {
  const c = rgb.map((v) => v / 255).map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

export function contrast(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

export const TEXT_CONTRAST = 4.5;
export const PAGE_BG = [0x1d, 0x20, 0x27];

// The colour a label is written in: `colour` itself when it has 4.5:1 on the page's background
// (an object's display colour may not), else that colour lightened toward white until it has,
// so the label keeps its object's hue and stays legible. As 'rgb(r,g,b)'.
export function textColour(colour, bg = PAGE_BG) {
  const c = parseColour(colour) || [255, 255, 255];
  let out = c;
  for (let t = 0; contrast(out, bg) < TEXT_CONTRAST && t <= 1; t += 0.05) {
    out = c.map((v) => Math.round(v + (255 - v) * Math.min(t, 1)));
  }
  return `rgb(${out.join(',')})`;
}

// The grid header's echo of its parameters (ui.md §4), each that the header holds.
export function gridEcho(grid) {
  const parts = [];
  const m = (k) => (Object.prototype.hasOwnProperty.call(grid, k) ? `${k} ${byName(k, grid[k])}` : null);
  for (const k of ['cell_m', 'z_band_m', 'floor_z_m', 'floor_sigma_m', 'height_cap_m']) parts.push(m(k));
  if (Object.prototype.hasOwnProperty.call(grid, 'blind_disc')) parts.push(`blind_disc ${grid.blind_disc ?? '—'}`);
  return parts.filter(Boolean).join(' · ');
}


// The pointer's readout (ui.md §4 "Reading values"): its map x and y in metres to the
// centimetre (three decimals below 0.1 m, §10 "Numbers") and, with a grid loaded, the cell under it: [row, col], its state, observation
// count, height_m and floor_observed, in words. `cell` is {row, col, state, observations,
// height, floor} or null.
export const STATE_WORDS = ['unknown', 'free', 'occupied'];
export const FLOOR_WORDS = ['floor not observed', 'floor observed', 'free by rule', 'drop (floor below the floor height)'];
export function pointerText(x, y, cell = null) {
  // lengths as everywhere (ui.md §10): two decimals, three below 0.1 m; no "-0"
  const len = (v) => metres(Math.abs(v) < 0.0005 ? 0 : v);
  const out = [`x ${len(x)}, y ${len(y)}`];
  if (cell) {
    const height = cell.height === null || cell.height === undefined || Number.isNaN(cell.height) ? null : cell.height;
    out.push(`cell [${cell.row}, ${cell.col}]: ${STATE_WORDS[cell.state] ?? `state ${cell.state}`}, ` +
      `${cell.observations} observation${cell.observations === 1 ? '' : 's'}, height_m ${byName('height_m', height)}, ` +
      `${FLOOR_WORDS[cell.floor] ?? `floor_observed ${cell.floor}`}`);
  }
  return out.join(' · ');
}

// The newest version a job has committed so far (api.md §4: provisional_version,
// result_version and latest_version, the last counting intermediate fusing versions), or null.
export function committedVersion(job) {
  const vs = ['provisional_version', 'result_version', 'latest_version']
    .map((k) => (job ? job[k] : null)).filter((v) => typeof v === 'number');
  return vs.length ? Math.max(...vs) : null;
}

// A job's states while it may still commit (api.md §4).
export const JOB_ACTIVE = ['queued', 'registering', 'fusing'];

// Whether a watched job has ended, so its poll stops (ui.md §7 "Active jobs", §9): its last
// body holds a terminal state, or the job is no longer kept (job_not_found). A failed read of
// any other kind ends nothing: the job is polled again, with the spacing of §9.
export function jobEnded(body, readError = null) {
  const gone = (e) => Boolean(e) && e.code === 'job_not_found';
  if (gone(readError)) return true;
  if (body && typeof body.state === 'string') return !JOB_ACTIVE.includes(body.state);
  return gone(body && body.error);
}

// The quality report of a job (ui.md §7, map.md §4): `head` the rows of accepted and
// failed_checks (each check followed by its plain words); `fields` every other field, numbers
// with their units, the known ones in the schema's order and then any field this console does
// not know; `tables` its lists, each {name, head, rows} of texts (rows empty for an empty list).
export const QUALITY_LISTS = ['rotation_pairs', 'depth_pairs', 'suspect_keyframes', 'reregistered', 'replaced',
  'height_inconsistent', 'floor_inconsistent'];
export const QUALITY_FIELDS = ['scale_ratio_vs_prev', 'gauge_shift', 'max_displacement_m', 'max_displacement_deg',
  'prior_residuals', 'previous_residuals', 'rejected_share', 'low_confidence_share', 'rebuilt', 'prior_gravity_deg', 'prior_gravity',
  'prior_disagreement_deg', 'drift_correction', 'scale_check', 'prior_scale'];
export function qualityReport(q, texts) {
  const over = Object.fromEntries(QUALITY_FIELDS.map((k) => [k, (v) => nested(k, v)]));
  const head = rows(q, ['accepted', 'failed_checks'], [], {
    accepted: (v) => String(v),
    failed_checks: (v) => (Array.isArray(v) && v.length ? v.map((c) => `${c}: ${words(texts, 'failed_checks', c)}`).join(' ') : 'none'),
  }).filter((r) => r.known);
  const fields = rows(q, QUALITY_FIELDS, ['accepted', 'failed_checks', ...QUALITY_LISTS], over);
  const tables = [];
  for (const name of QUALITY_LISTS) {
    const v = q[name];
    if (!Array.isArray(v)) continue;
    const records = v.every((x) => x !== null && typeof x === 'object' && !Array.isArray(x));
    const keys = records ? [...new Set(v.flatMap((x) => Object.keys(x)))] : ['name'];
    tables.push({
      name,
      head: keys,
      rows: v.map((x) => (records ? keys.map((k) => nested(k, x[k])) : [nested(name, x)])),
    });
  }
  return { head, fields, tables };
}

// An input's body link (api.md §4): its state and reason followed by their plain words, then
// every other field by its name and unit.
export function bodyLinkText(texts, link) {
  const parts = [];
  if (has(link, 'state')) parts.push(`${link.state} — ${words(texts, 'body_link_state', link.state)}`);
  if (link.reason !== null && link.reason !== undefined) parts.push(`reason ${link.reason} — ${words(texts, 'body_link_reason', link.reason)}`);
  for (const [k, v] of Object.entries(link)) if (k !== 'state' && k !== 'reason') parts.push(`${k} ${nested(k, v)}`);
  return parts.join('; ');
}

// -- the map picker (ui.md §3 "Map picker")

// The fields of a map list entry the console knows (api.schema.json MapEntry).
export const MAP_ENTRY_KNOWN = ['name', 'latest_version', 'frames', 'objects', 'updated_at', 'active_jobs', 'created_at', 'kept_versions', 'running_job'];

// The fields of a map list entry the console does not know, each by name with its raw value
// (ui.md §3 "Later minors"), for its line in the map picker; null when it holds none.
export function entryExtra(m) {
  const out = rows(m, [], MAP_ENTRY_KNOWN);
  return out.length ? out.map((r) => `${r.key} ${r.text}`).join(' · ') : null;
}

// The maps the picker lists: those whose name holds `filter` (any case), newest commit first.
export function mapsShown(maps, filter = '') {
  const f = String(filter || '').trim().toLowerCase();
  return [...(maps || [])].filter((m) => !f || String(m.name).toLowerCase().includes(f))
    .sort((a, b) => (Date.parse(b.updated_at) || 0) - (Date.parse(a.updated_at) || 0));
}

// A map's line in the picker: name, latest version, keyframes, objects, the age of its last
// commit, whether a job is active, and the fields the console does not know; each the entry holds.
export function mapLine(m, now = Date.now()) {
  return `${m.name} — ${joinPresent(has(m, 'latest_version') ? `v${m.latest_version}` : null, has(m, 'frames') ? `${m.frames} keyframes` : null,
    has(m, 'objects') ? `${m.objects} objects` : null, has(m, 'updated_at') ? `last commit ${instant(m.updated_at, now)}` : null,
    m.active_jobs ? `${m.active_jobs} job(s) active` : null, entryExtra(m))}`;
}

// The version picker's options (ui.md §3): follow latest, then the kept versions of the versions
// read's body, newest first; a pinned version the list does not hold is kept at the end.
export function versionOptions(body, { latest = null, follow = true, pinned = null, now = Date.now() } = {}) {
  const list = [...listOf(body, 'versions')].reverse();
  const out = [{ value: 'follow', text: `follow latest${latest ? ` (v${latest})` : ''}` }]
    .concat(list.map((v) => ({ value: String(v.version), text: `v${v.version} · ${v.kind} · ${instant(v.created_at, now)}` })));
  if (!follow && !list.some((v) => v.version === pinned)) out.push({ value: String(pinned), text: `v${pinned}` });
  return out;
}

// The note beside the version picker (ui.md §10 "Feedback"): its versions read in progress or
// failed, with the error's code and message; null otherwise.
export function versionsNote(r) {
  if (r && r.state === 'loading') return { cls: 'loading', text: 'versions: loading…' };
  if (r && r.state === 'error') return { cls: 'error', text: `versions: ${r.error.code}: ${r.error.message}` };
  return null;
}
