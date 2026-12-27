// Numbers as the console writes them (ui.md §10): lengths in metres with two decimals, three
// below 0.1 m; angles in degrees with one decimal; relative sigmas and shares as percentages
// with one decimal; durations in seconds; instants in local time with an age. A null is "—",
// never 0.

export const NONE = '—';

const missing = (v) => v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v));

export function metres(v) {
  if (missing(v)) return NONE;
  return `${v.toFixed(Math.abs(v) < 0.1 ? 3 : 2)} m`;
}

export function degrees(v) {
  if (missing(v)) return NONE;
  return `${v.toFixed(1)}°`;
}

export function percent(v) {
  if (missing(v)) return NONE;
  return `${(v * 100).toFixed(1)} %`;
}

export function seconds(v) {
  if (missing(v)) return NONE;
  return `${v < 10 ? v.toFixed(2) : v.toFixed(1)} s`;
}

export function squareMetres(v) {
  if (missing(v)) return NONE;
  return `${v.toFixed(2)} m²`;
}

export function count(v) {
  if (missing(v)) return NONE;
  return String(v);
}

// An age in seconds as the largest whole unit: "12 s", "3 min", "2 h", "4 d".
export function age(s) {
  if (missing(s)) return NONE;
  const a = Math.max(0, s);
  if (a < 60) return `${Math.floor(a)} s`;
  if (a < 3600) return `${Math.floor(a / 60)} min`;
  if (a < 86400) return `${Math.floor(a / 3600)} h`;
  return `${Math.floor(a / 86400)} d`;
}

// An ISO instant in the browser's local time, with its age at `now` (ms since the epoch).
export function instant(iso, now = Date.now()) {
  if (missing(iso)) return NONE;
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return String(iso);
  const d = new Date(t);
  const pad = (n) => String(n).padStart(2, '0');
  const local = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ` +
    `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  return `${local} (${age((now - t) / 1000)} ago)`;
}

// Fields that are shares (0 to 1) without the _share suffix: an object's detection vote's
// `share` (map.md §5 detection_votes), the quality report's pair overlap and agreement ratios
// (map.md §4), a locate's inlier ratio and a rival's support (api.md §6).
const SHARES = /^(share|overlap|agree_ratio_[a-z]+|inlier_ratio|support)$/;

// A value of a field by its unit suffix (api.md naming): _m metres, _deg degrees, _rel and
// _share percentages, _s seconds; other numbers as they are; anything else as JSON.
export function byName(key, v) {
  if (missing(v)) return NONE;
  if (typeof v === 'number') {
    if (/_m$/.test(key)) return metres(v);
    if (/_m2$/.test(key)) return squareMetres(v);
    if (/_deg$/.test(key)) return degrees(v);
    if (/(_rel|_share)$/.test(key) || SHARES.test(key)) return percent(v);
    if (/_s$/.test(key)) return seconds(v);
    return String(v);
  }
  if (typeof v === 'string' || typeof v === 'boolean') return String(v);
  if (/^T_/.test(key) && isTransform(v)) return transform(v);
  if (Array.isArray(v) && v.length && numberTree(v)) {
    const unit = /_m$/.test(key) ? ' m' : /_deg$/.test(key) ? '°' : '';
    // a flat list of plain numbers stays as it is; a list with a unit, a null or a nested list
    // (a polygon, jambs, a passage's regions) has each number written as its unit says and each
    // null as a dash (ui.md §10)
    const flat = v.every((x) => typeof x === 'number');
    if (unit || !flat) return `${numberList(v, unit)}${unit}`;
  }
  return JSON.stringify(v);
}

// Numbers, nulls and lists of them, at any depth.
function numberTree(v) {
  return v.every((x) => x === null || typeof x === 'number' || (Array.isArray(x) && numberTree(x)));
}

function numberList(v, unit) {
  const one = (x) => {
    if (Array.isArray(x)) return numberList(x, unit);
    if (missing(x)) return NONE;
    if (unit === ' m') return x.toFixed(Math.abs(x) < 0.1 ? 3 : 2);
    if (unit === '°') return x.toFixed(1);
    return String(x);
  };
  return `[${v.map(one).join(', ')}]`;
}

function isTransform(T) {
  return Array.isArray(T) && T.length >= 3 && T.slice(0, 3).every((r) => Array.isArray(r) && r.length >= 4 && r.slice(0, 4).every((x) => typeof x === 'number'));
}

// A pose T_a_b (4 x 4): its rotation's rows with three decimals, then its translation in metres.
export function transform(T) {
  if (!isTransform(T)) return missing(T) ? NONE : JSON.stringify(T);
  const R = T.slice(0, 3).map((r) => `[${r.slice(0, 3).map((x) => x.toFixed(3)).join(', ')}]`).join(', ');
  return `R [${R}] · t ${numberList(T.slice(0, 3).map((r) => r[3]), ' m')} m`;
}

// A value that may hold records (the quality report's objects and lists, map.md §4): each
// field of a record by its own name and unit, records of a list in parentheses, names of a list
// joined; anything else as byName.
export function nested(key, v) {
  if (missing(v)) return NONE;
  if (Array.isArray(v)) {
    if (!v.length) return 'none';
    if (v.every((x) => x !== null && typeof x === 'object' && !Array.isArray(x))) return v.map((x) => `(${nested(key, x)})`).join('; ');
    if (v.every((x) => typeof x === 'string')) return v.join(', ');
    return byName(key, v);
  }
  if (typeof v === 'object') return Object.entries(v).map(([k, x]) => `${k} ${shareIn(key, k, x) ? percent(x) : nested(k, x)}`).join(', ');
  return byName(key, v);
}

// Fields of the records of a list that are shares by that list's definition, not by their own
// name: a label score is the label's detection_votes share (api.schema.json MapObject
// label_scores).
const SHARES_IN = { label_scores: ['score'] };
function shareIn(list, key, v) {
  return typeof v === 'number' && Object.prototype.hasOwnProperty.call(SHARES_IN, list) && SHARES_IN[list].includes(key);
}
