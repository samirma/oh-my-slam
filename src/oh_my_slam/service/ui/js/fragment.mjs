// The selection as the URL's fragment (ui.md §3):
// #map=<name>&view=<plan|3d|jobs|service>&select=<kind>:<id>&job=<id>&last_camera=off
// each value percent-encoded; unknown keys and kinds are ignored. The cameras (ui.md §13, §14)
// are not part of it, chosen or not; only the switch of the last cameras is, while it is off.

export const VIEWS = ['plan', '3d', 'jobs', 'service'];
const KEYS = ['map', 'view', 'select', 'job', 'last_camera'];
const KINDS = ['object', 'surface', 'passage', 'region', 'frontier', 'camera'];

// The fragment of a selection {map, view, select: {kind, id}, job, lastCamera (whether its switch
// is on)}; absent values are left out.
export function writeFragment(sel) {
  const parts = [];
  for (const key of KEYS) {
    let v = sel[key];
    if (key === 'select') v = v && KINDS.includes(v.kind) ? `${v.kind}:${v.id}` : null;
    if (key === 'last_camera') v = sel.lastCamera === false ? 'off' : null;
    if (v === null || v === undefined || v === '') continue;
    parts.push(`${key}=${encodeURIComponent(String(v))}`);
  }
  return parts.length ? `#${parts.join('&')}` : '';
}

// The selection a fragment names: {map, view, select, job}, each null when absent or not
// understood, and lastCamera, on but for `last_camera=off`.
export function readFragment(hash) {
  const out = { map: null, view: null, select: null, job: null, lastCamera: true };
  const text = (hash || '').replace(/^#/, '');
  for (const part of text.split('&')) {
    const eq = part.indexOf('=');
    if (eq < 0) continue;
    const key = part.slice(0, eq);
    let value;
    try {
      value = decodeURIComponent(part.slice(eq + 1));
    } catch {
      continue;
    }
    if (!KEYS.includes(key)) continue;
    if (key === 'last_camera') {
      out.lastCamera = value !== 'off';
    } else if (key === 'view') {
      if (VIEWS.includes(value)) out.view = value;
    } else if (key === 'select') {
      const colon = value.indexOf(':');
      if (KINDS.includes(value.slice(0, Math.max(colon, 0)))) out.select = { kind: value.slice(0, colon), id: value.slice(colon + 1) };
    } else if (value !== '') {
      out[key] = value;
    }
  }
  return out;
}
