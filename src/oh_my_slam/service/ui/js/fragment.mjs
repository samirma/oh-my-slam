// The selection as the URL's fragment (ui.md §3):
// #map=<name>&version=<n|latest>&view=<plan|3d|jobs|versions|service>&select=<kind>:<id>&job=<id>
// each value percent-encoded; unknown keys and kinds are ignored. The input image (ui.md §13) is
// not part of it, chosen or not.

export const VIEWS = ['plan', '3d', 'jobs', 'versions', 'service'];
const KEYS = ['map', 'version', 'view', 'select', 'job'];
const KINDS = ['object', 'surface', 'passage', 'region', 'frontier', 'camera'];

// The fragment of a selection {map, version ('latest' or a number), view, select: {kind, id},
// job}; absent values are left out.
export function writeFragment(sel) {
  const parts = [];
  for (const key of KEYS) {
    let v = sel[key];
    if (key === 'select') v = v && KINDS.includes(v.kind) ? `${v.kind}:${v.id}` : null;
    if (v === null || v === undefined || v === '') continue;
    parts.push(`${key}=${encodeURIComponent(String(v))}`);
  }
  return parts.length ? `#${parts.join('&')}` : '';
}

// The selection a fragment names: {map, version, view, select, job}, each null when absent or
// not understood.
export function readFragment(hash) {
  const out = { map: null, version: null, view: null, select: null, job: null };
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
    if (key === 'version') {
      if (value === 'latest') out.version = 'latest';
      else if (/^[1-9][0-9]*$/.test(value)) out.version = Number(value);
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
