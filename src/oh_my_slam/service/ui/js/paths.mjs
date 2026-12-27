// Every request path the console sends: the reads (ui.md §9), GETs of routes of api.md §2 with
// `?version=<n>` on every versioned one so that one screen is one version (ui.md §3), and the
// writes and the locate an operator asks for (ui.md §12, §13).

const q = encodeURIComponent;
const m = (map) => `/api/maps/${q(map)}`;

export const paths = {
  health: () => '/api/health',
  maps: () => '/api/maps',
  jobs: (map = null, limit = 50) => `/api/jobs?${map ? `map=${q(map)}&` : ''}limit=${limit}`,
  job: (id) => `/api/jobs/${q(id)}`,
  versions: (map) => `${m(map)}/versions`,
  // versioned reads
  summary: (map, v) => `${m(map)}?version=${v}`,
  objects: (map, v) => `${m(map)}/objects?version=${v}`,
  grid: (map, v, params = null) => {
    let extra = '';
    for (const [k, val] of Object.entries(params || {})) {
      if (val !== null && val !== undefined && val !== '') extra += `&${q(k)}=${q(String(val))}`;
    }
    return `${m(map)}/grid?version=${v}${extra}`;
  },
  birdseye: (map, v) => `${m(map)}/birdseye?version=${v}`,
  birdseyePng: (map, v) => `${m(map)}/birdseye.png?version=${v}`,
  points: (map, v, min, max, voxel, maxPoints) =>
    `${m(map)}/points?version=${v}&min=${min.map(String).join(',')}&max=${max.map(String).join(',')}` +
    `&voxel_m=${voxel}&max_points=${maxPoints}`,
};

// The versioned reads, by name (each must carry ?version=).
export const VERSIONED = ['summary', 'objects', 'grid', 'birdseye', 'birdseyePng', 'points'];

// The GET routes of api.md §2 the console may call, as patterns of the path without its query.
export const ROUTES = [
  /^\/api\/health$/, /^\/api\/maps$/, /^\/api\/jobs$/, /^\/api\/jobs\/[^/]+$/,
  /^\/api\/maps\/[^/]+$/, /^\/api\/maps\/[^/]+\/(versions|objects|grid|points|birdseye|birdseye\.png)$/,
];

export function isApiRoute(path) {
  const bare = path.split('?')[0];
  return ROUTES.some((r) => r.test(bare));
}

// The writes (ui.md §12) and the locate (§13), each as [method, path].
export const writes = {
  update: (map) => ['POST', `${m(map)}/updates`],
  check: (map) => ['POST', `${m(map)}/updates?dry_run=1`],
  deleteMap: (map) => ['DELETE', m(map)],
  cancelJob: (id) => ['DELETE', `/api/jobs/${q(id)}`],
  locate: (map) => ['POST', `${m(map)}/locate`],
};

// The only requests but reads the console may send, as [method, pattern of the path and its query].
export const WRITES = [
  ['POST', /^\/api\/maps\/[^/?]+\/updates(\?dry_run=1)?$/],
  ['DELETE', /^\/api\/maps\/[^/?]+$/],
  ['DELETE', /^\/api\/jobs\/[^/?]+$/],
  ['POST', /^\/api\/maps\/[^/?]+\/locate$/],
];

export function isWrite(method, path) {
  return WRITES.some(([verb, r]) => verb === method && r.test(path));
}
