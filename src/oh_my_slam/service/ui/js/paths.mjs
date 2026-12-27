// Every request path the console sends: the reads (ui.md §9), GETs of routes of api.md §2, and
// the writes and the locate an operator asks for (ui.md §12, §13).

const q = encodeURIComponent;
const m = (map) => `/api/maps/${q(map)}`;

export const paths = {
  health: () => '/api/health',
  maps: () => '/api/maps',
  jobs: (map = null, limit = 50) => `/api/jobs?${map ? `map=${q(map)}&` : ''}limit=${limit}`,
  job: (id) => `/api/jobs/${q(id)}`,
  summary: (map) => m(map),
  objects: (map) => `${m(map)}/objects`,
  grid: (map, params = null) => {
    const sent = Object.entries(params || {}).filter(([, v]) => v !== null && v !== undefined && v !== '');
    return `${m(map)}/grid${sent.length ? '?' : ''}${sent.map(([k, v]) => `${q(k)}=${q(String(v))}`).join('&')}`;
  },
  birdseye: (map) => `${m(map)}/birdseye`,
  birdseyePng: (map) => `${m(map)}/birdseye.png`,
  points: (map, { min, max, voxel, maxPoints }) =>
    `${m(map)}/points?min=${min.join(',')}&max=${max.join(',')}&voxel_m=${voxel}&max_points=${maxPoints}`,
};

// The GET routes of api.md §2 the console may call, as patterns of the path without its query.
export const ROUTES = [
  /^\/api\/health$/, /^\/api\/maps$/, /^\/api\/jobs$/, /^\/api\/jobs\/[^/]+$/,
  /^\/api\/maps\/[^/]+$/, /^\/api\/maps\/[^/]+\/(objects|grid|points|birdseye|birdseye\.png)$/,
];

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
