// Every request path the console sends (ui.md §9): routes of api.md §2 only, all GET, and
// `?version=<n>` on every versioned read so that one screen is one version (ui.md §3).

const q = encodeURIComponent;
const m = (map) => `/api/maps/${q(map)}`;

export const paths = {
  health: () => '/api/health',
  maps: () => '/api/maps',
  jobs: (map = null, limit = 50) => `/api/jobs?${map ? `map=${q(map)}&` : ''}limit=${limit}`,
  job: (id) => `/api/jobs/${q(id)}`,
  versions: (map) => `${m(map)}/versions`,
  pose: (map) => `${m(map)}/pose`,
  // versioned reads
  summary: (map, v) => `${m(map)}?version=${v}`,
  frames: (map, v) => `${m(map)}/frames?version=${v}`,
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
  frameImage: (map, v, frame) => `${m(map)}/frames/image?version=${v}&frame=${q(frame)}`,
};

// The versioned reads, by name (each must carry ?version=).
export const VERSIONED = ['summary', 'frames', 'objects', 'grid', 'birdseye', 'birdseyePng', 'points', 'frameImage'];

// The GET routes of api.md §2 the console may call, as patterns of the path without its query.
export const ROUTES = [
  /^\/api\/health$/, /^\/api\/maps$/, /^\/api\/jobs$/, /^\/api\/jobs\/[^/]+$/,
  /^\/api\/maps\/[^/]+$/, /^\/api\/maps\/[^/]+\/(versions|frames|objects|grid|points|birdseye|birdseye\.png|pose)$/,
  /^\/api\/maps\/[^/]+\/frames\/image$/,
];

export function isApiRoute(path) {
  const bare = path.split('?')[0];
  return ROUTES.some((r) => r.test(bare));
}
