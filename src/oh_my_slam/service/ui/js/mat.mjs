// 4x4 matrices for the 3-D view, column-major Float32Array as WebGL takes them.

export function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  }
  return out;
}

export function perspective(fovyDeg, aspect, near, far) {
  const f = 1 / Math.tan((fovyDeg * Math.PI) / 360);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) / (near - far);
  out[11] = -1;
  out[14] = (2 * far * near) / (near - far);
  return out;
}

function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

export function lookAt(eye, target, up) {
  const z = norm(sub(eye, target));
  let x = cross(up, z);
  if (Math.hypot(...x) < 1e-9) x = [1, 0, 0]; // looking along up: any side
  x = norm(x);
  const y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}

// An orbit about `target` with z kept up: yaw counter-clockwise from +x, pitch above the
// horizontal (degrees), at `distance` metres.
export function orbitEye(target, yawDeg, pitchDeg, distance) {
  const y = (yawDeg * Math.PI) / 180, p = (pitchDeg * Math.PI) / 180;
  return [target[0] + distance * Math.cos(p) * Math.cos(y),
    target[1] + distance * Math.cos(p) * Math.sin(y),
    target[2] + distance * Math.sin(p)];
}

// The 3-D view's vertical field of view, degrees.
export const FOVY_DEG = 50;

// The orbit that fits a box [lo, hi] whole in the 3-D view (ui.md §5 "a fit to the bounds"),
// seen from `yaw` and `pitch`: about the box's centre, at the distance where the box's bounding
// sphere fits the narrower of the view's two fields of view (`aspect` its width over its height),
// with a margin. Every corner then lies inside the view, whatever the direction and the aspect.
export function fitOrbit(lo, hi, aspect, { yaw = -60, pitch = 35, fovyDeg = FOVY_DEG, margin = 1.05 } = {}) {
  const target = [0, 1, 2].map((i) => (lo[i] + hi[i]) / 2);
  const radius = Math.max(Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2, 0.5);
  const half = (fovyDeg * Math.PI) / 360;
  const halfX = Math.atan(Math.tan(half) * (aspect > 0 ? aspect : 1));
  return { target, yaw, pitch, distance: (margin * radius) / Math.sin(Math.min(half, halfX)) };
}

// The 3-D view's keys (ui.md §10, Keyboard): the arrows orbit by 5° (pitch kept within ±89.9°,
// so z stays up), Shift with an arrow pans the target by a tenth of the distance along the
// screen's right or its forward on the ground, + (or =) and - zoom. Answers the new orbit
// ({target, yaw, pitch, distance}, degrees and metres), or null for another key.
export function orbitKey(o, key, shift = false) {
  if (shift && key.startsWith('Arrow')) {
    const y = (o.yaw * Math.PI) / 180, step = o.distance / 10;
    const right = [-Math.sin(y), Math.cos(y)], forward = [-Math.cos(y), -Math.sin(y)];
    const [d, s] = { ArrowRight: [right, 1], ArrowLeft: [right, -1], ArrowUp: [forward, 1], ArrowDown: [forward, -1] }[key] || [null, 0];
    if (!d) return null;
    return { ...o, target: [o.target[0] + s * step * d[0], o.target[1] + s * step * d[1], o.target[2]] };
  }
  switch (key) {
    case 'ArrowLeft': return { ...o, yaw: o.yaw + 5 };
    case 'ArrowRight': return { ...o, yaw: o.yaw - 5 };
    case 'ArrowUp': return { ...o, pitch: Math.min(89.9, o.pitch + 5) };
    case 'ArrowDown': return { ...o, pitch: Math.max(-89.9, o.pitch - 5) };
    case '+': case '=': return { ...o, distance: Math.max(0.2, o.distance * 0.8) };
    case '-': return { ...o, distance: o.distance * 1.25 };
    default: return null;
  }
}

// A convex solid of the map as drawn on a width x height screen: its corners `points` projected,
// and where one of its `edges`, [from, to] pairs, passes the view's near plane, the point there; none
// when it lies all behind that plane.
export function projectSolid(m, points, edges, width, height) {
  const ahead = (p) => (m[2] + m[3]) * p[0] + (m[6] + m[7]) * p[1] + (m[10] + m[11]) * p[2] + m[14] + m[15]; // from that plane
  const cuts = edges.filter(([a, b]) => ahead(a) > 0 !== ahead(b) > 0).map(([a, b]) => {
    const t = ahead(a) / (ahead(a) - ahead(b));
    return a.map((v, i) => v + t * (b[i] - v));
  });
  return [...points.filter((p) => ahead(p) > 0), ...cuts].map((p) => project(m, p, width, height)).filter(Boolean);
}

// A map point through a view-projection matrix onto a width x height screen: [sx, sy, depth],
// null behind the camera.
export function project(m, p, width, height) {
  const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
  const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
  if (w <= 1e-9) return null;
  return [(x / w + 1) / 2 * width, (1 - y / w) / 2 * height, z / w];
}
