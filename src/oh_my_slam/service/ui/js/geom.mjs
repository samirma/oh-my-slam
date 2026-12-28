// What the console computes from a body (ui.md §4-§6, §11): binary arrays, the grid, the
// bird's-eye image and the screen as maps of the map frame, a camera's angles, footprints,
// boxes and frustums, and a measured distance. No page element
// is touched here, so Node's test runner checks it all.

const SIZES = { uint8: 1, uint16: 2, uint32: 4, float32: 4 };
const ARRAYS = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array, float32: Float32Array };
const DEG = 180 / Math.PI;

function base64Bytes(text) {
  const raw = atob(text);
  const out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
  return out;
}

// A Binary body (api.schema.json $defs/Binary) as {dtype, shape, data}: data a typed array of
// the product of shape, read little-endian. An unknown dtype or a wrong length throws.
export function decodeBinary(b) {
  const size = SIZES[b.dtype];
  if (!size) throw new Error(`unknown dtype ${b.dtype}`);
  const count = b.shape.reduce((a, n) => a * n, 1);
  const bytes = base64Bytes(b.data);
  if (bytes.length !== count * size) {
    throw new Error(`${bytes.length} bytes for ${count} values of ${b.dtype}`);
  }
  const view = new DataView(bytes.buffer);
  const data = new ARRAYS[b.dtype](count);
  for (let i = 0; i < count; i++) {
    const o = i * size;
    data[i] = b.dtype === 'uint8' ? bytes[o]
      : b.dtype === 'uint16' ? view.getUint16(o, true)
        : b.dtype === 'uint32' ? view.getUint32(o, true)
          : view.getFloat32(o, true);
  }
  return { dtype: b.dtype, shape: b.shape.slice(), data };
}

// -- the grid (map.md §6): cell [row, col] covers x from origin + col * cell, y from origin +
// row * cell, one cell wide

// The cell under map point (x, y), or null outside the grid.
export function mapToCell(grid, x, y) {
  const [ox, oy] = grid.origin_m;
  const col = Math.floor((x - ox) / grid.cell_m);
  const row = Math.floor((y - oy) / grid.cell_m);
  const [rows, cols] = grid.shape;
  if (row < 0 || col < 0 || row >= rows || col >= cols) return null;
  return [row, col];
}

// A grid layer is drawn K x K texture pixels per cell (K >= 2, fewer for larger grids) so that
// the state layer's patterns show at every grid size; the texture is drawn unsmoothed.
export function layerScale(cells) {
  return cells <= 250000 ? 4 : cells <= 1500000 ? 3 : 2;
}

// The colour of texture pixel (a, b), 0 <= a, b < K, of a state-layer cell (ui.md §4, §10):
// 'unknown', 'free', 'occupied', 'drop', or 'pattern' / 'bg' for a pattern's pixels. A free
// cell is plain when its floor was observed (floor_observed 1), dotted when free by rule (2)
// and hatched when its floor was not observed (0); a drop (3) is crossed apart from occupied.
export function stateTexel(state, floor, K, a, b) {
  if (state === 0) return 'unknown';
  if (state === 1) {
    if (floor === 2) return a === (K >> 1) && b === (K >> 1) ? 'pattern' : 'free';
    if (floor === 0) return a === b ? 'pattern' : 'free';
    return 'free';
  }
  if (floor === 3) return dropTexel(K, a, b);
  return 'occupied';
}

// The texture pixel (a, b) of a drop cell, in every base layer that draws one (the state and
// the height layers, ui.md §10 "Never by hue alone"): 'drop', crossed by 'bg' pixels.
export function dropTexel(K, a, b) {
  return a === K - 1 - b || (K > 2 && a === b) ? 'bg' : 'drop';
}

// The canvas transform [a, b, c, d, e, f] (CanvasRenderingContext2D.setTransform's order, in
// CSS pixels) that draws a grid layer of K texture pixels per cell at (0, 0): the texture's top
// row is the grid's last row, and cell [row, col] covers its map rectangle.
export function gridTransform(view, grid, K) {
  const rows = grid.shape[0];
  const k = (view.scale * grid.cell_m) / K;
  return [k, 0, 0, k, view.width / 2 + (grid.origin_m[0] - view.cx) * view.scale,
    view.height / 2 - (grid.origin_m[1] + rows * grid.cell_m - view.cy) * view.scale];
}

// The canvas transform that draws the bird's-eye image at (-0.5, -0.5): the centre of its pixel
// (u, v) lands on pixel_to_map(u, v) (map.md §8).
export function imageTransform(view, A) {
  const [[a, b, c], [d, e, f]] = A;
  const s = view.scale;
  return [s * a, -s * d, s * b, -s * e, view.width / 2 + (c - view.cx) * s, view.height / 2 - (f - view.cy) * s];
}

// The length one image pixel covers on the map, in metres (the size of pixel_to_map's first
// column): the bird's-eye legend's scale.
export function pixelSize(A) {
  return Math.hypot(A[0][0], A[1][0]);
}

// -- the plan view's screen: map +x right, +y up; view = {cx, cy, scale (px per m), width,
// height}, (cx, cy) the map point at the screen's centre

export function mapToScreen(view, x, y) {
  return [view.width / 2 + (x - view.cx) * view.scale, view.height / 2 - (y - view.cy) * view.scale];
}

export function screenToMap(view, sx, sy) {
  return [view.cx + (sx - view.width / 2) / view.scale, view.cy - (sy - view.height / 2) / view.scale];
}

// The view that fits bounds_m ([[x, y, z], [x, y, z]]) in width x height, with a margin.
export function fitView(bounds, width, height, margin = 0.05) {
  const [lo, hi] = bounds;
  const w = Math.max(hi[0] - lo[0], 0.5), h = Math.max(hi[1] - lo[1], 0.5);
  const scale = Math.min(width / w, height / h) * (1 - 2 * margin);
  return { cx: (lo[0] + hi[0]) / 2, cy: (lo[1] + hi[1]) / 2, scale, width, height };
}

// Zoom by factor about screen point (sx, sy): that point stays under the pointer.
export function zoomAt(view, factor, sx, sy) {
  const [x, y] = screenToMap(view, sx, sy);
  const scale = Math.min(Math.max(view.scale * factor, 0.5), 5000);
  const next = { ...view, scale };
  const [nx, ny] = screenToMap(next, sx, sy);
  return { ...next, cx: next.cx + (x - nx), cy: next.cy + (y - ny) };
}

// The plan view's keys (ui.md §10, Keyboard), so the view is used without a pointer: the arrows
// pan by 50 px, + (or =) and - zoom about the centre, 0 fits the map, and Enter or Space acts at
// the centre as a click there (a measured point while measuring, else a selection). Answers
// {view} for a new view, {fit: true}, {at: [sx, sy]} for the click, or null for another key.
export const PAN_PX = 50;
export function planKey(view, key) {
  const step = PAN_PX / view.scale;
  const centre = [view.width / 2, view.height / 2];
  switch (key) {
    case 'ArrowLeft': return { view: { ...view, cx: view.cx - step } };
    case 'ArrowRight': return { view: { ...view, cx: view.cx + step } };
    case 'ArrowUp': return { view: { ...view, cy: view.cy + step } };
    case 'ArrowDown': return { view: { ...view, cy: view.cy - step } };
    case '+': case '=': return { view: zoomAt(view, 1.25, ...centre) };
    case '-': return { view: zoomAt(view, 0.8, ...centre) };
    case '0': return { fit: true };
    case 'Enter': case ' ': return { at: centre };
    default: return null;
  }
}

// -- poses: T row-major nested 4x4; T_map_cam's columns are the camera's x (r), y (d) and z (f)
// axes in the map frame

export function position(T) {
  return [T[0][3], T[1][3], T[2][3]];
}

export function axes(T) {
  return {
    r: [T[0][0], T[1][0], T[2][0]],
    d: [T[0][1], T[1][1], T[2][1]],
    f: [T[0][2], T[1][2], T[2][2]],
  };
}

const VERTICAL_DEG = 5;

// A camera's angles and height (ui.md §6): heading counter-clockwise from +x (null within 5
// degrees of vertical), pitch positive upward, roll 0 when the image's horizontal is level.
export function poseAngles(T, floorZ = null) {
  const { r, d, f } = axes(T);
  const fz = Math.max(-1, Math.min(1, f[2]));
  const vertical = Math.abs(fz) > Math.cos(VERTICAL_DEG / DEG);
  const [x, y, z] = position(T);
  return {
    x, y, z,
    height: floorZ === null || floorZ === undefined ? null : z - floorZ,
    heading: vertical ? null : Math.atan2(f[1], f[0]) * DEG,
    pitch: Math.asin(fz) * DEG,
    roll: Math.atan2(r[2], -d[2]) * DEG,
  };
}

// -- objects (map.md §5): footprint and box about centre_m, turned by yaw_deg about z

export function footprint(obj) {
  const [cx, cy] = obj.centre_m;
  const [sx, sy] = obj.size_m;
  const a = (obj.yaw_deg || 0) / DEG;
  const c = Math.cos(a), s = Math.sin(a);
  return [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([i, j]) => {
    const u = i * sx / 2, v = j * sy / 2;
    return [cx + c * u - s * v, cy + s * u + c * v];
  });
}

// The footprint's sides in order (+x side, +y side, -x side, -y side of the box's own axes) as
// [start, end, axis]: a side normal to the box's x axis is 'x'.
export function footprintSides(obj) {
  const p = footprint(obj);
  return [[p[3], p[0], 'x'], [p[0], p[1], 'y'], [p[1], p[2], 'x'], [p[2], p[3], 'y']];
}

export function boxCorners(obj) {
  const z = obj.centre_m[2], h = obj.size_m[2] / 2;
  const foot = footprint(obj);
  return [...foot.map(([x, y]) => [x, y, z - h]), ...foot.map(([x, y]) => [x, y, z + h])];
}

export const BOX_EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7]];

// The corners of each end face of a box (boxCorners' order), per axis of its own: for 'x' the
// faces at +/- half of size_m x, those the axis crosses.
const END_FACES = { x: [[0, 3, 4, 7], [1, 2, 5, 6]], y: [[0, 1, 4, 5], [2, 3, 6, 7]], z: [[0, 1, 2, 3], [4, 5, 6, 7]] };

// Per edge of BOX_EDGES, whether it is drawn dashed (ui.md §4, §10 "partial extents"): an edge
// of an end face of an axis whose extent_seen is `partial` (the box may reach farther past it).
export function partialEdges(obj) {
  const seen = obj && obj.extent_seen && typeof obj.extent_seen === 'object' ? obj.extent_seen : {};
  const faces = Object.keys(END_FACES).filter((a) => seen[a] === 'partial').flatMap((a) => END_FACES[a]);
  return BOX_EDGES.map(([i, j]) => faces.some((f) => f.includes(i) && f.includes(j)));
}

// A box grown by `margin` metres on every side: the selected box's second outline (ui.md §10:
// the selection told apart by shape as well as colour).
export function grownBox(obj, margin) {
  return { ...obj, size_m: obj.size_m.map((v) => v + 2 * margin) };
}

// A 3-D line from a to b as dashes (ui.md §10 "Never by hue alone", the 3-D view): `pattern`
// alternates the lengths on and off in metres ([on, off], or [on, off, on, off] for a dash and a
// dot), repeated from a; [start, end] pairs, the last one cut at b.
export function dashes3d(a, b, ...pattern) {
  const d = [0, 1, 2].map((i) => b[i] - a[i]);
  const len = Math.hypot(...d);
  const at = (t) => [0, 1, 2].map((i) => a[i] + d[i] * t / len);
  const out = [];
  if (!(len > 0)) return out;
  for (let t = 0, i = 0; t < len; i = (i + 2) % pattern.length) {
    out.push([at(t), at(Math.min(t + pattern[i], len))]);
    t += pattern[i] + pattern[i + 1];
  }
  return out;
}

// The 3-D view's struck box edges are dotted, a moved object's arrow dashed (metres); a struck
// box's partial end faces dash-dotted, so a struck record keeps its partial extents apart.
export const DOTTED_3D = Object.freeze([0.02, 0.05]);
export const DASHED_3D = Object.freeze([0.10, 0.05]);
export const DASHDOT_3D = Object.freeze([0.10, 0.04, 0.02, 0.04]);

// The pattern of a box edge in the 3-D view (ui.md §10 "Never by hue alone"): null for a solid
// edge; an edge of a partial end face dashed; a struck box's edges dotted, those of its partial
// end faces dash-dotted. The four are told apart by dash.
export function edgePattern(struck, partial) {
  if (struck) return partial ? DASHDOT_3D : DOTTED_3D;
  return partial ? DASHED_3D : null;
}

// The plan view's line dash (canvas setLineDash, pixels) of an object footprint's side (ui.md
// §4, §10 "Never by hue alone"): solid; a side a partial axis crosses dashed; a struck record's
// sides dotted, its partial sides dash-dotted.
export const PLAN_DASH = Object.freeze({ solid: [], partial: [6, 4], struck: [2, 4], struckPartial: [8, 3, 2, 3] });
export function sideDash(struck, partial) {
  if (struck) return partial ? PLAN_DASH.struckPartial : PLAN_DASH.struck;
  return partial ? PLAN_DASH.partial : PLAN_DASH.solid;
}

// A moved object's arrow in the 3-D view, from where it was to where it is: its shaft dashed
// (DASHED_3D) and a head of two 0.1 m strokes at `to`, 25° either side of the shaft, in the
// horizontal plane. [start, end] pairs; none when the two points coincide.
export function movedArrow3d(from, to, head = 0.1) {
  const dx = to[0] - from[0], dy = to[1] - from[1];
  if (!(Math.hypot(dx, dy, to[2] - from[2]) > 0)) return [];
  const out = dashes3d(from, to, ...DASHED_3D);
  const a = Math.hypot(dx, dy) > 0 ? Math.atan2(-dy, -dx) : Math.PI; // a vertical move: a head along -x
  for (const s of [-1, 1]) {
    const t = a + s * 25 * Math.PI / 180;
    out.push([to, [to[0] + head * Math.cos(t), to[1] + head * Math.sin(t), to[2]]]);
  }
  return out;
}

// -- camera frustums (ui.md §15)

// The depth of every frustum along the optical axis, metres.
export const FRUSTUM_M = 0.25;
// How many times as far from the apex the second image rectangle of a selected one lies.
export const SELECTED_FAR = 1.3;
// The lens drawn when that of the camera is not known: 4:3, 60 degrees wide.
export const NOMINAL_LENS = Object.freeze({ width: 640, height: 480, fx: 320 / Math.tan(30 / DEG), fy: 320 / Math.tan(30 / DEG), cx: 320, cy: 240 });

// A camera's frustum in the map: its apex and the corners of its image rectangle `depth` metres
// along the optical axis, from fx, fy, cx, cy, width, height (distortion not drawn) and T_map_cam.
// It depends on nothing of a view.
export function frustum(cam, T, depth = FRUSTUM_M) {
  const corners = [[0, 0], [cam.width, 0], [cam.width, cam.height], [0, cam.height]];
  const apply = (p) => [0, 1, 2].map((i) => T[i][0] * p[0] + T[i][1] * p[1] + T[i][2] * p[2] + T[i][3]);
  return {
    apex: position(T),
    corners: corners.map(([u, v]) => apply([(u - cam.cx) / cam.fx * depth, (v - cam.cy) / cam.fy * depth, depth])),
  };
}

// The sides of its image rectangle, and all its edges, as [from, to] pairs of map points.
export const rectangleSides = ({ corners }) => corners.map((c, i) => [c, corners[(i + 1) % 4]]);
export const frustumEdges = (f) => [...f.corners.map((c) => [f.apex, c]), ...rectangleSides(f)];

// The dash of a camera's frustum (ui.md §10 "Never by hue alone", §15): solid; dashed when stale;
// dotted when its pose is uncertain (`kept_at_prior`); dash-dotted when both. `CAMERA_DASH` in the
// plan view's pixels, `CAMERA_DASH_3D` in metres.
export const CAMERA_DASH = Object.freeze({ solid: [], stale: [6, 3], uncertain: [2, 2], both: [6, 2, 2, 2] });
export const CAMERA_DASH_3D = Object.freeze({ solid: null, stale: [0.03, 0.02], uncertain: [0.006, 0.014], both: [0.04, 0.012, 0.006, 0.012] });
export function cameraDash(mark, dashes = CAMERA_DASH) {
  return dashes[mark.stale && mark.uncertain ? 'both' : mark.stale ? 'stale' : mark.uncertain ? 'uncertain' : 'solid'];
}

// The convex hull of points of the screen, in order round it: the outline of a frustum as drawn.
export function hull(points) {
  const p = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (list) => {
    const out = [];
    for (const [x, y] of list) {
      for (; out.length > 1; out.pop()) {
        const [[ax, ay], [bx, by]] = out.slice(-2);
        if ((bx - ax) * (y - ay) - (by - ay) * (x - ax) > 0) break;
      }
      out.push([x, y]);
    }
    return out.slice(0, -1);
  };
  return p.length < 2 ? p : [...half(p), ...half(p.reverse())];
}

// How far (x, y) lies outside a hull, 0 inside it; a hull may be a line or a point.
export function outside(outline, x, y) {
  let inside = outline.length > 2, best = Infinity;
  outline.forEach(([ax, ay], i) => {
    const [bx, by] = outline[(i + 1) % outline.length];
    const dx = bx - ax, dy = by - ay;
    if (dx * (y - ay) - dy * (x - ax) < 0) inside = false;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
    best = Math.min(best, Math.hypot(ax + t * dx - x, ay + t * dy - y));
  });
  return inside ? 0 : best;
}

// -- measuring (ui.md §4)

// Two points: distance, bearing counter-clockwise from +x in [0, 360), and the distance's
// sigma from the scale's (distance x scale_sigma_rel).
export function measure(a, b, scaleSigmaRel) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const distance = Math.hypot(dx, dy);
  let bearing = Math.atan2(dy, dx) * DEG;
  if (bearing < 0) bearing += 360;
  return { distance, bearing, sigma: scaleSigmaRel === null || scaleSigmaRel === undefined ? null : distance * scaleSigmaRel };
}

// -- the 3-D view's reads (ui.md §5)

export const OVERVIEW_MAX_POINTS = 200000;

// voxel_m = L / 250 rounded to the centimetre, within 0.01-0.10 m; L the bounds' longest side.
export function overviewVoxel(bounds) {
  const [lo, hi] = bounds;
  const L = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const v = Math.round((L / 250) * 100) / 100;
  return Math.min(0.1, Math.max(0.01, v));
}

// The closer look: a 1 m cube centred on a point, at voxel 0.01 m.
export function closerBox(centre) {
  return { min: centre.map((c) => c - 0.5), max: centre.map((c) => c + 0.5), voxel: 0.01 };
}

// The clip slider's range (ui.md §5) from the summary's bounds [min, max]: from the bounds'
// lowest z, rounded down to the decimetre, to their highest rounded up plus 0.5 m.
export function clipRange(bounds) {
  return { min: Math.floor(bounds[0][2] * 10) / 10, max: Math.round(Math.ceil(bounds[1][2] * 10) + 5) / 10 };
}

// The clip a slider at `value` of its range up to `max` sets, metres: null, nothing hidden, when
// it is fully raised.
export function clipAt(value, max) {
  return value >= max ? null : value;
}

// -- colour scales (README "Operator console"): sRGB between five stops, low to high

export const SCALE_STOPS = ['#440154', '#3b528b', '#21918c', '#5ec962', '#fde725'];

function hexRgb(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

export function scaleColour(t) {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (SCALE_STOPS.length - 1);
  const i = Math.min(Math.floor(x), SCALE_STOPS.length - 2);
  const a = hexRgb(SCALE_STOPS[i]), b = hexRgb(SCALE_STOPS[i + 1]);
  const w = x - i;
  return a.map((v, k) => Math.round(v + (b[k] - v) * w));
}

export function rgbOf(hex) {
  return hexRgb(hex);
}

// The mean of a polygon's vertices, where its label is written.
export function polygonCentre(poly) {
  return poly.reduce((acc, [x, y]) => [acc[0] + x / poly.length, acc[1] + y / poly.length], [0, 0]);
}

// The largest value of an array (0 when it is empty or holds no larger one).
export function maxOf(data) {
  let m = 0;
  for (const v of data) if (v > m) m = v;
  return m;
}

// Which labels are drawn (ui.md §4), as indices in drawing order: boxes {x, y, w, h, rank} in
// screen pixels, (x, y) their top left corner. Rank 0 is always drawn; another only when it
// overlaps none drawn before it, the lowest rank first, then in the order given.
export function placeLabels(boxes) {
  const order = boxes.map((_, i) => i).sort((a, b) => boxes[a].rank - boxes[b].rank || a - b);
  const placed = [];
  for (const i of order) {
    const b = boxes[i];
    const free = placed.every((j) => {
      const p = boxes[j];
      return b.x >= p.x + p.w || p.x >= b.x + b.w || b.y >= p.y + p.h || p.y >= b.y + b.h;
    });
    if (b.rank === 0 || free) placed.push(i);
  }
  return placed;
}
