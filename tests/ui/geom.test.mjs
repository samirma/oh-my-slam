// ui.md §11 "Logic": what the console computes from a body (geom.mjs), with Node's runner.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as g from '../../src/oh_my_slam/service/ui/js/geom.mjs';

const b64 = (bytes) => Buffer.from(bytes).toString('base64');
const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);

test('a binary array of every dtype decodes little-endian with its shape, NaN included', () => {
  const f = new Float32Array([1.5, NaN, -2, 0]);
  const got = g.decodeBinary({ dtype: 'float32', shape: [2, 2], data: b64(new Uint8Array(f.buffer)) });
  assert.deepEqual(got.shape, [2, 2]);
  assert.equal(got.data[0], 1.5);
  assert.ok(Number.isNaN(got.data[1]));
  assert.equal(got.data[2], -2);
  const u16 = g.decodeBinary({ dtype: 'uint16', shape: [2], data: b64([0x34, 0x12, 0xff, 0xff]) });
  assert.deepEqual([...u16.data], [0x1234, 0xffff]);
  const u32 = g.decodeBinary({ dtype: 'uint32', shape: [1], data: b64([1, 0, 0, 0x80]) });
  assert.deepEqual([...u32.data], [0x80000001]);
  const u8 = g.decodeBinary({ dtype: 'uint8', shape: [3, 1], data: b64([0, 7, 255]) });
  assert.deepEqual([...u8.data], [0, 7, 255]);
  const empty = g.decodeBinary({ dtype: 'float32', shape: [0, 3], data: '' });
  assert.equal(empty.data.length, 0);
  assert.throws(() => g.decodeBinary({ dtype: 'int8', shape: [1], data: b64([1]) }));
  assert.throws(() => g.decodeBinary({ dtype: 'uint16', shape: [2], data: b64([1, 2]) }));
});

test('grid cells and map points convert both ways', () => {
  const grid = { origin_m: [-1.0, 2.0], cell_m: 0.05, shape: [40, 60] };
  assert.deepEqual(g.cellRect(grid, 0, 0), { x0: -1.0, y0: 2.0, x1: -0.95, y1: 2.05 });
  for (const [row, col] of [[0, 0], [3, 7], [39, 59]]) {
    const [x, y] = g.cellCentre(grid, row, col);
    assert.deepEqual(g.mapToCell(grid, x, y), [row, col]);
  }
  assert.equal(g.mapToCell(grid, -1.01, 2.0), null);
  assert.equal(g.mapToCell(grid, 0, 4.0), null);
  assert.equal(g.mapToCell(grid, 2.0, 2.0), null);
});

test('pixel_to_map and its inverse', () => {
  const A = [[0.02, 0, -3], [0, -0.02, 5]];
  const [x, y] = g.pixelToMap(A, 10, 20);
  close(x, -2.8);
  close(y, 4.6);
  const [u, v] = g.mapToPixel(A, x, y);
  close(u, 10);
  close(v, 20);
  const R = [[0.01, -0.005, 1], [0.004, 0.012, -2]];
  const back = g.mapToPixel(R, ...g.pixelToMap(R, 123, 45));
  close(back[0], 123, 1e-9);
  close(back[1], 45, 1e-9);
  assert.throws(() => g.mapToPixel([[1, 2, 0], [2, 4, 0]], 0, 0));
});

test('map to screen and back at several zooms, within a pixel', () => {
  for (const scale of [0.7, 10, 333, 4000]) {
    const view = { cx: 1.2, cy: -0.4, scale, width: 800, height: 600 };
    for (const p of [[0, 0], [1.2, -0.4], [-3.3, 7.1]]) {
      const [sx, sy] = g.mapToScreen(view, ...p);
      const [x, y] = g.screenToMap(view, sx, sy);
      assert.ok(Math.abs(x - p[0]) * scale < 1e-6 && Math.abs(y - p[1]) * scale < 1e-6);
    }
    const [sx, sy] = g.mapToScreen(view, 1.2 + 1 / scale, -0.4 + 1 / scale);
    close(sx, 401, 1e-6); // +x right
    close(sy, 299, 1e-6); // +y up
  }
  const fit = g.fitView([[0, 0, 0], [10, 5, 2]], 1000, 500);
  close(fit.cx, 5);
  close(fit.cy, 2.5);
  close(fit.scale, 90);
  const z = g.zoomAt(fit, 2, 100, 100);
  const before = g.screenToMap(fit, 100, 100), after = g.screenToMap(z, 100, 100);
  close(before[0], after[0], 1e-9);
  close(before[1], after[1], 1e-9);
});

function Rz(deg) {
  const a = (deg * Math.PI) / 180;
  return [[Math.cos(a), -Math.sin(a), 0], [Math.sin(a), Math.cos(a), 0], [0, 0, 1]];
}
function mul(A, B) {
  return A.map((r) => [0, 1, 2].map((j) => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
}
function T(R, t) {
  return [[...R[0], t[0]], [...R[1], t[1]], [...R[2], t[2]], [0, 0, 0, 1]];
}
// a camera looking along +x, level: x right = -y map, y down = -z map, z forward = +x map
const LEVEL = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]];

test('heading, pitch, roll and height of a keyframe', () => {
  const a = g.poseAngles(T(mul(Rz(30), LEVEL), [1, 2, 1.5]), 0.2);
  close(a.heading, 30, 1e-9);
  close(a.pitch, 0, 1e-9);
  close(a.roll, 0, 1e-9);
  close(a.height, 1.3, 1e-12);
  assert.deepEqual([a.x, a.y, a.z], [1, 2, 1.5]);
  // pitched up by 20 degrees about the camera's x axis
  const p = (20 * Math.PI) / 180;
  const up = [[1, 0, 0], [0, Math.cos(p), -Math.sin(p)], [0, Math.sin(p), Math.cos(p)]];
  const b = g.poseAngles(T(mul(LEVEL, up), [0, 0, 0]));
  close(b.pitch, 20, 1e-9);
  close(b.heading, 0, 1e-9);
  assert.equal(b.height, null);
  // rolled by 10 degrees about the optical axis
  const r = (10 * Math.PI) / 180;
  const roll = [[Math.cos(r), -Math.sin(r), 0], [Math.sin(r), Math.cos(r), 0], [0, 0, 1]];
  close(Math.abs(g.poseAngles(T(mul(LEVEL, roll), [0, 0, 0])).roll), 10, 1e-9);
  // looking straight down: no heading
  const down = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
  const c = g.poseAngles(T(down, [0, 0, 2]), 0);
  assert.equal(c.heading, null);
  close(c.pitch, -90, 1e-9);
  // 6 degrees from vertical still has one
  const q = (84 * Math.PI) / 180;
  const tilt = [[1, 0, 0], [0, Math.cos(q), Math.sin(q)], [0, -Math.sin(q), Math.cos(q)]];
  assert.notEqual(g.poseAngles(T(mul(LEVEL, tilt), [0, 0, 0])).heading, null);
});

test("an object's footprint and box corners, and a camera's frustum corners", () => {
  const o = { centre_m: [1, 2, 0.5], size_m: [2, 1, 1], yaw_deg: 90 };
  const f = g.footprint(o);
  const want = [[0.5, 3], [0.5, 1], [1.5, 1], [1.5, 3]];
  f.forEach((p, i) => { close(p[0], want[i][0], 1e-12); close(p[1], want[i][1], 1e-12); });
  const sides = g.footprintSides(o);
  assert.deepEqual(sides.map((s) => s[2]), ['x', 'y', 'x', 'y']);
  const k = g.boxCorners(o);
  assert.equal(k.length, 8);
  assert.deepEqual(k.map((p) => p[2]), [0, 0, 0, 0, 1, 1, 1, 1]);
  assert.equal(g.footprint({ centre_m: [0, 0, 0], size_m: [2, 2, 2] })[0][0], 1);
  const cam = { fx: 100, fy: 100, cx: 50, cy: 40, width: 100, height: 80 };
  const fr = g.frustum(cam, T(LEVEL, [0, 0, 1]), 1);
  assert.deepEqual(fr.centre, [0, 0, 1]);
  // the top-left corner: u = 0 (left: +y map), v = 0 (up: +z map), 1 m ahead (+x)
  close(fr.corners[0][0], 1);
  close(fr.corners[0][1], 0.5);
  close(fr.corners[0][2], 1.4);
  close(fr.corners[2][1], -0.5);
  close(fr.corners[2][2], 0.6);
});

test('the comparison of two versions and a measured distance with its sigma', () => {
  const a = [{ name: 'a', T_map_cam: T(LEVEL, [0, 0, 1]) }, { name: 'b', T_map_cam: T(LEVEL, [1, 0, 1]) },
    { name: 'c', T_map_cam: T(mul(Rz(1), LEVEL), [2, 0, 1]) }, { name: 'only', T_map_cam: T(LEVEL, [9, 9, 9]) }];
  const b = [{ name: 'a', T_map_cam: T(LEVEL, [0, 0, 1]) }, { name: 'b', T_map_cam: T(LEVEL, [1, 0.03, 1]) },
    { name: 'c', T_map_cam: T(LEVEL, [2, 0, 1]) }];
  const c = g.compareFrames(a, b);
  assert.equal(c.common, 3);
  assert.equal(c.moved, 2);
  close(c.maxPos, 0.03, 1e-12);
  close(c.medianPos, 0, 1e-12);
  close(c.maxRot, 1, 1e-6);
  close(c.medianRot, 0, 1e-6);
  assert.deepEqual(c.pairs[1].from, [1, 0.03, 1]);
  const even = g.compareFrames(a.slice(0, 2), b.slice(0, 2));
  close(even.medianPos, 0.015, 1e-12);
  const none = g.compareFrames(a, []);
  assert.equal(none.common, 0);
  assert.equal(none.medianPos, null);
  assert.equal(none.maxRot, null);
  const m = g.measure([0, 0], [3, 4], 0.1);
  close(m.distance, 5);
  close(m.sigma, 0.5);
  close(m.bearing, (Math.atan2(4, 3) * 180) / Math.PI);
  close(g.measure([0, 0], [0, -1], null).bearing, 270);
  assert.equal(g.measure([0, 0], [1, 0], null).sigma, null);
});

test('voxel_m of the overview, the closer look and the clip of the slider', () => {
  assert.equal(g.overviewVoxel([[0, 0, 0], [10, 5, 2]]), 0.04);
  assert.equal(g.overviewVoxel([[0, 0, 0], [1, 1, 1]]), 0.01);
  assert.equal(g.overviewVoxel([[0, 0, 0], [100, 5, 2]]), 0.1);
  assert.equal(g.overviewVoxel([[0, 0, 0], [13.6, 1, 1]]), 0.05);
  const b = g.closerBox([1, 2, 3]);
  assert.deepEqual(b, { min: [0.5, 1.5, 2.5], max: [1.5, 2.5, 3.5], voxel: 0.01 });
  // the slider fully raised hides nothing; its end is a whole decimetre, which the control reaches
  assert.deepEqual([g.clipAt(3, 3), g.clipAt(2.99, 3), g.clipAt(-0.5, 3)], [null, 2.99, -0.5]);
  for (let z = -2; z < 12; z += 0.07) {
    const { max } = g.clipRange([[0, 0, -3], [1, 1, z]]);
    assert.ok(max >= z + 0.5 && String(max).length <= 4, String(max));
  }
});

test('the colour scale runs through its stops', () => {
  assert.deepEqual(g.scaleColour(0), [0x44, 0x01, 0x54]);
  assert.deepEqual(g.scaleColour(1), [0xfd, 0xe7, 0x25]);
  assert.deepEqual(g.scaleColour(0.5), [0x21, 0x91, 0x8c]);
  assert.deepEqual(g.scaleColour(-1), g.scaleColour(0));
  assert.deepEqual(g.scaleColour(NaN), g.scaleColour(0));
  assert.deepEqual(g.rgbOf('#1d2027'), [0x1d, 0x20, 0x27]);
});

test('the state layer tells every cell kind apart by its texture, at every grid size', () => {
  const kinds = [[0, 0], [1, 1], [1, 2], [1, 0], [2, 1], [2, 3]]; // unknown, free x3, occupied, drop
  for (const cells of [1e4, 1e6, 4e6]) {
    const K = g.layerScale(cells);
    assert.ok(K >= 2);
    const tex = kinds.map(([st, fo]) => {
      const out = [];
      for (let b = 0; b < K; b++) for (let a = 0; a < K; a++) out.push(g.stateTexel(st, fo, K, a, b));
      return out.join(',');
    });
    assert.equal(new Set(tex).size, kinds.length, `K ${K}: ${tex.join(' | ')}`);
    // a drop is mostly the drop colour; free cells mostly free
    assert.ok(tex[5].split(',').includes('drop') && tex[3].split(',').filter((x) => x === 'free').length >= K * K - K);
  }
  // the height layer's drop cell carries the same cross as the state layer's, not only its hue
  // (ui.md §10 "Never by hue alone": the scale's low end is violet too)
  for (const K of [2, 3, 4]) {
    const cross = [];
    for (let b = 0; b < K; b++) for (let a = 0; a < K; a++) cross.push(g.dropTexel(K, a, b));
    assert.ok(cross.includes('bg') && cross.includes('drop'), `K ${K}`);
    for (let b = 0; b < K; b++) for (let a = 0; a < K; a++) assert.equal(g.stateTexel(2, 3, K, a, b), g.dropTexel(K, a, b));
  }
  const plan = readFileSync(new URL('../../src/oh_my_slam/service/ui/js/plan.mjs', import.meta.url), 'utf8');
  assert.match(plan, /v < 0 \? C\[g\.dropTexel\(K, a2, b\)\]/);
  assert.match(plan, /rect\(PALETTE\.drop, 'cross'\), 'drop \(below the floor/);
  assert.equal(g.layerScale(250000), 4);
  assert.equal(g.layerScale(250001), 3);
  assert.equal(g.layerScale(1500001), 2);
});

test('grid cells and bird\'s-eye pixels are drawn within a pixel of their map place, at every zoom', () => {
  const grid = { origin_m: [-3.2, 1.05], cell_m: 0.05, shape: [40, 60] };
  const A = [[0.02, 0, -4.01], [0, -0.02, 6.99]]; // +v down the image, as the bird's-eye draws it
  for (const scale of [0.7, 12, 333, 4000]) {
    const view = { cx: -1.1, cy: 1.7, scale, width: 1024, height: 700 };
    for (const K of [2, 3, 4]) {
      const t = g.gridTransform(view, grid, K);
      for (const [row, col] of [[0, 0], [39, 59], [17, 3]]) {
        // texture pixel (col K, (rows - 1 - row) K) is the cell's top-left corner: x0, y1
        const [sx, sy] = g.applyTransform(t, col * K, (grid.shape[0] - 1 - row) * K);
        const r = g.cellRect(grid, row, col);
        const [ex, ey] = g.mapToScreen(view, r.x0, r.y1);
        assert.ok(Math.abs(sx - ex) < 1 && Math.abs(sy - ey) < 1, `cell ${row},${col} at scale ${scale}`);
        const [fx, fy] = g.applyTransform(t, (col + 1) * K, (grid.shape[0] - row) * K);
        const [gx, gy] = g.mapToScreen(view, r.x1, r.y0);
        assert.ok(Math.abs(fx - gx) < 1 && Math.abs(fy - gy) < 1);
      }
    }
    const it = g.imageTransform(view, A);
    for (const [u, v] of [[0, 0], [399, 0], [123, 456]]) {
      // the image is drawn at (-0.5, -0.5): pixel (u, v) spans u - 0.5 .. u + 0.5, its centre at u
      const [sx, sy] = g.applyTransform(it, u, v);
      const [ex, ey] = g.mapToScreen(view, ...g.pixelToMap(A, u, v));
      assert.ok(Math.abs(sx - ex) < 1e-6 * Math.max(1, scale) && Math.abs(sy - ey) < 1e-6 * Math.max(1, scale));
    }
  }
});

test("on the image base layer an object's footprint lies where the bird's-eye image draws it (D8)", () => {
  // the image draws a footprint corner at pixel mapToPixel(A, corner); the overlay draws it at
  // mapToScreen(corner): through the image's transform both are one screen point, at every zoom
  const A = [[0.02, 0, -4.01], [0, -0.02, 6.99]];
  const obj = { centre_m: [1.3, 2.2, 0.4], size_m: [0.8, 0.5, 0.9], yaw_deg: 33 };
  for (const scale of [0.7, 40, 900]) {
    const view = { cx: 1, cy: 2, scale, width: 1200, height: 800 };
    const it = g.imageTransform(view, A);
    for (const [x, y] of g.footprint(obj)) {
      const [u, v] = g.mapToPixel(A, x, y);
      const [sx, sy] = g.applyTransform(it, u, v);
      const [ex, ey] = g.mapToScreen(view, x, y);
      assert.ok(Math.abs(sx - ex) < 1 && Math.abs(sy - ey) < 1, `scale ${scale}: ${sx},${sy} != ${ex},${ey}`);
    }
  }
});

test('the 3-D view tells struck and moved objects apart by dash (ui.md §10)', () => {
  const close = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-9);
  // dotted: 0.02 m every 0.07 m, the last dash cut at the end
  const d = g.dashes3d([0, 0, 0], [0.3, 0, 0], ...g.DOTTED_3D);
  assert.equal(d.length, 5);
  assert.ok(close(d[0][0], [0, 0, 0]) && close(d[0][1], [0.02, 0, 0]));
  assert.ok(close(d[1][0], [0.07, 0, 0]));
  assert.ok(d.every(([p, q]) => q[0] - p[0] <= 0.02 + 1e-9 && q[0] <= 0.3 + 1e-9));
  const cut = g.dashes3d([0, 0, 0], [0, 0, 0.18], ...g.DASHED_3D);
  assert.equal(cut.length, 2);
  assert.ok(close(cut[0][1], [0, 0, 0.1]) && close(cut[1][0], [0, 0, 0.15]) && close(cut[1][1], [0, 0, 0.18]));
  assert.deepEqual(g.dashes3d([1, 1, 1], [1, 1, 1], 0.1, 0.1), []);
  // moved: a dashed shaft to the centre, and a head of two strokes there, 25° off the shaft
  const arrow = g.movedArrow3d([0, 0, 0.5], [1, 0, 0.5]);
  const head = arrow.slice(-2);
  const shaft = arrow.slice(0, -2);
  assert.equal(shaft.length, 7); // 0.15 m period over 1 m
  for (const [p, q] of head) {
    assert.ok(close(p, [1, 0, 0.5]));
    assert.ok(Math.abs(Math.hypot(q[0] - 1, q[1]) - 0.1) < 1e-9 && q[0] < 1 && q[2] === 0.5);
    assert.ok(Math.abs(Math.abs(Math.atan2(q[1], 1 - q[0])) - 25 * Math.PI / 180) < 1e-9);
  }
  assert.deepEqual(g.movedArrow3d([1, 2, 3], [1, 2, 3]), []);
  // a purely vertical move still has a head, along -x
  const up = g.movedArrow3d([0, 0, 0], [0, 0, 1]).slice(-2);
  assert.ok(up.every(([, q]) => q[0] < 0 && q[2] === 1));
});

test('the 3-D view tells partial extents and the selection apart by dash and shape (ui.md §10)', async () => {
  const { lineArrays, legend3d, View3d } = await import('../../src/oh_my_slam/service/ui/js/view3d.mjs');
  const box = { id: 1, centre_m: [0, 0, 0.5], size_m: [1, 1, 1], yaw_deg: 0, state: 'confirmed', color: [10, 20, 30] };
  // the edges of the end faces of a partial axis: x crosses the faces at +/- 0.5 m in x
  const ex = g.partialEdges({ ...box, extent_seen: { x: 'partial', y: 'full', z: 'full' } });
  const k = g.boxCorners(box);
  g.BOX_EDGES.forEach(([i, j], e) => assert.equal(ex[e], Math.abs(k[i][0]) === 0.5 && k[i][0] === k[j][0], `edge ${i}-${j}`));
  assert.equal(ex.filter(Boolean).length, 8); // two faces of 4 edges each, none shared
  assert.equal(g.partialEdges({ ...box, extent_seen: { z: 'partial' } }).filter(Boolean).length, 8);
  assert.equal(g.partialEdges({ ...box, extent_seen: { x: 'partial', y: 'partial', z: 'partial' } }).filter(Boolean).length, 12);
  assert.ok(g.partialEdges(box).every((d) => !d));
  assert.ok(g.partialEdges(null).every((d) => !d));
  // drawn: a full box 12 segments; with a partial axis those 8 edges as dashes
  const segs = (objects, opts) => lineArrays({ cameras: {} }, [], objects, opts)[0].length / 6 - 3; // without the axes
  assert.equal(segs([box]), 12);
  const partial = segs([{ ...box, extent_seen: { x: 'partial', y: 'full', z: 'full' } }]);
  assert.equal(partial, 4 + 8 * g.dashes3d([0, 0, 0], [1, 0, 0], ...g.DASHED_3D).length);
  // the selected box: a second outline 0.05 m outside it, the same 12 edges
  assert.equal(segs([box], { select: { kind: 'object', id: '1' } }), 24);
  const grown = g.grownBox(box, 0.05);
  assert.deepEqual(grown.size_m, [1.1, 1.1, 1.1]);
  assert.deepEqual(box.size_m, [1, 1, 1]);
  // the selected keyframe: a second image rectangle beyond its frustum
  const I = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  const cam = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 };
  const f = { name: 'f1', camera_id: 'c', T_map_cam: I, pose_state: 'fused' };
  const frameSegs = (opts) => lineArrays({ cameras: { c: cam } }, [f], [], opts)[0].length / 6 - 3;
  assert.equal(frameSegs({}), 8);
  assert.equal(frameSegs({ select: { kind: 'keyframe', id: 'f1' } }), 12);
  const legend = legend3d().map(([, t]) => t).join(' | ');
  assert.ok(legend.includes('selected: a second outline') && legend.includes('extent partial: the end faces of that axis dashed'));
  // a toggle draws again with its legend; before the first update there is nothing to draw
  const calls = [];
  const view = Object.assign(Object.create(View3d.prototype), { draw: () => calls.push('draw'), renderInfo: () => calls.push('legend') });
  view.refresh();
  assert.deepEqual(calls, []);
  view.d = {};
  view.refresh();
  assert.deepEqual(calls, ['draw', 'legend']);
  const src = readFileSync(new URL('../../src/oh_my_slam/service/ui/js/view3d.mjs', import.meta.url), 'utf8');
  assert.match(src, /this\.colourMode = e\.target\.value; this\.uploadPoints\(true\); this\.refresh\(\);/);
  assert.match(src, /this\.showStruck = e\.target\.checked; this\.uploadLines\(\); this\.refresh\(\);/);
});

test('what the plan view computes from a body: a pixel\'s size, a polygon\'s centre, a layer\'s maximum', () => {
  close(g.pixelSize([[0.03, 0, -1], [0.04, -0.02, 2]]), 0.05);
  assert.deepEqual(g.polygonCentre([[0, 0], [2, 0], [2, 4], [0, 4]]), [1, 2]);
  assert.equal(g.maxOf(new Uint16Array([3, 9, 2])), 9);
  assert.equal(g.maxOf([]), 0);
});
