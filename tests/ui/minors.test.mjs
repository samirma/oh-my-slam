// ui.md §3 "Later minors" in the views: removing a field from a body never breaks the console.
// A list, the summary's bounds or a record field a later minor removed leaves out what it drew;
// the rest of the plan view and the 3-D view is still drawn and can still be picked.
import test from 'node:test';
import assert from 'node:assert/strict';
import { PlanView, PALETTE } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { lineArrays, objectRgb } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';
import { rgbOf } from '../../src/oh_my_slam/service/ui/js/geom.mjs';

const quiet = (fn) => {
  const warn = console.warn;
  console.warn = () => {};
  try { return fn(); } finally { console.warn = warn; }
};

const I = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
const cam = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 };
const box = (id, extra = {}) => ({ id, label: 'cup', centre_m: [1, 1, 0.5], size_m: [0.2, 0.2, 0.2], yaw_deg: 0, state: 'confirmed', color: [10, 20, 30], ...extra });

test('3-D lines: a summary without bounds_m has no floor squares, the axes and records are still drawn', () => {
  const frames = [{ name: 'f1', camera_id: 'c', T_map_cam: I, pose_state: 'fused' }];
  const withBounds = lineArrays({ bounds_m: { min: [0, 0, 0], max: [2, 2, 1] }, floor_z_m: 0, cameras: { c: cam } }, frames, [box(1)]);
  const without = lineArrays({ floor_z_m: 0, cameras: { c: cam } }, frames, [box(1)]);
  // floor squares: 3 + 3 segments of 6 values
  assert.equal(withBounds[0].length - without[0].length, 6 * 6);
  // axes (3) + frustum (4 rays + 4 sides) + box (12 edges)
  assert.equal(without[0].length, (3 + 8 + 12) * 6);
  assert.equal(without[0].length, without[1].length);
  // no summary at all, and a summary without cameras: the axes only
  assert.equal(lineArrays(null, frames, [])[0].length, 3 * 6);
  assert.equal(lineArrays({ bounds_m: null }, frames, [])[0].length, 3 * 6);
});

test('3-D lines: an object without color is drawn in the default colour, one without size_m is left out, the rest drawn', () => {
  const s = { bounds_m: { min: [0, 0, 0], max: [0.5, 0.5, 1] }, cameras: {} };
  const [xyz, rgb] = quiet(() => lineArrays(s, [{ name: 'f', camera_id: 'c', T_map_cam: I }], [
    box(1, { color: undefined }), box(2, { size_m: undefined }), box(3)]));
  // floor squares (2 + 2), axes (3), two boxes (2 x 12); the frame's camera is not in the summary
  assert.equal(xyz.length, (4 + 3 + 24) * 6);
  const white = rgbOf(PALETTE.fused).map((v) => v / 255);
  const boxStart = (4 + 3) * 6;
  assert.deepEqual(rgb.slice(boxStart, boxStart + 3), white);
  assert.deepEqual(rgb.slice(boxStart + 12 * 6, boxStart + 12 * 6 + 3), [10 / 255, 20 / 255, 30 / 255]);
  assert.deepEqual(objectRgb({}), white);
  assert.deepEqual(objectRgb({ color: [255, 0, 0] }), [1, 0, 0]);
  // a frame without T_map_cam is left out, the others drawn
  const [fx] = quiet(() => lineArrays({ cameras: { c: cam } }, [{ name: 'a', camera_id: 'c' }, { name: 'b', camera_id: 'c', T_map_cam: I }], []));
  assert.equal(fx.length, (3 + 8) * 6);
  // a struck object hidden, a moved one with its arrow, the closer look's cube, a selected one
  const [all] = lineArrays({ cameras: {} }, [], [box(4, { state: 'struck' }), box(5, { state: 'moved', moved_from_m: [0, 0, 0.5] })],
    { select: { kind: 'object', id: '5' }, closer: { centre: [0, 0, 0] } });
  assert.ok(all.length > (3 + 12 + 12) * 6);
});

function planWith(d) {
  const view = { cx: 0, cy: 0, scale: 100, width: 400, height: 400 };
  return Object.assign(Object.create(PlanView.prototype), { d, view, overlays: { struck: false } });
}

test('plan pick: a grid without passages, frontiers or regions and objects without surfaces still pick', () => {
  const region = { id: 'r1', polygon_m: [[-1, -1], [1, -1], [1, 1], [-1, 1]] };
  const plan = planWith({ frames: { body: {} }, objects: { body: { objects: [box(1, { centre_m: [1.5, 1.5, 0.5] })] } }, grid: { body: { regions: [region] } } });
  // the screen centre is the map origin: inside the region
  assert.deepEqual(plan.pick(200, 200), ['region', 'r1']);
  // over the object
  assert.deepEqual(plan.pick(350, 50), ['object', 1]);
  // a grid without any list: nothing to pick there, no error
  const bare = planWith({ frames: null, objects: { body: {} }, grid: { body: {} } });
  assert.equal(bare.pick(200, 200), null);
  // a record without a field it needs is skipped, the next one picked
  const partial = planWith({
    frames: { body: { frames: [{ name: 'no-pose' }, { name: 'f1', T_map_cam: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]] }] } },
    objects: { body: { objects: [{ id: 9, state: 'confirmed' }], surfaces: [{ id: 's0' }, { id: 's1', polygon_m: region.polygon_m }] } },
    grid: { body: { passages: [{ id: 'p0' }, { id: 'p1', centre_m: [0, 0] }], frontiers: [{ id: 'q0', centre_m: [-1, -1] }] } },
  });
  assert.deepEqual(quiet(() => partial.pick(200, 200)), ['keyframe', 'f1']);
  partial.d.frames = null;
  assert.deepEqual(quiet(() => partial.pick(200, 200)), ['passage', 'p1']);
  assert.deepEqual(quiet(() => partial.pick(100, 300)), ['frontier', 'q0']);
  assert.deepEqual(quiet(() => partial.pick(250, 250)), ['surface', 's1']);
  // a struck object is not picked while struck objects are hidden
  const struck = planWith({ frames: null, objects: { body: { objects: [box(2, { state: 'struck', centre_m: [0, 0, 0.5] })] } }, grid: null });
  assert.equal(struck.pick(200, 200), null);
  struck.overlays.struck = true;
  assert.deepEqual(struck.pick(200, 200), ['object', 2]);
});

test('plan update: a versions body without versions leaves the comparison list empty and the view drawn', () => {
  globalThis.Node = class {};
  globalThis.document = { createElement: () => ({ append() {}, replaceChildren() {}, setAttribute() {}, addEventListener() {} }),
    createTextNode: () => ({}) };
  try {
    let drawn = 0;
    const versions = { state: 'ok', body: { schema: 'oms/2.20', map: 'm' } };
    const app = { has: () => true, state: { shown: 3, compare: null } };
    const plan = Object.assign(Object.create(PlanView.prototype), {
      app, base: 'image', baseSelect: { value: '', options: [] }, overlayInputs: {}, overlayReasons: {},
      compareSelect: { value: '', dataset: {}, replaceChildren() {}, append() {} }, measureButton: { setAttribute() {} },
      measuring: false, data: () => ({ versions }), draw: () => { drawn += 1; }, renderTexts() {},
    });
    for (const k of ['pose', 'objects', 'struck', 'surfaces', 'regions', 'passages', 'frontiers']) {
      plan.overlayInputs[k] = {};
      plan.overlayReasons[k] = {};
    }
    plan.update();
    assert.equal(drawn, 1);
    assert.equal(plan.compareSelect.dataset.sig, '[]');
    versions.body.versions = [{ version: 1 }, { version: 3 }];
    plan.update();
    assert.equal(plan.compareSelect.dataset.sig, '[1]');
  } finally {
    delete globalThis.document;
    delete globalThis.Node;
  }
});
