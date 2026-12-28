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
  const withBounds = lineArrays({ bounds_m: { min: [0, 0, 0], max: [2, 2, 1] }, floor_z_m: 0 }, [box(1)]);
  const without = lineArrays({ floor_z_m: 0 }, [box(1)]);
  // floor squares: 3 + 3 segments of 6 values
  assert.equal(withBounds[0].length - without[0].length, 6 * 6);
  // axes (3) + box (12 edges)
  assert.equal(without[0].length, (3 + 12) * 6);
  assert.equal(without[0].length, without[1].length);
  // no summary at all, and one without bounds: the axes only
  assert.equal(lineArrays(null, [])[0].length, 3 * 6);
  assert.equal(lineArrays({ bounds_m: null }, [])[0].length, 3 * 6);
});

test('3-D lines: an object without color is drawn in the default colour, one without size_m is left out, the rest drawn', () => {
  const s = { bounds_m: { min: [0, 0, 0], max: [0.5, 0.5, 1] } };
  const [xyz, rgb] = quiet(() => lineArrays(s, [
    box(1, { color: undefined }), box(2, { size_m: undefined }), box(3)]));
  // floor squares (2 + 2), axes (3), two boxes (2 x 12)
  assert.equal(xyz.length, (4 + 3 + 24) * 6);
  const white = rgbOf(PALETTE.mark).map((v) => v / 255);
  const boxStart = (4 + 3) * 6;
  assert.deepEqual(rgb.slice(boxStart, boxStart + 3), white);
  assert.deepEqual(rgb.slice(boxStart + 12 * 6, boxStart + 12 * 6 + 3), [10 / 255, 20 / 255, 30 / 255]);
  assert.deepEqual(objectRgb({}), white);
  assert.deepEqual(objectRgb({ color: [255, 0, 0] }), [1, 0, 0]);
  // a struck object hidden, a moved one with its arrow, the closer look's cube, a selected one
  const [all] = lineArrays({}, [box(4, { state: 'struck' }), box(5, { state: 'moved', moved_from_m: [0, 0, 0.5] })],
    { select: { kind: 'object', id: '5' }, closer: { centre: [0, 0, 0] } });
  assert.ok(all.length > (3 + 12 + 12) * 6);
});

function planWith(d) {
  const view = { cx: 0, cy: 0, scale: 100, width: 400, height: 400 };
  return Object.assign(Object.create(PlanView.prototype), { d, view, app: { cameras: () => [], state: { select: null } }, overlays: { image: true, struck: false } });
}

test('plan pick: anywhere in a frustum, of several the input image of the nearest centre, a last camera only where no input image is', () => {
  const plan = planWith({ objects: null, grid: null });
  // looking along +y, level: a triangle from its apex to the image's edge 0.25 m ahead, 0.16 m to each side
  const at = (kind, id, x) => ({ kind, id, camera: cam, pose: { T: [[1, 0, 0, x], [0, 0, 1, 0], [0, -1, 0, 1], [0, 0, 0, 1]] } });
  plan.app.cameras = () => [at('image', 'a', 0)];
  const pick = (x, y) => (plan.pick(...plan.S(x, y)) || [])[1] ?? null;
  assert.deepEqual([pick(0, 0), pick(0, 0.2), pick(0.13, 0.24), pick(0.16, 0.25), pick(-0.08, 0.125)], ['a', 'a', 'a', 'a', 'a']); // apex, inside, a corner, an edge
  assert.deepEqual([pick(0, -0.05), pick(0.12, 0.1), pick(0.2, 0.25), pick(0, 0.3)], [null, null, null, null]); // beside it, however near its apex
  // it grows with the map: the same map points, ten times nearer
  plan.view = { ...plan.view, scale: 1000 };
  assert.deepEqual([pick(0.13, 0.24), pick(0, -0.01), pick(0.12, 0.1)], ['a', null, null]);
  plan.view = { ...plan.view, scale: 100 };
  // photos taken close together: each by the centre of its frustum, both reached
  plan.app.cameras = () => [at('last', 'l', 0.05), at('image', 'a', 0), at('image', 'b', 0.1)];
  assert.deepEqual([0, 0.04, 0.06, 0.1].map((x) => pick(x, 0.2)), ['a', 'a', 'b', 'b']);
  plan.app.cameras = () => [at('image', 'a', 0.2), at('last', 'l', 0)];
  assert.deepEqual([pick(0.1, 0.23), pick(0, 0.2)], ['a', 'l']);
  // at one place, the one drawn on top
  plan.app.cameras = () => [at('image', 'a', 0), at('image', 'b', 0)];
  assert.equal(pick(0, 0.1), 'b');
});

test('plan labels: the input images\' in the order sent, then that of a last camera alone, before every mark', () => {
  const plan = planWith({});
  const drawn = [];
  const ctx = { measureText: () => ({ width: 40 }), strokeText() {}, fillText: (t) => drawn.push(t) };
  Object.assign(plan, { labels: [], hover: null, stroke() {} });
  plan.app.state = { select: null };
  const canvas = { ...ctx, fill() {} };
  const camera = (kind, id, x) => ({ kind, id, name: id, alone: true, camera: cam, pose: { T: [[1, 0, 0, x], ...I.slice(1)] } });
  const left = (draw) => {
    plan.labels = [];
    drawn.length = 0;
    draw();
    plan.drawLabels(ctx);
    return [...drawn];
  };
  globalThis.Path2D = class { moveTo() {} lineTo() {} arc() {} closePath() {} };
  try {
    const passage = { id: 'p', kind: 'door', jambs_m: [[0.2, 0.1], [0.2, 0.2]], centre_m: [0.24, 0.08], width_m: 0.8, regions: ['r', null] };
    const marks = () => { plan.drawPassages(canvas, { passages: [passage] }); plan.label('x', 214, 190); };
    // all on one spot: the first image's name alone, the pointed one's beside it, and the '?' of a
    // passage to an unobserved side, which is part of its mark
    const all = () => { marks(); for (const c of [camera('last', 'last', 0), camera('image', 'a', 0), camera('image', 'b', 0.05)]) plan.drawCamera(canvas, c); };
    assert.deepEqual(left(all), ['?', 'a']);
    plan.hover = { kind: 'image', id: 'b' };
    assert.ok(left(all).includes('b'));
    plan.hover = null;
    // without the images that of the last camera alone is kept, and without cameras the marks
    assert.ok(left(() => { marks(); plan.drawCamera(canvas, camera('last', 'last', 0)); }).includes('last'));
    assert.deepEqual(left(marks), ['?', 'x']);
    // of two passages side by side the first keeps its label, the other still its '?'
    const door = (id, x, far) => ({ id, kind: 'door', jambs_m: [[x, 0], [x, 0.2]], centre_m: [x, 0.1], width_m: 0.8, regions: ['r', far] });
    const labels = left(() => plan.drawPassages(canvas, { passages: [door('p1', 0, 's'), door('p2', 0.3, null)] }));
    assert.deepEqual(labels, ['?', 'door p1 · 0.80 m']);
  } finally {
    delete globalThis.Path2D;
  }
});

test('plan pick: a grid without passages, frontiers or regions and objects without surfaces still pick', () => {
  const region = { id: 'r1', polygon_m: [[-1, -1], [1, -1], [1, 1], [-1, 1]] };
  const plan = planWith({ objects: { body: { objects: [box(1, { centre_m: [1.5, 1.5, 0.5] })] } }, grid: { body: { regions: [region] } } });
  // the screen centre is the map origin: inside the region
  assert.deepEqual(plan.pick(200, 200), ['region', 'r1']);
  // over the object
  assert.deepEqual(plan.pick(350, 50), ['object', 1]);
  // a grid without any list: nothing to pick there, no error
  const bare = planWith({ objects: { body: {} }, grid: { body: {} } });
  assert.equal(bare.pick(200, 200), null);
  // a record without a field it needs is skipped, the next one picked
  const partial = planWith({
    objects: { body: { objects: [{ id: 9, state: 'confirmed' }], surfaces: [{ id: 's0' }, { id: 's1', polygon_m: region.polygon_m }] } },
    grid: { body: { passages: [{ id: 'p0' }, { id: 'p1', centre_m: [0, 0] }], frontiers: [{ id: 'q0', centre_m: [-1, -1] }] } },
  });
  partial.app.cameras = () => [{ kind: 'image', id: 'f1', camera: cam, pose: { T: I } }];
  assert.deepEqual(quiet(() => partial.pick(200, 200)), ['image', 'f1']);
  partial.app.cameras = () => []; // rejected: nothing to pick
  assert.deepEqual(quiet(() => partial.pick(200, 200)), ['passage', 'p1']);
  assert.deepEqual(quiet(() => partial.pick(100, 300)), ['frontier', 'q0']);
  assert.deepEqual(quiet(() => partial.pick(250, 250)), ['surface', 's1']);
  // a struck object is not picked while struck objects are hidden
  const struck = planWith({ objects: { body: { objects: [box(2, { state: 'struck', centre_m: [0, 0, 0.5] })] } }, grid: null });
  assert.equal(struck.pick(200, 200), null);
  struck.overlays.struck = true;
  assert.deepEqual(struck.pick(200, 200), ['object', 2]);
});
