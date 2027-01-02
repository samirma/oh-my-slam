// ui.md §4 "Labels", §5 "Layers" and "Another map": nothing of a map stays when
// another is selected, even one of equal updated_at and object count; the view is fitted anew
// then, not at a commit; the 3-D layers and point size; labels that would overlap.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as g from '../../src/oh_my_slam/service/ui/js/geom.mjs';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { LocatedImages } from '../../src/oh_my_slam/service/ui/js/located.mjs';
import { PlanView } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { View3d, legend3d, lineArrays } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';

class FakeNode {
  constructor() { this.children = []; }
  append(...cs) { this.children.push(...cs); }
  replaceChildren(...cs) { this.children = cs; }
  get textContent() { return this.text ?? this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.text = String(v); this.children = []; }
}
class FakeElement extends FakeNode {
  constructor(tag) { super(); Object.assign(this, { tag, attrs: {}, on: {}, className: '', style: {}, dataset: {}, value: '', clientWidth: 400, clientHeight: 400, drawn: [] }); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, fn) { this.on[k] = fn; }
  get options() { return this.children; }
  all(test_) { return [test_(this) ? [this] : [], ...this.children.filter((c) => c instanceof FakeElement).map((c) => c.all(test_))].flat(); }
  // a 2-D context that notes the texts drawn since the last clear; WebGL 2 as a stand-in
  getContext(kind) {
    if (kind === 'webgl2') return new Proxy({}, { get: (_, k) => (/^[A-Z_]+$/.test(String(k)) ? k : (...a) => { this.drawn.push([k, ...a]); return {}; }) });
    return new Proxy({}, { set: () => true, get: (_, k) => (...a) => {
      if (k === 'clearRect' || k === 'fillRect') this.drawn = [];
      if (k === 'fillText') this.drawn.push(a[0]);
      return k === 'measureText' ? { width: a[0].length * 7 } : undefined;
    } });
  }
}
const GLOBALS = { Node: FakeNode, requestAnimationFrame: () => {}, ResizeObserver: class { observe() {} }, Path2D: class { moveTo() {} lineTo() {} closePath() {} arc() {} rect() {} }, window: { devicePixelRatio: 1 },
  document: { hidden: false, createElement: (tag) => new FakeElement(tag), createTextNode: (t) => Object.assign(new FakeNode(), { text: t }) } };
function withDom(fn) {
  Object.assign(globalThis, GLOBALS);
  try { return fn(); } finally { for (const k of Object.keys(GLOBALS)) delete globalThis[k]; }
}

const bin = (dtype, shape, array) => ({ dtype, shape, order: 'C', encoding: 'base64', data: Buffer.from(array.buffer).toString('base64') });
const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
const points = (map, x) => ({ map, updated_at: AT(1), voxel_m: 0.04, truncated: false, xyz: bin('float32', [1, 3], new Float32Array([x, 0, 0])),
  rgb: bin('uint8', [1, 3], new Uint8Array([255, 0, 0])), object_id: bin('uint32', [1], new Uint32Array([1])) });
const box = (id, extra = {}) => ({ id, label: 'cup', centre_m: [0, 0, 0.5], size_m: [0.2, 0.2, 0.2], yaw_deg: 0, state: 'confirmed', color: [10, 20, 30], ...extra });
const summary = (map, hi, n = 1) => ({ map, updated_at: AT(n), floor_z_m: 0, cameras: {}, bounds_m: { min: [0, 0, 0], max: [hi, hi, 1] } });

// an app of maps a and b, both committed at the same instant with one object, whose reads answer
// from `bodies`
function setup() {
  const app = new App();
  app.syncPollers = () => {};
  app.maps = ['a', 'b'].map((name) => ({ name, updated_at: AT(1) }));
  const bodies = { 'a|points': points('a', 1), 'b|points': points('b', 2), 'a|objects': { objects: [box(1, { client_label: 'my mug' })] }, 'b|objects': { objects: [box(1, { color: [200, 0, 0] })] } };
  app.read = (kind) => {
    const body = bodies[`${app.state.map}|${kind}`];
    return body ? { state: 'ok', body, at: AT(1), stale: app.reads.stale(AT(1)) } : { state: 'loading', body: null, at: null, stale: false };
  };
  app.selectMap('a');
  app.summary = summary('a', 4);
  return { app, bodies };
}

function view3dOf(app) {
  const view = (app.view3d = new View3d(app));
  view.fills = [];
  const real = view.fillMesh;
  view.fillMesh = function (m, xyz, rgb) { if (m === this.buffers.points) this.fills.push([xyz[0], ...rgb]); real.call(this, m, xyz, rgb); };
  return view;
}
const drew = (view) => { view.canvas.drawn = []; view.draw(); return view.canvas.drawn.filter((c) => c[0] === 'drawArrays').map((c) => c[1]); };

test('two maps of equal updated_at and object count: the second map\'s points replace the first\'s', () => withDom(() => {
  const { app } = setup();
  const view = view3dOf(app);
  view.update();
  view.update(); // nothing changed: not filled again
  assert.deepEqual(view.fills.map((f) => f[0]), [1]);
  app.selectMap('b');
  app.summary = summary('b', 4);
  view.update();
  assert.deepEqual(view.fills.map((f) => f[0]), [1, 2]);
  assert.equal(view.buffers.points.count, 1);
}));

test('while another map loads nothing of the previous one is drawn; a commit keeps the earlier points, stale', () => withDom(() => {
  const { app, bodies } = setup();
  const view = view3dOf(app);
  view.update();
  assert.deepEqual(drew(view), ['POINTS', 'LINES']);
  assert.deepEqual(view.labels.drawn, ['cup · my mug #1']);
  view.clip = 0.5;
  view.closer = { centre: [0, 0, 0] };
  // a commit of the same map, its points not read yet
  app.reads.saw('a', AT(2));
  app.summary = summary('a', 4, 2);
  view.update();
  assert.equal(view.buffers.points.count, 1);
  assert.deepEqual([view.d.points.at, view.d.points.stale], [AT(1), true]);
  delete bodies['b|points'];
  delete bodies['b|objects'];
  app.selectMap('b');
  assert.deepEqual(drew(view), []);
  view.update(); // no summary yet
  assert.deepEqual(view.labels.drawn, []);
  assert.deepEqual(drew(view), []);
  app.summary = summary('b', 4);
  view.update();
  assert.equal(view.buffers.points.count, 0);
  assert.deepEqual([view.clip, view.closer, view.d.points.state], [null, null, 'loading']);
}));

// ui.md §5 "Clip": the height each point mesh is cut at, as the shader is told it
const cutAt = (view) => {
  view.loc.clip = 'clip';
  view.canvas.drawn = [];
  view.draw();
  return view.canvas.drawn.filter((c) => c[0] === 'uniform1f' && c[1] === 'clip').map((c) => c[2]);
};
const readout = (view) => [view.info.textContent, view.legend.textContent];

test('the 3-D view shows the full height until the slider hides points, and again when it is fully raised', () => withDom(() => {
  const { app, bodies } = setup();
  app.summary = { ...summary('a', 4), bounds_m: { min: [0, 0, 0], max: [4, 4, 9] } };
  const view = view3dOf(app);
  view.closer = { centre: [0, 0, 8] };
  view.update();
  assert.ok(cutAt(view).every((z) => z > 1e6), String(cutAt(view)));
  assert.deepEqual([view.clip, view.clipInput.max, view.clipInput.value], [null, '9.5', '9.5']);
  for (const text of readout(view)) assert.match(text, /clip off: full height/);
  // lowered: the overview and the closer look are cut, never the lines
  view.clipInput.on.input({ target: { value: '2', max: '9.5' } });
  assert.deepEqual([view.clip, cutAt(view)[0], cutAt(view).at(-1) > 1e6], [2, 2, true]);
  for (const text of readout(view)) assert.match(text, /clip above 2\.00 m/);
  // Fit changes the camera only
  view.root.all((e) => e.attrs['data-key'] === '3d-fit')[0].on.click();
  assert.equal(view.clip, 2);
  // fully raised: nothing hidden, nor once the map is taller
  view.clipInput.on.input({ target: { value: '9.5', max: '9.5' } });
  assert.equal(view.clip, null);
  app.reads.saw('a', AT(2));
  app.summary = { ...summary('a', 4, 2), bounds_m: { min: [0, 0, 0], max: [4, 4, 12] } };
  view.update();
  assert.ok(cutAt(view).every((z) => z > 1e6));
  assert.deepEqual([view.clipInput.max, view.clipInput.value], ['12.5', '12.5']);
}));

test('the closer look and the points coloured by object follow the bodies they are drawn from', () => withDom(() => {
  const { app, bodies } = setup();
  const view = view3dOf(app);
  view.colourMode = 'object';
  view.update();
  bodies['a|objects'] = { objects: [box(1, { color: [0, 255, 0] })] }; // as many objects, other colours
  view.update();
  assert.deepEqual(view.fills.at(-1).slice(1), [0, 1, 0]);
  bodies['a|closer'] = points('a', 1);
  view.closer = { centre: [0, 0, 0] };
  view.update();
  assert.equal(view.buffers.closer.count, 1);
  view.closer = null;
  view.update();
  assert.equal(view.buffers.closer.count, 0);
}));

test('both views are fitted when the map changes and kept at a commit of it', () => withDom(() => {
  const { app } = setup();
  const view = view3dOf(app);
  const plan = (app.plan = new PlanView(app));
  view.update();
  plan.update();
  assert.deepEqual(view.orbit.target, [2, 2, 0.5]);
  view.orbit = { ...view.orbit, yaw: 10 };
  plan.view = { ...plan.view, cx: 9 };
  plan.marks = [[0, 0]];
  app.reads.saw('a', AT(2));
  app.summary = summary('a', 8, 2);
  view.update();
  plan.update();
  assert.deepEqual([view.orbit.yaw, view.orbit.target[0], plan.view.cx], [10, 2, 9]);
  app.selectMap('b');
  assert.deepEqual([plan.marks, plan.view, view.orbit], [[], null, null]);
  app.summary = summary('b', 20);
  view.update();
  plan.update();
  assert.deepEqual(view.orbit.target, [10, 10, 0.5]);
  assert.equal(plan.view.cx, 10);
}));

test('grid layers and bird\'s-eye bitmaps are kept per body: a map made again under its name has its own', () => withDom(() => {
  const plan = new PlanView(setup().app);
  const grid = (v) => ({ map: 'a', updated_at: AT(1), cell_m: 0.05, z_band_m: [0, 1], height_cap_m: 2, blind_disc: 'full', shape: [1, 1], layers: {
    state: bin('uint8', [1, 1], new Uint8Array([v])), observations: bin('uint16', [1, 1], new Uint16Array([v])),
    height_m: bin('float32', [1, 1], new Float32Array([v])), floor_observed: bin('uint8', [1, 1], new Uint8Array([1])) } });
  const [a, b] = [grid(1), grid(2)];
  assert.equal(plan.layer(a, 'raw').state.data[0], 1);
  assert.equal(plan.layer(b, 'raw').state.data[0], 2);
  assert.equal(plan.layer(a, 'raw'), plan.layer(a, 'raw'));
  globalThis.createImageBitmap = () => new Promise(() => {});
  const [p, q] = [{}, {}];
  plan.bitmap(p);
  plan.images.set(p, 'bitmap of p');
  assert.equal(plan.bitmap(q), null);
  assert.equal(plan.bitmap(p), 'bitmap of p');
  delete globalThis.createImageBitmap;
}));

test('the job list of the previous map is dropped when only the selected map\'s jobs are listed', () => withDom(() => {
  const { app } = setup();
  app.jobs = { jobs: [] };
  app.selectMap('b');
  assert.ok(app.jobs); // every map's jobs
  app.jobsAll = false;
  app.selectMap('a');
  assert.equal(app.jobs, null);
}));

test('the input image, boxes and labels are hidden by their toggles, with their legend and picking; the point size is set', () => withDom(() => {
  const I = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]];
  const image = { name: 'f.jpg', camera: { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 }, pose: { T: I, at: AT(1) } };
  const mark = { kind: 'image', id: 'f.jpg', ...image, lensKnown: true, stale: false };
  const segs = (o) => lineArrays({}, [box(1)], o)[0].length / 6 - 3;
  assert.deepEqual([segs({}), segs({ boxes: false })], [12, 0]);
  const legend = (o) => legend3d(o).map(([, t]) => t).join(' | ');
  assert.match(legend({ cameras: [mark] }), /input image: the frustum of its camera.*objects: box.*object label/);
  assert.match(legend({ cameras: [{ ...mark, stale: true }] }), /input image: .*dashed: stale: the map has changed since/);
  // images drawn alike share an entry
  assert.equal(legend({ cameras: [mark, { ...mark, id: 'g.jpg' }, { ...mark, id: 'h.jpg', stale: true }] }).match(/input image/g).length, 2);
  assert.doesNotMatch(legend({}), /input image|last camera|keyframe/);
  assert.doesNotMatch(legend({ boxes: false }), /objects: box|extent partial/);
  assert.doesNotMatch(legend({ labels: false }), /object label/);
  const { app } = setup();
  const view = view3dOf(app);
  view.update();
  const control = (key) => view.root.all((e) => e.attrs['data-key'] === key)[0];
  const at = () => { const c = view.vp; const w = c[15] + c[11] * 0.5; return [(1 + (c[8] * 0.5 + c[12]) / w) * 200, (1 - (c[9] * 0.5 + c[13]) / w) * 200]; };
  assert.deepEqual(view.pick(...at()), ['object', 1]);
  const lines = view.buffers.lines.count;
  control('3d-show-boxes').on.change({ target: { checked: false } });
  assert.equal(view.buffers.lines.count, lines - 24);
  assert.deepEqual(view.pick(...at()), ['object', 1]); // its label still shows
  control('3d-show-labels').on.change({ target: { checked: false } });
  assert.deepEqual(view.labels.drawn, []);
  assert.equal(view.pick(...at()), null);
  // the input image where the object was: drawn, named and picked, until its own toggle is off
  app.located = new LocatedImages({ map: 'a', images: [{ name: 'f.jpg', camera: image.camera }], body: { map: 'a', updated_at: AT(1),
    frames: [{ name: 'f.jpg', status: 'located', T_map_cam: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.5], [0, 0, 0, 1]] }] } });
  view.update();
  assert.deepEqual(view.labels.drawn, ['f.jpg']);
  assert.deepEqual(view.pick(...at()), ['image', 'f.jpg']);
  assert.equal(view.buffers.cameras.count, 8 * 6); // its eight edges, no face
  app.reads.saw('a', AT(2)); // a label was written
  view.draw();
  assert.deepEqual(view.labels.drawn, ['f.jpg']);
  app.reads.sawUpdate('a', AT(3));
  view.draw();
  assert.deepEqual(view.labels.drawn, ['f.jpg (stale)']);
  control('3d-show-image').on.change({ target: { checked: false } });
  assert.deepEqual([view.labels.drawn, view.pick(...at()), view.buffers.cameras.count], [[], null, 0]);
  control('3d-point-size').on.input({ target: { value: '6' } });
  assert.equal(view.pointPx, 6);
  assert.ok(view.canvas.drawn.some((c) => c[0] === 'uniform1f' && c[2] === 6));
}));

test('plan labels that would overlap are left out; the selected and the pointed item keep theirs', () => withDom(() => {
  const b = (x, rank) => ({ x, y: 0, w: 50, h: 13, rank });
  assert.deepEqual(g.placeLabels([b(0, 3), b(10, 3), b(50, 3), b(20, 1)]), [3]);
  assert.deepEqual(g.placeLabels([b(0, 3), b(10, 3), b(50, 3)]), [0, 2]);
  assert.deepEqual(g.placeLabels([b(0, 0), b(10, 0), b(20, 3)]), [0, 1]);
  const { app, bodies } = setup();
  bodies['a|objects'] = { objects: [box(1, { centre_m: [2, 2, 0], client_label: 'my mug' }), box(2, { centre_m: [2.05, 2, 0] })] };
  const plan = new PlanView(app);
  plan.update();
  const shown = () => plan.canvas.drawn.filter((t) => t.startsWith('cup'));
  assert.deepEqual(shown(), ['cup · my mug #1']);
  assert.match(plan.legend.textContent, /label that would overlap another is left out/);
  for (const k of ['objects', 'surfaces', 'regions', 'passages', 'frontiers']) plan.overlays[k] = false;
  plan.renderLegend();
  assert.doesNotMatch(plan.legend.textContent, /label that would overlap/);
  plan.cameras = () => [{ kind: 'image', id: 'f.jpg', pose: { T: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] }, camera: { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 }, lensKnown: true }];
  plan.renderLegend();
  assert.match(plan.legend.textContent, /label that would overlap another is left out/);
  delete plan.cameras;
  plan.overlays.objects = true;
  app.state.select = { kind: 'object', id: '2' };
  plan.draw();
  assert.deepEqual(shown(), ['cup #2']);
  app.state.select = null;
  plan.setHover(['object', 2]);
  assert.deepEqual(shown(), ['cup #2']);
  plan.canvas.on.pointerleave();
  assert.deepEqual(shown(), ['cup · my mug #1']);
}));
