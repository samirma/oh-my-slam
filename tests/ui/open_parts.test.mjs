// ui.md §9 "Heavy reads" and "In flight", in the parts that open and close within a view: the
// bird's-eye reads of the image base layer, a custom grid replaced, a closer look cleared or
// replaced (their reads still queued are never sent); and a poll's answer for a selection that
// changed meanwhile is dropped.
import test from 'node:test';
import assert from 'node:assert/strict';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { Loader, PollSet, Poller } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { PlanView } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { View3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';

const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };

class FakeSend {
  constructor() { this.calls = []; }
  send(path) {
    return new Promise((resolve, reject) => this.calls.push({ path, resolve: (body) => resolve({ body }), reject }));
  }
  paths() { return this.calls.map((c) => c.path); }
}

const BOX = { min: [0, 0, 0], max: [9, 9, 9], voxel: 0.04, maxPoints: 200000 };
const POINTS = '/api/maps/m/points?min=0,0,0&max=9,9,9&voxel_m=0.04&max_points=200000';
const AT = '2026-12-27T10:00:00.000Z';

function setup() {
  globalThis.document = { hidden: false };
  globalThis.requestAnimationFrame = () => {};
  const send = new FakeSend();
  const app = new App();
  app.loader = app.reads.loader = new Loader((p, o) => send.send(p, o));
  app.syncPollers = () => {};
  app.maps = [{ name: 'm', updated_at: AT }];
  app.selectMap('m');
  return { app, send };
}

test("leaving the image base layer: its bird's-eye reads still queued are never sent", async () => {
  const { app, send } = setup();
  try {
    const plan = Object.assign(Object.create(PlanView.prototype), { app, base: 'image' });
    app.read('points', BOX); // in flight
    app.read('birdseye'); // queued
    app.read('birdseyePng'); // queued
    app.read('objects'); // queued: still shown by the plan view
    await flush();
    plan.setBase('height');
    assert.equal(plan.base, 'height');
    await flush();
    assert.deepEqual(['birdseye', 'birdseyePng', 'objects'].map((k) => app.reads.held(k).state), ['none', 'none', 'loading']);
    send.calls[0].resolve({});
    await flush();
    send.calls[1].resolve({ objects: [] });
    await flush();
    assert.deepEqual(send.paths(), [POINTS, '/api/maps/m/objects']);
    // between grid layers nothing is dropped; back on the image layer it is asked again
    app.read('grid');
    plan.setBase('state');
    await flush();
    assert.equal(send.paths().at(-1), '/api/maps/m/grid');
    plan.setBase('image');
    app.read('birdseye');
    send.calls[2].resolve({});
    await flush();
    assert.equal(send.paths().at(-1), '/api/maps/m/birdseye');
  } finally {
    delete globalThis.document;
  }
});

test('a custom grid replaced, and a closer look cleared or replaced: their queued reads are never sent', async () => {
  const { app, send } = setup();
  try {
    app.read('objects'); // in flight: the others queue behind it
    const old = { cell_m: 0.1 };
    app.planOptions.gridParams = old;
    app.read('grid', old);
    const input = (v) => ({ value: v });
    const plan = Object.assign(Object.create(PlanView.prototype), {
      app, gridInputs: { cell_m: input('0.2'), z_min: input(''), z_max: input(''), footprint_radius_m: input(''), height_cap_m: input('') },
      discSelect: { value: '' },
    });
    plan.applyGrid();
    assert.deepEqual(app.planOptions.gridParams, { cell_m: 0.2 });
    await flush();
    assert.equal(app.reads.held('custom grid').state, 'none');
    // the closer look: one box at a time, none once cleared
    const view = Object.assign(Object.create(View3d.prototype), { app });
    app.read('closer', { min: [0, 0, 0], max: [1, 1, 1], voxel: 0.01, maxPoints: 200000 });
    app.read('points', BOX); // the overview
    view.dropCloser();
    send.calls[0].resolve({ objects: [] });
    await flush();
    // neither the old custom grid nor the closer look: the overview, still open, is sent next
    assert.deepEqual(send.paths(), ['/api/maps/m/objects', POINTS]);
  } finally {
    delete globalThis.document;
  }
});

test('a poll answered after the selection changed is dropped: neither its result nor its error is used', async () => {
  const clock = { now: () => 0, setTimeout: (fn) => { setImmediate(fn); return 1; }, clearTimeout() {} };
  let release;
  const got = [];
  const p = new Poller(() => new Promise((resolve) => { release = resolve; }), (b) => got.push(['ok', b]), (e) => got.push(['err', e]), { clock });
  p.start();
  await flush();
  p.stop(); // another map chosen: this poll's read is still in flight
  release({ map: 'm' });
  await flush();
  assert.deepEqual(got, []);
  let fail;
  const q = new Poller(() => new Promise((_, reject) => { fail = reject; }), (b) => got.push(['ok', b]), (e) => got.push(['err', e]), { clock });
  q.start();
  await flush();
  q.stop();
  fail(new Error('boom'));
  await flush();
  assert.deepEqual(got, []);
});

test("the page drops the summary of the map it no longer shows (ui.md §9 'In flight')", async () => {
  globalThis.document = { hidden: false };
  globalThis.requestAnimationFrame = () => {};
  try {
    const send = new FakeSend();
    const app = new App();
    app.loader = app.reads.loader = new Loader((path, o) => send.send(path, o));
    // a clock whose timers run at the next turn: the first polls are sent within the flush
    const clock = { now: () => Date.now(), setTimeout: (fn, ms) => (ms > 0 ? setTimeout(fn, ms) : setImmediate(fn)), clearTimeout: (id) => { clearTimeout(id); clearImmediate(id); } };
    app.polls = new PollSet({ clock, hidden: () => false });
    app.maps = ['m', 'n'].map((name) => ({ name, updated_at: AT }));
    app.selectMap('m');
    await flush();
    const old = send.calls.find((c) => c.path === '/api/maps/m');
    assert.ok(old, send.paths().join(' '));
    app.selectMap('n'); // while the summary of m is in flight
    old.resolve({ schema: 'oms/4.0', map: 'm', updated_at: AT });
    await flush();
    assert.deepEqual([app.summary, app.state.map], [null, 'n']);
    app.polls.sync(new Map());
  } finally {
    delete globalThis.document;
  }
});
