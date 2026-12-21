// ui.md §9 "Heavy reads" and "In flight", in the parts that open and close within a view: the
// bird's-eye reads of the image base layer, a custom grid replaced, a closer look cleared or
// replaced (their reads still queued are never sent); and a poll's answer for a selection that
// changed meanwhile is dropped.
import test from 'node:test';
import assert from 'node:assert/strict';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { Loader, PollSet, Poller } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { PlanView, isBirdseyeKey } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { View3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';

const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };

class FakeSend {
  constructor() { this.calls = []; }
  send(path) {
    return new Promise((resolve, reject) => this.calls.push({ path, resolve: (body) => resolve({ body }), reject }));
  }
  paths() { return this.calls.map((c) => c.path); }
}

function setup() {
  globalThis.document = { hidden: false };
  globalThis.requestAnimationFrame = () => {};
  const send = new FakeSend();
  const app = new App();
  app.loader = new Loader((p, o) => send.send(p, o));
  app.syncPollers = () => {};
  Object.assign(app.state, { map: 'm', shown: 3 });
  return { app, send };
}

test("leaving the image base layer: its bird's-eye reads still queued are never sent", async () => {
  const { app, send } = setup();
  try {
    const plan = Object.assign(Object.create(PlanView.prototype), { app, base: 'image' });
    app.want('frames'); // in flight
    app.want('birdseye'); // queued
    app.want('birdseyePng'); // queued
    app.want('objects'); // queued: still shown by the plan view
    await flush();
    plan.setBase('height');
    assert.equal(plan.base, 'height');
    await flush();
    assert.equal(app.results.has(app.key('birdseye', 3, '')), false);
    assert.equal(app.results.has(app.key('birdseyePng', 3, '')), false);
    assert.equal(app.results.get(app.key('objects', 3, '')).state, 'loading');
    send.calls[0].resolve({ frames: [] });
    await flush();
    send.calls[1].resolve({ objects: [] });
    await flush();
    assert.deepEqual(send.paths(), ['/api/maps/m/frames?version=3', '/api/maps/m/objects?version=3']);
    // between grid layers nothing is dropped; back on the image layer it is asked again
    app.want('grid');
    plan.setBase('state');
    await flush();
    assert.equal(send.paths().at(-1), '/api/maps/m/grid?version=3');
    plan.setBase('image');
    app.want('birdseye');
    send.calls[2].resolve({});
    await flush();
    assert.equal(send.paths().at(-1), '/api/maps/m/birdseye?version=3');
    assert.ok(isBirdseyeKey('m|birdseyePng|3|') && isBirdseyeKey('m|birdseye|3|') && !isBirdseyeKey('m|grid|3|') && !isBirdseyeKey(null));
  } finally {
    delete globalThis.document;
  }
});

test('a custom grid replaced, and a closer look cleared or replaced: their queued reads are never sent', async () => {
  const { app, send } = setup();
  try {
    app.want('frames'); // in flight: the others queue behind it
    const old = { cell_m: 0.1 };
    app.planOptions.gridParams = old;
    app.want('grid', 3, old);
    const input = (v) => ({ value: v });
    const plan = Object.assign(Object.create(PlanView.prototype), {
      app, gridInputs: { cell_m: input('0.2'), z_min: input(''), z_max: input(''), footprint_radius_m: input(''), height_cap_m: input('') },
      discSelect: { value: '' },
    });
    plan.applyGrid();
    assert.deepEqual(app.planOptions.gridParams, { cell_m: 0.2 });
    await flush();
    assert.equal(app.results.has(app.key('grid', 3, JSON.stringify(old))), false);
    // the closer look: one box at a time, none once cleared
    const view = Object.assign(Object.create(View3d.prototype), { app });
    app.want('points', 3, { min: [0, 0, 0], max: [1, 1, 1], voxel: 0.01, maxPoints: 200000 });
    app.want('points', 3, { min: [0, 0, 0], max: [9, 9, 9], voxel: 0.04, maxPoints: 200000 }); // the overview
    view.dropCloser();
    send.calls[0].resolve({ frames: [] });
    await flush();
    // neither the old custom grid nor the closer look: the overview, still open, is sent next
    assert.deepEqual(send.paths(), ['/api/maps/m/frames?version=3', '/api/maps/m/points?version=3&min=0,0,0&max=9,9,9&voxel_m=0.04&max_points=200000']);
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
  p.stop(); // another version shown: this poll's read is still in flight
  release({ map: 'm', map_version: 3 });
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

test("the page drops the summary of the version it no longer shows (ui.md §9 'In flight')", async () => {
  globalThis.document = { hidden: false };
  globalThis.requestAnimationFrame = () => {};
  try {
    const send = new FakeSend();
    const app = new App();
    app.loader = new Loader((path, o) => send.send(path, o));
    // a clock whose timers run at the next turn: the first polls are sent within the flush
    const clock = { now: () => Date.now(), setTimeout: (fn, ms) => (ms > 0 ? setTimeout(fn, ms) : setImmediate(fn)), clearTimeout: (id) => { clearTimeout(id); clearImmediate(id); } };
    app.polls = new PollSet({ clock, hidden: () => false });
    app.maps = [{ name: 'm', latest_version: 3 }];
    Object.assign(app.state, { map: 'm', shown: 3, follow: false, pinned: 3 });
    app.syncPollers();
    await flush();
    const old = send.calls.find((c) => c.path === '/api/maps/m?version=3');
    assert.ok(old, send.paths().join(' '));
    app.pin(2); // the operator pins version 2 while version 3's summary is in flight
    old.resolve({ schema: 'oms/2.20', map: 'm', map_version: 3, latest_version: 3 });
    await flush();
    assert.equal(app.summary, null);
    assert.equal(app.state.shown, 2);
    app.polls.sync(new Map());
  } finally {
    delete globalThis.document;
  }
});
