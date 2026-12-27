// ui.md §7 and §9 in the page's state (main.mjs App), against a fake fetch: an item
// chosen again is closed; moving to another view drops the reads the closed one queued; the heavy
// reads carry their spacing; every polled read waits while the page is hidden.
import test from 'node:test';
import assert from 'node:assert/strict';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { LIMITS, Loader } from '../../src/oh_my_slam/service/ui/js/load.mjs';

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
  app.loader = app.reads.loader = new Loader((p, o) => send.send(p, o));
  app.syncPollers = () => {}; // the polls are not under test here
  app.maps = [{ name: 'm', updated_at: '2026-12-27T10:00:00.000Z' }];
  app.selectMap('m');
  return { app, send };
}

function teardown() {
  delete globalThis.document;
}

test('an item chosen again is closed', () => {
  const { app } = setup();
  try {
    app.select('object', 1);
    assert.deepEqual(app.state.select, { kind: 'object', id: '1' });
    app.select('object', 1);
    assert.equal(app.state.select, null);
  } finally {
    teardown();
  }
});

test('moving to another view drops the heavy reads the closed one queued', async () => {
  const { app, send } = setup();
  const states = () => ['birdseye', 'objects', 'grid'].map((k) => app.reads.held(k).state);
  try {
    app.read('birdseye'); // in flight
    app.read('objects'); // queued
    app.read('grid'); // queued
    await flush();
    app.setView('plan'); // the same view: nothing dropped
    await flush();
    assert.deepEqual(states(), ['loading', 'loading', 'loading']);
    app.setView('jobs');
    await flush();
    assert.deepEqual(states(), ['loading', 'none', 'none']);
    send.calls[0].resolve({});
    await flush();
    assert.deepEqual(send.paths(), ['/api/maps/m/birdseye']);
    // a job opened from another view drops them too
    app.setView('plan');
    app.read('grid'); // in flight
    app.read('objects'); // queued
    app.showJob('j1');
    await flush();
    assert.deepEqual([...states(), app.state.view], ['ok', 'none', 'loading', 'jobs']);
  } finally {
    teardown();
  }
});

test('the heavy reads carry their spacing: 5 s per kind, 30 s for points; a custom grid is beside the default one', () => {
  const { app } = setup();
  try {
    const asked = [];
    app.reads.want = (name, path, { spacing = LIMITS.contentSpacingMs, as = 'json' }) => asked.push([name, spacing, as]);
    const box = { min: [0, 0, 0], max: [1, 1, 1], voxel: 0.04, maxPoints: 200000 };
    for (const [kind, params] of [['objects'], ['grid'], ['grid', { cell_m: 0.1 }], ['birdseyePng'], ['points', box], ['closer', box]]) app.read(kind, params);
    assert.deepEqual(asked, [['objects', 5000, 'json'], ['grid', 5000, 'json'], ['custom grid', 5000, 'json'], ['birdseyePng', 5000, 'blob'], ['points', 30000, 'json'], ['closer', 30000, 'json']]);
  } finally {
    teardown();
  }
});

test('every polled read is marked as such, so it waits in the queue while the page is hidden', () => {
  globalThis.document = { hidden: false };
  globalThis.requestAnimationFrame = () => {};
  try {
    const app = new App();
    const asked = [];
    app.loader = { cancel() {}, light: (path, opts) => { asked.push([path, opts]); return new Promise(() => {}); } };
    const started = [];
    app.polls = { sync: (want) => { for (const w of want.values()) { started.push(w.key); w.read(); } } };
    app.maps = [{ name: 'm', updated_at: '2026-12-27T10:00:00.000Z' }];
    app.selectMap('m');
    Object.assign(app.state, { view: 'jobs', job: 'j1' });
    app.summary = { map: 'm', running_job: 'j2' };
    app.syncPollers();
    Object.assign(app.state, { view: 'plan' });
    app.syncPollers();
    assert.deepEqual(new Set(started), new Set(['health', 'maps', 'summary|m', 'jobs|m', 'jobs|null', 'job:0']));
    assert.ok(asked.length >= 6 && asked.every(([, opts]) => opts && opts.poll === true), JSON.stringify(asked));
    // the loader of the page knows when it is hidden
    const page = new App();
    assert.equal(page.loader.hidden(), false);
    globalThis.document.hidden = true;
    assert.equal(page.loader.hidden(), true);
  } finally {
    teardown();
  }
});
