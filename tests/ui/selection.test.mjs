// ui.md §7 and §9 in the page's state (main.mjs App), against a fake fetch: a job's version
// link selects the job's map before showing the version; a link to a keyframe opens it, never
// closes it; moving to another view drops the reads the closed one queued; a followed version's
// heavy reads carry their spacing; every polled read waits while the page is hidden; the last
// pose read in progress is told; the map picker writes the last commit as an instant.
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
  app.loader = new Loader((p, o) => send.send(p, o));
  app.syncPollers = () => {}; // the polls are not under test here
  Object.assign(app.state, { map: 'm', shown: 3 });
  return { app, send };
}

function teardown() {
  delete globalThis.document;
}

test("a job's version link selects the job's map, then shows that version in the plan view", () => {
  const { app } = setup();
  try {
    app.maps = [{ name: 'm', latest_version: 3 }, { name: 'other', latest_version: 9 }];
    app.state.view = 'jobs';
    app.showVersion('other', 7);
    assert.deepEqual([app.state.map, app.state.follow, app.state.pinned, app.state.shown, app.state.view], ['other', false, 7, 7, 'plan']);
    app.showVersion('other', 8); // the same map: only the version changes
    assert.deepEqual([app.state.map, app.state.pinned, app.state.shown], ['other', 8, 8]);
    app.showVersion(undefined, 2); // a job body without its map: the map shown
    assert.deepEqual([app.state.map, app.state.shown], ['other', 2]);
  } finally {
    teardown();
  }
});

test('a link to a keyframe opens its panel, chosen before or not; a list item chosen again closes it', () => {
  const { app } = setup();
  try {
    app.select('keyframe', 'f1');
    assert.deepEqual(app.state.select, { kind: 'keyframe', id: 'f1' });
    app.select('keyframe', 'f1', { toggle: false });
    assert.deepEqual(app.state.select, { kind: 'keyframe', id: 'f1' });
    app.select('keyframe', 'f1');
    assert.equal(app.state.select, null);
    app.select('keyframe', 'f1', { toggle: false });
    assert.deepEqual(app.state.select, { kind: 'keyframe', id: 'f1' });
  } finally {
    teardown();
  }
});

test('moving to another view drops the heavy reads the closed one queued; the versions read stays', async () => {
  const { app, send } = setup();
  try {
    app.want('frames'); // in flight
    app.want('objects'); // queued
    app.want('grid'); // queued
    app.want('versions', 3); // queued: the version picker's, always open
    await flush();
    assert.deepEqual(send.paths(), ['/api/maps/m/frames?version=3']);
    app.setView('plan'); // the same view: nothing dropped
    await flush();
    assert.equal(app.results.get(app.key('objects', 3, '')).state, 'loading');
    app.setView('jobs');
    await flush();
    assert.equal(app.results.has(app.key('objects', 3, '')), false);
    assert.equal(app.results.has(app.key('grid', 3, '')), false);
    assert.equal(app.results.get(app.key('versions', 3, '')).state, 'loading');
    send.calls[0].resolve({ frames: [] });
    await flush();
    assert.deepEqual(send.paths(), ['/api/maps/m/frames?version=3', '/api/maps/m/versions']);
    // a job opened from another view drops them too
    app.setView('plan');
    app.want('objects');
    app.showJob('j1');
    await flush();
    assert.equal(app.results.has(app.key('objects', 3, '')), false);
    assert.equal(app.state.view, 'jobs');
  } finally {
    teardown();
  }
});

test("a followed version's heavy reads carry their spacing: 5 s per kind, 30 s for every points read", () => {
  const { app } = setup();
  try {
    assert.deepEqual(app.spaceOf('frames', 3), { group: 'm|frames|', ms: LIMITS.contentSpacingMs });
    assert.deepEqual(app.spaceOf('grid', 3, { cell_m: 0.1 }), { group: 'm|grid|{"cell_m":0.1}', ms: 5000 });
    assert.deepEqual(app.spaceOf('points', 3, { voxel: 0.04 }), { group: 'm|points', ms: LIMITS.pointsSpacingMs });
    assert.deepEqual(app.spaceOf('points', 3, { voxel: 0.01 }), { group: 'm|points', ms: 30000 }); // the closer look too
    app.state.compare = 2;
    assert.equal(app.spaceOf('frames', 2), null); // the version compared is read when asked
    app.state.follow = false;
    assert.equal(app.spaceOf('frames', 3), null); // a pinned version too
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
    app.loader = { light: (path, opts) => { asked.push([path, opts]); return new Promise(() => {}); } };
    const started = [];
    app.polls = { sync: (want) => { for (const w of want.values()) { started.push(w.key); w.read(); } } };
    Object.assign(app.state, { map: 'm', shown: 3, view: 'jobs', job: 'j1' });
    app.summary = { map: 'm', running_job: 'j2' };
    app.syncPollers();
    Object.assign(app.state, { view: 'plan' });
    app.syncPollers();
    assert.deepEqual(new Set(started), new Set(['health', 'maps', 'summary|m|3', 'jobs|null', 'job|j1', 'job|j2', 'pose|m']));
    assert.ok(asked.length >= 7 && asked.every(([, opts]) => opts && opts.poll === true), JSON.stringify(asked));
    // the loader of the page knows when it is hidden
    const page = new App();
    assert.equal(page.loader.hidden(), false);
    globalThis.document.hidden = true;
    assert.equal(page.loader.hidden(), true);
  } finally {
    teardown();
  }
});

test('the last pose read in progress is told in the plan view until it answers or fails', () => {
  const { app } = setup();
  try {
    app.state.view = 'plan';
    assert.equal(app.poseLoading(), true);
    app.pose = { name: 'p' };
    assert.equal(app.poseLoading(), false);
    app.pose = null;
    app.poseError = { code: 'pose_not_found', message: 'none' };
    assert.equal(app.poseLoading(), false);
    app.poseError = null;
    app.plan = { overlays: { pose: false } };
    assert.equal(app.poseLoading(), false); // the overlay is off: not read
    app.plan = { overlays: { pose: true } };
    app.health = { capabilities: ['O1'] };
    assert.equal(app.poseLoading(), false); // O5 not served: not read
    app.health = null;
    app.state.view = 'jobs';
    assert.equal(app.poseLoading(), false);
  } finally {
    teardown();
  }
});
