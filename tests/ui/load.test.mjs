// ui.md §11 "Logic": the limits of §9 against a fake clock and a fake fetch, every path within
// api.md §2 with ?version= on every versioned read, and the one request function (a GET).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Cancelled, LIMITS, Loader, PollSet, Poller, Spacer, VersionHold } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { ROUTES, VERSIONED, isApiRoute, paths } from '../../src/oh_my_slam/service/ui/js/paths.mjs';
import { ReadError, get } from '../../src/oh_my_slam/service/ui/js/api.mjs';
import { lookAt, multiply, orbitEye, perspective, project } from '../../src/oh_my_slam/service/ui/js/mat.mjs';
import { View3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';

const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };

class Clock {
  constructor() { this.t = 0; this.timers = []; this.next = 1; }
  now() { return this.t; }
  setTimeout(fn, ms) { const id = this.next++; this.timers.push({ id, at: this.t + ms, fn }); return id; }
  clearTimeout(id) { this.timers = this.timers.filter((x) => x.id !== id); }
  async advance(ms) {
    const end = this.t + ms;
    for (;;) {
      this.timers.sort((a, b) => a.at - b.at);
      const due = this.timers[0];
      if (!due || due.at > end) break;
      this.timers.shift();
      this.t = due.at;
      due.fn();
      await flush();
    }
    this.t = end;
    await flush();
  }
}

// a fetch whose answers the test releases: every call is recorded with its method
class FakeSend {
  constructor() { this.calls = []; }
  send(path, { signal }) {
    return new Promise((resolve, reject) => {
      const call = { path, signal, resolve: (body = {}) => resolve({ body }), reject };
      signal.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })));
      this.calls.push(call);
    });
  }
  open() { return this.calls.filter((c) => !c.done); }
  answer(i, body) { this.calls[i].done = true; this.calls[i].resolve(body); }
  fail(i, exc) { this.calls[i].done = true; this.calls[i].reject(exc); }
}

test('at most 4 requests in flight, heavy reads one at a time', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const got = [];
  for (let i = 0; i < 3; i++) loader.heavy(`/api/maps/m/frames?version=${i + 1}`).then((b) => got.push(b));
  for (let i = 0; i < 5; i++) loader.light(`/api/health?${i}`);
  await flush();
  assert.equal(f.calls.length, 4);
  assert.equal(f.calls.filter((c) => c.path.includes('frames')).length, 1);
  assert.equal(loader.inFlight, 4);
  f.answer(0, { v: 1 });
  await flush();
  assert.equal(loader.inFlight, 4);
  assert.equal(f.calls.filter((c) => c.path.includes('frames')).length, 2);
  assert.deepEqual(got, [{ v: 1 }]);
  for (let i = 1; i < f.calls.length; i++) if (!f.calls[i].done) f.answer(i, {});
  await flush();
  for (let i = 1; i < f.calls.length; i++) if (!f.calls[i].done) f.answer(i, {});
  await flush();
  for (let i = 1; i < f.calls.length; i++) if (!f.calls[i].done) f.answer(i, {});
  await flush();
  assert.equal(f.calls.length, 8);
  assert.equal(loader.sent.length, 8);
});

test('a kept answer is never asked twice; retain drops the other versions', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const a = loader.heavy('/x?version=1', { version: 1 });
  const b = loader.heavy('/x?version=1', { version: 1 }); // asked while in flight: shared
  await flush();
  assert.equal(f.calls.length, 1);
  f.answer(0, { n: 1 });
  assert.deepEqual(await a, { n: 1 });
  assert.deepEqual(await b, { n: 1 });
  assert.deepEqual(await loader.heavy('/x?version=1', { version: 1 }), { n: 1 });
  assert.equal(f.calls.length, 1);
  assert.ok(loader.isKept('/x?version=1'));
  loader.heavy('/y', { key: 'y-none' });
  await flush();
  f.answer(1, {});
  await flush();
  loader.retain(new Set([2]));
  assert.ok(!loader.isKept('/x?version=1'));
  assert.ok(loader.isKept('y-none'));
  // a failed heavy read is not kept
  const c = loader.heavy('/z?version=2', { version: 2 });
  await flush();
  f.fail(2, new ReadError('internal', 'boom', 500));
  await assert.rejects(c, (e) => e.code === 'internal');
  assert.ok(!loader.isKept('/z?version=2'));
});

test('a changed selection cancels the reads of the previous one', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const inflight = loader.heavy('/a?version=1', { version: 1 });
  const queued = loader.heavy('/b?version=1', { version: 1 });
  const light = loader.light('/api/health');
  await flush();
  assert.equal(f.calls.length, 2);
  loader.cancel();
  await assert.rejects(inflight, Cancelled);
  await assert.rejects(queued, Cancelled);
  await assert.rejects(light, Cancelled);
  assert.ok(f.calls[0].signal.aborted);
  await flush();
  assert.equal(f.calls.length, 2); // the queued read was never sent
  // an answer that arrives for an earlier selection is dropped
  const late = loader.light('/c');
  await flush();
  loader.generation++;
  f.answer(2, { late: true });
  await assert.rejects(late, Cancelled);
  const failing = loader.light('/d');
  await flush();
  loader.generation++;
  f.fail(3, new ReadError('internal', 'x'));
  await assert.rejects(failing, Cancelled);
});

test('a version no longer shown nor compared: its queued heavy reads are never sent', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const first = loader.heavy('/a?version=1', { version: 1 });
  const old = loader.heavy('/b?version=1', { version: 1 });
  const kept = loader.heavy('/b?version=2', { version: 2 });
  const plain = loader.heavy('/c', { key: 'c' });
  await flush();
  assert.equal(f.calls.length, 1); // heavy reads one at a time
  loader.retain(new Set([2]));
  await assert.rejects(old, Cancelled);
  f.answer(0, { a: 1 });
  await first;
  await flush();
  f.answer(1, { b: 2 });
  assert.deepEqual(await kept, { b: 2 });
  await flush();
  f.answer(2, {});
  await plain;
  assert.deepEqual(f.calls.map((c) => c.path), ['/a?version=1', '/b?version=2', '/c']);
});

test('a changed item drops the queued reads of the previous one, by key', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const busy = loader.heavy('/frames?version=1', { version: 1, key: 'm|frames|1|' });
  const before = loader.heavy('/image?frame=a', { version: 1, key: 'm|frameImage|1|a' });
  const now = loader.heavy('/image?frame=b', { version: 1, key: 'm|frameImage|1|b' });
  await flush();
  loader.drop((j) => j.key.includes('|frameImage|') && !j.key.endsWith('|b'));
  await assert.rejects(before, Cancelled);
  f.answer(0, {});
  await busy;
  await flush();
  f.answer(1, { b: true });
  assert.deepEqual(await now, { b: true });
  assert.deepEqual(f.calls.map((c) => c.path), ['/frames?version=1', '/image?frame=b']);
  // a dropped read is asked again when wanted again
  const again = loader.heavy('/image?frame=a', { version: 1, key: 'm|frameImage|1|a' });
  await flush();
  f.answer(2, { a: true });
  assert.deepEqual(await again, { a: true });
});

test('a poll runs at most every 2 s, not while hidden, and backs off to 30 s', async () => {
  const clock = new Clock();
  let hidden = false;
  const starts = [];
  const outcomes = [];
  let fail = true;
  const p = new Poller(() => { starts.push(clock.now()); return fail ? Promise.reject(new ReadError('unreachable', 'x')) : Promise.resolve({ ok: 1 }); },
    (b) => outcomes.push(['ok', b]), (e) => outcomes.push(['err', e.code]), { clock, hidden: () => hidden });
  p.start();
  await clock.advance(0);
  await clock.advance(70000);
  const gaps = starts.slice(1).map((t, i) => t - starts[i]);
  assert.deepEqual(gaps.slice(0, 4), [4000, 8000, 16000, 30000]);
  assert.ok(gaps.every((g) => g >= LIMITS.pollMs && g <= LIMITS.maxPollMs));
  assert.equal(Math.max(...gaps), 30000);
  fail = false;
  await clock.advance(30000);
  const n = starts.length;
  await clock.advance(10000);
  assert.deepEqual(starts.slice(n).map((t, i, a) => (i ? t - a[i - 1] : 2000)), [2000, 2000, 2000, 2000, 2000].slice(0, starts.length - n));
  assert.ok(starts.length - n >= 4);
  assert.equal(outcomes.at(-1)[0], 'ok');
  // hidden: nothing is sent; visible again: wake polls at once
  hidden = true;
  const m = starts.length;
  await clock.advance(20000);
  assert.equal(starts.length, m);
  hidden = false;
  p.wake();
  await clock.advance(0);
  assert.equal(starts.length, m + 1);
  // wake right after a poll waits for the period
  p.wake();
  await clock.advance(1000);
  assert.equal(starts.length, m + 1);
  await clock.advance(1000);
  assert.equal(starts.length, m + 2);
  p.stop();
  await clock.advance(10000);
  assert.equal(starts.length, m + 2);
  p.wake(); // stopped: nothing
  await clock.advance(10000);
  assert.equal(starts.length, m + 2);
});

test('a cancelled poll is neither a success nor a failure', async () => {
  const clock = new Clock();
  const seen = [];
  const p = new Poller(() => Promise.reject(new Cancelled()), () => seen.push('ok'), () => seen.push('err'), { clock });
  p.start();
  await clock.advance(10);
  assert.deepEqual(seen, []);
  assert.equal(p.period, LIMITS.pollMs);
  p.stop();
  // a poll stopped before its timer fires sends nothing
  const q = new Poller(() => { seen.push('sent'); return Promise.resolve(); }, () => {}, () => {}, { clock });
  q.start();
  q.active = false;
  await clock.advance(10);
  assert.deepEqual(seen, []);
});

test('a poll that replaces another (a new version) keeps its spacing and back-off', async () => {
  const clock = new Clock();
  const starts = [];
  let fail = false;
  const read = (tag) => () => { starts.push([tag, clock.now()]); return fail ? Promise.reject(new ReadError('unreachable', 'x')) : Promise.resolve({}); };
  const old = new Poller(read('v1'), () => {}, () => {}, { clock });
  old.start();
  await clock.advance(2500); // v1 at 0 and 2000
  old.stop();
  const next = new Poller(read('v2'), () => {}, () => {}, { clock });
  next.start(old);
  await clock.advance(1499);
  assert.deepEqual(starts, [['v1', 0], ['v1', 2000]]); // not at once: 2 s after the last
  await clock.advance(1);
  assert.deepEqual(starts, [['v1', 0], ['v1', 2000], ['v2', 4000]]);
  // a poller never started passes nothing on: the new one starts at once
  const fresh = new Poller(read('v3'), () => {}, () => {}, { clock });
  fresh.start(new Poller(read('x'), () => {}, () => {}, { clock }));
  await clock.advance(0);
  assert.deepEqual(starts.at(-1), ['v3', 4000]);
  fresh.stop();
  next.stop();
  // the back-off passes on as well
  fail = true;
  const failing = new Poller(read('f'), () => {}, () => {}, { clock });
  failing.start();
  await clock.advance(0);
  failing.stop();
  assert.equal(failing.period, 2 * LIMITS.pollMs);
  const after = new Poller(read('g'), () => {}, () => {}, { clock });
  after.start(failing);
  await clock.advance(3999);
  assert.notEqual(starts.at(-1)[0], 'g');
  await clock.advance(1);
  assert.deepEqual(starts.at(-1), ['g', clock.now()]);
  after.stop();
});

test('a part closed and opened again within 2 s does not poll its read again before 2 s', async () => {
  const clock = new Clock();
  const starts = [];
  let hidden = false;
  const polls = new PollSet({ clock, hidden: () => hidden });
  const read = (tag) => () => { starts.push([tag, clock.now()]); return Promise.resolve({}); };
  const entry = (key, tag) => ({ key, read: read(tag), ok: () => {}, err: () => {} });
  const jobs = new Map([['health', entry('health', 'h')], ['jobs', entry('jobs|null', 'j')]]);
  polls.sync(jobs);
  await clock.advance(500);
  assert.deepEqual(starts, [['h', 0], ['j', 0]]);
  // the jobs view left, then entered again 0.5 s later: the job list waits for its 2 s
  polls.sync(new Map([['health', jobs.get('health')]]));
  assert.equal(polls.pollers.has('jobs'), false);
  await clock.advance(500);
  polls.sync(new Map([['health', jobs.get('health')], ['jobs', entry('jobs|null', 'j2')]]));
  await clock.advance(999);
  assert.deepEqual(starts.filter(([t]) => t !== 'h'), [['j', 0]]);
  await clock.advance(1);
  assert.deepEqual(starts.filter(([t]) => t !== 'h'), [['j', 0], ['j2', 2000]]);
  // the same with the last-pose overlay off and on, under a new key (another map) as well
  polls.sync(new Map([['pose', entry('pose|a', 'p')]]));
  await clock.advance(100);
  polls.sync(new Map());
  assert.equal(polls.pollers.size, 0);
  polls.sync(new Map([['pose', entry('pose|b', 'p2')]]));
  await clock.advance(1899);
  assert.deepEqual(starts.filter(([t]) => t.startsWith('p')), [['p', 2000]]);
  await clock.advance(1);
  assert.deepEqual(starts.filter(([t]) => t.startsWith('p')), [['p', 2000], ['p2', 4000]]);
  // a poll kept under the same key is left running; a hidden page is woken through the set
  const kept = polls.pollers.get('pose').poller;
  polls.sync(new Map([['pose', entry('pose|b', 'p3')]]));
  assert.equal(polls.pollers.get('pose').poller, kept);
  hidden = true;
  await clock.advance(2000);
  assert.equal(starts.at(-1)[1], 4000);
  hidden = false;
  polls.wake();
  await clock.advance(0);
  assert.deepEqual(starts.at(-1), ['p2', 6000]);
  // a name never polled before starts at once
  polls.sync(new Map([['maps', entry('maps', 'm')]]));
  await clock.advance(0);
  assert.deepEqual(starts.at(-1), ['m', 6000]);
  polls.sync(new Map());
});

test('a new version is read at most every 5 s, points at most every 30 s', async () => {
  const clock = new Clock();
  const runs = [];
  const s = new Spacer(LIMITS.contentSpacingMs, { clock });
  assert.equal(s.run(() => runs.push(['v2', clock.now()])), true);
  assert.equal(s.run(() => runs.push(['v3', clock.now()])), false);
  assert.equal(s.run(() => runs.push(['v4', clock.now()])), false); // the last asked wins
  await clock.advance(4999);
  assert.equal(runs.length, 1);
  await clock.advance(1);
  assert.deepEqual(runs, [['v2', 0], ['v4', 5000]]);
  s.run(() => runs.push(['v5', clock.now()]));
  s.cancel();
  await clock.advance(10000);
  assert.equal(runs.length, 2);
  const p = new Spacer(LIMITS.pointsSpacingMs, { clock });
  p.run(() => runs.push(['p1', clock.now()]));
  p.run(() => runs.push(['p2', clock.now()]));
  await clock.advance(29999);
  assert.equal(runs.length, 3);
  await clock.advance(1);
  assert.deepEqual(runs.at(-1), ['p2', 45000]);
  assert.equal(LIMITS.contentSpacingMs, 5000);
  assert.equal(LIMITS.pointsSpacingMs, 30000);
  assert.equal(LIMITS.inFlight, 4);
});

test('a points read moves to a new version at most every 30 s, overview and closer look alike', async () => {
  const clock = new Clock();
  const hold = new VersionHold(LIMITS.pointsSpacingMs, { clock });
  assert.deepEqual(hold.pick('m', 3), { version: 3, wait: 0 });
  await clock.advance(5000); // following: v4 shown 5 s later
  assert.deepEqual(hold.pick('m', 4), { version: 3, wait: 25000 });
  await clock.advance(20000);
  assert.deepEqual(hold.pick('m', 5), { version: 3, wait: 5000 });
  await clock.advance(5000);
  assert.deepEqual(hold.pick('m', 5), { version: 5, wait: 0 });
  assert.deepEqual(hold.pick('m', 5), { version: 5, wait: 0 });
  await clock.advance(1000);
  assert.equal(hold.pick('m', 6).wait, 29000);
  // another map, or a new region (reset), is read at the version shown at once
  assert.deepEqual(hold.pick('n', 1), { version: 1, wait: 0 });
  assert.equal(hold.pick('n', 2).wait, 30000);
  hold.reset();
  assert.deepEqual(hold.pick('n', 2), { version: 2, wait: 0 });
  // the 3-D view sends every points read, the closer look's too, through such a hold
  const view = readFileSync(new URL('../../src/oh_my_slam/service/ui/js/view3d.mjs', import.meta.url), 'utf8');
  assert.equal(view.match(/want\('points'/g).length, 1);
  assert.match(view, /pointsRead\('points', this\.pointsHold/);
  assert.match(view, /pointsRead\('closer', this\.closerHold/);
});

test('a new version whose summary brings new bounds makes one points read, at most every 30 s', async () => {
  // the 3-D view's overview box is the summary's bounds_m: after the views move to a new
  // version it waits for that version's summary, so the previous bounds are never read again
  globalThis.Node = class {};
  globalThis.document = { createElement: () => ({ append() {}, replaceChildren() {}, setAttribute() {} }), createTextNode: () => ({}) };
  try {
    const clock = new Clock();
    const reads = [];
    const summary = (v, hi) => ({ map: 'm', map_version: v, bounds_m: { min: [0, 0, 0], max: [hi, hi, 1] } });
    const app = {
      state: { map: 'm', shown: 1 }, summary: summary(1, 4), has: () => true, changed() {}, staleText: () => null,
      shown: () => ({ state: 'none' }),
      want: (kind, v, p) => { reads.push([clock.now(), v, p.max[0]]); return { state: 'ok', body: { map_version: v } }; },
    };
    const view = Object.assign(Object.create(View3d.prototype), {
      app, gl: null, note: { replaceChildren() {}, append() {} }, closer: null, retry: 'held', drawn: { points: null, closer: null },
      pointsHold: new VersionHold(LIMITS.pointsSpacingMs, { clock }),
    });
    const points = () => { view.update(); return view.d.points; };
    assert.deepEqual(points(), { state: 'ok', body: { map_version: 1 }, stale: false, version: 1 });
    await clock.advance(40000);
    app.state.shown = 2; // the views move to v2; the summary polled is still v1's
    assert.deepEqual(points(), { state: 'ok', body: { map_version: 1 }, stale: true, version: 1 });
    await clock.advance(1500);
    app.summary = summary(2, 6); // v2's summary, other bounds: one read, with them
    assert.equal(points().version, 2);
    points();
    await clock.advance(3500);
    app.state.shown = 3;
    await clock.advance(1000);
    app.summary = summary(3, 8);
    assert.deepEqual(points(), { state: 'ok', body: { map_version: 2 }, stale: true, version: 2 });
    await clock.advance(25499);
    assert.equal(points().version, 2); // 30 s after v2's read, not before
    await clock.advance(1);
    assert.equal(points().version, 3);
    assert.deepEqual(reads.filter((r, i) => !i || r[0] !== reads[i - 1][0]), [[0, 1, 4], [41500, 2, 6], [71500, 3, 8]]);
    // a summary without map_version is taken as the version shown's; a view never read draws
    // nothing yet
    app.summary = { map: 'm', bounds_m: summary(3, 8).bounds_m };
    assert.equal(view.boxReady(), true);
    app.summary = summary(2, 6);
    view.drawn.points = null;
    assert.deepEqual(points(), { state: 'loading', stale: false, version: 3 });
  } finally {
    delete globalThis.document;
    delete globalThis.Node;
  }
});

test('every path is a GET route of api.md §2, with ?version= on every versioned read', () => {
  const sent = [paths.health(), paths.maps(), paths.jobs(), paths.jobs('a&b', 50), paths.job('j1'),
    paths.versions('m'), paths.pose('m')];
  for (const kind of VERSIONED) {
    const p = kind === 'points' ? paths.points('m', 7, [0, 0, 0], [1, 1, 1], 0.04, 200000)
      : kind === 'frameImage' ? paths.frameImage('m', 7, 'a&b c/d')
        : kind === 'grid' ? paths.grid('m', 7, { cell_m: 0.1, blind_disc: 'none', z_min: null, z_max: '' })
          : paths[kind]('m', 7);
    assert.match(p, /[?&]version=7(&|$)/, p);
    sent.push(p);
  }
  for (const p of sent) assert.ok(isApiRoute(p), p);
  assert.ok(!isApiRoute('/api/maps/m/locate'));
  assert.ok(!isApiRoute('/api/frames/analyse'));
  assert.ok(!isApiRoute('/api/maps/m/revert'));
  assert.ok(ROUTES.length >= 7);
  assert.equal(paths.jobs('a&b'), '/api/jobs?map=a%26b&limit=50');
  assert.equal(paths.jobs(), '/api/jobs?limit=50');
  assert.ok(paths.frameImage('m', 1, 'a&b c').endsWith('frame=a%26b%20c'));
  assert.equal(paths.grid('m', 2), '/api/maps/m/grid?version=2');
  assert.ok(paths.grid('m', 2, { cell_m: 0.1, z_min: null }).endsWith('&cell_m=0.1'));
  assert.equal(paths.points('m', 1, [0, 1, 2], [3, 4, 5], 0.04, 200000),
    '/api/maps/m/points?version=1&min=0,1,2&max=3,4,5&voxel_m=0.04&max_points=200000');
  for (const p of sent) assert.ok(!p.includes('wait_s'));
});

test('the one request function sends a GET and types the errors', async () => {
  const seen = [];
  const ok = (body) => ({ ok: true, status: 200, json: async () => body, blob: async () => 'BLOB' });
  const fetcher = async (path, init) => { seen.push([path, init.method]); return ok({ a: 1 }); };
  assert.deepEqual(await get('/api/health', { fetcher }), { status: 200, body: { a: 1 } });
  assert.deepEqual((await get('/x', { fetcher, as: 'blob' })).body, 'BLOB');
  assert.deepEqual(seen.map((s) => s[1]), ['GET', 'GET']);
  const typed = async () => ({ ok: false, status: 410, json: async () => ({ schema: 'oms/2.20', error: { code: 'version_gone', message: 'gone' } }) });
  await assert.rejects(get('/x', { fetcher: typed }), (e) => e instanceof ReadError && e.code === 'version_gone' && e.status === 410 && e.message === 'gone');
  const plain = async () => ({ ok: false, status: 502, json: async () => { throw new Error('no json'); } });
  await assert.rejects(get('/x', { fetcher: plain }), (e) => e.code === 'http_502');
  const other = async () => ({ ok: false, status: 404, json: async () => ({ detail: 'x' }) });
  await assert.rejects(get('/x', { fetcher: other }), (e) => e.code === 'http_404');
  const down = async () => { throw new TypeError('Failed to fetch'); };
  await assert.rejects(get('/x', { fetcher: down }), (e) => e.code === 'unreachable');
  const abort = async () => { throw Object.assign(new Error('a'), { name: 'AbortError' }); };
  await assert.rejects(get('/x', { fetcher: abort }), (e) => e.name === 'AbortError');
  const nothing = async () => { throw null; };
  await assert.rejects(get('/x', { fetcher: nothing }), (e) => e.code === 'unreachable');
});

test('the 3-D view projects map points onto the screen', () => {
  const eye = orbitEye([0, 0, 0], 0, 0, 5);
  assert.deepEqual(eye.map((v) => Math.round(v * 1e9) / 1e9), [5, 0, 0]);
  const vp = multiply(perspective(90, 1, 0.1, 100), lookAt(eye, [0, 0, 0], [0, 0, 1]));
  const c = project(vp, [0, 0, 0], 200, 200);
  assert.ok(Math.abs(c[0] - 100) < 1e-6 && Math.abs(c[1] - 100) < 1e-6);
  const up = project(vp, [0, 0, 1], 200, 200);
  assert.ok(up[1] < 100); // z up is up on the screen
  const right = project(vp, [0, 1, 0], 200, 200);
  assert.ok(right[0] > 100); // seen from +x looking at the origin, +y is to the right
  assert.equal(project(vp, [10, 0, 0], 200, 200), null); // behind the eye
  const top = lookAt([0, 0, 5], [0, 0, 0], [0, 0, 1]); // looking along up: still a view
  assert.ok(top.every(Number.isFinite));
});

test('a polled read waits in the queue while the page is hidden, and is sent when it shows', async () => {
  const f = new FakeSend();
  let hidden = false;
  const loader = new Loader((p, o) => f.send(p, o), { hidden: () => hidden });
  for (let i = 0; i < 4; i++) loader.light(`/api/jobs/busy${i}`);
  const polled = loader.light('/api/health', { poll: true });
  const once = loader.light('/api/jobs/j1'); // read once, not polled
  await flush();
  assert.equal(f.calls.length, 4);
  hidden = true; // a slot frees while the page is hidden: the poll is not sent
  f.answer(0, {});
  await flush();
  assert.deepEqual(f.calls.slice(4).map((c) => c.path), ['/api/jobs/j1']);
  f.answer(1, {});
  await flush();
  assert.equal(f.calls.length, 5);
  loader.wake(); // still hidden
  await flush();
  assert.equal(f.calls.length, 5);
  hidden = false;
  loader.wake();
  await flush();
  assert.equal(f.calls.at(-1).path, '/api/health');
  f.answer(5, { ok: 1 });
  f.answer(4, { j: 1 });
  assert.deepEqual(await polled, { ok: 1 });
  assert.deepEqual(await once, { j: 1 });
});

test("a followed version's heavy read is sent its spacing after the previous version's, whenever it reaches the queue's head", async () => {
  const clock = new Clock();
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o), { clock });
  const png = { group: 'm|birdseyePng|', ms: LIMITS.contentSpacingMs };
  const pts = { group: 'm|points', ms: LIMITS.pointsSpacingMs };
  await clock.advance(4900); // v1's image read waited behind the others: sent at 4.9 s
  loader.heavy('/png?version=1', { version: 1, space: png });
  loader.heavy('/points?version=1', { version: 1, space: pts });
  await flush();
  f.answer(0, {});
  await flush();
  f.answer(1, {});
  await clock.advance(100); // 5 s: the views move to v2
  const p2 = loader.heavy('/png?version=2', { version: 2, space: png });
  loader.heavy('/points?version=2', { version: 2, space: pts });
  loader.heavy('/frames?version=2', { version: 2 }); // no spacing of its own: not held behind them
  await flush();
  assert.deepEqual(f.calls.map((c) => c.path), ['/png?version=1', '/points?version=1', '/frames?version=2']);
  assert.equal(loader.spaceWait({ space: png, version: 2 }), 4900);
  assert.equal(loader.spaceWait({ space: png, version: 1 }), 0); // the same version: no wait
  f.answer(2, {});
  await clock.advance(4899);
  assert.equal(f.calls.length, 3);
  await clock.advance(1);
  assert.equal(f.calls.at(-1).path, '/png?version=2'); // 5 s after v1's was sent
  f.answer(3, { png: 2 });
  assert.deepEqual(await p2, { png: 2 });
  // a points read waits 30 s from the last points read sent (at 4.9 s), overview or closer look
  await clock.advance(24999);
  assert.equal(f.calls.length, 4);
  await clock.advance(1);
  assert.equal(f.calls.at(-1).path, '/points?version=2');
  f.answer(4, {});
  loader.heavy('/png?version=3', { version: 3, space: png }); // 25 s after v2's: at once
  await flush();
  assert.equal(f.calls.at(-1).path, '/png?version=3');
  f.answer(5, {});
  await clock.advance(1000);
  // a shorter wait queued after a longer one is not held by the longer one's timer
  loader.heavy('/points?version=3', { version: 3, space: pts }); // waits 29 s
  loader.heavy('/png?version=4', { version: 4, space: png }); // waits 4 s
  await clock.advance(3999);
  assert.equal(f.calls.length, 6);
  await clock.advance(1);
  assert.equal(f.calls.at(-1).path, '/png?version=4');
  f.answer(6, {});
  loader.heavy('/png?version=5', { version: 5, space: png });
  loader.light('/api/health'); // a pump with the same earliest wait keeps its timer
  await flush();
  f.answer(7, {});
  await clock.advance(5000);
  assert.equal(f.calls.at(-1).path, '/png?version=5');
  f.answer(8, {});
  await clock.advance(19999);
  assert.ok(!f.calls.some((c) => c.path === '/points?version=3'));
  await clock.advance(1);
  assert.equal(f.calls.at(-1).path, '/points?version=3'); // 30 s after v2's points read
});

test('a read dropped while in flight is aborted and its answer dropped; a queued-only drop leaves it', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const a = loader.heavy('/img?a', { key: 'a' });
  await flush();
  loader.drop((j) => j.key === 'a');
  assert.equal(f.calls[0].signal.aborted, false);
  loader.drop((j) => j.key === 'b', { running: true });
  assert.equal(f.calls[0].signal.aborted, false);
  loader.drop((j) => j.key === 'a', { running: true });
  assert.equal(f.calls[0].signal.aborted, true);
  await assert.rejects(a, Cancelled);
  assert.equal(loader.isKept('a'), false);
  // a light read in flight is never dropped this way
  const l = loader.light('/api/health');
  await flush();
  loader.drop(() => true, { running: true });
  assert.equal(f.calls[1].signal.aborted, false);
  f.answer(1, { h: 1 });
  assert.deepEqual(await l, { h: 1 });
});
