// ui.md §11 "Logic": the limits of §9 against a fake clock and a fake fetch, every path within
// api.md §2, and the one request function (a GET). The heavy reads kept: reads.test.mjs.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Cancelled, LIMITS, Loader, PollSet, Poller } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { ROUTES, paths } from '../../src/oh_my_slam/service/ui/js/paths.mjs';
import { ReadError, get } from '../../src/oh_my_slam/service/ui/js/api.mjs';
import { lookAt, multiply, orbitEye, perspective, project } from '../../src/oh_my_slam/service/ui/js/mat.mjs';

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
  for (let i = 0; i < 3; i++) loader.heavy(`/api/maps/m${i}/objects`).then((b) => got.push(b));
  for (let i = 0; i < 5; i++) loader.light(`/api/health?${i}`);
  await flush();
  assert.equal(f.calls.length, 4);
  assert.equal(f.calls.filter((c) => c.path.includes('objects')).length, 1);
  assert.equal(loader.inFlight, 4);
  f.answer(0, { v: 1 });
  await flush();
  assert.equal(loader.inFlight, 4);
  assert.equal(f.calls.filter((c) => c.path.includes('objects')).length, 2);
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

test('a changed selection cancels the reads of the previous one', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const inflight = loader.heavy('/a');
  const queued = loader.heavy('/b');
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

test('a changed item drops the queued reads of the previous one, by key', async () => {
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o));
  const busy = loader.heavy('/objects', { key: 'm|objects' });
  const before = loader.heavy('/grid?cell_m=a', { key: 'm|grid a' });
  const now = loader.heavy('/grid?cell_m=b', { key: 'm|grid b' });
  await flush();
  assert.deepEqual(['m|objects', 'm|grid a', 'm|grid c'].map((k) => loader.queued(k)), [false, true, false]);
  loader.drop((j) => j.key === 'm|grid a');
  await assert.rejects(before, Cancelled);
  f.answer(0, {});
  await busy;
  await flush();
  f.answer(1, { b: true });
  assert.deepEqual(await now, { b: true });
  assert.deepEqual(f.calls.map((c) => c.path), ['/objects', '/grid?cell_m=b']);
  // a dropped read is asked again when wanted again
  const again = loader.heavy('/grid?cell_m=a', { key: 'm|grid a' });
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

test('a poll that replaces another (a new map or filter) keeps its spacing and back-off', async () => {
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
  // the same with a poll that ends and begins again, under a new key (another map) as well
  polls.sync(new Map([['other', entry('other|a', 'p')]]));
  await clock.advance(100);
  polls.sync(new Map());
  assert.equal(polls.pollers.size, 0);
  polls.sync(new Map([['other', entry('other|b', 'p2')]]));
  await clock.advance(1899);
  assert.deepEqual(starts.filter(([t]) => t.startsWith('p')), [['p', 2000]]);
  await clock.advance(1);
  assert.deepEqual(starts.filter(([t]) => t.startsWith('p')), [['p', 2000], ['p2', 4000]]);
  // a poll kept under the same key is left running; a hidden page is woken through the set
  const kept = polls.pollers.get('other').poller;
  polls.sync(new Map([['other', entry('other|b', 'p3')]]));
  assert.equal(polls.pollers.get('other').poller, kept);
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

test('every path is a GET route of api.md §2, and none asks for a past state', () => {
  const box = { min: [0, 1, 2], max: [3, 4, 5], voxel: 0.04, maxPoints: 200000 };
  const sent = [paths.health(), paths.maps(), paths.jobs(), paths.jobs('a&b', 50), paths.job('j1'), paths.summary('m'), paths.objects('m'),
    paths.grid('m'), paths.grid('m', { cell_m: 0.1 }), paths.birdseye('m'), paths.birdseyePng('m'), paths.points('m', box)];
  assert.deepEqual(new Set(sent.map((p) => p.split('?')[0].split('/').pop())), new Set(['health', 'maps', 'jobs', 'j1', 'm', 'objects', 'grid', 'birdseye', 'birdseye.png', 'points']));
  assert.equal(Object.keys(paths).length, 10); // every one of them is above
  const isApiRoute = (path) => ROUTES.some((r) => r.test(path.split('?')[0]));
  for (const p of sent) assert.ok(!p.includes('version'), p);
  for (const p of sent) assert.ok(isApiRoute(p), p);
  for (const gone of ['versions', 'revert', 'frames', 'frames/image?frame=a', 'other', 'locate']) assert.ok(!isApiRoute(`/api/maps/m/${gone}`), gone);
  assert.ok(!isApiRoute('/api/frames/analyse'));
  assert.equal(paths.jobs('a&b'), '/api/jobs?map=a%26b&limit=50');
  assert.equal(paths.jobs(), '/api/jobs?limit=50');
  assert.equal(paths.grid('m'), '/api/maps/m/grid');
  assert.equal(paths.grid('m', { cell_m: 0.1, z_min: null, z_max: '', blind_disc: 'none' }), '/api/maps/m/grid?cell_m=0.1&blind_disc=none');
  assert.equal(paths.points('m', box), '/api/maps/m/points?min=0,1,2&max=3,4,5&voxel_m=0.04&max_points=200000');
  for (const p of sent) assert.ok(!p.includes('wait_s'));
});

test('the one request function sends a GET and types the errors', async () => {
  const seen = [];
  const ok = (body) => ({ ok: true, status: 200, json: async () => body, blob: async () => 'BLOB' });
  const fetcher = async (path, init) => { seen.push([path, init.method]); return ok({ a: 1 }); };
  assert.deepEqual(await get('/api/health', { fetcher }), { status: 200, body: { a: 1 } });
  assert.deepEqual((await get('/x', { fetcher, as: 'blob' })).body, 'BLOB');
  assert.deepEqual(seen.map((s) => s[1]), ['GET', 'GET']);
  const typed = async () => ({ ok: false, status: 404, json: async () => ({ schema: 'oms/3.0', error: { code: 'map_not_found', message: 'gone' } }) });
  await assert.rejects(get('/x', { fetcher: typed }), (e) => e instanceof ReadError && e.code === 'map_not_found' && e.status === 404 && e.message === 'gone');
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

test('a heavy read sent again waits for its spacing after the last one of its key, whenever it reaches the head of the queue', async () => {
  const clock = new Clock();
  const f = new FakeSend();
  const loader = new Loader((p, o) => f.send(p, o), { clock });
  const again = (path, spacing) => loader.heavy(path, { spacing });
  await clock.advance(4900); // the first ones waited behind others: sent at 4.9 s
  loader.heavy('/png');
  loader.heavy('/points');
  await flush();
  f.answer(0, {});
  await flush();
  f.answer(1, {});
  await clock.advance(100); // a commit at 5 s
  const png = again('/png', LIMITS.contentSpacingMs);
  again('/points', LIMITS.pointsSpacingMs);
  again('/objects', LIMITS.contentSpacingMs); // never sent before: not held behind them
  await flush();
  assert.deepEqual(f.calls.map((c) => c.path), ['/png', '/points', '/objects']);
  assert.equal(loader.spaceWait({ key: '/png', spacing: 5000 }), 4900);
  assert.equal(loader.spaceWait({ key: '/png', spacing: 0 }), 0);
  f.answer(2, {});
  await clock.advance(4899);
  assert.equal(f.calls.length, 3);
  await clock.advance(1);
  assert.equal(f.calls.at(-1).path, '/png'); // 5 s after the one before was sent
  f.answer(3, { png: 2 });
  assert.deepEqual(await png, { png: 2 });
  await clock.advance(24999);
  assert.equal(f.calls.length, 4);
  // a shorter wait queued after a longer one is not held by the longer one's timer, and a light
  // read keeps the timer
  again('/objects', LIMITS.contentSpacingMs);
  loader.light('/api/health');
  await flush();
  assert.deepEqual(f.calls.slice(4).map((c) => c.path), ['/objects', '/api/health']);
  f.answer(4, {});
  f.answer(5, {});
  await clock.advance(1);
  assert.equal(f.calls.at(-1).path, '/points'); // 30 s after the one before
  assert.deepEqual([LIMITS.contentSpacingMs, LIMITS.pointsSpacingMs, LIMITS.inFlight], [5000, 30000, 4]);
});
