// ui.md §3 "Current state" and §9 "Heavy reads" with no page element: which answer is current and
// which is stale, in whatever order they arrive; what is kept, what is sent again and when, against
// a fake clock and a fake fetch; and nothing of a map once another is selected.
import test from 'node:test';
import assert from 'node:assert/strict';
import { LIMITS, Loader } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { MapReads } from '../../src/oh_my_slam/service/ui/js/reads.mjs';

const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => { setImmediate(r); }); };

class Clock {
  constructor() { this.t = 0; this.timers = []; this.next = 1; }
  now() { return this.t; }
  setTimeout(fn, ms) { const id = this.next++; this.timers.push({ id, at: this.t + ms, fn }); return id; }
  clearTimeout(id) { this.timers = this.timers.filter((x) => x.id !== id); }
  async advance(ms) {
    const end = this.t + ms;
    for (;;) {
      const due = this.timers.sort((a, b) => a.at - b.at)[0];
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

function setup() {
  const clock = new Clock();
  const calls = [];
  let changes = 0;
  const loader = new Loader((path) => new Promise((resolve, reject) => { calls.push({ path, at: clock.now(), ok: (body) => resolve({ body }), fail: reject }); }), { clock });
  const reads = new MapReads(loader, () => { changes += 1; });
  reads.reset('m');
  return { clock, calls, loader, reads, sent: () => calls.map((c) => c.path), changes: () => changes };
}

test('the current state is the latest updated_at any answer gave, in whatever order they arrive', () => {
  const orders = [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]];
  for (const order of orders) {
    const { reads } = setup();
    assert.equal(reads.stale(AT(1)), false); // nothing known yet
    for (const n of order) reads.saw('m', AT(n));
    reads.saw('m', null); // a job that has not committed
    reads.saw('other', AT(9)); // another map
    assert.equal(reads.current, AT(3), String(order));
    assert.deepEqual([1, 2, 3].map((n) => reads.stale(AT(n))), [true, true, false], String(order));
  }
});

test('nothing is asked of a map before its first commit is known, and an answer is kept', async () => {
  const { reads, calls, sent, changes } = setup();
  assert.deepEqual(reads.want('objects', '/objects').state, 'none');
  reads.saw('m', AT(1));
  assert.equal(reads.want('objects', '/objects').state, 'loading');
  reads.want('objects', '/objects'); // drawn again while it is in flight
  calls[0].ok({ updated_at: AT(1), objects: [] });
  await flush();
  const got = reads.want('objects', '/objects');
  assert.deepEqual([got.state, got.at, got.stale, got.body.objects], ['ok', AT(1), false, []]);
  reads.saw('m', AT(1)); // the same state told again
  reads.want('objects', '/objects');
  await flush();
  assert.deepEqual([sent(), changes()], [['/objects'], 1]);
});

test('after a commit the earlier body stays, stale, until the new one; an answer older than the current state stays stale and is asked again', async () => {
  const { reads, calls, clock, sent } = setup();
  reads.saw('m', AT(1));
  reads.want('objects', '/objects');
  calls[0].ok({ updated_at: AT(1), n: 1 });
  await flush();
  reads.saw('m', AT(2));
  let r = reads.want('objects', '/objects');
  assert.deepEqual([r.state, r.body.n, r.stale], ['loading', 1, true]);
  await clock.advance(5000);
  reads.saw('m', AT(4)); // a commit while its answer is under way
  calls[1].ok({ updated_at: AT(3), n: 3 });
  await flush();
  r = reads.want('objects', '/objects');
  assert.deepEqual([r.state, r.body.n, r.at, r.stale], ['loading', 3, AT(3), true]);
  await clock.advance(5000);
  // an answer of a state later than any told: it is the current one, and so marks the others
  reads.want('grid', '/grid');
  calls[2].ok({ updated_at: AT(5), n: 5 });
  await flush();
  assert.deepEqual([reads.held('objects').stale, reads.current], [false, AT(5)]);
  calls[3].ok({ updated_at: AT(4) });
  await flush();
  assert.deepEqual([reads.held('grid').stale, sent()], [true, ['/objects', '/objects', '/objects', '/grid']]);
});

test('commits in quick succession: a part is read at most every 5 s, the points every 30 s, and then in the latest state once', async () => {
  const { reads, calls, clock } = setup();
  const want = () => { reads.want('objects', '/objects'); reads.want('points', '/points', { spacing: LIMITS.pointsSpacingMs }); };
  for (let i = 0; i < 70; i++) { // a commit every second, for 70 s
    reads.saw('m', new Date(Date.parse(AT(0)) + i * 1000).toISOString());
    want();
    await clock.advance(500);
    for (const c of calls) c.ok({ updated_at: reads.current });
    await flush();
    want();
    await clock.advance(500);
  }
  const times = (path) => calls.filter((c) => c.path === path).map((c) => c.at);
  const gaps = (path) => times(path).slice(1).map((t, i) => t - times(path)[i]);
  assert.ok(times('/objects').length >= 12 && gaps('/objects').every((g) => g >= 5000), String(gaps('/objects')));
  assert.ok(times('/points').length === 3 && gaps('/points').every((g) => g >= 30000), String(gaps('/points')));
  const n = calls.length;
  await clock.advance(60000); // no commit: the last queued read at most, then nothing
  for (const c of calls) c.ok({ updated_at: reads.current });
  await flush();
  want();
  await clock.advance(60000);
  assert.ok(calls.length <= n + 2, `${calls.length - n}`);
});

test('a failed read keeps the body before it and is sent again after the next commit, not before', async () => {
  const { reads, calls, clock } = setup();
  reads.saw('m', AT(1));
  reads.want('grid', '/grid');
  calls[0].ok({ updated_at: AT(1) });
  await flush();
  reads.saw('m', AT(2));
  reads.want('grid', '/grid');
  await clock.advance(5000);
  calls[1].fail(Object.assign(new Error('boom'), { code: 'internal' }));
  await flush();
  const r = reads.want('grid', '/grid');
  assert.deepEqual([r.state, r.error.code, r.at, r.stale], ['error', 'internal', AT(1), true]);
  await clock.advance(60000);
  assert.equal(calls.length, 2);
  reads.saw('m', AT(3));
  assert.equal(reads.want('grid', '/grid').state, 'loading');
  await flush();
  assert.equal(calls.length, 3);
});

test('a read wanted with other parameters replaces the one still queued; one closed is never sent and is asked again when wanted', async () => {
  const { reads, calls, sent } = setup();
  reads.saw('m', AT(1));
  reads.want('objects', '/objects'); // in flight: the others queue
  reads.want('points', '/points?a', { ready: false }); // not until its bounds are known
  assert.equal(reads.held('points').state, 'none');
  reads.want('points', '/points?a');
  reads.want('points', '/points?b');
  reads.want('grid', '/grid');
  reads.close(['grid']);
  await flush();
  assert.equal(reads.held('grid').state, 'none');
  calls[0].ok({ updated_at: AT(1) });
  await flush();
  calls[1].ok({ updated_at: AT(1) });
  await flush();
  assert.deepEqual(sent(), ['/objects', '/points?b']);
  assert.equal(reads.want('grid', '/grid').state, 'loading');
  // forgotten: its answer goes too
  reads.close(['points'], { forget: true });
  assert.equal(reads.held('points').body, null);
});

test('another map selected, or the same name made again: nothing of the one before is kept, its late answers included', async () => {
  for (const name of ['other', 'm']) {
    const { reads, calls } = setup();
    reads.saw('m', AT(5));
    reads.want('objects', '/objects');
    reads.reset(name);
    assert.deepEqual([reads.current, reads.held('objects').state], [null, 'none']);
    reads.saw(name, AT(6));
    calls[0].ok({ updated_at: AT(5) }); // of the earlier map
    await flush();
    assert.deepEqual([reads.current, reads.held('objects').body], [AT(6), null]);
  }
});
