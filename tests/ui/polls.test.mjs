// ui.md §9 "Reference session": at most five light polls in total per 2 s, whatever is open.
import test from 'node:test';
import assert from 'node:assert/strict';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { LocatedImages } from '../../src/oh_my_slam/service/ui/js/located.mjs';
import { PollSet } from '../../src/oh_my_slam/service/ui/js/load.mjs';

const active = (id) => ({ job_id: id, map: 'm', state: 'registering' });

function page(state, { running = null, run = null, modal = null, last = true } = {}) {
  globalThis.requestAnimationFrame = () => {};
  const app = new App();
  app.polls = { sync: (want) => { app.want = want; }, wake() {} };
  const sent = [];
  app.loader = { light: (path) => { sent.push(path); return path; } };
  app.health = { capabilities: ['O3-jobs', 'O5', 'O11'] };
  Object.assign(app.state, { map: 'm' }, state);
  app.reads.reset('m');
  app.reads.saw('m', '2026-12-27T10:00:00.000Z');
  app.last.on = last;
  app.summary = { map: 'm', running_job: running };
  app.run = run && { phase: 'waiting', job: active(run), onJob() {}, onGone() {} };
  app.modal = modal;
  app.syncPollers();
  return { app, sent, names: [...app.want.keys()] };
}

test('the light polls are never more than five, and every watched job is among them', () => {
  for (const view of ['plan', '3d', 'jobs', 'service']) {
    for (const modal of [null, {}]) {
      for (const running of [null, 'j1']) {
        for (const job of [null, 'j2']) {
          for (const run of [null, 'j3']) {
            const { app, sent, names } = page({ view, job }, { running, run, modal });
            const what = JSON.stringify({ view, modal, running, job, run, names });
            assert.ok(names.length <= 5, what);
            // every watched job is read within three periods
            const asked = new Set();
            for (let at = 0; at < 6000; at += 2000) {
              for (const [n, w] of app.want) {
                if (!n.startsWith('job:')) continue;
                const before = sent.length;
                w.read(at);
                asked.add(sent[before].split('/').pop());
              }
            }
            assert.deepEqual([...asked].sort(), [running, view === 'jobs' ? job : null, run].filter(Boolean).sort(), what);
          }
        }
      }
    }
  }
});

test('one job list is polled: that of the last cameras in a view of the map, and first that of a dialog or of the jobs view', () => {
  const watched = { running: 'j1' };
  for (const [view, opts, names, list] of [
    ['plan', {}, ['health', 'maps', 'summary', 'jobs'], '/api/jobs?map=m&limit=50'],
    ['3d', watched, ['health', 'maps', 'summary', 'jobs', 'job:0'], '/api/jobs?map=m&limit=50'],
    ['plan', { ...watched, last: false }, ['health', 'maps', 'summary', 'job:0'], null],
    ['plan', { ...watched, modal: {} }, ['health', 'maps', 'summary', 'jobs', 'job:0'], '/api/jobs?limit=50'],
    ['plan', { modal: {}, last: false }, ['health', 'maps', 'summary', 'jobs'], '/api/jobs?limit=50'],
    ['jobs', {}, ['health', 'maps', 'summary', 'jobs'], '/api/jobs?limit=50'],
    ['service', {}, ['health', 'maps', 'summary'], null],
  ]) {
    const got = page({ view }, opts);
    assert.deepEqual(got.names, names, view);
    if (list) assert.equal(got.app.want.get('jobs').read(), list);
  }
  // without the jobs of api.md no list is asked for the last cameras
  const { app } = page({ view: 'plan' });
  app.health = { capabilities: ['O1', 'O5'] };
  app.syncPollers();
  assert.deepEqual([...app.want.keys()], ['health', 'maps', 'summary']);
});

test('the job list tells whether a later state of the map is an update: the input images turn stale by it, not by the write of a label', () => {
  const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
  const { app } = page({ view: 'plan' }, { last: false });
  const T = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]];
  app.located = new LocatedImages({ map: 'm', images: [{ name: 'a.jpg', camera: {} }],
    body: { map: 'm', updated_at: AT(0), frames: [{ name: 'a.jpg', status: 'located', T_map_cam: T }] } });
  const now = () => [app.want.has('jobs'), app.cameras(true).map((c) => c.stale)];
  // the list answers with a job that committed at AT(n), and one of another map, later
  const job = (id, map, n) => ({ job_id: id, map, state: 'committed', updated_at: AT(n), statuses: { registered: 1 } });
  const answer = (jobs, n) => jobs.ok({ jobs: [job('k', 'other', 9), job('j', 'm', n)] });
  const list = (n) => { const jobs = app.want.get('jobs'); jobs.read(); answer(jobs, n); };
  app.syncPollers();
  list(0);
  assert.deepEqual(now(), [false, [false]]);
  app.onSummary({ map: 'm', updated_at: AT(1) }); // the write of a label, or an update: not known
  assert.deepEqual(now(), [true, [false]]);
  const jobs = app.want.get('jobs');
  jobs.read(); // sent before the next change is known, answered after: it is asked again
  app.onSummary({ map: 'm', updated_at: AT(2) });
  answer(jobs, 0);
  assert.deepEqual(now(), [true, [false]]);
  list(0); // it was a label: the list is not asked for again
  assert.deepEqual([now(), app.reads.current], [[false, [false]], AT(2)]);
  app.onSummary({ map: 'm', updated_at: AT(3) });
  list(3);
  assert.deepEqual(now(), [false, [true]]);
  // the list of every map, of a dialog, tells it as well; another map's is no news of this one
  app.onSummary({ map: 'm', updated_at: AT(4) });
  app.modal = {};
  app.syncPollers();
  list(3);
  app.modal = null;
  app.syncPollers();
  assert.deepEqual([now(), app.reads.updated], [[false, [true]], AT(3)]);
});

test('a job of a map that is not known to be there tells no state of it', () => {
  const { app } = page({ view: 'plan' });
  app.reads.reset('m'); // chosen, and not in the map list: deleted, or never committed
  const job = { job_id: 'j', map: 'm', state: 'committed', updated_at: '2026-12-27T10:00:01.000Z' };
  app.onJobs({ jobs: [job] }, null);
  app.onJob(job);
  assert.equal(app.reads.current, null);
});

test('the last cameras are stale from a later state of the map until the job list has been asked for since', () => {
  const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
  const { app } = page({ view: 'plan' });
  const T = [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]];
  const body = { jobs: [{ job_id: 'j', map: 'm', state: 'committed', updated_at: AT(0), statuses: { registered: 1 } }] };
  const stale = () => app.lastCameras.map((c) => c.stale);
  const jobs = app.want.get('jobs');
  jobs.read();
  jobs.ok(body);
  app.onJob({ job_id: 'j', map: 'm', state: 'committed', updated_at: AT(0), inputs: [{ name: 'a', camera_id: 'c', status: 'registered', T_map_cam: T }] });
  assert.deepEqual(stale(), [false]);
  jobs.read(); // sent before the write of a label is known, answered after
  app.onSummary({ map: 'm', updated_at: AT(1), cameras: {} });
  jobs.ok(body);
  assert.deepEqual(stale(), [true]);
  jobs.read();
  assert.deepEqual(stale(), [true]);
  jobs.ok(body);
  assert.deepEqual(stale(), [false]);
});

test('watched jobs that share a poll take turns, each answer its own job', () => {
  const { app, sent } = page({ view: 'jobs', job: 'j2' }, { running: 'j1' });
  const shared = app.want.get('job:0');
  shared.read(0);
  shared.ok(active('j1'));
  shared.read(2000);
  shared.err(Object.assign(new Error('boom'), { code: 'internal' }));
  shared.read(4000);
  assert.deepEqual(sent, ['/api/jobs/j1', '/api/jobs/j2', '/api/jobs/j1']);
  assert.equal(app.watched.get('j1').state, 'registering');
  assert.deepEqual([app.jobErrors.has('j1'), app.jobErrors.get('j2').code], [false, 'internal']);
  shared.ok({ ...active('j1'), state: 'committed' }); // it ended: the other has the poll alone
  assert.deepEqual([...app.want.keys()], ['health', 'maps', 'summary', 'jobs', 'job:0']);
  shared.read(6000);
  shared.ok(active('j2')); // it answers again: back to 2 s
  shared.read(8000);
  assert.deepEqual(sent.slice(3), ['/api/jobs/j2', '/api/jobs/j2']);
});

test('the answer of a job no longer watched is dropped', () => {
  const { app } = page({ view: 'jobs', job: 'j2' });
  const shared = app.want.get('job:0');
  shared.read(0);
  app.state.job = 'j3';
  app.syncPollers();
  shared.ok(active('j2'));
  shared.err(new Error('boom'));
  assert.deepEqual([app.watched.has('j2'), app.jobErrors.has('j2')], [false, false]);
});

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
      for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r));
    }
    this.t = end;
  }
}

test('no job is read twice within 2 s, whatever is selected meanwhile', async () => {
  const clock = new Clock();
  const { app } = page({ view: 'jobs' }, { running: 'j1' });
  const at = new Map(); // job -> when it was read
  app.polls = new PollSet({ clock });
  app.loader = { light: (path) => {
    const id = path.split('/').pop();
    if (!path.startsWith('/api/jobs/')) return new Promise(() => {}); // the other polls are not under test
    at.set(id, [...(at.get(id) || []), clock.now()]);
    return Promise.resolve(active(id));
  } };
  const spaced = () => {
    for (const [id, times] of at) times.forEach((t, i) => assert.ok(i === 0 || t - times[i - 1] >= 2000, `${id}: ${times}`));
  };
  app.syncPollers();
  await clock.advance(4000);
  for (const id of ['j2', 'j3', 'j4']) {
    app.state.job = id;
    app.syncPollers();
    await clock.advance(300);
  }
  await clock.advance(1100);
  assert.deepEqual([...at], [['j1', [0, 2000, 4000]], ['j4', [6000]]]); // the selected one next
  // fewer and more places for the jobs: moving from one poll to another keeps the spacing too
  app.run = { phase: 'waiting', job: active('j5'), onJob() {}, onGone() {} };
  for (const view of ['3d', 'jobs', 'plan', 'service', 'jobs', '3d', 'jobs']) {
    app.state.view = view;
    app.syncPollers();
    await clock.advance(700);
  }
  await clock.advance(8000);
  spaced();
  assert.ok(['j1', 'j4', 'j5'].every((id) => at.get(id).at(-1) > clock.now() - 6100), JSON.stringify([...at]));
});

test('a job whose reads fail backs off on its own, whichever poll reads it, and slows no other', async () => {
  for (const [view, job, run] of [['3d', null, 'j3'], ['jobs', 'j3', null]]) { // two polls, and one shared
    const clock = new Clock();
    const { app } = page({ view, job }, { running: 'j1', run, last: false });
    const at = { j1: [], j3: [] };
    let failing = true;
    app.polls = new PollSet({ clock });
    app.loader = { light: (path) => {
      const id = path.split('/').pop();
      if (!path.startsWith('/api/jobs/')) return new Promise(() => {}); // the other polls are not under test
      at[id].push(clock.now());
      return id === 'j1' && failing ? Promise.reject(Object.assign(new Error('boom'), { code: 'internal' })) : Promise.resolve(active(id));
    } };
    app.syncPollers();
    await clock.advance(89000);
    assert.deepEqual(at.j1, [0, 4000, 12000, 28000, 58000, 88000], view);
    const gaps = at.j3.slice(1).map((t, i) => t - at.j3[i]);
    assert.ok(gaps.every((g) => g >= 2000 && g <= 4000), `${view}: ${at.j3}`);
    failing = false; // the first success: every 2 s again, or in turn with the other
    await clock.advance(41000);
    assert.deepEqual(at.j1.slice(6, 9), view === '3d' ? [118000, 120000, 122000] : [118000, 122000, 126000], view);
  }
});
