// ui.md §10 "Feedback" (R1551, by construction): a read's in-progress state is set in the task
// that sends it, with no timer in between, and the panel is drawn at the next animation frame; a
// failed read shows its code and message in its panel. Against a fake fetch and a minimal DOM.
import test from 'node:test';
import assert from 'node:assert/strict';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { LIMITS, Loader } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { ReadError } from '../../src/oh_my_slam/service/ui/js/api.mjs';
import { renderJobs, renderService } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { PlanView } from '../../src/oh_my_slam/service/ui/js/plan.mjs';

const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };

// the few DOM calls the console's renderers make (dom.mjs h, fill, append)
class FakeNode {
  constructor() { this.children = []; }
  append(...cs) { this.children.push(...cs); }
  replaceChildren(...cs) { this.children = cs; }
  get textContent() { return this.text ?? this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.text = String(v); this.children = []; }
}
class FakeElement extends FakeNode {
  constructor(tag) { super(); Object.assign(this, { tag, attrs: {}, className: '', style: {}, dataset: {}, value: '', hidden: false }); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener() {}
  find(cls) { return [this.className.split(' ').includes(cls) ? [this] : [], ...this.children.filter((c) => c instanceof FakeElement).map((c) => c.find(cls))].flat(); }
}
const elements = {};
function fakeDom() {
  globalThis.Node = FakeNode;
  globalThis.document = {
    hidden: false,
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (t) => Object.assign(new FakeNode(), { text: t }),
    getElementById: (id) => (elements[id] ||= new FakeElement('div')),
  };
}

// a fetch whose answers the test releases
class FakeSend {
  constructor() { this.calls = []; }
  send(path) {
    return new Promise((resolve, reject) => this.calls.push({ path, resolve: (body) => resolve({ body }), reject }));
  }
}

function appWith(send) {
  const app = new App();
  app.loader = new Loader((p, o) => send.send(p, o));
  Object.assign(app.state, { map: 'm', shown: 3 });
  return app;
}

test('a read is shown in progress in the task that sends it, drawn at the next frame, no timer between', async () => {
  const frames = [];
  const timers = [];
  const realSetTimeout = globalThis.setTimeout;
  globalThis.requestAnimationFrame = (fn) => frames.push(fn);
  globalThis.setTimeout = (fn, ms, ...rest) => { timers.push(ms ?? 0); return realSetTimeout(fn, ms, ...rest); };
  try {
    const send = new FakeSend();
    const app = appWith(send);
    app.changed(); // a render is asked: the panel is drawn at the next animation frame
    const r = app.want('frames');
    // in progress at once, before the fetch answers: the request is already sent
    assert.equal(r.state, 'loading');
    assert.equal(app.shown('frames').state, 'loading');
    assert.equal(send.calls.length, 1);
    assert.equal(send.calls[0].path, '/api/maps/m/frames?version=3');
    assert.equal(app.loader.inFlight, 1);
    assert.equal(frames.length, 1);
    assert.deepEqual(timers.filter((ms) => ms >= 100), []);
    send.calls[0].resolve({ schema: 'oms/2.20', map_version: 3, frames: [] });
    await flush();
    assert.equal(app.want('frames').state, 'ok');
    // a failed read: its code and message are kept for its panel
    const o = app.want('objects');
    assert.equal(o.state, 'loading');
    send.calls[1].reject(new ReadError('internal', 'the objects could not be read'));
    await flush();
    const failed = app.want('objects');
    assert.equal(failed.state, 'error');
    assert.equal(failed.error.code, 'internal');
    assert.equal(failed.error.message, 'the objects could not be read');
    assert.deepEqual(timers.filter((ms) => ms >= 100), []);
  } finally {
    globalThis.setTimeout = realSetTimeout;
  }
});

test('a failed read shows its code and message in its panel: map list, health, job list, last pose', () => {
  fakeDom();
  globalThis.requestAnimationFrame = () => {};
  const app = new App();
  const err = new ReadError('internal', 'boom');
  // the map list: beside the picker, and in the picker until a list was read
  app.mapsError = err;
  app.renderPickers();
  assert.equal(elements['map-error'].hidden, false);
  assert.equal(elements['map-error'].textContent, 'map list: internal: boom');
  assert.ok(elements['map-picker'].textContent.includes('map list: internal'));
  app.maps = [];
  app.renderPickers();
  assert.ok(elements['map-error'].textContent.includes('(the list shown is the last one read)'));
  app.mapsError = null;
  app.renderPickers();
  assert.equal(elements['map-error'].hidden, true);
  // health: any failure, not only no answer; in the status bar and the service view
  app.onHealthError(err);
  assert.equal(app.downSince, null);
  app.renderStatus();
  assert.ok(elements.status.textContent.includes('health: internal: boom'));
  const view = new FakeElement('section');
  const side = new FakeElement('aside');
  renderService(app, view, side);
  assert.ok(view.textContent.includes('health: internal: boom'));
  assert.ok(!view.textContent.includes('loading'));
  app.onHealth({ schema: 'oms/2.20', service: 'ok', version: 'x', capabilities: [], inference: { state: 'ready' } });
  assert.equal(app.healthError, null);
  app.onHealthError(err);
  renderService(app, view, side);
  assert.ok(view.textContent.includes('health: internal: boom (below: the last answer)'));
  assert.ok(view.textContent.includes('Inference server'));
  app.onHealthError(new ReadError('unreachable', 'no answer'));
  assert.notEqual(app.downSince, null);
  // the job list: before any answer, and after one (above the list last read)
  app.jobsError = err;
  renderJobs(app, view, side);
  assert.ok(view.textContent.includes('job list: internal: boom'));
  app.jobs = { schema: 'oms/2.20', jobs: [], truncated: false };
  renderJobs(app, view, side);
  assert.ok(view.textContent.includes('job list: internal: boom (the list below is the last one read)'));
  assert.ok(view.textContent.includes('No kept job.'));
  app.jobsError = null;
  renderJobs(app, view, side);
  assert.ok(!view.textContent.includes('job list:'));
  // the last pose: in the plan view's notes while its overlay is on
  const note = new FakeElement('div');
  const plan = { d: { frames: null, objects: null, grid: null, png: null }, app, overlays: { pose: true }, note,
    echo: new FakeElement('div'), renderMeasure() {}, renderCompare() {}, renderLegend() {} };
  app.poseError = new ReadError('internal', 'no pose read');
  PlanView.prototype.renderTexts.call(plan);
  assert.ok(note.textContent.includes('last pose: internal: no pose read'));
  plan.overlays.pose = false;
  PlanView.prototype.renderTexts.call(plan);
  assert.ok(!note.textContent.includes('last pose'));
  // in progress: the last pose until it answers, the bird's-eye metadata as the image
  app.poseError = null;
  app.state.map = 'm';
  app.health = { ...app.health, capabilities: ['O5'] };
  plan.overlays.pose = true;
  plan.d.birdseye = { state: 'loading' };
  PlanView.prototype.renderTexts.call(plan);
  assert.ok(note.textContent.includes('last pose: loading…'));
  assert.ok(note.textContent.includes("bird's-eye metadata: loading…"));
  plan.d.birdseye = { state: 'error', error: new ReadError('internal', 'no metadata') };
  app.pose = { name: 'p' };
  PlanView.prototype.renderTexts.call(plan);
  assert.ok(!note.textContent.includes('last pose'));
  assert.ok(note.textContent.includes("bird's-eye metadata: internal: no metadata"));
  app.selectMap('another');
  assert.equal(app.poseError, null);
  app.polls.sync(new Map()); // the polls selectMap started: stopped before the DOM goes
  delete globalThis.document;
  delete globalThis.Node;
});

test('ui.md §7 Active jobs: a failed poll of an active job keeps it polled and its last body beside the error', () => {
  globalThis.requestAnimationFrame = () => {};
  const app = new App();
  const syncs = [];
  app.polls = { sync: (want) => syncs.push(want), wake() {} };
  Object.assign(app.state, { map: 'm', shown: 3, view: 'jobs', job: 'j1' });
  app.summary = { map: 'm', running_job: 'j1' };
  const last = () => syncs[syncs.length - 1];
  const paths = [];
  app.loader = { light: (path) => { paths.push(path); return new Promise(() => {}); } };
  let at = 0;
  const asked = () => { const w = last().get('job:0'); w.read(at += LIMITS.maxPollMs); return w; }; // its read is sent, past any back-off
  app.syncPollers();
  assert.ok(last().has('job:0'));
  // the first read fails before any answer: no body yet, still polled
  asked().err(new ReadError('unreachable', 'no answer'));
  app.syncPollers();
  assert.ok(last().has('job:0'));
  assert.equal(app.watched.get('j1').error.code, 'unreachable');
  // an answer: the error is gone, the body kept
  asked().ok({ schema: 'oms/2.20', job_id: 'j1', map: 'm', state: 'registering', progress: 0.2 });
  assert.equal(app.jobErrors.has('j1'), false);
  // a transient failure: the last body stays, the error beside it, and the job is polled again
  asked().err(new ReadError('internal', 'boom'));
  assert.equal(app.watched.get('j1').state, 'registering');
  assert.equal(app.jobErrors.get('j1').code, 'internal');
  app.syncPollers(); // a new version shown, a view change, an overlay toggle
  assert.ok(last().has('job:0'));
  fakeDom();
  const view = new FakeElement('section');
  const side = new FakeElement('aside');
  app.jobs = { schema: 'oms/2.20', jobs: [], truncated: false };
  renderJobs(app, view, side);
  assert.ok(side.textContent.includes('job read: internal: boom (below: the last answer)'));
  assert.ok(side.textContent.includes('registering'));
  // a terminal state ends the poll
  asked().ok({ schema: 'oms/2.20', job_id: 'j1', map: 'm', state: 'committed', progress: 1 });
  assert.ok(!last().has('job:0'));
  renderJobs(app, view, side);
  assert.ok(!side.textContent.includes('job read:'));
  // a job no longer kept ends it too
  app.state.job = 'j2';
  app.summary = { map: 'm', running_job: null };
  app.syncPollers();
  assert.ok(last().has('job:0'));
  const n = syncs.length;
  asked().err(new ReadError('job_not_found', 'no such job'));
  assert.equal(syncs.length, n + 1);
  assert.deepEqual([...new Set(paths)], ['/api/jobs/j1', '/api/jobs/j2']);
  assert.ok(!last().has('job:0'));
  delete globalThis.document;
  delete globalThis.Node;
});
