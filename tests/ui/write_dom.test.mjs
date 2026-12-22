// ui.md §12 in the page itself, against a minimal DOM: the update form and the two confirmations,
// what they send and when, a single submission, the content kept after an error, the focus given
// back, a deleted map forgotten, and the notice of a run.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { ReadError } from '../../src/oh_my_slam/service/ui/js/api.mjs';
import { renderJobs } from '../../src/oh_my_slam/service/ui/js/panels.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url)));
const flush = async () => { for (let i = 0; i < 60; i++) await new Promise((r) => { setImmediate(r); }); };

class FakeNode {
  constructor() { this.children = []; this.parent = null; }
  append(...cs) { for (const c of cs) { c.parent = this; this.children.push(c); } }
  replaceChildren(...cs) { for (const c of this.children) c.parent = null; this.children = []; this.append(...cs); }
  remove() { if (this.parent) this.parent.children = this.parent.children.filter((c) => c !== this); this.parent = null; }
  get textContent() { return this.text ?? this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.text = String(v); this.children = []; }
}
class FakeElement extends FakeNode {
  constructor(tag) { super(); Object.assign(this, { tag, attrs: {}, className: '', style: {}, dataset: {}, value: '', hidden: false, disabled: false, open: false, on: {} }); }
  setAttribute(k, v) { this.attrs[k] = v; if (k === 'data-key') this.dataset.key = v; if (['disabled', 'open', 'hidden'].includes(k)) this[k] = true; }
  addEventListener(k, fn) { (this.on[k] ||= []).push(fn); }
  fire(k, e = {}) { return Promise.all((this.on[k] || []).map((fn) => fn({ target: this, preventDefault() {}, ...e }))); }
  walk() { return [this, ...this.children.filter((c) => c instanceof FakeElement).flatMap((c) => c.walk())]; }
  contains(el) { return this.walk().includes(el); }
  querySelector(sel) { const key = /data-key="(.*)"\]/.exec(sel)[1]; return this.walk().find((e) => e.dataset.key === key) ?? null; }
  get isConnected() { let n = this; while (n.parent) n = n.parent; return n === globalThis.document.body; }
  scrollIntoView() { globalThis.document.revealed = this; }
  focus() { globalThis.document.activeElement = this; }
  showModal() { this.open = true; }
  close() { this.open = false; }
}

function page({ maps = [{ name: 'room', latest_version: 2, kept_versions: 2, frames: 7, objects: 1, updated_at: '2026-12-20T10:00:00Z' }] } = {}) {
  globalThis.Node = FakeNode;
  const body = new FakeElement('body');
  const byId = {};
  globalThis.document = {
    hidden: false, body, activeElement: body,
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (t) => Object.assign(new FakeNode(), { text: t }),
    getElementById: (id) => { if (!byId[id]) { byId[id] = new FakeElement('div'); byId[id].dataset.key = id; body.append(byId[id]); } return byId[id]; },
    querySelector: (sel) => body.querySelector(sel),
  };
  globalThis.CSS = { escape: (s) => s };
  const app = new App();
  Object.assign(app, { texts, maps, health: { capabilities: ['O1', 'O2', 'O3-jobs', 'O10'], inference: { state: 'ready' } }, downSince: null });
  app.changed = () => { if (app.modal) app.modal.refresh(); };
  app.syncPollers = () => {};
  app.want = () => ({ state: 'ok', body: { frames: [{ name: 'old.jpg' }] } });
  const sent = [];
  app.send = (method, path, o = {}) => new Promise((resolve, reject) => sent.push({ method, path, o, resolve: (b) => resolve({ body: b }), reject }));
  const key = (k) => body.querySelector(`[data-key="${k}"]`);
  const type = (k, v) => { const e = key(k); e.value = v; return e.fire('input'); };
  const click = (k) => { const e = key(k); assert.ok(e, k); assert.equal(e.disabled, false, `${k} is disabled`); e.fire('click'); };
  const jobs = (...list) => app.onJobs({ jobs: list }, null);
  return { app, body, sent, key, type, click, jobs };
}
const png = (name, w = 320, h = 240) => {
  const b = new Uint8Array(40);
  b.set([0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10]);
  new DataView(b.buffer).setUint32(16, w);
  new DataView(b.buffer).setUint32(20, h);
  b.set([8, 2], 24);
  return new File([b], name, { type: 'image/png' });
};
const requestOf = (call) => JSON.parse(call.o.body.get('request'));

test('a new map: nothing is sent until asked, once, in the order of the names, then its job is shown', async () => {
  const { app, sent, key, type, click, jobs, body } = page({ maps: [] });
  const opener = document.getElementById('new-map');
  opener.focus();
  app.openForm(true);
  jobs();
  assert.equal(key('form-send').disabled, true);
  await type('form-name', 'kitchen');
  await key('form-images').fire('change', { target: { files: [png('i10.png'), png('i2.png'), png('i2.png')], value: 'x' } });
  await flush();
  assert.equal(sent.length, 0);
  click('form-send');
  key('form-send').fire('click'); // a double click
  await flush();
  assert.equal(sent.length, 1);
  assert.deepEqual([sent[0].method, sent[0].path], ['POST', '/api/maps/kitchen/updates']);
  const doc = requestOf(sent[0]);
  assert.deepEqual(doc.frames.map((f) => f.name), ['i2.png', 'i10.png']); // the same file twice is one
  assert.ok(doc.cameras[doc.frames[0].camera_id]);
  let shown = null;
  app.showJob = (id) => { shown = id; };
  app.selectMap = (m) => { app.state.map = m; };
  sent[0].resolve({ job_id: 'j1', map: 'kitchen', state: 'queued' });
  await flush();
  assert.equal(shown, 'j1');
  assert.equal(body.walk().some((e) => e.tag === 'dialog'), false);
  assert.equal(document.activeElement, opener); // the focus went back
  app.onJob({ job_id: 'j1', map: 'kitchen', state: 'committed', result_version: 1, base_version: null, inputs: [{ status: 'registered' }] });
  assert.equal(app.state.map, 'kitchen');
  assert.equal(app.form.items.length, 0); // committed: the form is empty
  app.renderNotice();
  assert.match(document.getElementById('notice').textContent, /Map kitchen created: version 1/);
});

test('after a create that committed, New map starts empty; after a rejected one it keeps its content', async () => {
  const { app, sent, key, type, click, jobs } = page({ maps: [] });
  app.showJob = () => {};
  app.selectMap = (m) => { app.state.map = m; };
  const create = async (name) => {
    app.openForm(true);
    jobs();
    await type('form-name', name);
    await type('form-labels', 'mug');
    await type('form-height', '1.2');
    await key('form-images').fire('change', { target: { files: [png('a.png')] } });
    await flush();
    click('form-send');
    await flush();
    sent.at(-1).resolve({ job_id: name, map: name, state: 'queued' });
    await flush();
  };
  const content = () => [...['name', 'labels', 'height'].map((k) => key(`form-${k}`).value), app.form.items.length];
  await create('one');
  app.onJob({ job_id: 'one', map: 'one', state: 'rejected', base_version: null, inputs: [{ name: 'a.png', status: 'rejected', reason: 'no_overlap' }], quality: { accepted: false, failed_checks: ['hard_limit'] } });
  app.openForm(true);
  assert.deepEqual(content(), ['one', 'mug', '1.2', 1]);
  assert.match(app.form.el.status.textContent, /No map one was created/);
  click('form-close');
  app.form.clear();
  await create('two');
  app.onJob({ job_id: 'two', map: 'two', state: 'committed', result_version: 1, base_version: null, inputs: [{ status: 'registered' }] });
  app.openForm(true);
  assert.deepEqual(content(), ['', '', '', 0]);
  assert.doesNotMatch(app.form.el.status.textContent, /two/);
});

test('with no map, or none chosen, a view of a map says so and offers New map', () => {
  const { app } = page({ maps: [] });
  document.getElementById('new-map').textContent = 'New map';
  for (const v of ['plan', '3d', 'versions']) assert.equal(app.nothingToShow(v), true, v);
  assert.equal(app.nothingToShow('jobs'), false);
  const pane = new FakeElement('div');
  document.body.append(pane);
  app.renderEmpty(pane);
  assert.match(pane.textContent, /There is no map yet.*New map/);
  pane.querySelector('[data-key="empty-new-map"]').fire('click');
  assert.equal(app.modal, app.form);
  app.maps = [{ name: 'a' }, { name: 'b' }];
  app.renderEmpty(pane);
  assert.match(pane.textContent, /No map is chosen/);
  app.state.map = 'a';
  assert.equal(app.nothingToShow('plan'), false);
  app.state.map = null;
  app.maps = null; // the list is not read yet
  assert.equal(app.nothingToShow('plan'), false);
});

test('a refused update keeps the form, tells the code, and can be sent again', async () => {
  const { app, body, sent, key, type, click, jobs } = page();
  app.openForm(true);
  jobs();
  await type('form-name', 'kitchen');
  await key('form-images').fire('change', { target: { files: [png('a.png')] } });
  await flush();
  click('form-send');
  await flush();
  sent[0].reject(new ReadError('payload_too_large', 'too big', 413));
  await flush();
  assert.match(body.textContent, /payload_too_large: too big/);
  assert.match(app.form.el.status.textContent, /payload_too_large: too big/); // beside the buttons
  assert.equal(document.revealed, app.form.el.outcome);
  assert.equal(app.form.items.length, 1);
  assert.equal(app.form.text.name, 'kitchen');
  click('form-close');
  app.reopenForm();
  jobs();
  assert.equal(key('form-name').value, 'kitchen');
  click('form-send');
  await flush();
  assert.equal(sent.length, 2);
});

test('a taken name offers the map; adding warns of its active job and of names it holds', async () => {
  const { app, body, key, type, click, jobs } = page();
  app.openForm(true);
  jobs();
  await type('form-name', 'Room');
  assert.match(body.textContent, /only by upper and lower case/);
  await type('form-name', 'room');
  app.selectMap = (m) => { app.state.map = m; };
  click('form-add-instead');
  assert.equal(app.form.isNew, false);
  jobs({ job_id: 'r1', map: 'room', state: 'registering', progress: 0.5 });
  await key('form-images').fire('change', { target: { files: [png('old.jpg'), png('new.png')] } });
  await flush();
  assert.match(body.textContent, /maybe the robot's/);
  assert.match(body.textContent, /name the map already holds: 1/);
  assert.equal(key('form-send').disabled, true);
  await key('form-agreed').fire('change', { target: { checked: true } });
  assert.equal(key('form-send').disabled, false);
});

test('a name that differs only by case offers the map by its own name, whose camera is typed still', async () => {
  const { app, key, type, click, jobs } = page({ maps: [{ name: 'room', latest_version: 2 }, { name: 'hall', latest_version: 1 }] });
  app.selectMap = (m) => {
    app.state.map = m;
    app.summary = { map: m, cameras: { [`${m}-cam`]: { width: 320, height: 240, fx: 200, fy: 200, cx: 160, cy: 120 } } };
  };
  app.openForm(true);
  jobs();
  const files = { target: { files: [png('a.png'), png('b.png', 640, 480)] } };
  await key('form-images').fire('change', files);
  await flush();
  const [small, large] = app.form.gather().groups.map((g) => g.key);
  await key(`form-cam-${small}`).fire('change', { target: { value: 'manual' } });
  for (const [k, v] of [['fx', '300'], ['fy', '301'], ['distortion', '0.1 0 0 0']]) await type(`form-cam-${k}-${small}`, v);
  await type('form-name', 'Hal');
  assert.equal(key('form-add-instead'), null);
  await type('form-name', 'Room');
  assert.match(key('form-add-instead').textContent, /to room$/);
  click('form-add-instead');
  assert.equal(app.form.map, 'room');
  const typed = () => { const c = app.form.gather().cameras; return Object.values(c).map((x) => [x.fx, x.fy, x.distortion]); };
  assert.deepEqual(typed()[0], [300, 301, { model: 'opencv', coefficients: [0.1, 0, 0, 0] }]);
  // a camera chosen from one map is not another's: only that choice goes
  await key(`form-cam-${large}`).fire('change', { target: { value: 'known:room-cam' } });
  assert.equal(app.form.choices.get(large).known, 'room-cam');
  click('form-close');
  app.selectMap('hall');
  app.openForm(false);
  assert.deepEqual(typed()[0], [300, 301, { model: 'opencv', coefficients: [0.1, 0, 0, 0] }]);
  assert.notEqual(app.form.choices.get(large).mode, 'known');
});

test('the check sends a dry run, shows each image\'s prediction, and is outdated by a change', async () => {
  const { app, body, sent, key, type, click, jobs } = page();
  app.openForm(true);
  jobs();
  await type('form-name', 'kitchen');
  await key('form-images').fire('change', { target: { files: [png('a.png')] } });
  await flush();
  click('form-check');
  await flush();
  assert.equal(sent[0].path, '/api/maps/kitchen/updates?dry_run=1');
  assert.equal(key('form-send').disabled, true); // one write at a time
  const { status, result } = app.form.el;
  assert.ok(app.form.modal.foot.contains(status) && !app.form.modal.body.contains(status)); // outside what scrolls
  assert.deepEqual([status.attrs.role, status.attrs['aria-live']], ['status', 'polite']);
  assert.match(status.textContent, /Sending the images/);
  sent[0].o.onProgress(10, 10);
  assert.match(status.textContent, /matching the images/);
  sent[0].resolve({ predicted_s: { registration: 1, fusion: 0 }, scale_source: 'monocular', scale_sigma_rel: 0.6, quality: { accepted: false, failed_checks: ['hard_limit'] },
    frames: [{ name: 'a.png', predicted_status: 'rejected', predicted_reason: 'no_overlap' }] });
  await flush();
  assert.match(body.textContent, /would be rejected and no map created/);
  assert.match(body.textContent, /no baseline/);
  assert.match(status.textContent, /would be rejected and no map created/);
  assert.equal(document.revealed, result);
  assert.match(app.form.el.list.textContent, /Will be rejected: it shares too little with the other images/);
  assert.doesNotMatch(app.form.el.list.textContent, /_inconsistent/);
  click('form-send');
  await flush();
  assert.equal(result.textContent, ''); // a sent update replaces the prediction
  assert.doesNotMatch(app.form.el.list.textContent, /Will be/);
  sent.at(-1).reject(Object.assign(new Error('stopped'), { name: 'AbortError' }));
  await flush();
  click('form-check');
  await flush();
  sent.at(-1).resolve({ predicted_s: {}, scale_source: 'monocular', scale_sigma_rel: 0.6, quality: { accepted: true, failed_checks: [] }, frames: [{ name: 'a.png', predicted_status: 'registered', predicted_reason: null, prediction_uncertain: true }] });
  await flush();
  assert.match(status.textContent, /would be accepted.*full pose check may change/); // in the fixed footer
  assert.match(result.textContent, /full pose check may change/);
  assert.match(app.form.el.list.textContent, /Will be placed in the map \(uncertain\)/);
  await type('form-name', 'kitchen2');
  assert.doesNotMatch(status.textContent, /full pose check/);
  assert.match(body.textContent, /changed since the last check/);
});

test('a down inference server or a missing group disables the send with the reason, not the form', async () => {
  const { app, body, key, type, jobs } = page();
  app.health.inference.state = 'down';
  app.openForm(true);
  jobs();
  await type('form-name', 'kitchen');
  await key('form-images').fire('change', { target: { files: [png('a.png')] } });
  await flush();
  assert.equal(key('form-send').disabled, true);
  assert.match(body.textContent, /inference server is not ready \(state: down\)/);
  app.health = { capabilities: ['O1', 'O3-jobs'], inference: { state: 'ready' } };
  app.changed();
  assert.deepEqual([key('form-send').disabled, key('form-check').disabled], [false, true]);
  assert.match(body.textContent, /needs O10/);
  app.health.capabilities = ['O1'];
  app.renderActions();
  assert.equal(document.getElementById('new-map').disabled, true);
  assert.match(document.getElementById('actions-note').textContent, /O3 or O3-jobs/);
});

test('a map is deleted once its name is typed and no job of it is active; nothing of it is kept', async () => {
  const { app, body, sent, key, type, click, jobs } = page();
  app.state.map = 'room';
  app.selectMap = (m) => { app.state.map = m; };
  app.loader.cache.set('room|2|frames', { state: 'ok' });
  app.run = { active: false, phase: 'done', map: 'room', parts: [{}], at: 0, sent: 1, jobs: [{ inputs: [] }], isNew: true };
  app.openDelete();
  assert.match(body.textContent, /cannot be undone/);
  assert.match(body.textContent, /kept versions: 2 .*keyframes: 7/);
  await type('delete-name', 'room');
  assert.equal(key('delete-go').disabled, true); // the jobs are not read yet
  jobs({ job_id: 'r1', map: 'room', state: 'queued', progress: 0 });
  assert.equal(key('delete-go').disabled, true);
  jobs({ job_id: 'r1', map: 'room', state: 'committed', progress: 1 });
  await type('delete-name', 'roo');
  assert.equal(key('delete-go').disabled, true);
  await type('delete-name', 'room');
  click('delete-go');
  key('delete-go').fire('click');
  assert.deepEqual(sent.map((s) => [s.method, s.path]), [['DELETE', '/api/maps/room']]);
  sent[0].reject(new ReadError('map_busy', 'a job of it is queued', 409)); // one queued meanwhile
  await flush();
  assert.match(body.textContent, /map_busy: a job of it is queued/);
  assert.equal(app.state.map, 'room');
  click('delete-go');
  sent[1].resolve(null);
  await flush();
  assert.deepEqual([app.state.map, app.maps.length, app.loader.cache.size, app.modal], [null, 0, 0, null]);
  app.renderNotice(); // told even though an update ended before
  assert.match(document.getElementById('notice').textContent, /^Map room was deleted/);
});

test('a job is cancelled after its confirmation, once', async () => {
  const { app, body, sent, key, click } = page();
  const job = { job_id: 'j7', map: 'room', state: 'registering', inputs: [] };
  app.watched.set('j7', job);
  app.openCancel(job);
  assert.match(body.textContent, /robot's update is lost/);
  assert.equal(sent.length, 0);
  click('cancel-go');
  key('cancel-go').fire('click');
  assert.deepEqual(sent.map((s) => [s.method, s.path]), [['DELETE', '/api/jobs/j7']]);
  sent[0].resolve({ ...job, state: 'registering' });
  await flush();
  assert.equal(app.modal, null);
  Object.assign(app.state, { view: 'jobs', job: 'j7' });
  app.jobs = { jobs: [job] };
  const side = new FakeElement('aside');
  renderJobs(app, new FakeElement('section'), side);
  assert.equal(side.querySelector('[data-key="job-cancel"]').disabled, true);
  assert.match(side.textContent, /Cancel asked/);
});

test('a rejected first job says in the jobs view that no map was created, and what to try', () => {
  const { app } = page({ maps: [] });
  const job = { job_id: 'j8', map: 'attic', state: 'rejected', base_version: null, inputs: [{ name: 'a', status: 'rejected', reason: 'no_overlap' }], quality: { accepted: false, failed_checks: ['hard_limit'] } };
  app.watched.set('j8', job);
  Object.assign(app.state, { view: 'jobs', job: 'j8' });
  app.jobs = { jobs: [job] };
  const side = new FakeElement('aside');
  renderJobs(app, new FakeElement('section'), side);
  assert.match(side.textContent, /No map was created/);
  assert.match(side.textContent, /no baseline/);
});
