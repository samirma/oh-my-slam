// ui.md §12 and §13 in the page itself, against a minimal DOM: the update form and the two confirmations,
// what they send and when, a single submission, the content kept after an error, the focus given
// back, a deleted map forgotten, and the notice of a run.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { ReadError } from '../../src/oh_my_slam/service/ui/js/api.mjs';
import { renderJobs, renderSide } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { LocatedImages } from '../../src/oh_my_slam/service/ui/js/located.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url)));
const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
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

function page({ maps = [{ name: 'room', frames: 7, objects: 1, updated_at: AT(2) }] } = {}) {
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
  Object.assign(app, { texts, maps, health: { capabilities: ['O1', 'O2', 'O3-jobs', 'O5', 'O10'], inference: { state: 'ready' } }, downSince: null });
  app.changed = () => { if (app.modal) app.modal.refresh(); };
  app.syncPollers = () => {};
  app.read = () => assert.fail('a form reads nothing of the map');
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
  return new File([b], name, { type: 'image/png', lastModified: 1 });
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
  app.onJob({ job_id: 'j1', map: 'kitchen', state: 'committed', updated_at: AT(1), inputs: [{ status: 'registered' }] });
  assert.equal(app.state.map, 'kitchen');
  assert.equal(app.form.items.length, 0); // committed: the form is empty
  app.renderNotice();
  assert.match(document.getElementById('notice').textContent, /Map kitchen created\. Images: /);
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
    await key('form-images').fire('change', { target: { files: [png('a.png')] } });
    await flush();
    click('form-send');
    await flush();
    sent.at(-1).resolve({ job_id: name, map: name, state: 'queued' });
    await flush();
  };
  const content = () => [...['name', 'labels'].map((k) => key(`form-${k}`).value), app.form.items.length];
  await create('one');
  app.onJob({ job_id: 'one', map: 'one', state: 'rejected', inputs: [{ name: 'a.png', status: 'rejected', reason: 'no_overlap' }], quality: { accepted: false, failed_checks: ['hard_limit'] } });
  app.openForm(true);
  assert.deepEqual(content(), ['one', 'mug', 1]);
  assert.match(app.form.el.status.textContent, /No map one was created/);
  click('form-close');
  app.form.clear();
  await create('two');
  app.onJob({ job_id: 'two', map: 'two', state: 'committed', updated_at: AT(1), inputs: [{ status: 'registered' }] });
  app.openForm(true);
  assert.deepEqual(content(), ['', '', 0]);
  assert.doesNotMatch(app.form.el.status.textContent, /two/);
});

test('with no map, or none chosen, a view of a map says so and offers New map', () => {
  const { app } = page({ maps: [] });
  document.getElementById('new-map').textContent = 'New map';
  for (const v of ['plan', '3d']) assert.equal(app.nothingToShow(v), true, v);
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

test('the form says what the images must share, for a new map also which of them are kept', async () => {
  const { app, body, key, click } = page();
  const share = () => ['images_share', 'images_share_new'].map((k) => body.textContent.includes(texts.write[k]));
  app.openForm(true);
  assert.deepEqual(share(), [true, true]);
  assert.match(texts.write.images_share, /must overlap the map, or another image that does.*rejected/);
  assert.match(texts.write.images_share_new, /first usable image by name decides which images are kept.*first name to the image that most others overlap/);
  click('form-close');
  app.state.map = 'room';
  app.openForm(false);
  assert.deepEqual(share(), [true, false]);
  assert.equal(body.walk().filter((e) => e.attrs.type === 'file').length, 1); // the images are the only file asked for
  assert.ok(key('form-images'));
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

test('a taken name offers the map; adding warns of its active job; a name can be changed', async () => {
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
  assert.equal(key('form-send').disabled, true);
  await key('form-agreed').fire('change', { target: { checked: true } });
  assert.equal(key('form-send').disabled, false);
  // each image's name is a field: neither empty nor another's, and sent as typed
  for (const [name, why] of [['', /Each image needs a name/], ['old.jpg', /same name/]]) {
    await type('form-name-0', name);
    assert.match(body.textContent, why);
    assert.equal(key('form-send').disabled, true);
  }
  await type('form-name-0', 'hall 1');
  assert.deepEqual(app.form.gather().frames.map((f) => f.name), ['hall 1', 'old.jpg']);
});

test('a name that differs only by case offers the map by its own name, whose camera is typed still', async () => {
  const { app, key, type, click, jobs } = page({ maps: [{ name: 'room', updated_at: AT(2) }, { name: 'hall', updated_at: AT(1) }] });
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
  app.form.gather();
  assert.equal(app.form.choices.get(large).known, 'room-cam');
  // nor is one the map no longer holds: it was made again under its name
  const { summary } = app;
  app.summary = { ...summary, cameras: { other: Object.values(summary.cameras)[0] } };
  app.form.gather();
  assert.notEqual(app.form.choices.get(large).known, 'room-cam');
  app.summary = summary;
  await key(`form-cam-${large}`).fire('change', { target: { value: 'known:room-cam' } });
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
  assert.match(status.textContent, /checking the images/);
  sent[0].resolve({ predicted_s: { registration: 1, fusion: 0 }, scale_sigma_rel: 0.6, quality: { accepted: false, failed_checks: ['hard_limit'] },
    frames: [{ name: 'a.png', predicted_status: 'rejected', predicted_reason: 'no_overlap' }] });
  await flush();
  assert.match(body.textContent, /would be rejected and no map created/);
  assert.ok(result.textContent.includes(texts.advice.overlap));
  assert.match(status.textContent, /would be rejected and no map created/);
  assert.equal(document.revealed, result);
  assert.match(app.form.el.list.textContent, /Will be rejected: nothing in it ties it to the map/);
  assert.doesNotMatch(app.form.el.list.textContent, /_inconsistent/);
  click('form-send');
  await flush();
  assert.equal(result.textContent, ''); // a sent update replaces the prediction
  assert.doesNotMatch(app.form.el.list.textContent, /Will be/);
  sent.at(-1).reject(Object.assign(new Error('stopped'), { name: 'AbortError' }));
  await flush();
  click('form-check');
  await flush();
  sent.at(-1).resolve({ predicted_s: {}, scale_sigma_rel: 0.6, quality: { accepted: true, failed_checks: [] }, frames: [{ name: 'a.png', predicted_status: 'registered', predicted_reason: null, prediction_uncertain: true }] });
  await flush();
  assert.match(status.textContent, /would be accepted.*update may end otherwise/); // in the fixed footer
  assert.match(result.textContent, /update may end otherwise/);
  assert.match(app.form.el.list.textContent, /Will be placed in the map \(uncertain\)/);
  await type('form-name', 'kitchen2');
  assert.doesNotMatch(status.textContent, /may end otherwise/);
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
  app.run = { active: false, phase: 'done', map: 'room', parts: [{}], at: 0, sent: 1, jobs: [{ inputs: [] }], isNew: true };
  app.openDelete();
  assert.match(body.textContent, /cannot be undone/);
  assert.match(body.textContent, /room · keyframes: 7 · objects: 1 · last changed /);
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
  assert.deepEqual([app.state.map, app.maps.length, app.modal], [null, 0, null]);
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
  const job = { job_id: 'j8', map: 'attic', state: 'rejected', inputs: [{ name: 'a', status: 'rejected', reason: 'no_overlap' }], quality: { accepted: false, failed_checks: ['hard_limit'] } };
  app.watched.set('j8', job);
  Object.assign(app.state, { view: 'jobs', job: 'j8' });
  app.jobs = { jobs: [job] };
  const side = new FakeElement('aside');
  renderJobs(app, new FakeElement('section'), side);
  assert.match(side.textContent, /No map was created/);
  assert.ok(side.textContent.includes(texts.advice.overlap));
});

// -- ui.md §13 -----------------------------------------------------------------------------------

const POSE = [[1, 0, 0, 1], [0, 0, 1, 2], [0, -1, 0, 1.5], [0, 0, 0, 1]];
const answer = (name, extra = {}, result = {}) => ({ map: 'room', updated_at: AT(2), frames: [{ name, status: 'located', reason: null, T_map_cam: POSE, sigma_pos_m: 0.02, sigma_rot_deg: 0.5, ambiguity: null, rivals: [], ...result }], ...extra });

function locatePage() {
  const p = page();
  Object.assign(p.app.state, { map: 'room', view: 'jobs' });
  p.app.reads.reset('room');
  p.app.reads.saw('room', AT(1));
  p.app.openLocate();
  return p;
}
const choose = async (p, ...files) => { await p.key('form-images').fire('change', { target: { files } }); await flush(); };
const tick = (p, on) => p.key('form-adding').fire('change', { target: { checked: on } });

test('an image is located in the map, once and only when asked; its camera is drawn, the map not changed', async () => {
  const p = locatePage();
  const { app, sent, key, type, click } = p;
  assert.equal(key('form-send').disabled, true); // no image yet
  await choose(p, png('c.png'));
  await type('form-name-0', 'hall');
  assert.equal(sent.length, 0);
  assert.equal(app.activeBody, null); // the job list is not needed: nothing is added
  click('form-send');
  key('form-send').fire('click');
  await flush();
  assert.deepEqual(sent.map((c) => [c.method, c.path]), [['POST', '/api/maps/room/locate']]);
  const doc = requestOf(sent[0]);
  assert.deepEqual([Object.keys(doc).sort(), doc.frames.length, doc.frames[0].name], [['cameras', 'frames'], 1, 'hall']);
  assert.equal(key('form-close').disabled, true); // held while it runs
  sent[0].resolve(answer('hall'));
  await flush();
  assert.equal(app.modal, null);
  const [image] = app.located.items;
  assert.deepEqual([app.located.items.length, image.name, image.pose.T, app.state.view], [1, 'hall', POSE, 'plan']);
  assert.equal(image.camera.width, 320);
  assert.equal(app.locateForm.items.length, 1); // kept until cleared
  app.renderNotice();
  assert.match(document.getElementById('notice').textContent, /hall was located in the map/);
});

test('several images go in one request, in the order of their names, each with its camera; all are drawn, listed, chosen and cleared', async () => {
  const p = locatePage();
  const { app, sent, click } = p;
  await choose(p, png('img10.png'), png('img2.png'));
  await choose(p, png('img1.png')); // added to those chosen
  assert.ok('multiple' in p.key('form-images').attrs || p.key('form-images').multiple);
  click('form-send');
  await flush();
  assert.equal(sent.length, 1);
  assert.deepEqual(requestOf(sent[0]).frames.map((f) => f.name), ['img1.png', 'img2.png', 'img10.png']);
  const all = ['img1.png', 'img2.png', 'img10.png'].map((name, k) => ({ ...answer(name).frames[0], ...(k ? {} : { status: 'rejected', reason: 'plain', T_map_cam: null }) }));
  sent[0].resolve({ ...answer(''), frames: all });
  await flush();
  assert.match(app.note.text, /^2 of 3 images were located in the map\.$/);
  assert.deepEqual(app.cameras(true).map((c) => c.name), ['img2.png', 'img10.png']);
  assert.deepEqual(app.cameras(false), []);
  assert.ok(app.located.items.every((i) => i.camera.width === 320));
  Object.assign(app, { read: () => ({ state: 'none' }), summary: { map: 'room', updated_at: AT(2), floor_z_m: 0.5 } });
  const side = new FakeElement('aside');
  const text = () => { renderSide(app, side); return side.textContent; };
  assert.match(text(), /Input images2 of 3 images were located.*img1\.png could not be located.*img2\.png was located.*img10\.png was located.*Input image: img2\.png/);
  side.querySelector('[data-key="item-image-img1.png"]').fire('click');
  assert.match(text(), /Input image: img1\.png.*too plain/);
  app.select('object', '4'); // the part stays the one last chosen
  assert.match(text(), /Input image: img1\.png/);
  side.querySelector('[data-key="image-clear"]').fire('click');
  assert.deepEqual([app.located, app.note, app.cameras(true)], [null, null, []]);
  assert.doesNotMatch(text(), /Input image/);
});

test('images beyond the request limit: none is sent, and the form says so and keeps them', async () => {
  const p = locatePage();
  const { app, sent, click } = p;
  await choose(p, png('a.png'), png('b.png'));
  for (const i of app.locateForm.items) Object.defineProperty(i.file, 'size', { value: 300 * 1024 * 1024 });
  click('form-send');
  await flush();
  assert.deepEqual([sent.length, app.locateForm.items.length, app.locateForm.busy], [0, 2, null]);
  assert.match(app.locateForm.el.status.textContent, /too large for one request/);
  // one image alone beyond it is not sent either
  const alone = locatePage();
  await choose(alone, png('a.png'));
  Object.defineProperty(alone.app.locateForm.items[0].file, 'size', { value: 600 * 1024 * 1024 });
  alone.click('form-send');
  await flush();
  assert.deepEqual([alone.sent.length, alone.app.locateForm.items.length, alone.app.locateForm.busy], [0, 1, null]);
  assert.match(alone.app.locateForm.el.status.textContent, /too large for one request/);
});

test('with the option on: update_map, the active-job confirmation; the job\'s commit moves the camera and empties the form', async () => {
  const p = locatePage();
  const { app, sent, key, click, jobs } = p;
  await choose(p, png('a.png'));
  await tick(p, true);
  assert.equal(key('form-send').disabled, true); // the job list is not read yet
  jobs({ job_id: 'r1', map: 'room', state: 'registering', progress: 0.5 });
  assert.match(app.locateForm.modal.body.textContent, /maybe the robot's/);
  assert.equal(key('form-send').disabled, true);
  await key('form-agreed').fire('change', { target: { checked: true } });
  click('form-send');
  await flush();
  const doc = requestOf(sent[0]);
  assert.equal(doc.update_map, true);
  sent[0].resolve(answer('a.png', { job: { job_id: 'j7', map: 'room', state: 'queued' } }));
  await flush();
  assert.deepEqual([app.located.waiting, app.state.job, app.watched.get('j7').state], ['j7', 'j7', 'queued']);
  assert.equal(app.locateForm.items.length, 1);
  const moved = [[1, 0, 0, 9], ...POSE.slice(1)];
  app.onJob({ job_id: 'j7', map: 'room', state: 'committed', updated_at: AT(3), inputs: [{ name: 'a.png', status: 'registered', T_map_cam: moved, sigma_pos_m: 0.01, sigma_rot_deg: 0.1 }] });
  const [{ pose }] = app.located.items;
  assert.deepEqual([pose.T[0][3], pose.at, app.locateForm.items.length, app.locateForm.adding], [9, AT(3), 0, false]);
  app.renderNotice();
  assert.match(document.getElementById('notice').textContent, /a\.png was added to the map\./);
});

test('an input image is stale by a later update of its map alone; the job list tells it only while its camera can be seen', () => {
  const { app } = page();
  delete app.syncPollers;
  let polled = [];
  app.polls = { sync: (want) => { polled = [...want.keys()]; } };
  Object.assign(app.state, { map: 'room', view: 'plan' });
  app.last.on = false; // the last cameras ask for the job list too
  app.reads.reset('room');
  app.onSummary({ map: 'room', updated_at: AT(2) });
  app.located = new LocatedImages({ map: 'room', images: [{ name: 'a.png', camera: {} }], body: answer('a.png') });
  const job = (id, map, state, at) => app.onJob({ job_id: id, map, state, updated_at: at, inputs: [] });
  const told = () => [app.reads.updated, app.located.items[0].mark(app.reads).stale];
  app.showJob('elsewhere'); // the list of all maps' jobs opens one of another map
  assert.ok(app.jobIds.includes('elsewhere'));
  job('elsewhere', 'hall', 'committed', AT(9));
  assert.deepEqual(told(), [null, false]);
  job('new', 'room', 'committed', AT(4));
  assert.deepEqual(told(), [AT(4), true]);
  job('running', 'room', 'registering', null);
  job('old', 'room', 'committed', AT(3));
  assert.deepEqual(told(), [AT(4), true]);
  // the map changed once more: by an update or by a label
  const asked = (view, capabilities) => {
    app.state.view = view;
    app.health = { ...app.health, capabilities };
    app.syncPollers();
    return polled.includes('jobs');
  };
  app.onSummary({ map: 'room', updated_at: AT(5) });
  assert.deepEqual([asked('plan', ['O1', 'O3-jobs']), asked('3d', ['O1', 'O3']), asked('service', ['O1', 'O3-jobs']), asked('plan', ['O1'])],
    [true, true, false, false]);
});

test('the job that adds an image empties its form whatever is drawn by then, unless the form was changed since', async () => {
  const add = async () => {
    const p = locatePage();
    delete p.app.syncPollers;
    p.app.polls = { sync() {} };
    p.app.maps = [{ name: 'room', updated_at: AT(2) }, { name: 'hall', updated_at: AT(1) }];
    await choose(p, png('a.png'));
    await tick(p, true);
    p.jobs();
    p.click('form-send');
    await flush();
    p.sent[0].resolve(answer('a.png', { job: { job_id: 'j7', map: 'room', state: 'queued' } }));
    await flush();
    return p;
  };
  const commit = (app, id = 'j7') => app.onJob({ job_id: id, map: 'room', state: 'committed', updated_at: AT(3), inputs: [{ name: 'a.png', status: 'registered', T_map_cam: POSE }] });
  const held = (app) => app.locateForm.items.length;
  for (const leave of [(app) => app.clearLocated(), (app) => app.selectMap('hall')]) {
    const { app } = await add();
    leave(app);
    app.syncPollers();
    assert.deepEqual([app.located, app.jobIds, held(app)], [null, ['j7'], 1]);
    commit(app);
    assert.deepEqual([app.located, app.note, app.jobIds, held(app)], [null, null, [], 0]); // told of nothing drawn
  }
  // the job ends without the image, or can no longer be read: the form keeps it
  for (const end of [(app) => app.onJob({ job_id: 'j7', map: 'room', state: 'cancelled', inputs: null }),
    (app) => app.onJobError('j7', new ReadError('job_not_found', 'gone', 404))]) {
    const { app } = await add();
    app.clearLocated();
    end(app);
    assert.deepEqual([app.adds.size, app.jobIds, held(app)], [0, [], 1]);
  }
  // another image added since, or the same one's name: not the content committed
  const changed = await add();
  changed.app.openLocate();
  await choose(changed, png('b.png'));
  commit(changed.app);
  assert.deepEqual([held(changed.app), changed.app.located.items[0].pose.from], [2, 'job']);
  // sent again before the commit: emptied by the first job, once the second request is answered
  const again = await add();
  again.app.openLocate();
  again.jobs();
  again.click('form-send');
  await flush();
  commit(again.app);
  assert.equal(held(again.app), 1);
  again.sent[1].resolve(answer('a.png', { job: { job_id: 'j8', map: 'room', state: 'queued' } }));
  await flush();
  assert.deepEqual([held(again.app), again.app.located.waiting, again.app.modal], [0, 'j8', null]);
});

test('a map made again under its name by another client: nothing of the earlier one is kept', () => {
  const entry = (made, n) => ({ name: 'room', updated_at: `2026-12-2${made}T10:00:0${n}.000Z`, created_at: `2026-12-2${made}T10:00:00.000Z` });
  const image = new LocatedImages({ map: 'room', images: [{ name: 'a.png', camera: {} }], body: answer('b.png') });
  const hall = { ...entry(0, 1), name: 'hall' };
  const setup = () => {
    const { app } = page();
    app.loader.cancel = () => {};
    app.onMaps({ maps: [entry(0, 5), hall] });
    app.selectMap('room');
    app.onSummary({ map: 'room', ...entry(0, 5) });
    app.reads.slots.set('objects', { state: 'ok', body: {}, at: entry(0, 5).updated_at });
    app.onJobs({ jobs: [{ job_id: 'old', map: 'room', state: 'committed', updated_at: entry(0, 5).updated_at, statuses: { registered: 1 } }] }, 'room');
    app.last.onJob({ job_id: 'old', state: 'committed', updated_at: entry(0, 5).updated_at, inputs: [{ name: 'f', status: 'registered', T_map_cam: POSE }] });
    app.located = image;
    assert.equal(app.lastCameras[0].name, 'f');
    return app;
  };
  const kept = (app) => [app.state.map, app.reads.current, app.located, app.reads.slots.size, app.summary, app.lastCameras.length];
  const fresh = (n) => ['room', entry(1, n).updated_at, null, 0, null, 0];
  let app = setup();
  app.onMaps({ maps: [entry(0, 6), hall] }); // a commit makes no new map
  assert.deepEqual([app.reads.current, app.located, app.reads.slots.size, app.lastCameras[0].stale], [entry(0, 6).updated_at, image, 1, true]);
  app.onMaps({ maps: [entry(1, 1), hall] });
  assert.deepEqual(kept(app), fresh(1));
  assert.match(app.note.text, /Map room was deleted and made again by another client/);
  // the earlier map's job is still in the list: it is not the new map's last update
  app.onJobs({ jobs: [{ job_id: 'old', map: 'room', state: 'committed', updated_at: entry(0, 5).updated_at, statuses: { registered: 1 } }] }, 'room');
  assert.deepEqual([app.last.wanted, app.last.none.key], [null, 'last_none_recent']);
  // the summary may tell it first, or the list only after one without the map
  app = setup();
  app.onSummary({ map: 'room', ...entry(1, 4) });
  assert.deepEqual(kept(app), fresh(4));
  app.note = null;
  app.onMaps({ maps: [entry(1, 4)] }); // told once
  assert.equal(app.note, null);
  app = setup();
  app.onMaps({ maps: [] });
  app.onMaps({ maps: [entry(1, 2)] });
  assert.deepEqual(kept(app), fresh(2));
  // one that is not selected: the selected one keeps its own
  app = setup();
  app.onMaps({ maps: [entry(0, 5), { ...entry(1, 1), name: 'hall' }] });
  assert.deepEqual([app.located, app.reads.slots.size, app.lastCameras[0].name, app.note], [image, 1, 'f', null]);
});

test('an error or no answer draws nothing new, keeps the form and is told; with the option on it may have started a job', async () => {
  const p = locatePage();
  const { app, sent, click, jobs } = p;
  const before = { map: 'room', name: 'before', pose: null, waiting: null };
  app.located = before;
  await choose(p, png('a.png'));
  const status = () => app.locateForm.el.status.textContent;
  const fail = async (exc) => { click('form-send'); await flush(); sent.at(-1).reject(exc); await flush(); };
  await fail(new ReadError('map_not_found', 'no such map', 404));
  assert.match(status(), /Nothing was located\. map_not_found: no such map/);
  await fail(new ReadError('unreachable', 'no answer'));
  assert.match(status(), /No answer.*map was not changed/);
  await tick(p, true);
  assert.doesNotMatch(status(), /No answer/); // the form changed: the failure is no longer told
  jobs();
  await fail(new ReadError('unreachable', 'no answer'));
  assert.match(status(), /may have started a job/);
  // stopped before the request had left: nothing to tell; after it: it may have started a job
  const stop = async (part) => {
    click('form-send');
    await flush();
    sent.at(-1).o.onProgress(part, 100);
    click('form-stop');
    assert.equal(sent.at(-1).o.signal.aborted, true);
    sent.at(-1).reject(Object.assign(new Error('stopped'), { name: 'AbortError' }));
    await flush();
  };
  await stop(40);
  assert.equal(app.locateForm.error, null);
  await stop(100);
  assert.match(status(), /may have started a job/);
  assert.equal(app.located, before);
  assert.deepEqual([app.locateForm.items.length, app.locateForm.adding, app.modal !== null], [1, true, true]);
});

test('locating needs O5 and the inference server; its option needs an update\'s groups, and is disabled with the reason', async () => {
  const p = locatePage();
  const { app, key } = p;
  await choose(p, png('a.png'));
  app.health = { capabilities: ['O1', 'O5'], inference: { state: 'down' } };
  app.modal.refresh();
  assert.equal(key('form-send').disabled, true);
  assert.match(app.locateForm.el.status.textContent, /inference server is not ready/);
  app.health.inference.state = 'ready';
  app.modal.refresh();
  assert.equal(key('form-send').disabled, false);
  assert.equal(key('form-adding').disabled, true);
  assert.match(app.locateForm.modal.body.textContent, /which this service does not serve/);
  app.health = { capabilities: ['O1', 'O2', 'O3-jobs', 'O5'], inference: { state: 'ready' } };
  app.modal.refresh();
  assert.equal(key('form-adding').disabled, false);
  app.health = { capabilities: ['O1', 'O2'], inference: { state: 'ready' } };
  assert.match(app.whyOff()['locate-image'], /needs O5/);
});

test('the input image\'s panel: its pose with sigmas, its warning and its job; cleared by the operator and with its map', async () => {
  const { app } = locatePage();
  app.locateForm.modal.close();
  Object.assign(app, { read: () => ({ state: 'none' }), summary: { map: 'room', updated_at: AT(2), floor_z_m: 0.5 } });
  app.state.view = 'plan';
  const image = (extra, result) => new LocatedImages({ map: 'room', images: [{ name: 'a.png', camera: {} }], body: answer('a.png', extra, result) });
  app.showLocated(image({}, { ambiguity: { pos_m: 2, rot_deg: 90 }, rivals: [{ pos_m: 2, rot_deg: 90, support: 0.5 }] }));
  const side = new FakeElement('aside');
  const text = () => { renderSide(app, side); return side.textContent; };
  assert.match(text(), /Input image: a\.pngupdated_at 2026-12-/);
  assert.match(text(), /1\.00 m ± 0\.020 m/);
  assert.match(text(), /another place in the map also fits this image, 2\.00 m and 90\.0° away/);
  assert.match(text(), /support 50\.0 %/);
  app.select('image', 'a.png');
  side.querySelector('[data-key="image-clear"]').fire('click');
  assert.deepEqual([app.located, app.state.select, app.note], [null, null, null]);
  assert.doesNotMatch(text(), /Input image/);
  // another image takes its place; another map keeps nothing of it
  app.showLocated(image({ job: { job_id: 'j8', map: 'room', state: 'queued' } }));
  app.showLocated(image({}, { status: 'rejected', reason: 'plain', T_map_cam: null }));
  assert.match(text(), /could not be located in the map\. The image is too plain/);
  assert.doesNotMatch(text(), /j8|Camera pose, located/);
  app.maps = [{ name: 'room', updated_at: AT(2) }, { name: 'hall', updated_at: AT(1) }];
  app.selectMap('hall');
  assert.deepEqual([app.located, app.note], [null, null]);
  // answered after its map was left: told, not drawn
  app.showLocated(image({}));
  assert.equal(app.located, null);
  assert.match(app.note.text, /was located/);
});
