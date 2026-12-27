// ui.md §6 and §7 in the panels themselves, against a minimal DOM that keeps each element's
// listeners: a job's version links show that version of the job's own map; its inputs table has
// every field of an input status but its pose, each with its unit.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { renderJobs } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url)));

class FakeNode {
  constructor() { this.children = []; }
  append(...cs) { this.children.push(...cs); }
  replaceChildren(...cs) { this.children = cs; }
  get textContent() { return this.text ?? this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.text = String(v); this.children = []; }
}
class FakeElement extends FakeNode {
  constructor(tag) { super(); Object.assign(this, { tag, attrs: {}, className: '', style: {}, dataset: {}, value: '', hidden: false, on: {} }); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, fn) { this.on[k] = fn; }
  all(tag) { return [this.tag === tag ? [this] : [], ...this.children.filter((c) => c instanceof FakeElement).map((c) => c.all(tag))].flat(); }
  byKeyAll() { return [this, ...this.children.filter((c) => c instanceof FakeElement).flatMap((c) => c.byKeyAll())]; }
}
const click = (el) => el.on.click({ preventDefault() {} });

function withDom(fn) {
  globalThis.Node = FakeNode;
  globalThis.document = {
    hidden: false,
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (t) => Object.assign(new FakeNode(), { text: t }),
  };
  try {
    return fn();
  } finally {
    delete globalThis.document;
    delete globalThis.Node;
  }
}

const T = [[1, 0, 0, 1.5], [0, 1, 0, 0.05], [0, 0, 1, -2], [0, 0, 0, 1]];

function jobsApp(job, calls) {
  return {
    state: { map: 'm', shown: 4, view: 'jobs', job: job.job_id, select: null }, texts, has: () => true,
    jobs: { schema: 'oms/2.20', jobs: [job], truncated: false }, jobsAll: true,
    watched: new Map([[job.job_id, job]]), jobErrors: new Map(),
    want: () => assert.fail('the jobs view reads nothing of the map'),
    showVersion: (map, n) => calls.push(['showVersion', map, n]),
    syncPollers() {}, changed() {},
  };
}

test("a job's version links show that version of the job's own map", () => withDom(() => {
  const calls = [];
  const job = { schema: 'oms/2.20', job_id: 'j9', map: 'other', state: 'committed', created_at: '2026-12-20T10:00:00Z',
    base_version: 6, provisional_version: null, result_version: 7, latest_version: 7 };
  const app = jobsApp(job, calls);
  const view = new FakeElement('section');
  const side = new FakeElement('aside');
  renderJobs(app, view, side);
  const links = side.byKeyAll().filter((e) => e.tag === 'a' && /^v-\d+$/.test(e.attrs['data-key'] || ''));
  assert.deepEqual(links.map((a) => a.textContent), ['v6', 'v7', 'v7']); // provisional null: a dash
  assert.ok(side.textContent.includes('provisional —'));
  click(links[0]);
  click(links[1]);
  assert.deepEqual(calls, [['showVersion', 'other', 6], ['showVersion', 'other', 7]]);
}));

test("a job's inputs: every field of an input status with its unit; its pose is in the raw body alone", () => withDom(() => {
  const calls = [];
  const job = { schema: 'oms/2.20', job_id: 'j1', map: 'm', state: 'committed', created_at: '2026-12-20T10:00:00Z',
    inputs: [
      { name: 'f1', status: 'registered', reason: null, detail: null, T_map_cam: T, stereo_scale: { scale: 1.01, sigma_rel: 0.034 },
        body_link: { from: 'f0', state: 'used', reason: null, rotation_deg: 12.345, rotation_residual_deg: 0.24 } },
      { name: 'f2', status: 'kept_at_prior', reason: 'too_close', detail: 'conflict_unsupported', T_map_cam: T },
    ] };
  const app = jobsApp(job, calls);
  const view = new FakeElement('section');
  const side = new FakeElement('aside');
  renderJobs(app, view, side);
  const heads = side.all('th').map((t) => t.textContent);
  for (const k of ['name', 'status', 'reason', 'detail', 'stereo_scale', 'body_link']) assert.ok(heads.includes(k), k);
  assert.ok(!heads.includes('T_map_cam'));
  const text = side.textContent;
  assert.ok(text.includes('sigma_rel 3.4 %'));
  assert.ok(text.includes('rotation_deg 12.3°') && text.includes('rotation_residual_deg 0.2°'));
  // the plain words of a frame with a conflicting prior: nothing contributed
  assert.ok(text.includes(texts.contribution.conflict_unsupported));
  assert.ok(!text.includes(texts.contribution.kept_at_prior));
  // the frame whose prior alone places a group; a null one says that the images tie it to the map
  assert.ok(!heads.includes('group_seed'));
  Object.assign(job.inputs[0], { group_seed: 'f0' });
  Object.assign(job.inputs[1], { status: 'registered', group_seed: null });
  job.focal_warnings = [{ camera_id: 'c1', stated_fx_px: 500, estimated_fx_px: 612.34, views: 9 }];
  renderJobs(app, view, side);
  assert.match(side.textContent, /f0.*— \(tied to the map by its images\)/);
  assert.match(side.textContent, /check their calibration.*c1500\.0 px612\.3 px9/);
  assert.ok(!side.byKeyAll().some((e) => e.attrs.title === 'a field this console does not know'));
  // a job no longer kept is told so, any other failed read by its code
  app.watched.set('j1', { error: { code: 'job_not_found', message: 'gone' }, job_id: 'j1' });
  renderJobs(app, view, side);
  assert.match(side.textContent, /no longer kept.*24 hours/);
  app.watched.set('j1', { error: { code: 'internal', message: 'boom' }, job_id: 'j1' });
  renderJobs(app, view, side);
  assert.match(side.textContent, /internal: boom/);
}));

test("the map picker writes each map's last commit in local time with its age (ui.md §10)", () => withDom(() => {
  const els = {};
  globalThis.document.getElementById = (id) => (els[id] ||= new FakeElement(id === 'map-picker' || id === 'version-picker' ? 'select' : 'div'));
  globalThis.requestAnimationFrame = () => {};
  const app = new App();
  app.maps = [{ name: 'm', latest_version: 2, frames: 5, objects: 1, updated_at: new Date(Date.now() - 120000).toISOString() }];
  app.renderPickers();
  assert.match(els['map-picker'].textContent, /last commit \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(2 min ago\)/);
  app.polls.sync(new Map());
}));
