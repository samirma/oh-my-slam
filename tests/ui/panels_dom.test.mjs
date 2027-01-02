// ui.md §3 in the panels themselves, against a minimal DOM: "Current state" (every
// panel drawn from a body of an earlier state than the current one is marked stale, the
// sources and the camera panel too) and "Later minors" (a body's own fields the console does not
// know are shown by name with their raw value, in every panel drawn from its lists:
// objects, jobs, the map list; never rounded by their name).
import test from 'node:test';
import assert from 'node:assert/strict';
import { entryExtra, App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { renderJobs, renderService, renderSide } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { cellOf, columns, rawValue, rows } from '../../src/oh_my_slam/service/ui/js/fields.mjs';
import { instant } from '../../src/oh_my_slam/service/ui/js/format.mjs';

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
  all(tag) { return [this.tag === tag ? [this] : [], ...this.children.filter((c) => c instanceof FakeElement).map((c) => c.all(tag))].flat(); }
}
const elements = {};
function withDom(fn) {
  globalThis.Node = FakeNode;
  globalThis.document = {
    hidden: false,
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (t) => Object.assign(new FakeNode(), { text: t }),
    getElementById: (id) => (elements[id] ||= new FakeElement('div')),
  };
  try {
    return fn();
  } finally {
    delete globalThis.document;
    delete globalThis.Node;
  }
}

// a <details> panel by the start of its summary's text
const panelOf = (root, title) => root.all('details').find((d) => d.children[0].textContent.startsWith(title));

const [AT3, AT4] = ['2026-12-20T10:00:03.000Z', '2026-12-20T10:00:04.000Z'];
const STALE = `Showing the map of ${instant(AT3)} while its newer state loads (stale).`;

function sideApp(view = 'plan') {
  const read = (body) => ({ state: 'loading', body: { schema: 'oms/5.0', map: 'm', updated_at: AT3, ...body }, at: AT3, stale: true });
  const results = {
    objects: read({ objects: [{ id: 1, state: 'confirmed' }], surfaces: [], x_m: 0.123456 }),
    grid: read({ cell_m: 0.05, passages: [], regions: [], frontiers: [] }),
  };
  const d = { grid: results.grid, birdseye: read({ width: 10, height: 10 }), points: read({ voxel_m: 0.04, truncated: false }) };
  return {
    state: { map: 'm', view, select: null },
    has: () => true,
    read: (kind) => results[kind],
    reads: { stale: (at) => at < AT4 },
    summaryRead: App.prototype.summaryRead,
    planOptions: { gridParams: null },
    plan: { overlays: { struck: false }, d },
    view3d: { d },
    summary: { schema: 'oms/5.0', map: 'm', updated_at: AT3, cameras: { c: { fx: 500 } } },
    located: null,
    texts: {},
    select() {},
  };
}

test('every panel drawn from an earlier state than the current one is marked stale', () => withDom(() => {
  const app = sideApp();
  const side = new FakeElement('aside');
  renderSide(app, side);
  for (const title of ['Objects', 'Map summary', 'Grid header', "Bird's-eye metadata"]) {
    const p = panelOf(side, title);
    assert.ok(p, title);
    assert.ok(p.children[0].textContent.endsWith(`updated_at ${instant(AT3)} (stale)`), title);
    assert.ok(p.textContent.includes(STALE), title);
  }
  app.state.view = '3d';
  renderSide(app, side);
  assert.ok(panelOf(side, 'Points read').textContent.includes(STALE));
  // the camera panel is drawn from the summary: stale with it
  app.state.select = { kind: 'camera', id: 'c' };
  renderSide(app, side);
  const camera = side.children.find((c) => c.tag === 'section');
  assert.ok(camera.textContent.startsWith('Camera c'));
  assert.ok(camera.textContent.includes(`updated_at ${instant(AT3)}`));
  assert.ok(camera.textContent.includes(STALE));
  // the current state's summary: neither it nor the camera panel is stale
  app.summary = { ...app.summary, updated_at: AT4 };
  assert.equal(app.summaryRead().stale, false);
  renderSide(app, side);
  assert.ok(!side.children.find((c) => c.tag === 'section').textContent.includes('stale'));
  assert.ok(panelOf(side, 'Map summary').children[0].textContent.endsWith(`updated_at ${instant(AT4)}`));
  // a summary of another map is none; one without updated_at is not stale
  assert.equal(App.prototype.summaryRead.call({ ...app, summary: { map: 'n' } }), null);
  assert.equal(App.prototype.summaryRead.call({ ...app, summary: { map: 'm' } }).stale, false);
}));

test("an object's fields are listed as the console knows them, with their units and sigma", () => withDom(() => {
  const app = sideApp();
  const o = { id: 1, label: 'box', label_scores: [{ label: 'box', score: 0.6 }], state: 'confirmed', centre_m: [1.23456, 0.5, 0.1], sigma_centre_m: 0.02,
    size_m: [0.3, 0.2, 0.4], extent_seen: { x: 'full', y: 'partial', z: 'full' }, new_m: 0.123456 };
  app.read('objects').body.objects = [o];
  app.state.select = { kind: 'object', id: '1' };
  app.texts = { object_state: { confirmed: 'Seen there.' } };
  const side = new FakeElement('aside');
  renderSide(app, side);
  const list = side.children.find((c) => c.textContent.startsWith('Object #1')).all('dl')[0];
  const values = list.all('dd');
  const shown = Object.fromEntries(list.all('dt').map((dt, i) => [dt.textContent, [values[i].textContent, dt.className]]));
  assert.deepEqual(shown, {
    id: ['1', ''], label: ['box', ''], label_scores: ['(label box, score 60.0 %)', ''], state: ['confirmed — Seen there.', ''],
    centre_m: ['[1.23, 0.50, 0.10] m ± 0.020 m', ''], sigma_centre_m: ['0.020 m', ''], size_m: ['[0.30, 0.20, 0.40] m', ''], extent_seen: ['x full, y partial, z full', ''],
    new_m: ['0.123456', 'unknown'],
  });
}));

test("the list of objects names each by its label and by the client's", () => withDom(() => {
  const app = sideApp();
  app.read('objects').body.objects = [{ id: 1, label: 'box', client_label: 'my tin', state: 'confirmed' }, { id: 2, label: 'cup', client_label: null, state: 'moved' }];
  const side = new FakeElement('aside');
  renderSide(app, side);
  assert.deepEqual(panelOf(side, 'Objects').all('li').map((li) => li.textContent), ['#1 box · my tin · confirmed', '#2 cup · moved']);
}));

test("a list body's unknown fields are shown by name with their raw value, never rounded by their name", () => withDom(() => {
  const side = new FakeElement('aside');
  renderSide(sideApp(), side);
  const objects = panelOf(side, 'Objects');
  assert.ok(objects.textContent.includes('x_m0.123456'));
  assert.ok(!objects.textContent.includes('0.12 m'));
  // shown once per body: the surfaces drawn from the same body do not repeat them
  assert.ok(!panelOf(side, 'Surfaces').textContent.includes('x_m'));
  // the fields of a record or body the console does not know: raw, not by their unit suffix
  assert.deepEqual(rows({ a: 1, new_m: 0.123456, s: 'text', o: { b_deg: 1.25 } }, ['a']).map((r) => r.text), ['1', '0.123456', 'text', '{"b_deg":1.25}']);
  const cols = columns([{ v: 1, new_s: 12.3456 }], [{ key: 'v' }]);
  assert.equal(cellOf(cols[1], { v: 1, new_s: 12.3456 }), '12.3456');
  assert.equal(rawValue(undefined), '—');
  assert.equal(rawValue(null), 'null');
}));

test('the jobs and service views and the map picker keep a body\'s unknown fields', () => withDom(() => {
  globalThis.requestAnimationFrame = () => {};
  const view = new FakeElement('section');
  const side = new FakeElement('aside');
  const app = {
    state: { map: 'm', view: 'jobs', job: null }, texts: {}, has: () => true,
    jobs: { schema: 'oms/5.0', jobs: [{ job_id: 'j1', state: 'committed', map: 'm', created_at: '2026-12-20T10:00:00Z', weird_m: 1.23456 }], truncated: false, page_s: 0.123456 },
    jobsAll: true, watched: new Map(), jobErrors: new Map(),
  };
  renderJobs(app, view, side);
  assert.ok(view.textContent.includes('page_s0.123456'));
  assert.ok(view.textContent.includes('weird_m') && view.textContent.includes('1.23456'));
  // a job's inputs: a field the console does not know, raw; a known one by its unit
  app.state.job = 'j1';
  app.watched.set('j1', { schema: 'oms/5.0', job_id: 'j1', map: 'other', state: 'committed',
    inputs: [{ name: 'f1', status: 'registered', min_distance_m: 0.5, new_m: 0.123456 }] });
  renderJobs(app, view, side);
  assert.ok(side.textContent.includes('0.123456'));
  assert.ok(side.textContent.includes('0.50 m'));
  // the map list's own fields in the service view; each entry's in its line of the map picker
  const real = new App();
  real.onHealth({ schema: 'oms/5.0', service: 'ok', version: 'x', capabilities: [], inference: { state: 'ready' } });
  real.onMaps({ schema: 'oms/5.0', maps: [{ name: 'm', updated_at: AT3, brand_new_m: 0.123456 }], list_note: 'kept' });
  renderService(real, view, side);
  assert.ok(view.textContent.includes('Map list') && view.textContent.includes('list_notekept'));
  real.renderPickers();
  assert.ok(elements['map-picker'].textContent.includes('brand_new_m 0.123456'));
  assert.equal(entryExtra({ name: 'm', updated_at: AT3 }), null);
  // with no field the console does not know, the map list still shows the body it was drawn
  // from (ui.md §3 "Raw body"), and nothing by name
  real.mapsBody = { schema: 'oms/5.0', maps: [] };
  renderService(real, view, side);
  assert.ok(view.textContent.includes('Map list') && view.textContent.includes('Raw body of the map list'));
  assert.ok(!view.textContent.includes('list_note'));
  real.polls.sync(new Map());
}));

// ui.md §2 "Capability" (high_level_spec.md §12, `O11`): a
// view a link names is checked against capabilities as its tab is.
test('a view whose group is not served is disabled with its reason, also when a link names it', () => withDom(() => {
  const app = new App();
  assert.equal(app.viewOff('plan'), null);
  assert.equal(app.viewOff('jobs'), null);
  assert.match(app.viewOff('3d'), /capabilities \(health\)/); // health not read yet: waits
  app.onHealth({ schema: 'oms/5.0', service: 'ok', version: 'x', capabilities: ['O1', 'O4'], inference: { state: 'ready' } });
  assert.match(app.viewOff('3d'), /needs O6, which this service does not serve/);
  app.onHealth({ schema: 'oms/5.0', service: 'ok', version: 'x', capabilities: ['O1', 'O2', 'O6'], inference: { state: 'ready' } });
  assert.equal(app.viewOff('3d'), null);
  // a health read that failed before any answer: the capabilities stay unknown, the view is drawn
  const failed = new App();
  failed.onHealthError({ code: 'internal', message: 'boom' });
  assert.equal(failed.viewOff('3d'), null);
  app.polls.sync(new Map());
  failed.polls.sync(new Map());
}));
