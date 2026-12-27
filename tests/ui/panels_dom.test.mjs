// ui.md §3 in the panels themselves, against a minimal DOM: "One version per screen" (every
// panel drawn from a previous version's body while the version shown loads is marked stale, the
// sources and the camera panel too) and "Later minors" (a body's own fields the console does not
// know are shown by name with their raw value, in every panel drawn from its lists:
// objects, versions, jobs, the map list; never rounded by their name).
import test from 'node:test';
import assert from 'node:assert/strict';
import { entryExtra, App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { jobKept, renderJobs, renderService, renderSide, renderVersions, summaryRead } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { cellOf, columns, rawValue, rows } from '../../src/oh_my_slam/service/ui/js/fields.mjs';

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

const STALE = 'Showing version 3 while version 4 loads (stale).';

function sideApp(view = 'plan') {
  const read = (body) => ({ state: 'loading', body: { schema: 'oms/2.20', map: 'm', map_version: 3, ...body }, version: 3, stale: true });
  const results = {
    objects: read({ objects: [{ id: 1, state: 'confirmed' }], surfaces: [], x_m: 0.123456 }),
    grid: read({ cell_m: 0.05, passages: [], regions: [], frontiers: [] }),
  };
  const d = { grid: results.grid, birdseye: read({ width: 10, height: 10 }), points: read({ voxel_m: 0.04, truncated: false }) };
  return {
    state: { map: 'm', shown: 4, view, select: null },
    has: () => true,
    shown: (kind) => results[kind],
    planOptions: { gridParams: null },
    plan: { overlays: { struck: false }, d },
    view3d: { d },
    staleText: () => null,
    summary: { schema: 'oms/2.20', map: 'm', map_version: 3, latest_version: 4, cameras: { c: { fx: 500 } } },
    located: null,
    texts: {},
    select() {},
  };
}

test('every panel drawn from the previous version while the version shown loads is marked stale', () => withDom(() => {
  const app = sideApp();
  const side = new FakeElement('aside');
  renderSide(app, side);
  for (const title of ['Objects', 'Map summary', 'Grid header', "Bird's-eye metadata"]) {
    const p = panelOf(side, title);
    assert.ok(p, title);
    assert.match(p.children[0].textContent, /map_version 3 \(stale\)$/, title);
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
  assert.ok(camera.textContent.includes('map_version 3'));
  assert.ok(camera.textContent.includes(STALE));
  // the version shown's summary: neither it nor the camera panel is stale
  app.summary = { ...app.summary, map_version: 4 };
  assert.equal(summaryRead(app).stale, false);
  renderSide(app, side);
  assert.ok(!side.children.find((c) => c.tag === 'section').textContent.includes('stale'));
  assert.match(panelOf(side, 'Map summary').children[0].textContent, /map_version 4$/);
  // a summary of another map is none; one without map_version is not stale
  assert.equal(summaryRead({ ...app, summary: { map: 'n' } }), null);
  assert.equal(summaryRead({ ...app, summary: { map: 'm' } }).stale, false);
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

test('the versions, jobs and service views and the map picker keep a body\'s unknown fields', () => withDom(() => {
  globalThis.requestAnimationFrame = () => {};
  const view = new FakeElement('section');
  const side = new FakeElement('aside');
  const versions = { schema: 'oms/2.20', map: 'm', latest_version: 2, versions: [{ version: 2, kind: 'update', created_at: '2026-12-20T10:00:00Z' }], extra_top: 'kept' };
  const app = {
    state: { map: 'm', shown: 2, view: 'versions', job: null }, texts: {}, has: () => true,
    want: () => ({ state: 'ok', body: versions }), versionsVersion: () => 2,
    jobs: { schema: 'oms/2.20', jobs: [{ job_id: 'j1', state: 'committed', map: 'm', created_at: '2026-12-20T10:00:00Z', weird_m: 1.23456 }], truncated: false, page_s: 0.123456 },
    jobsAll: true, watched: new Map(), jobErrors: new Map(),
  };
  renderVersions(app, view, side);
  assert.ok(view.textContent.includes('extra_topkept'));
  // a version's job is a link while the job may be kept, 24 hours after its end; then its id
  const now = Date.parse('2026-12-21T10:00:00Z');
  assert.deepEqual(['2026-12-20T10:00:01Z', '2026-12-20T09:59:59Z', undefined].map((at) => jobKept({ created_at: at }, now)), [true, false, true]);
  renderJobs(app, view, side);
  assert.ok(view.textContent.includes('page_s0.123456'));
  assert.ok(view.textContent.includes('weird_m') && view.textContent.includes('1.23456'));
  // a job's inputs: a field the console does not know, raw; a known one by its unit
  app.state.job = 'j1';
  app.watched.set('j1', { schema: 'oms/2.20', job_id: 'j1', map: 'other', state: 'committed',
    inputs: [{ name: 'f1', status: 'registered', min_distance_m: 0.5, new_m: 0.123456 }] });
  renderJobs(app, view, side);
  assert.ok(side.textContent.includes('0.123456'));
  assert.ok(side.textContent.includes('0.50 m'));
  // the map list's own fields in the service view; each entry's in its line of the map picker
  const real = new App();
  real.onHealth({ schema: 'oms/2.20', service: 'ok', version: 'x', capabilities: [], inference: { state: 'ready' } });
  real.onMaps({ schema: 'oms/2.20', maps: [{ name: 'm', latest_version: 2, brand_new_m: 0.123456 }], list_note: 'kept' });
  renderService(real, view, side);
  assert.ok(view.textContent.includes('Map list') && view.textContent.includes('list_notekept'));
  real.renderPickers();
  assert.ok(elements['map-picker'].textContent.includes('brand_new_m 0.123456'));
  assert.equal(entryExtra({ name: 'm', latest_version: 2 }), null);
  // with no field the console does not know, the map list still shows the body it was drawn
  // from (ui.md §3 "Raw body"), and nothing by name
  real.mapsBody = { schema: 'oms/2.20', maps: [] };
  renderService(real, view, side);
  assert.ok(view.textContent.includes('Map list') && view.textContent.includes('Raw body of the map list'));
  assert.ok(!view.textContent.includes('list_note'));
  real.polls.sync(new Map());
}));

// ui.md §2 "Capability" (high_level_spec.md §12 "O11 shows only what ... capabilities serve"): a
// view a link names is checked against capabilities as its tab is; the versions view never asks
// for versions without O2 and says why.
test('a view whose group is not served is disabled with its reason, also when a link names it', () => withDom(() => {
  const app = new App();
  assert.equal(app.viewOff('plan'), null);
  assert.equal(app.viewOff('jobs'), null);
  assert.match(app.viewOff('versions'), /capabilities \(health\)/); // health not read yet: waits
  app.onHealth({ schema: 'oms/2.20', service: 'ok', version: 'x', capabilities: ['O1', 'O4'], inference: { state: 'ready' } });
  assert.match(app.viewOff('versions'), /needs O2, which this service does not serve/);
  assert.match(app.viewOff('3d'), /needs O6/);
  app.onHealth({ schema: 'oms/2.20', service: 'ok', version: 'x', capabilities: ['O1', 'O2', 'O6'], inference: { state: 'ready' } });
  assert.equal(app.viewOff('versions'), null);
  assert.equal(app.viewOff('3d'), null);
  // a health read that failed before any answer: the capabilities stay unknown, the view is drawn
  const failed = new App();
  failed.onHealthError({ code: 'internal', message: 'boom' });
  assert.equal(failed.viewOff('versions'), null);
  app.polls.sync(new Map());
  failed.polls.sync(new Map());

  const view = new FakeElement('section');
  const side = new FakeElement('aside');
  let asked = 0;
  const fake = { state: { map: 'm', shown: 2, view: 'versions' }, has: (g) => g !== 'O2',
    want: () => { asked += 1; return { state: 'ok', body: {} }; }, versionsVersion: () => 2 };
  renderVersions(fake, view, side);
  assert.equal(asked, 0);
  assert.ok(view.textContent.includes('versions: not served by this service (capabilities).'));
}));
