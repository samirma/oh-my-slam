// ui.md §3 "Raw body", §5 "fit to the bounds", §7 Inputs (the plain-words line after status,
// reason and detail), §10 "Never by hue alone" (struck and partial together, ghosts), "Numbers"
// (shares as percentages), "Feedback" (the versions read beside the version picker and in the
// plan view), §11 (what the console computes from a body, in modules with no page element).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as g from '../../src/oh_my_slam/service/ui/js/geom.mjs';
import * as fmt from '../../src/oh_my_slam/service/ui/js/format.mjs';
import { FOVY_DEG, fitOrbit, lookAt, multiply, orbitEye, perspective, project } from '../../src/oh_my_slam/service/ui/js/mat.mjs';
import { INPUT_LINE, contribution, entryExtra, frameLine, inputColumns, inputTableColumns, mapLine, mapsShown, rows, versionOptions, versionsNote } from '../../src/oh_my_slam/service/ui/js/fields.mjs';
import { lineArrays, legend3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { PlanView } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { renderJobs, renderSide } from '../../src/oh_my_slam/service/ui/js/panels.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url), 'utf8'));

// the few DOM calls the renderers make
class FakeNode {
  constructor() { this.children = []; }
  append(...cs) { this.children.push(...cs); }
  replaceChildren(...cs) { this.children = cs; }
  get textContent() { return this.text ?? this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.text = String(v); this.children = []; }
}
class FakeElement extends FakeNode {
  constructor(tag) { super(); Object.assign(this, { tag, attrs: {}, className: '', style: {}, dataset: {}, value: '', hidden: false, open: false }); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener() {}
  all(tag) { return [this.tag === tag ? [this] : [], ...this.children.filter((c) => c instanceof FakeElement).map((c) => c.all(tag))].flat(); }
}
function withDom(fn, elements = {}) {
  globalThis.Node = FakeNode;
  globalThis.requestAnimationFrame = () => {};
  globalThis.document = {
    hidden: false,
    createElement: (tag) => new FakeElement(tag),
    createTextNode: (t) => Object.assign(new FakeNode(), { text: t }),
    getElementById: (id) => (elements[id] ||= new FakeElement(id.endsWith('picker') ? 'select' : 'div')),
  };
  try {
    return fn(elements);
  } finally {
    delete globalThis.document;
    delete globalThis.Node;
  }
}

test('struck and partial together stay apart by dash, in the plan view and the 3-D view; ghosts too', () => {
  const plan = [g.sideDash(false, false), g.sideDash(false, true), g.sideDash(true, false), g.sideDash(true, true)].map((d) => JSON.stringify(d));
  assert.equal(new Set(plan).size, 4);
  assert.deepEqual(g.sideDash(false, false), []);
  const solid = g.edgePattern(false, false);
  assert.equal(solid, null);
  const edges = [g.edgePattern(false, true), g.edgePattern(true, false), g.edgePattern(true, true)].map((d) => JSON.stringify(d));
  assert.equal(new Set(edges).size, 3);
  // a dash-dot pattern: a dash, a gap, a dot, a gap, repeated; the last cut at the end
  const dd = g.dashes3d([0, 0, 0], [0.4, 0, 0], ...g.DASHDOT_3D);
  const lens = dd.map(([p, q]) => Math.round((q[0] - p[0]) * 1000));
  assert.deepEqual(lens, [100, 20, 100, 20]);
  assert.ok(Math.abs(dd[1][0][0] - 0.14) < 1e-9 && Math.abs(dd[2][0][0] - 0.2) < 1e-9);
  // drawn: a struck box with a partial axis has its partial end faces dash-dotted, the rest dotted
  const box = { id: 1, centre_m: [0, 0, 0.5], size_m: [1, 1, 1], yaw_deg: 0, color: [10, 20, 30] };
  const segs = (o) => lineArrays({ cameras: {} }, [], [o], { showStruck: true })[0].length / 6 - 3;
  const per = (pattern) => g.dashes3d([0, 0, 0], [1, 0, 0], ...pattern).length;
  assert.equal(segs({ ...box, state: 'struck' }), 12 * per(g.DOTTED_3D));
  assert.equal(segs({ ...box, state: 'struck', extent_seen: { x: 'partial' } }), 4 * per(g.DOTTED_3D) + 8 * per(g.DASHDOT_3D));
  assert.notEqual(segs({ ...box, state: 'struck', extent_seen: { x: 'partial' } }), segs({ ...box, state: 'struck' }));
  assert.match(legend3d({ struck: true }).map(([, t]) => t).join(' '), /dash-dotted/);
  // a version compared: its keyframes' pose_state told by shape
  const marks = ['fused', 'provisional', 'kept_at_prior'].map((s) => JSON.stringify(g.ghostMark(s)));
  assert.equal(new Set(marks).size, 3);
  assert.deepEqual(g.ghostMark('kept_at_prior'), { shape: 'square', size: 4 });
  assert.ok(g.ghostMark('provisional').size < g.ghostMark('fused').size);
  // the plan view draws every footprint side and every ghost keyframe through them
  const src = readFileSync(new URL('../../src/oh_my_slam/service/ui/js/plan.mjs', import.meta.url), 'utf8');
  assert.match(src, /g\.sideDash\(struck, partial\)/);
  assert.match(src, /g\.ghostMark\(f\.pose_state\)/);
});

test('the fit to the bounds holds every corner of the box in the view, at any aspect and direction', () => {
  const boxes = [[[0, 0, 0], [1, 1, 1]], [[-5, -5, 0], [5, 5, 0]], [[-12, 1, -1.2], [3, 4, 1.4]], [[0, 0, 0], [0.1, 0.1, 0.1]], [[-1, -20, 0], [1, 20, 3]]];
  for (const [lo, hi] of boxes) {
    for (const [w, h] of [[800, 600], [600, 900], [1600, 400], [400, 400]]) {
      for (const [yaw, pitch] of [[-60, 35], [-90, 89.9], [0, 0], [45, -30]]) {
        const o = fitOrbit(lo, hi, w / h, { yaw, pitch });
        const eye = orbitEye(o.target, o.yaw, o.pitch, o.distance);
        const vp = multiply(perspective(FOVY_DEG, w / h, Math.max(o.distance / 1000, 0.01), o.distance * 20 + 100), lookAt(eye, o.target, [0, 0, 1]));
        for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) {
          const p = project(vp, [x, y, z], w, h);
          assert.ok(p && p[0] >= 0 && p[0] <= w && p[1] >= 0 && p[1] <= h && p[2] > -1 && p[2] < 1,
            `${JSON.stringify([lo, hi])} ${w}x${h} yaw ${yaw} pitch ${pitch}: ${p}`);
        }
      }
    }
  }
  const o = fitOrbit([0, 0, 0], [2, 4, 1], 1);
  assert.deepEqual(o.target, [1, 2, 0.5]);
  assert.deepEqual([o.yaw, o.pitch], [-60, 35]);
  assert.ok(fitOrbit([0, 0, 0], [2, 4, 1], 0).distance === o.distance); // no aspect yet: square
  assert.ok(fitOrbit([0, 0, 0], [2, 4, 1], 0.5).distance > o.distance); // a narrow view: farther
});

test("an input's status, reason and detail are followed by the line of plain words", () => {
  assert.deepEqual(inputTableColumns(['name', 'status', 'reason', 'detail', 'inliers']), ['name', 'status', 'reason', 'detail', INPUT_LINE, 'inliers']);
  // a reason first seen after other fields is brought beside the status, the line after it
  assert.deepEqual(inputTableColumns(['name', 'status', 'T_map_cam', 'reason']), ['name', 'status', 'reason', INPUT_LINE, 'T_map_cam']);
  assert.deepEqual(inputTableColumns(['status', 'x']), ['status', INPUT_LINE, 'x']);
  assert.deepEqual(inputTableColumns([]), [INPUT_LINE]);
  withDom(() => {
    const inputs = [{ name: 'f1', status: 'registered', reason: null, detail: null, inliers: 120 },
      { name: 'f2', status: 'kept_at_prior', reason: 'too_close', detail: null, inliers: 0 }];
    const job = { schema: 'oms/2.20', job_id: 'j1', map: 'other', state: 'committed', inputs, quality: null };
    const app = { state: { map: 'm', shown: 2, view: 'jobs', job: 'j1' }, texts, has: () => true, jobs: { schema: 'oms/2.20', jobs: [], truncated: false },
      jobsAll: true, watched: new Map([['j1', job]]), jobErrors: new Map() };
    const view = new FakeElement('section');
    const side = new FakeElement('aside');
    renderJobs(app, view, side);
    const table = side.all('table').at(-1);
    const heads = table.all('th').map((t) => t.textContent);
    assert.deepEqual(heads, ['name', 'status', 'reason', 'detail', INPUT_LINE, 'inliers']);
    const row = table.all('tr')[2].all('td').map((t) => t.textContent);
    assert.equal(row[1], 'kept_at_prior');
    assert.equal(row[2], 'too_close');
    assert.equal(row[4], frameLine(texts, inputs[1]));
    assert.ok(row[4].endsWith(texts.contribution.too_close));
  });
});

test('what a frame contributes is never asserted beyond what its fields establish', () => {
  // a registered frame the quality report lists as excluded from content: withheld
  const q = { height_inconsistent: ['a'], floor_inconsistent: ['b'] };
  assert.equal(contribution({ name: 'a', status: 'registered' }, q), 'content_withheld');
  assert.equal(contribution({ name: 'b', status: 'provisional' }, q), 'content_withheld');
  assert.equal(contribution({ name: 'c', status: 'registered' }, q), 'registered');
  assert.equal(contribution({ name: 'a', status: 'kept_at_prior', reason: 'blur' }, q), 'kept_at_prior');
  assert.equal(frameLine(texts, { name: 'a', status: 'registered' }, q).endsWith(texts.contribution.content_withheld), true);
  // with no quality report yet, the registered text says what would withhold its content
  assert.match(texts.contribution.registered, /unless .*height_inconsistent.*floor_inconsistent/);
  // the too-close exception: both priors told, the older mapper's depth-only exception too
  const tc = texts.contribution.too_close;
  assert.match(tc, /metric prior/);
  assert.match(tc, /drifting prior/);
  assert.match(tc, /older mapper/);
  assert.match(tc, /does not say which prior/);
  assert.match(texts.contribution.content_withheld, /older mapper/);
});

test('shares are percentages with one decimal: a detection vote, a label score', () => {
  assert.equal(fmt.byName('share', 0.4567), '45.7 %');
  const o = { detection_votes: [{ label: 'cup', share: 0.6 }, { label: 'mug', share: 0.25 }], label_scores: [{ label: 'cup', score: 0.6 }] };
  const r = Object.fromEntries(rows(o, ['detection_votes', 'label_scores']).map((x) => [x.key, x.text]));
  assert.equal(r.detection_votes, '(label cup, share 60.0 %); (label mug, share 25.0 %)');
  assert.equal(r.label_scores, '(label cup, score 60.0 %)');
  assert.equal(fmt.nested('other', { score: 0.6 }), 'score 0.6'); // a score elsewhere stays as it is
  assert.equal(fmt.nested('label_scores', [{ label: 'x', score: null }]), '(label x, score —)');
});

test('the map picker and the version picker are computed from their bodies with no page element', () => {
  const maps = [{ name: 'Kitchen', updated_at: '2026-12-20T10:00:00Z' }, { name: 'hall', updated_at: '2026-12-21T10:00:00Z' }, { name: 'attic' }];
  assert.deepEqual(mapsShown(maps).map((m) => m.name), ['hall', 'Kitchen', 'attic']);
  assert.deepEqual(mapsShown(maps, ' KIT ').map((m) => m.name), ['Kitchen']);
  assert.deepEqual(mapsShown(null, 'x'), []);
  const now = Date.parse('2026-12-21T10:02:00Z');
  assert.match(mapLine({ name: 'hall', latest_version: 3, frames: 10, objects: 2, updated_at: '2026-12-21T10:00:00Z', active_jobs: 1, new_x: 5 }, now),
    /^hall — v3 · 10 keyframes · 2 objects · last commit .* \(2 min ago\) · 1 job\(s\) active · new_x 5$/);
  assert.equal(mapLine({ name: 'a' }), 'a — ');
  assert.equal(entryExtra({ name: 'a', latest_version: 1 }), null);
  const body = { versions: [{ version: 1, kind: 'update', created_at: '2026-12-21T10:00:00Z' }, { version: 2, kind: 'revert', created_at: '2026-12-21T10:01:00Z' }] };
  const opts = versionOptions(body, { latest: 2, now });
  assert.deepEqual(opts.map((o) => o.value), ['follow', '2', '1']);
  assert.equal(opts[0].text, 'follow latest (v2)');
  assert.match(opts[1].text, /^v2 · revert · /);
  assert.deepEqual(versionOptions(null, { follow: false, pinned: 7 }).map((o) => [o.value, o.text]), [['follow', 'follow latest'], ['7', 'v7']]);
  assert.deepEqual(versionOptions(body, { follow: false, pinned: 1 }).map((o) => o.value), ['follow', '2', '1']);
  assert.deepEqual(g.clipRange([[0, 0, -1.23], [5, 5, 2.41]]), { min: -1.3, max: 3 });
  // main.mjs and view3d.mjs draw these, they no longer compute them
  const main = readFileSync(new URL('../../src/oh_my_slam/service/ui/js/main.mjs', import.meta.url), 'utf8');
  assert.ok(!/\.sort\(/.test(main) && !/toLowerCase/.test(main));
  const view = readFileSync(new URL('../../src/oh_my_slam/service/ui/js/view3d.mjs', import.meta.url), 'utf8');
  assert.ok(!/Math\.floor\(b\[0\]\[2\]/.test(view) && /g\.clipRange\(b\)/.test(view));
});

test('the versions read in progress or failed is told beside the version picker and in the plan view', () => withDom((els) => {
  assert.equal(versionsNote(null), null);
  assert.equal(versionsNote({ state: 'ok', body: {} }), null);
  assert.deepEqual(versionsNote({ state: 'loading' }), { cls: 'loading', text: 'versions: loading…' });
  assert.deepEqual(versionsNote({ state: 'error', error: { code: 'internal', message: 'boom' } }), { cls: 'error', text: 'versions: internal: boom' });
  const app = new App();
  app.maps = [{ name: 'm', latest_version: 3 }];
  Object.assign(app.state, { map: 'm', shown: 3 });
  const key = app.key('versions', 3, '');
  app.results.set(key, { state: 'loading' });
  app.versionsAt = { map: 'm', version: 3 };
  app.renderPickers();
  assert.equal(els['version-note'].hidden, false);
  assert.equal(els['version-note'].className, 'loading');
  assert.equal(els['version-note'].textContent, 'versions: loading…');
  app.results.set(key, { state: 'error', error: { code: 'internal', message: 'no versions' } });
  app.renderPickers();
  assert.equal(els['version-note'].className, 'error');
  assert.equal(els['version-note'].textContent, 'versions: internal: no versions');
  app.results.set(key, { state: 'ok', body: { versions: [{ version: 3, kind: 'update' }] } });
  app.renderPickers();
  assert.equal(els['version-note'].hidden, true);
  assert.equal(els['version-note'].textContent, '');
  // the plan view's compare picker reads the same body; its state is in the view's notes
  const note = new FakeElement('div');
  const plan = { d: { versions: { state: 'error', error: { code: 'internal', message: 'no versions' } } }, app, overlays: { pose: false }, note,
    echo: new FakeElement('div'), renderMeasure() {}, renderCompare() {}, renderLegend() {} };
  PlanView.prototype.renderTexts.call(plan);
  assert.ok(note.textContent.includes('versions (compare): internal: no versions'));
  plan.d.versions = { state: 'loading' };
  PlanView.prototype.renderTexts.call(plan);
  assert.ok(note.textContent.includes('versions (compare): loading…'));
  const d = PlanView.prototype.data.call({ app, base: 'state' });
  assert.equal(d.versions, app.results.get(key));
  app.health = { capabilities: [] };
  assert.equal(PlanView.prototype.data.call({ app, base: 'state' }).versions, undefined);
  app.polls.sync(new Map());
}));

test("the plan view's sources show the raw bodies of the version compared; a keyframe's panel its job's", () => withDom(() => {
  const ok = (body, version) => ({ state: 'ok', body: { schema: 'oms/2.20', map: 'm', map_version: version, ...body }, version, stale: false });
  const cframes = ok({ frames: [{ name: 'g1' }] }, 2);
  const cobjects = ok({ objects: [], surfaces: [] }, 2);
  const frames = ok({ frames: [{ name: 'f1', added_version: 3 }] }, 3);
  const job = { schema: 'oms/2.20', job_id: 'j3', state: 'committed', inputs: [{ name: 'f1', status: 'registered', reason: null, detail: null, inliers: 7 }] };
  const app = {
    state: { map: 'm', shown: 3, view: 'plan', compare: 2, select: { kind: 'keyframe', id: 'f1' } }, texts, has: () => true,
    shown: (kind) => (kind === 'frames' ? frames : { state: 'none' }), want: () => ({ state: 'ok', body: { versions: [{ version: 3, job_id: 'j3' }] } }),
    versionsVersion: () => 3, jobOnce: () => job, frameImage: () => ({ state: 'none' }), planOptions: { gridParams: null },
    plan: { overlays: { struck: false }, d: { cframes, cobjects } }, staleText: () => null, summary: null, pose: null, select() {}, showJob() {},
  };
  const side = new FakeElement('aside');
  renderSide(app, side);
  const titles = side.all('summary').map((s) => s.textContent);
  assert.ok(titles.some((t) => t.startsWith('Keyframes compared (ghosts) · map_version 2')), titles.join(' | '));
  assert.ok(titles.some((t) => t.startsWith('Objects compared (ghosts) · map_version 2')));
  assert.ok(titles.includes('Raw body of job j3'));
  // the keyframe's input status: status, reason and detail, then the line, then the rest
  const text = side.textContent;
  const at = (s) => text.indexOf(s);
  assert.ok(at('statusregistered') >= 0 && at('statusregistered') < at(texts.contribution.registered));
  assert.ok(at(texts.contribution.registered) < at('inliers7'));
}));
