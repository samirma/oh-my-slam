// ui.md §14, the last camera: the job and the image chosen, each reason there is none, when it is
// stale and when it is uncertain, its panel, its marks beside the
// input image's in both views, its switch, and the requests it takes (§9).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as g from '../../src/oh_my_slam/service/ui/js/geom.mjs';
import { LAST, LastCamera, cameraLabel, cameraWords, lastInput, lastLine, lastLines, lastUpdate } from '../../src/oh_my_slam/service/ui/js/last_camera.mjs';
import { LastSwitch } from '../../src/oh_my_slam/service/ui/js/last_switch.mjs';
import { PollSet } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { LocatedImages } from '../../src/oh_my_slam/service/ui/js/located.mjs';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { renderSide } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { PALETTE, PlanView } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { MapReads } from '../../src/oh_my_slam/service/ui/js/reads.mjs';
import { drawLastCamera, legend3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';
import { lookAt, multiply, perspective } from '../../src/oh_my_slam/service/ui/js/mat.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url), 'utf8'));
const schema = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/api.schema.json', import.meta.url), 'utf8'));
const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
const MADE = AT(0);
const pose = (x) => [[1, 0, 0, x], [0, 0, 1, 2], [0, -1, 0, 1.5], [0, 0, 0, 1]]; // looks along +y, level
const lens = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 };

const entry = (id, n, more = {}) => ({ job_id: id, map: 'm', state: 'committed', updated_at: n === null ? null : AT(n), statuses: { registered: 2, rejected: 1 }, ...more });
const input = (name, status, x = 1, more = {}) => ({ name, status, reason: null, detail: null, T_map_cam: status === 'rejected' ? null : pose(x), sigma_pos_m: 0.02, sigma_rot_deg: 0.5, ...more });
const jobOf = (id, n, inputs) => ({ job_id: id, map: 'm', state: 'committed', updated_at: AT(n), inputs });
const list = (jobs, truncated = false) => ({ jobs, truncated });
function reads(n) {
  const r = new MapReads({});
  r.reset('m');
  r.saw('m', AT(n));
  return r;
}
// a last camera whose list and job were read
function chosen(inputs = [input('a.jpg', 'registered', 3)], n = 2) {
  const last = new LastCamera();
  last.onList(list([entry('j', n)]), MADE);
  last.onJob(jobOf('j', n, inputs));
  return last;
}

test('the update: the latest committed job that placed an image, of this map and not of a deleted one', () => {
  const id = (jobs, created = MADE) => (lastUpdate(jobs, created) || {}).job_id ?? null;
  assert.equal(id([entry('a', 1), entry('c', 3), entry('b', 2)]), 'c'); // whatever the order of the list
  // no pose of a job that did not commit, whatever its fields hold
  for (const state of ['rejected', 'failed', 'cancelled', 'queued', 'registering', 'fusing']) {
    assert.equal(id([entry('x', 5, { state }), entry('a', 1)]), 'a', state);
  }
  // the newest one placed nothing: the one before
  assert.equal(id([entry('none', 5, { statuses: { rejected: 3 } }), entry('zero', 4, { statuses: { registered: 0, rejected: 1 } }), entry('nul', 3, { statuses: null }), entry('a', 1)]), 'a');
  for (const status of ['registered', 'provisional', 'kept_at_prior']) assert.equal(id([entry('a', 1, { statuses: { [status]: 1 } })]), 'a', status);
  // of a deleted map of the name: before the map's created_at; its first commit is at it
  assert.equal(id([entry('old', 1)], AT(2)), null);
  assert.equal(id([entry('old', 1), entry('first', 2)], AT(2)), 'first');
  assert.equal(id([entry('a', 1)], null), 'a'); // created_at not known
  assert.equal(id([entry('a', null)]), null);
  assert.equal(id([]), null);
});

test('the image: the last input in request order that is not rejected and has a pose', () => {
  const name = (...inputs) => (lastInput({ inputs }) || {}).name ?? null;
  assert.equal(name(input('a', 'registered'), input('b', 'provisional')), 'b');
  assert.equal(name(input('b', 'registered'), input('a', 'registered'), input('c', 'rejected')), 'a');
  assert.equal(name(input('a', 'registered'), input('b', 'kept_at_prior')), 'b');
  assert.equal(name(input('a', 'registered'), input('b', 'registered', 1, { T_map_cam: null })), 'a');
  assert.equal(name(input('a', 'rejected')), null);
  assert.equal(lastInput({ inputs: null }), null);
  // the statuses are those of the schema, `rejected` the only one without a pose
  assert.deepEqual([...schema.$defs.InputStatus.properties.status.enum].sort(), ['kept_at_prior', 'provisional', 'registered', 'rejected']);
});

test('the pose drawn is that of the job, as of its updated_at, with its sigmas', () => {
  const mark = chosen([input('a.jpg', 'registered', 3), input('b.jpg', 'rejected')]).mark(reads(2));
  assert.deepEqual([mark.kind, mark.id, mark.name], [LAST, LAST, 'a.jpg']);
  assert.deepEqual(mark.pose, { T: pose(3), sigmaPos: 0.02, sigmaRot: 0.5, at: AT(2) });
  assert.deepEqual([mark.stale, mark.uncertain], [false, false]);
  assert.equal(chosen([input('a', 'provisional')]).mark(reads(2)).uncertain, false);
  assert.equal(chosen([input('a', 'kept_at_prior')]).mark(reads(2)).uncertain, true);
});

test('each reason there is none, the first that holds, and the line beside the switch', () => {
  const last = new LastCamera();
  const why = () => { assert.equal(last.mark(reads(9)), null); return last.none.key; }; // no camera, and why
  const line = () => lastLine(texts, last, last.mark(reads(9)));
  const down = Object.assign(new Error('no answer'), { code: 'unreachable' });
  assert.equal(why(), 'last_reading');
  last.listError = down;
  assert.equal(why(), 'last_unread');
  assert.match(line(), /unreachable: no answer/);
  last.onList(list([]), MADE);
  assert.equal(why(), 'last_none_recent');
  assert.match(line(), /No update was committed in the last 24 hours/);
  last.onList(list([entry('a', 1, { state: 'rejected', updated_at: null }), entry('b', 2, { state: 'queued', updated_at: null })]), MADE);
  assert.equal(why(), 'last_none_recent');
  last.onList(list([entry('old', 1)]), AT(3)); // only a deleted map's
  assert.equal(why(), 'last_none_recent');
  last.onList(list([entry('a', 1, { statuses: { rejected: 1 } })]), MADE);
  assert.equal(why(), 'last_none_placed');
  last.onList(list([entry('a', 1, { statuses: { rejected: 1 } })], true), MADE);
  assert.equal(why(), 'last_none_listed');
  assert.match(line(), /50 newest jobs/);
  // chosen, its job not read yet, then failed, then read
  last.onList(list([entry('a', 1)], true), MADE);
  assert.deepEqual([why(), last.wanted], ['last_reading', 'a']);
  last.jobError = down;
  assert.equal(why(), 'last_unread');
  last.onJob(jobOf('other', 1, [input('x', 'registered')])); // an answer for a job no longer chosen
  last.onJob({ ...jobOf('a', 1, null), state: 'fusing' }); // one sent before its commit
  assert.equal(why(), 'last_unread');
  last.onJob(jobOf('a', 1, [input('a.jpg', 'registered')]));
  assert.deepEqual([last.wanted, last.jobError], [null, null]);
  assert.equal(lastLine(texts, last, last.mark(reads(1)), Date.parse(AT(1)) + 180000), 'a.jpg, 3 min ago');
  assert.match(lastLine(texts, last, last.mark(reads(2))), /^a\.jpg, .* ago \(stale\)$/);
});

test('a newer update replaces the camera: the earlier one stays, stale, until the new job is read; one whose job left the list goes', () => {
  const last = chosen();
  assert.equal(last.mark(reads(3)).stale, true); // the map is newer than every job listed
  last.onList(list([entry('k', 3), entry('j', 2)]), MADE);
  const between = last.mark(reads(3));
  assert.deepEqual([last.wanted, between.name, between.stale], ['k', 'a.jpg', true]);
  last.onJob(jobOf('k', 3, [input('b.jpg', 'registered')]));
  assert.deepEqual([last.wanted, last.mark(reads(3)).name, last.mark(reads(3)).stale], [null, 'b.jpg', false]);
  // a later update that placed no image: the camera is still the last one, and current
  last.onList(list([entry('l', 4, { statuses: { rejected: 1 } }), entry('k', 3)]), MADE);
  assert.deepEqual([last.wanted, last.mark(reads(4)).stale], [null, false]);
  assert.equal(last.mark(reads(5)).stale, true);
  // a failed read of the list or the newer job keeps the one drawn
  last.listError = new Error('x');
  assert.equal(last.mark(reads(4)).name, 'b.jpg');
  // its job is no longer kept
  last.onList(list([entry('l', 4, { statuses: { rejected: 1 } })]), MADE);
  assert.deepEqual([last.mark(reads(4)), last.none.key], [null, 'last_none_placed']);
  // the same while an older job is chosen instead: that one is not drawn before it is read
  const other = chosen();
  other.onList(list([entry('i', 1)]), MADE);
  assert.deepEqual([other.mark(reads(2)), other.wanted, other.none.key], [null, 'i', 'last_reading']);
});

test('its panel tells what became of the image, the age, and what is stale', () => {
  const told = (last, n = 2) => lastLines(texts, last, last.mark(reads(n))).map((l) => l.text).join(' | ');
  assert.match(told(chosen()), /^Registered: .*The last image of the map's last update, of /);
  assert.doesNotMatch(told(chosen()), /Stale/);
  assert.match(told(chosen(), 3), /Stale: the map has changed since/);
  const kept = told(chosen([input('a', 'kept_at_prior', 1, { reason: 'no_overlap' })]));
  assert.ok(kept.startsWith("Kept at its prior: the images did not confirm the pose sent, because it shares too little with the map's images."), kept);
});

// -- in the page -----------------------------------------------------------------------------------

class FakeNode {
  constructor() { this.children = []; }
  append(...cs) { this.children.push(...cs); }
  replaceChildren(...cs) { this.children = cs; }
  get textContent() { return this.text ?? this.children.map((c) => c.textContent).join(''); }
  set textContent(v) { this.text = String(v); this.children = []; }
}
class FakeElement extends FakeNode {
  constructor(tag) { super(); Object.assign(this, { tag, attrs: {}, on: {}, className: '', style: {}, dataset: {}, value: '', hidden: false, disabled: false, clientWidth: 400, clientHeight: 400, drawn: [] }); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, fn) { this.on[k] = fn; }
  get options() { return this.children; }
  walk() { return [this, ...this.children.filter((c) => c instanceof FakeElement).flatMap((c) => c.walk())]; }
  key(k) { return this.walk().find((e) => e.attrs['data-key'] === k); }
  // a 2-D context that notes the texts drawn, and the dash and colour of each stroke
  getContext() {
    const at = { dash: [], strokeStyle: null };
    return new Proxy({}, { set: (_, k, v) => { at[k] = v; return true; }, get: (_, k) => (...a) => {
      if (k === 'clearRect' || k === 'fillRect') this.drawn = [];
      if (k === 'setLineDash') [at.dash] = a;
      if (k === 'stroke' || k === 'fill') this.drawn.push([k, k === 'stroke' ? at.strokeStyle : at.fillStyle, at.dash.join(' ')]);
      if (k === 'fillText') this.drawn.push(['text', a[0]]);
      return k === 'measureText' ? { width: a[0].length * 7 } : undefined;
    } });
  }
}
const GLOBALS = { Node: FakeNode, requestAnimationFrame: () => {}, ResizeObserver: class { observe() {} }, Path2D: class { moveTo() {} lineTo() {} closePath() {} arc() {} rect() {} }, window: { devicePixelRatio: 1 },
  document: { hidden: false, createElement: (tag) => new FakeElement(tag), createTextNode: (t) => Object.assign(new FakeNode(), { text: t }) } };
async function withDom(fn) {
  Object.assign(globalThis, GLOBALS);
  try { return await fn(); } finally { for (const k of Object.keys(GLOBALS)) delete globalThis[k]; }
}

function page() {
  const app = new App();
  Object.assign(app, { texts, maps: [{ name: 'm', created_at: MADE, updated_at: AT(2) }, { name: 'n', updated_at: AT(2) }], health: { capabilities: ['O3-jobs', 'O5', 'O6', 'O8'] } });
  app.madeAt.set('m', MADE);
  app.syncPollers = () => {};
  app.read = () => ({ state: 'none', body: null });
  app.selectMap('m');
  app.summary = { map: 'm', updated_at: AT(2), floor_z_m: 0.5, cameras: {}, bounds_m: { min: [0, 0, 0], max: [4, 4, 2] } };
  return app;
}
function shown(app, inputs = [input('a.jpg', 'registered', 1)], n = 2) {
  app.onJobs(list([entry('j', n)]), 'm');
  app.onJob(jobOf('j', n, inputs));
}
const locate = (app, x, name = 'mine.png') => app.showLocated(new LocatedImages({ map: 'm', images: [{ name, camera: lens }], body: { map: 'm', updated_at: AT(2), frames: [{ name, status: 'located', T_map_cam: pose(x), sigma_pos_m: 0.02, sigma_rot_deg: 0.5 }] } }));

test('its panel in the page: name, update, job link, pose with sigmas above the summary\'s floor; no other image\'s pose in the raw body', () => withDom(() => {
  const app = page();
  shown(app, [input('other.jpg', 'registered', 7.125), input('a.jpg', 'kept_at_prior', 8.375, { reason: 'no_overlap' })]);
  app.select(LAST, LAST);
  const side = new FakeElement('aside');
  renderSide(app, side);
  const text = side.textContent;
  for (const want of [`${texts.write.last_title}: a.jpg`, 'updated_at 2026-12-', 'Kept at its prior', 'job j', '8.38 m', '± 0.020 m', '1.00 m ± 0.020 m', '90.0° ± 0.5°']) assert.ok(text.includes(want), want);
  const raw = side.walk().find((e) => e.tag === 'details' && e.children[0].attrs['data-key'] === 'raw-last-job');
  raw.open = true;
  raw.on.toggle();
  assert.ok(raw.textContent.includes('8.375') && raw.textContent.includes('"other.jpg"') && !raw.textContent.includes('7.125'));
  assert.ok(side.textContent.includes(texts.write.job_other_poses_left_out));
  // the link opens the job
  side.key('last-job').on.click({ preventDefault() {} });
  assert.deepEqual([app.state.view, app.state.job], ['jobs', 'j']);
  // chosen while there is none: the reason
  app.state.view = 'plan';
  app.onJobs(list([]), 'm');
  renderSide(app, side);
  assert.ok(side.textContent.includes(texts.write.last_none_recent));
}));

test('both cameras at one place in the plan: each with its mark and legend entry; a click selects the input image\'s, whose label is kept but where the other is selected', () => withDom(() => {
  const app = page();
  shown(app);
  locate(app, 1);
  const plan = (app.plan = new PlanView(app));
  plan.update();
  assert.deepEqual(plan.cameras().map((c) => c.kind), [LAST, 'image']); // the last one under the other
  const strokes = () => plan.canvas.drawn.filter(([k]) => k === 'stroke').map(([, colour]) => colour);
  assert.ok(strokes().includes(PALETTE.last) && strokes().lastIndexOf(PALETTE.image) > strokes().lastIndexOf(PALETTE.last));
  const names = () => plan.canvas.drawn.filter(([k]) => k === 'text').map(([, t]) => t).filter((t) => /jpg|png/.test(t));
  assert.deepEqual(names(), ['mine.png']);
  assert.match(plan.legend.textContent, /last camera: that of the map's last update \(filled triangle\)/);
  assert.match(plan.legend.textContent, /input image: its camera \(filled diamond\)/);
  const [x, y] = plan.S(1, 2);
  assert.deepEqual(plan.pick(x, y), ['image', 'mine.png']);
  assert.deepEqual(plan.pick(x + 13, y), [LAST, LAST]); // beside the smaller mark, on the larger
  // the last camera selected by the line beside the switch: the selected one's label is drawn (§4)
  plan.root.key('plan-last-open').on.click({});
  assert.deepEqual(app.state.select, { kind: LAST, id: LAST });
  plan.update();
  assert.deepEqual(names(), ['a.jpg']);
  // the input image hidden or gone: the last camera is named and picked there
  app.clearLocated();
  plan.update();
  assert.deepEqual([names(), plan.pick(x, y)], [['a.jpg'], [LAST, LAST]]);
  // its diamond lies inside the triangle, at every heading
  for (const heading of [0, 37, 90, 200, null]) {
    const t = g.triangle(heading, 15);
    for (const [px, py] of [[7, 0], [0, 7], [-7, 0], [0, -7]]) {
      const side = t.map(([ax, ay], i) => { const [bx, by] = t[(i + 1) % 3]; return Math.sign((bx - ax) * (py - ay) - (by - ay) * (px - ax)); });
      assert.equal(new Set(side).size, 1, `${heading}: ${px}, ${py}`);
    }
  }
}));

test('stale, kept at its prior and both are three dashes, in the plan, in 3-D and in words', () => withDom(() => {
  const marks = [{ stale: false, uncertain: false }, { stale: true, uncertain: false }, { stale: false, uncertain: true }, { stale: true, uncertain: true }]
    .map((m) => ({ kind: LAST, id: LAST, name: 'a', pose: { T: pose(0) }, ...m }));
  for (const table of [g.CAMERA_DASH, g.CAMERA_DASH_3D]) assert.equal(new Set(marks.map((m) => JSON.stringify(g.cameraDash(m, table)))).size, 4);
  assert.deepEqual(marks.map(cameraLabel), ['a', 'a (stale)', 'a (not confirmed)', 'a (not confirmed, stale)']);
  assert.deepEqual(marks.map((m) => cameraWords(m).dash), [null, 'dashed', 'dotted', 'dash-dotted']);
  const app = page();
  shown(app, [input('a.jpg', 'kept_at_prior')]);
  const plan = (app.plan = new PlanView(app));
  plan.update();
  const strokes = () => plan.canvas.drawn.filter(([k, colour]) => k !== 'text' && colour === PALETTE.last).map(([k, , dash]) => [k, dash]);
  assert.deepEqual(strokes(), [['stroke', '2 2'], ['stroke', '2 2']]); // tick and mark
  assert.ok(plan.canvas.drawn.some(([k, colour]) => k === 'fill' && colour === PALETTE.last + g.PALE)); // pale
  assert.match(plan.legend.textContent, /pale dotted triangle: its pose not confirmed by the images/);
  app.reads.saw('m', AT(3));
  plan.update();
  assert.equal(strokes()[1][1], '6 2 2 2');
}));

test('in 3-D: the plan\'s triangle and a tick along its direction as seen, of one size at any distance; in the legend', () => {
  const mark = (kind, more = {}) => ({ kind, id: kind, name: 'a', pose: { T: pose(0) }, stale: false, uncertain: false, ...more });
  // seen from `eye` towards `to`, on a stage of 400 x 400: each stroke's colour, dash and points, and the fills
  const drawn = (camera, eye, to = [0, 2, 1.5], selected = false) => {
    const out = [];
    let path = [], dash = [];
    const ctx = { beginPath: () => { path = []; }, moveTo: (x, y) => path.push([x, y]), lineTo: (x, y) => path.push([x, y]), arc: (x, y, radius) => path.push([x, y, radius]), closePath() {},
      setLineDash: (d) => { dash = d; }, stroke() { out.push([this.strokeStyle, dash.join(' '), path]); }, fill() { out.push(['fill', this.fillStyle, path]); } };
    drawLastCamera(ctx, multiply(perspective(50, 1, 0.05, 100), lookAt(eye, to, [0, 0, 1])), 400, 400, camera, selected);
    return out.filter(([style]) => style !== PALETTE.bg);
  };
  const near = (a, b) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 0.6, `${a} ${b}`));
  for (const far of [2, 20]) { // it looks along +y: from +x that is to the right, from -x to the left
    for (const side of [1, -1]) {
      const [tick, triangle, fill, more] = drawn(mark(LAST), [side * far, 2, 1.5]);
      assert.deepEqual([tick[0], tick[1], triangle[0], fill[0], fill[1], more], [PALETTE.last, '', PALETTE.last, 'fill', PALETTE.last, undefined]);
      near(tick[2].flat(), [200 + side * 11, 200, 200 + side * 30, 200]);
      near(triangle[2][0], [200 + side * 11, 200]);
    }
  }
  // looking straight away from the eye: the triangle alone; behind the eye: nothing
  assert.equal(drawn(mark(LAST), [0, -5, 1.5]).length, 2);
  assert.deepEqual(drawn(mark(LAST), [5, 2, 1.5], [9, 2, 1.5]), []);
  // pale and dashed as in the plan; a ring when selected
  assert.deepEqual(drawn(mark(LAST, { uncertain: true }), [5, 2, 1.5]).map(([colour, dash]) => [colour, dash]), [[PALETTE.last, '2 2'], [PALETTE.last, '2 2'], ['fill', PALETTE.last + g.PALE]]);
  assert.deepEqual(drawn(mark(LAST), [5, 2, 1.5], undefined, true).at(-1).slice(0, 2), [PALETTE.select, '']);
  const legend = legend3d({ cameras: [mark(LAST), mark('image', { camera: lens })] }).map(([, t]) => t).join(' | ');
  assert.match(legend, /a camera name that would overlap another is left out/);
  assert.doesNotMatch(legend3d({ cameras: [mark(LAST)] }).map(([, t]) => t).join(' | '), /left out/);
  assert.match(legend, /last camera: .*a triangle and a tick along its viewing direction.* \| input image: .*frustum 0\.25 m deep/);
});

test('the switch is one for both views: off, no mark, legend entry, panel or selection; the line beside it says why there is none', () => withDom(() => {
  const app = page();
  const [a, b] = [new LastSwitch(app, 'plan'), new LastSwitch(app, '3d')];
  const update = () => { a.update(); b.update(); return [a, b].map((s) => [s.input.checked, s.input.disabled, s.open.hidden, s.open.textContent + s.why.textContent]); };
  assert.deepEqual(update()[0], [true, false, true, texts.write.last_reading]);
  assert.deepEqual(update()[0], update()[1]);
  // a map whose first job has not committed is not in the map list, and its jobs are not read
  const { maps } = app;
  app.maps = maps.slice(1);
  assert.deepEqual(update().map((s) => s[3]), [texts.write.last_none_yet, texts.write.last_none_yet]);
  app.maps = maps;
  shown(app);
  assert.match(update()[1][3], /^a\.jpg, .* ago$/);
  assert.deepEqual(update()[1].slice(0, 3), [true, false, false]);
  b.open.on.click({});
  assert.equal(app.state.select.kind, LAST);
  assert.equal(app.fragment, '#map=m&view=plan'); // neither the camera nor its selection is in the link
  a.input.on.change({ target: { checked: false } });
  assert.deepEqual(update(), [[false, false, true, ''], [false, false, true, '']]);
  assert.deepEqual([app.lastCamera, app.cameras(true), app.state.select, app.fragment], [null, [], null, '#map=m&view=plan&last_camera=off']);
  app.selectMap('n'); // for every map
  assert.equal(app.last.on, false);
  app.selectMap('m');
  b.input.on.change({ target: { checked: true } });
  shown(app);
  assert.equal(app.lastCamera.name, 'a.jpg');
  // without the jobs of api.md: disabled, with the reason
  app.health = { capabilities: ['O5'] };
  assert.deepEqual(update()[0].slice(0, 3), [true, true, true]);
  assert.match(update()[0][3], /O3 or O3-jobs/);
  assert.equal(app.lastCamera, null);
}));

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
      for (let i = 0; i < 6; i++) await new Promise((r) => { setImmediate(r); });
    }
    this.t = end;
  }
}

// a page whose polls run against `answers` (path -> body, or an Error)
function polled(answers) {
  const app = page();
  delete app.syncPollers;
  const clock = new Clock();
  const sent = [];
  app.polls = new PollSet({ clock, hidden: () => false });
  app.loader.light = (path) => {
    sent.push([path, clock.now()]);
    const got = answers[path];
    return got === undefined ? new Promise(() => {}) : got instanceof Error ? Promise.reject(got) : Promise.resolve(got);
  };
  const of = (path) => sent.filter(([p]) => p === path).map(([, t]) => t);
  return { app, clock, sent, of };
}
const LIST = '/api/jobs?map=m&limit=50';

test('its requests: one job list polled at a time and each job read once; none while the switch is off', () => withDom(async () => {
  const answers = { [LIST]: list([entry('j', 2)]), '/api/jobs/j': jobOf('j', 2, [input('a.jpg', 'registered')]), '/api/jobs?limit=50': list([entry('j', 2)]) };
  const { app, clock, sent, of } = polled(answers);
  const jobs = () => sent.filter(([p]) => p.startsWith('/api/jobs')).length;
  app.last.on = false;
  app.syncPollers();
  await clock.advance(6000);
  assert.equal(jobs(), 0);
  app.switchLast(true);
  await clock.advance(20000);
  assert.equal(app.lastCamera.name, 'a.jpg');
  assert.equal(of('/api/jobs/j').length, 1);
  assert.ok(of(LIST).slice(1).every((t, i) => t - of(LIST)[i] >= 2000));
  assert.ok(sent.every(([p]) => !p.includes('wait_s')));
  // a commit of another client: the camera moves on by itself, its job read once
  answers[LIST] = list([entry('k', 3), entry('j', 2)]);
  answers['/api/jobs/k'] = jobOf('k', 3, [input('b.jpg', 'registered', 4)]);
  await clock.advance(10000);
  assert.deepEqual([app.lastCamera.name, app.lastCamera.stale, app.reads.current], ['b.jpg', false, AT(3)]);
  assert.deepEqual([of('/api/jobs/j').length, of('/api/jobs/k').length], [1, 1]);
  // 3-D draws the same camera with no other read; a view without it asks for no list
  app.setView('3d');
  await clock.advance(6000);
  assert.equal(of('/api/jobs/k').length, 1);
  app.setView('service');
  const n = jobs();
  await clock.advance(6000);
  assert.equal(jobs(), n);
  // a dialog's list takes its place
  app.setView('plan');
  app.modal = { refresh() {} };
  app.syncPollers();
  const before = of(LIST).length;
  await clock.advance(6000);
  assert.ok(of(LIST).length === before && of('/api/jobs?limit=50').length > 0);
  app.modal = null;
  app.switchLast(false);
  const m = jobs();
  await clock.advance(6000);
  assert.deepEqual([jobs(), app.lastCamera], [m, null]);
  app.polls.sync(new Map());
}));

test('a failed read of its job is told and sent again at the periods of a failed poll; a body read already is not asked again', () => withDom(async () => {
  const answers = { [LIST]: list([entry('j', 2)]), '/api/jobs/j': Object.assign(new Error('boom'), { code: 'internal' }) };
  const { app, clock, of } = polled(answers);
  app.syncPollers();
  await clock.advance(29000);
  assert.deepEqual(of('/api/jobs/j').slice(1).map((t, i) => t - of('/api/jobs/j')[i]), [4000, 8000, 16000]);
  assert.match(lastLine(texts, app.last, app.lastCamera), /could not be read\. internal: boom/);
  answers['/api/jobs/j'] = jobOf('j', 2, [input('a.jpg', 'registered')]);
  await clock.advance(31000);
  assert.equal(app.lastCamera.name, 'a.jpg');
  // this page's own update: its job was watched to its end
  const k = jobOf('k', 3, [input('b.jpg', 'registered')]);
  app.watched.set('k', k);
  answers[LIST] = list([entry('k', 3), entry('j', 2)]);
  await clock.advance(4000);
  assert.deepEqual([app.lastCamera.name, of('/api/jobs/k').length], ['b.jpg', 0]);
  app.polls.sync(new Map());
}));

test('the located image added to the map: its job is the last update, and both cameras are at one place', () => withDom(() => {
  const app = page();
  shown(app, [input('before.jpg', 'registered', 9)], 1);
  const job = { job_id: 'k', map: 'm', state: 'queued', inputs: null };
  app.showLocated(new LocatedImages({ map: 'm', images: [{ name: 'mine.png', camera: lens }], body: { map: 'm', updated_at: AT(2), frames: [{ name: 'mine.png', status: 'located', T_map_cam: pose(1) }], job } }));
  const done = jobOf('k', 3, [input('mine.png', 'registered', 1.5)]);
  app.watched.set('k', done);
  app.onJob(done);
  assert.deepEqual([app.cameras(true).map((c) => [c.kind, c.pose.T[0][3], c.stale])], [[[LAST, 9, true], ['image', 1.5, false]]]);
  app.onJobs(list([entry('k', 3), entry('j', 1)]), 'm');
  assert.deepEqual(app.cameras(true).map((c) => [c.kind, c.name, c.pose.T[0][3], c.stale]), [[LAST, 'mine.png', 1.5, false], ['image', 'mine.png', 1.5, false]]);
}));
