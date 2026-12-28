// ui.md §14, the last cameras: the job chosen, the image drawn of each camera, each reason there is
// none, when they are stale and one uncertain, the lens of each, the names written, their panel, their frustums
// beside the input image's in both views, their switch, and the requests they take (§9).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as g from '../../src/oh_my_slam/service/ui/js/geom.mjs';
import { LAST, LastCameras, NONE_CHOSEN, cameraLabel, cameraRank, cameraWords, lastLine, lastLines, lastPartLines, lastUpdate, lensOf } from '../../src/oh_my_slam/service/ui/js/last_camera.mjs';
import { LastSwitch } from '../../src/oh_my_slam/service/ui/js/last_switch.mjs';
import { PollSet } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { LocatedImages } from '../../src/oh_my_slam/service/ui/js/located.mjs';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { renderSide } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { PALETTE, PlanView } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { MapReads } from '../../src/oh_my_slam/service/ui/js/reads.mjs';
import { legend3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url), 'utf8'));
const schema = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/api.schema.json', import.meta.url), 'utf8'));
const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
const MADE = AT(0);
const pose = (x) => [[1, 0, 0, x], [0, 0, 1, 2], [0, -1, 0, 1.5], [0, 0, 0, 1]]; // looks along +y, level
const lens = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 };

const entry = (id, n, more = {}) => ({ job_id: id, map: 'm', state: 'committed', updated_at: n === null ? null : AT(n), statuses: { registered: 2, rejected: 1 }, ...more });
const input = (name, status, x = 1, more = {}) => ({ name, status, reason: null, detail: null, T_map_cam: status === 'rejected' ? null : pose(x), sigma_pos_m: 0.02, sigma_rot_deg: 0.5, ...more });
const by = (camera_id, more = {}) => ({ camera_id, ...more }); // the camera that took it
const jobOf = (id, n, inputs) => ({ job_id: id, map: 'm', state: 'committed', updated_at: AT(n), inputs });
const list = (jobs, truncated = false) => ({ jobs, truncated });
function reads(n) {
  const r = new MapReads({});
  r.reset('m');
  r.saw('m', AT(n));
  return r;
}
// the last cameras once their list and job were read
function chosen(inputs = [input('a.jpg', 'registered', 3)], n = 2) {
  const last = new LastCameras();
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

test('one camera for each camera of the update, at the last of its images that is not rejected and has a pose', () => {
  const names = (...inputs) => chosen(inputs).marks(reads(2)).map((m) => m.name);
  const of = (camera, names_, status = 'registered') => names_.map((n, i) => input(n, status, i, by(camera)));
  // one camera, whatever the names; several, their images alternating or one after the other
  assert.deepEqual(names(...of('head', ['f', 'b', 'd', 'a', 'e', 'c'])), ['c']);
  const [h, l, r] = [of('head', ['h0', 'h1', 'h2']), of('left', ['l0', 'l1', 'l2']), of('right', ['r0'])];
  assert.deepEqual(names(h[0], l[0], h[1], l[1], r[0], h[2], l[2]), ['h2', 'l2', 'r0']);
  assert.deepEqual(names(...h, ...l), ['h2', 'l2']);
  // the newest of a camera rejected, once or twice: the one before; all of them: none
  const bad = (camera, ...ns) => of(camera, ns, 'rejected');
  assert.deepEqual(names(h[0], l[0], h[1], l[1], ...bad('head', 'x')), ['h1', 'l1']);
  assert.deepEqual(names(h[0], l[0], ...bad('head', 'x', 'y'), l[1]), ['h0', 'l1']);
  assert.deepEqual(names(...bad('head', 'x', 'y'), l[0]), ['l0']);
  assert.deepEqual(names(...bad('head', 'x')), []);
  // `rejected` alone is not placed; a body without the pose is not drawn
  for (const status of ['provisional', 'kept_at_prior']) assert.deepEqual(names(h[0], ...of('head', ['p'], status)), ['p'], status);
  assert.deepEqual(names(h[0], input('b', 'registered', 1, by('head', { T_map_cam: null }))), ['h0']);
  // a job before oms/3.2 names no camera: one for all its images
  assert.deepEqual(names(input('a', 'registered'), input('b', 'registered'), input('c', 'rejected')), ['b']);
  assert.deepEqual(chosen(null).marks(reads(2)), []);
  // a rejected image may have the name of another (`duplicate`): each has an id of its own
  const last = chosen([input('a', 'registered', 1, by('head')), input('a', 'rejected', 0, by('head', { reason: 'duplicate' })), input('b', 'registered', 2, by('arm'))]);
  assert.equal(new Set(last.items.map((i) => i.id)).size, 3);
  assert.deepEqual(last.marks(reads(2)).map((m) => [m.id, m.pose.T[0][3]]), [[last.items[0].id, 1], [last.items[2].id, 2]]);
  assert.equal(last.item(last.items[1].id).input.status, 'rejected');
  // the statuses are those of the schema, `rejected` the only one without a pose
  assert.deepEqual([...schema.$defs.InputStatus.properties.status.enum].sort(), ['kept_at_prior', 'provisional', 'registered', 'rejected']);
});

test('the pose drawn is that of the job, as of its updated_at, with its sigmas', () => {
  const [mark, ...more] = chosen([input('a.jpg', 'registered', 3), input('b.jpg', 'rejected')]).marks(reads(2));
  assert.deepEqual([mark.kind, mark.name, mark.alone, more], [LAST, 'a.jpg', true, []]);
  assert.deepEqual(mark.pose, { T: pose(3), sigmaPos: 0.02, sigmaRot: 0.5, at: AT(2) });
  assert.deepEqual([mark.stale, mark.uncertain], [false, false]);
  const of = (...statuses) => chosen(statuses.map((s, i) => input(`${i}`, s, 1, by(`${i}`)))).marks(reads(2)).map((m) => [m.uncertain, m.alone]);
  assert.deepEqual(of('provisional', 'kept_at_prior'), [[false, false], [true, false]]);
});

test('the lens: the camera the input names, else the only one of the map, else a nominal one, told (§15)', () => {
  const arm = { ...lens, fx: 250 };
  assert.equal(lensOf({ camera_id: 'arm' }, { head: lens, arm }), arm);
  assert.equal(lensOf({ camera_id: 'arm' }, { arm }), arm);
  assert.equal(lensOf({}, { arm }), arm); // a job before oms/3.2, a map of one camera
  assert.equal(lensOf({}, { head: lens, arm }), null); // of several: not known
  assert.equal(lensOf({ camera_id: 'gone' }, { head: lens }), null); // named, not the only one instead
  assert.equal(lensOf({ camera_id: 'toString' }, { head: lens }), null);
  for (const none of [null, undefined, {}]) assert.equal(lensOf({}, none), null);
  assert.equal(lensOf({ camera_id: 'arm' }, { arm: { fx: 1 } }), null); // fields a later minor removed
  const three = chosen([input('a', 'registered', 1, by('head')), input('b', 'registered', 1, by('arm')), input('c0', 'registered', 1, by('gone')), input('c', 'registered', 1, by('gone'))]);
  const marks = (cameras) => three.marks(reads(2), cameras);
  assert.deepEqual(marks({ head: lens, arm }).map((m) => [m.camera.fx, m.lensKnown]), [[500, true], [250, true], [g.NOMINAL_LENS.fx, false]]);
  assert.equal(g.NOMINAL_LENS.width / g.NOMINAL_LENS.height, 4 / 3);
  assert.ok(Math.abs(2 * Math.atan(g.NOMINAL_LENS.width / 2 / g.NOMINAL_LENS.fx) * 180 / Math.PI - 60) < 1e-9);
  const [known, , not] = marks({ head: lens, arm });
  assert.match(cameraWords(not), /lens is not known/);
  assert.doesNotMatch(cameraWords(known), /lens/);
  const part = (i) => lastPartLines(texts, three, three.items[i], marks({ head: lens, arm })).map((l) => l.text).join(' | ');
  for (const i of [2, 3]) assert.match(part(i), /lens of this camera is not known/); // drawn or not
  assert.doesNotMatch(part(0), /lens/);
});

test('the names written: one camera alone has its own; of several, the selected one and the one under the pointer', () => {
  const [alone] = chosen().marks(reads(2));
  assert.ok(cameraRank(alone) > 0);
  const [one] = chosen([input('a', 'registered', 1, by('head')), input('b', 'registered', 1, by('head'))]).marks(reads(2));
  assert.deepEqual([one.name, cameraRank(one)], ['b', cameraRank(alone)]); // of the camera, not of the images
  const [a, b] = chosen([input('a', 'registered', 1, by('head')), input('b', 'registered', 1, by('arm'))]).marks(reads(2));
  const at = ({ kind, id }) => ({ kind, id });
  assert.deepEqual([cameraRank(a, null, null), cameraRank(a, at(b)), cameraRank(a, at(a), null), cameraRank(a, null, at(a))], [null, null, 0, 0]);
  const image = { kind: 'image', id: 'a' };
  assert.ok(cameraRank(image) < cameraRank(alone) && cameraRank(image, at(a)) > 0); // before a last one's
});

test('each reason there is none, the first that holds, and the line beside the switch', () => {
  const last = new LastCameras();
  const why = () => { assert.deepEqual(last.marks(reads(9)), []); return last.none.key; }; // no camera, and why
  const line = () => lastLine(texts, last, last.marks(reads(9)));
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
  // how many cameras, how many images when they are more, and the update's age
  const told = (...inputs) => { const l = chosen(inputs, 1); return lastLine(texts, l, l.marks(reads(1)), Date.parse(AT(1)) + 180000); };
  assert.equal(told(input('a.jpg', 'registered')), '1 camera, 3 min ago');
  assert.equal(told(input('a', 'registered', 1, by('head')), input('b', 'kept_at_prior', 1, by('arm'))), '2 cameras, 3 min ago');
  assert.equal(told(...'abcdefghijkl'.split('').map((n, i) => input(n, 'registered', i, by(i % 2 ? 'arm' : 'head')))), '2 cameras, 12 images, 3 min ago');
  assert.equal(told(...'abcdef'.split('').map((n) => input(n, 'registered'))), '1 camera, 6 images, 3 min ago');
  assert.equal(told(input('a', 'registered', 1, by('head')), input('b', 'rejected', 1, by('arm'))), '1 camera, 2 images, 3 min ago');
  assert.match(lastLine(texts, last, last.marks(reads(2))), /^1 camera, .* ago \(stale\)$/);
});

test('a newer update replaces all the cameras at once: the earlier ones stay, stale, until the new job is read; those whose job left the list go', () => {
  const last = chosen([input('a.jpg', 'registered', 3, by('head')), input('b.jpg', 'registered', 4, by('arm'))]);
  const told = (n) => last.marks(reads(n)).map((m) => [m.name, m.stale]);
  assert.deepEqual(told(3), [['a.jpg', true], ['b.jpg', true]]); // the map is newer than every job listed
  const before = last.items[0].id;
  last.onList(list([entry('k', 3), entry('j', 2)]), MADE);
  assert.deepEqual([last.wanted, told(3)], ['k', [['a.jpg', true], ['b.jpg', true]]]);
  last.onJob(jobOf('k', 3, [input('c.jpg', 'registered', 1, by('head')), input('d.jpg', 'rejected', 1, by('head')), input('e.jpg', 'registered', 1, by('arm'))]));
  assert.deepEqual([last.wanted, told(3)], [null, [['c.jpg', false], ['e.jpg', false]]]);
  assert.equal(last.item(before), null); // the image chosen of the earlier one is none of these
  // a later update that placed no image: the cameras are still the last ones, and current
  last.onList(list([entry('l', 4, { statuses: { rejected: 1 } }), entry('k', 3)]), MADE);
  assert.deepEqual([last.wanted, told(4)[0]], [null, ['c.jpg', false]]);
  assert.equal(told(5)[0][1], true);
  // a failed read of the list or the newer job keeps those drawn
  last.listError = new Error('x');
  assert.equal(told(4)[0][0], 'c.jpg');
  // their job is no longer kept
  last.onList(list([entry('l', 4, { statuses: { rejected: 1 } })]), MADE);
  assert.deepEqual([told(4), last.none.key], [[], 'last_none_placed']);
  // the same while an older job is chosen instead: that one is not drawn before it is read
  const other = chosen();
  other.onList(list([entry('i', 1)]), MADE);
  assert.deepEqual([other.marks(reads(2)), other.wanted, other.none.key], [[], 'i', 'last_reading']);
});

test('the panel tells the age, what is stale, and what became of an image', () => {
  const told = (last, n = 2) => lastLines(texts, last, last.marks(reads(n))).map((l) => l.text).join(' | ');
  assert.match(told(chosen()), /^The images of the map's last update, of .* ago\)\. Each of its cameras is drawn at its newest placed image; one whose images were all rejected is not drawn\.$/);
  assert.doesNotMatch(told(chosen()), /Stale/);
  assert.match(told(chosen(), 3), /Stale: the map has changed since/);
  const parts = (...inputs) => { const l = chosen(inputs); return l.items.map((i) => lastPartLines(texts, l, i, l.marks(reads(2), { head: lens, arm: lens })).map((x) => x.text).join(' | ')); };
  const part = (...of) => parts(input('a', ...of))[0];
  assert.match(part('registered'), /^Registered: /);
  const kept = part('kept_at_prior', 1, { reason: 'no_overlap' });
  assert.ok(kept.startsWith("Kept at its prior: the images did not confirm the pose sent, because it shares too little with the map's images."), kept);
  // the image its camera is drawn at, when it is not the last one sent of that camera
  const newer = (name) => new RegExp(`This image is not drawn: ${name}, a newer image of its camera, is\\.`);
  const rejected = /Newer images of this camera were rejected: it is drawn at this one/;
  const [h0, a0, h1, h2, a1] = parts(input('h0', 'registered', 1, by('head')), input('a0', 'registered', 1, by('arm')), input('h1', 'registered', 1, by('head')),
    input('h2', 'rejected', 1, by('head', { reason: 'blur' })), input('a1', 'registered', 1, by('arm')));
  assert.match(h0, newer('h1'));
  assert.match(a0, newer('a1'));
  assert.match(h1, rejected);
  assert.match(h2, /^Rejected: /);
  for (const [text, not] of [[h0, rejected], [h1, /not drawn/], [h2, /not drawn|Newer/], [a1, /not drawn|Newer/]]) assert.doesNotMatch(text, not);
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
  constructor(tag) { super(); Object.assign(this, { tag, attrs: {}, on: {}, className: '', style: {}, dataset: {}, value: '', hidden: false, disabled: false, clientWidth: 400, clientHeight: 400, drawn: [], paths: [] }); }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, fn) { this.on[k] = fn; }
  get options() { return this.children; }
  walk() { return [this, ...this.children.filter((c) => c instanceof FakeElement).flatMap((c) => c.walk())]; }
  key(k) { return this.walk().find((e) => e.attrs['data-key'] === k); }
  // a 2-D context that notes the texts drawn, the dash and colour of each stroke, and the paths
  getContext() {
    const at = { dash: [], strokeStyle: null };
    return new Proxy({}, { set: (_, k, v) => { at[k] = v; return true; }, get: (_, k) => (...a) => {
      if (k === 'clearRect' || k === 'fillRect') { this.drawn = []; this.paths = []; }
      if (k === 'setLineDash') [at.dash] = a;
      if (k === 'stroke' || k === 'fill') this.drawn.push([k, k === 'stroke' ? at.strokeStyle : at.fillStyle, at.dash.join(' ')]);
      if (k === 'stroke' && a[0]) this.paths.push([at.strokeStyle, a[0].points]);
      if (k === 'fillText') this.drawn.push(['text', a[0]]);
      return k === 'measureText' ? { width: a[0].length * 7 } : undefined;
    } });
  }
}
const GLOBALS = { Node: FakeNode, requestAnimationFrame: () => {}, ResizeObserver: class { observe() {} }, Path2D: class { constructor() { this.points = []; } moveTo(...p) { this.points.push(p); } lineTo(...p) { this.points.push(p); } closePath() {} arc() {} rect() {} }, window: { devicePixelRatio: 1 },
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
  app.summary = { map: 'm', updated_at: AT(2), floor_z_m: 0.5, cameras: { head: lens }, bounds_m: { min: [0, 0, 0], max: [4, 4, 2] } };
  return app;
}
function shown(app, inputs = [input('a.jpg', 'registered', 1)], n = 2) {
  app.onJobs(list([entry('j', n)]), 'm');
  app.onJob(jobOf('j', n, inputs));
}
const locate = (app, x, name = 'mine.png') => app.showLocated(new LocatedImages({ map: 'm', images: [{ name, camera: lens }], body: { map: 'm', updated_at: AT(2), frames: [{ name, status: 'located', T_map_cam: pose(x), sigma_pos_m: 0.02, sigma_rot_deg: 0.5 }] } }));

const panelOf = (app) => { const side = new FakeElement('aside'); renderSide(app, side); return side; };

test('the panel: every image in request order with its status, the drawn ones told; the part of the one chosen, one that is not drawn with its pose and no frustum, a rejected one without a pose; every pose of the update in the raw body', () => withDom(() => {
  const app = page();
  app.summary.cameras.arm = lens;
  shown(app, [input('other.jpg', 'registered', 7.125, by('head')), input('bad.jpg', 'rejected', 0, by('head', { reason: 'blur' })), input('a.jpg', 'kept_at_prior', 8.375, by('head', { reason: 'no_overlap' })), input('arm.jpg', 'registered', 2, by('arm'))]);
  app.openLast(); // the line beside the switch
  assert.deepEqual(app.state.select, { kind: LAST, id: NONE_CHOSEN });
  let side = panelOf(app);
  const rows = () => side.walk().filter((e) => String(e.attrs['data-key']).startsWith('item-last-'));
  assert.deepEqual(rows().map((e) => e.textContent), ['other.jpg · registered', 'bad.jpg · rejected, because the image is blurred.', 'a.jpg · kept_at_prior · drawn', 'arm.jpg · registered · drawn']);
  for (const want of [texts.write.last_title, 'updated_at 2026-12-', 'job j']) assert.ok(side.textContent.includes(want), want);
  assert.doesNotMatch(side.textContent, /position x, y, z/); // no part before one is chosen
  rows()[2].on.click({});
  side = panelOf(app);
  assert.equal(app.state.select.id, app.lastCameras[0].id); // its frustum is the one selected
  for (const want of ['Kept at its prior', '8.38 m', '± 0.020 m', '1.00 m ± 0.020 m', '90.0° ± 0.5°']) assert.ok(side.textContent.includes(want), want);
  assert.equal(rows()[2].attrs['aria-pressed'], 'true');
  const raw = side.walk().find((e) => e.tag === 'details' && e.children[0].attrs['data-key'] === 'raw-last-job');
  raw.open = true;
  raw.on.toggle();
  assert.ok(raw.textContent.includes('8.375') && raw.textContent.includes('7.125'));
  assert.ok(!side.textContent.includes('leaves out T_map_cam'));
  // one that is not drawn: its pose, the newer image that is, and no frustum selected or added
  const drawn = app.lastCameras.map((c) => c.id);
  rows()[0].on.click({});
  side = panelOf(app);
  for (const want of ['This image is not drawn: a.jpg, a newer image of its camera, is.', 'position x, y, z', '7.13 m']) assert.ok(side.textContent.includes(want), want);
  assert.equal(rows()[0].attrs['aria-pressed'], 'true');
  assert.deepEqual(app.lastCameras.map((c) => c.id), drawn);
  assert.ok(!drawn.includes(app.state.select.id));
  rows()[1].on.click({});
  side = panelOf(app);
  assert.match(side.textContent, /Rejected: .*because the image is blurred/);
  assert.doesNotMatch(side.textContent, /position x, y, z/);
  assert.ok(!app.lastCameras.some((c) => c.id === app.state.select.id));
  rows()[1].on.click({}); // chosen again: the panel stays, none chosen
  assert.deepEqual(app.state.select, { kind: LAST, id: NONE_CHOSEN });
  // a newer update: the open panel moves on to it, no image chosen
  app.select(LAST, app.lastCameras[0].id);
  app.onJobs(list([entry('k', 3), entry('j', 2)]), 'm');
  app.onJob(jobOf('k', 3, [input('new1.jpg', 'registered', 1, by('head')), input('new2.jpg', 'registered', 1, by('arm'))]));
  side = panelOf(app);
  assert.deepEqual(rows().map((e) => [e.textContent, e.attrs['aria-pressed']]), [['new1.jpg · registered · drawn', 'false'], ['new2.jpg · registered · drawn', 'false']]);
  assert.doesNotMatch(side.textContent, /position x, y, z/);
  // one of an image alone: its part is open, and its frustum the selected one
  app.select(LAST, app.lastCameras[1].id);
  app.onJobs(list([entry('l', 4), entry('k', 3)]), 'm');
  app.onJob(jobOf('l', 4, [input('new3.jpg', 'registered', 6.125, by('head'))]));
  assert.deepEqual(app.state.select, { kind: LAST, id: app.lastCameras[0].id });
  assert.match(panelOf(app).textContent, /new3\.jpg.*6\.13 m/);
  app.onJob(jobOf('l', 4, [input('new3.jpg', 'registered', 6.125, by('head'))])); // read again: nothing moves
  assert.equal(app.state.select.id, app.lastCameras[0].id);
  // another selection is left alone
  app.select('object', '1');
  app.onJobs(list([entry('k', 5)]), 'm');
  app.onJob(jobOf('k', 5, [input('new1.jpg', 'registered', 1, by('head'))]));
  assert.deepEqual(app.state.select, { kind: 'object', id: '1' });
  app.openLast();
  side = panelOf(app);
  // the link opens the job
  side.key('last-job').on.click({ preventDefault() {} });
  assert.deepEqual([app.state.view, app.state.job], ['jobs', 'k']);
  // open while there is none any more: the reason
  app.state.view = 'plan';
  app.onJobs(list([]), 'm');
  assert.ok(panelOf(app).textContent.includes(texts.write.last_none_recent));
}));

test('a camera new to the map: its job waits for the summary that has its lens, the cameras before kept, stale; not for one that cannot be read', () => withDom(() => {
  const app = page();
  shown(app, [input('a.jpg', 'registered', 1, { camera_id: 'head' })]);
  const told = () => app.lastCameras.map((c) => [c.name, c.stale, c.lensKnown, c.camera.fx]);
  const jobs = [entry('j', 2)];
  const newer = (id, n, camera) => {
    jobs.unshift(entry(id, n));
    app.onJobs(list(jobs), 'm');
    const job = jobOf(id, n, [input(`${id}.jpg`, 'registered', 2, { camera_id: camera }), input('no.jpg', 'rejected', 0, { camera_id: 'never' })]);
    app.watched.set(id, job); // as its poll does
    app.onJob(job);
  };
  const { summary } = app;
  newer('k', 3, 'head'); // the earlier summary has its lens: no wait
  assert.deepEqual(told(), [['k.jpg', false, true, 500]]);
  newer('l', 4, 'arm');
  assert.deepEqual(told(), [['k.jpg', true, true, 500]]);
  app.onSummary({ ...summary, updated_at: AT(3) }); // sent before the commit
  assert.deepEqual(told(), [['k.jpg', true, true, 500]]);
  app.onSummary({ ...summary, updated_at: AT(4), cameras: { head: lens, arm: { ...lens, fx: 250 } } });
  assert.deepEqual(told(), [['l.jpg', false, true, 250]]);
  // a summary as new as the job that lacks the camera: not known
  newer('p', 5, 'gone');
  app.onSummary({ ...summary, updated_at: AT(5) });
  assert.deepEqual(told(), [['p.jpg', false, false, g.NOMINAL_LENS.fx]]);
  // the first summary of the map: awaited, unless its read fails
  const fresh = page();
  fresh.summary = null;
  fresh.watched.set('j', jobOf('j', 2, [input('a.jpg', 'registered', 1, { camera_id: 'head' })]));
  fresh.onJobs(list([entry('j', 2)]), 'm');
  assert.deepEqual([fresh.lastCameras, fresh.last.none.key], [[], 'last_reading']);
  delete fresh.syncPollers;
  const wants = [];
  fresh.polls = { sync: (want) => wants.push(want) };
  fresh.syncPollers();
  wants.at(-1).get('summary').err(new Error('x'));
  assert.deepEqual(fresh.lastCameras.map((c) => c.lensKnown), [false]);
}));

test('an image alone: its part without a list, its frustum selected by the line, which closes the panel again', () => withDom(() => {
  const app = page();
  shown(app, [input('a.jpg', 'registered', 3)]);
  app.openLast();
  assert.equal(app.state.select.id, app.lastCameras[0].id);
  const side = panelOf(app);
  assert.match(side.textContent, /a\.jpg.*Registered: .*position x, y, z/);
  assert.ok(!side.walk().some((e) => String(e.attrs['data-key']).startsWith('item-last-')));
  app.openLast();
  assert.equal(app.state.select, null);
}));

test('both cameras at one place in the plan: each with its frustum and legend entry; a click selects the input image\'s', () => withDom(() => {
  const app = page();
  shown(app);
  locate(app, 1);
  const plan = (app.plan = new PlanView(app));
  plan.update();
  assert.deepEqual(plan.cameras().map((c) => c.kind), [LAST, 'image']); // the last one under the other
  const strokes = () => plan.canvas.drawn.filter(([k]) => k === 'stroke').map(([, colour]) => colour);
  assert.ok(strokes().includes(PALETTE.last) && strokes().lastIndexOf(PALETTE.image) > strokes().lastIndexOf(PALETTE.last));
  const fills = plan.canvas.drawn.filter(([k]) => k === 'fill').map(([, colour]) => colour);
  assert.ok(fills.includes(`${PALETTE.last}40`) && !fills.some((f) => String(f).startsWith(PALETTE.image))); // told apart by fill
  const names = () => plan.canvas.drawn.filter(([k]) => k === 'text').map(([, t]) => t).filter((t) => /jpg|png/.test(t));
  assert.deepEqual(names(), ['mine.png']);
  assert.match(plan.legend.textContent, /last camera, at its newest placed image of the map's last update: its frustum, filled/);
  assert.match(plan.legend.textContent, /input image: the frustum of its camera, edges only/);
  const [x, y] = plan.S(1, 2.2); // inside it, away from its apex
  assert.deepEqual(plan.pick(x, y), ['image', 'mine.png']);
  // the last camera selected by the line beside the switch: the selected one's label is drawn (§4)
  plan.root.key('plan-last-open').on.click({});
  plan.update();
  assert.deepEqual(names(), ['a.jpg']);
  assert.ok(strokes().includes(PALETTE.select));
  // the input image hidden or gone: the last camera is named and picked there
  app.clearLocated();
  plan.update();
  assert.deepEqual([names(), plan.pick(x, y)], [['a.jpg'], [LAST, app.lastCameras[0].id]]);
}));

test('three cameras: three frustums in the plan, each picked by itself, none for an older or a rejected image; names only of the selected and the pointed one', () => withDom(() => {
  const app = page();
  const inputs = [0, 1, 2, 3, 4, 5].map((i) => input(`f${i}.jpg`, 'registered', 0.4 + 0.6 * i, by(`c${i % 3}`)));
  shown(app, [...inputs, input('bad.jpg', 'rejected', 0, by('c0', { reason: 'blur' }))]);
  const plan = (app.plan = new PlanView(app));
  plan.update();
  const drawn = () => plan.canvas.paths.filter(([colour]) => colour === PALETTE.last);
  const names = () => plan.canvas.drawn.filter(([k]) => k === 'text').map(([, t]) => t).filter((t) => /jpg/.test(t));
  assert.equal(drawn().length, 3);
  assert.deepEqual(names(), []);
  const picks = app.lastCameras.map((c) => plan.pick(...plan.S(c.pose.T[0][3], 2.2)));
  assert.deepEqual(picks, app.lastCameras.map((c) => [LAST, c.id]));
  assert.equal(new Set(picks.map(([, id]) => id)).size, 3);
  assert.equal(plan.pick(...plan.S(0.4, 2.2)), null); // an older image's place
  plan.setHover(picks[1]);
  assert.deepEqual(names(), ['f4.jpg']);
  app.select(...picks[2]);
  plan.draw();
  assert.deepEqual(names().sort(), ['f4.jpg', 'f5.jpg']);
  assert.match(plan.legend.textContent, /camera frustum: 0\.25 m deep.*selected camera: a second image rectangle/);
  // told once in the legend
  assert.equal(plan.legend.textContent.match(/last camera,/g).length, 1);
}));

test('a frustum in the plan: the map points of its edges, whatever the pan and the zoom, its size in step with the scale', () => withDom(() => {
  const app = page();
  // tilted down, off the axes: every coordinate counts
  const [c, s] = [Math.cos(0.6), Math.sin(0.6)];
  const T = [[0.6, -0.8 * s, 0.8 * c, 1.3], [-0.8, -0.6 * s, 0.6 * c, 0.7], [0, -c, -s, 1.1], [0, 0, 0, 1]];
  shown(app, [input('a.jpg', 'registered', 0, { T_map_cam: T })]);
  const plan = (app.plan = new PlanView(app));
  plan.update();
  const want = g.frustumEdges(g.frustum(lens, T)).flat().map(([x, y]) => [x, y]);
  const lengths = [];
  for (const view of [{ cx: 2, cy: 2, scale: 100 }, { cx: 1, cy: -0.5, scale: 100 }, { cx: 2, cy: 2, scale: 10 }, { cx: 1.2, cy: 0.8, scale: 1000 }]) {
    plan.view = { ...plan.view, ...view };
    plan.draw();
    const [[, points], more] = plan.canvas.paths.filter(([colour]) => colour === PALETTE.last);
    assert.equal(more, undefined);
    assert.equal(points.length, 16); // four rays and the four sides of the image rectangle
    points.forEach((p, i) => g.screenToMap(plan.view, ...p).forEach((v, k) => assert.ok(Math.abs(v - want[i][k]) < 1e-9, `${view.scale}: ${v} ${want[i][k]}`)));
    lengths.push(Math.hypot(points[0][0] - points[1][0], points[0][1] - points[1][1]) / view.scale);
  }
  assert.ok(lengths.every((l) => Math.abs(l - lengths[0]) < 1e-9 && l > 0.05), String(lengths)); // no least size
}));

test('stale, kept at its prior and both are three dashes, in the plan, in 3-D and in words, for both kinds of camera', () => withDom(() => {
  const marks = [{ stale: false, uncertain: false }, { stale: true, uncertain: false }, { stale: false, uncertain: true }, { stale: true, uncertain: true }]
    .map((m) => ({ kind: LAST, id: LAST, name: 'a', lensKnown: true, pose: { T: pose(0) }, ...m }));
  for (const table of [g.CAMERA_DASH, g.CAMERA_DASH_3D]) assert.equal(new Set(marks.map((m) => JSON.stringify(g.cameraDash(m, table)))).size, 4);
  assert.deepEqual(marks.map(cameraLabel), ['a', 'a (stale)', 'a (not confirmed)', 'a (not confirmed, stale)']);
  assert.deepEqual(marks.map((m) => (/(dash-dotted|dashed|dotted):/.exec(cameraWords(m)) || [null, null])[1]), [null, 'dashed', 'dotted', 'dash-dotted']);
  const app = page();
  shown(app, [input('a.jpg', 'kept_at_prior')]);
  const plan = (app.plan = new PlanView(app));
  plan.update();
  const strokes = () => plan.canvas.drawn.filter(([k, colour]) => k === 'stroke' && colour === PALETTE.last).map(([, , dash]) => dash);
  assert.deepEqual(strokes(), ['2 2']);
  assert.match(plan.legend.textContent, /filled; dotted: its pose not confirmed by the images/);
  app.reads.saw('m', AT(3));
  plan.update();
  assert.deepEqual(strokes(), ['6 2 2 2']);
  const legend = legend3d({ cameras: [marks[2], { ...marks[1], kind: 'image' }] }).map(([, t]) => t).join(' | ');
  assert.match(legend, /last camera, .*filled; dotted: .* \| input image: .*edges only; dashed: stale: .* \| camera frustum: 0\.25 m deep; fainter where something hides it/);
  assert.match(legend, /a camera name that would overlap another is left out/);
}));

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
  assert.match(update()[1][3], /^1 camera, .* ago$/);
  assert.deepEqual(update()[1].slice(0, 3), [true, false, false]);
  b.open.on.click({});
  assert.equal(app.state.select.kind, LAST);
  assert.equal(app.fragment, '#map=m&view=plan'); // neither the camera nor its selection is in the link
  a.input.on.change({ target: { checked: false } });
  assert.deepEqual(update(), [[false, false, true, ''], [false, false, true, '']]);
  assert.deepEqual([app.lastCameras, app.cameras(true), app.state.select, app.fragment], [[], [], null, '#map=m&view=plan&last_camera=off']);
  app.selectMap('n'); // for every map
  assert.equal(app.last.on, false);
  const { summary } = page();
  app.selectMap('m');
  app.summary = summary;
  b.input.on.change({ target: { checked: true } });
  shown(app);
  assert.equal(app.lastCameras[0].name, 'a.jpg');
  // without the jobs of api.md: disabled, with the reason
  app.health = { capabilities: ['O5'] };
  assert.deepEqual(update()[0].slice(0, 3), [true, true, true]);
  assert.match(update()[0][3], /O3 or O3-jobs/);
  assert.deepEqual(app.lastCameras, []);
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
  app.summary.cameras.arm = lens;
  const jobs = () => sent.filter(([p]) => p.startsWith('/api/jobs')).length;
  app.last.on = false;
  app.syncPollers();
  await clock.advance(6000);
  assert.equal(jobs(), 0);
  app.switchLast(true);
  await clock.advance(20000);
  assert.equal(app.lastCameras[0].name, 'a.jpg');
  assert.equal(of('/api/jobs/j').length, 1);
  assert.ok(of(LIST).slice(1).every((t, i) => t - of(LIST)[i] >= 2000));
  assert.ok(sent.every(([p]) => !p.includes('wait_s')));
  // a commit of another client: the cameras move on by themselves, its job read once
  answers[LIST] = list([entry('k', 3), entry('j', 2)]);
  answers['/api/jobs/k'] = jobOf('k', 3, [input('a2.jpg', 'registered', 3, by('head')), input('b.jpg', 'registered', 4, by('head')), input('c.jpg', 'registered', 5, by('arm'))]);
  await clock.advance(10000);
  assert.deepEqual([app.lastCameras.map((c) => [c.name, c.stale]), app.reads.current], [[['b.jpg', false], ['c.jpg', false]], AT(3)]);
  assert.deepEqual([of('/api/jobs/j').length, of('/api/jobs/k').length], [1, 1]);
  // 3-D draws the same cameras with no other read; a view without it asks for no list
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
  assert.deepEqual([jobs(), app.lastCameras], [m, []]);
  app.polls.sync(new Map());
}));

test('a failed read of its job is told and sent again at the periods of a failed poll; a body read already is not asked again', () => withDom(async () => {
  const answers = { [LIST]: list([entry('j', 2)]), '/api/jobs/j': Object.assign(new Error('boom'), { code: 'internal' }) };
  const { app, clock, of } = polled(answers);
  app.syncPollers();
  await clock.advance(29000);
  assert.deepEqual(of('/api/jobs/j').slice(1).map((t, i) => t - of('/api/jobs/j')[i]), [4000, 8000, 16000]);
  assert.match(lastLine(texts, app.last, app.lastCameras), /could not be read\. internal: boom/);
  answers['/api/jobs/j'] = jobOf('j', 2, [input('a.jpg', 'registered')]);
  await clock.advance(31000);
  assert.equal(app.lastCameras[0].name, 'a.jpg');
  // this page's own update: its job was watched to its end
  const k = jobOf('k', 3, [input('b.jpg', 'registered')]);
  app.watched.set('k', k);
  answers[LIST] = list([entry('k', 3), entry('j', 2)]);
  await clock.advance(4000);
  assert.deepEqual([app.lastCameras[0].name, of('/api/jobs/k').length], ['b.jpg', 0]);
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
