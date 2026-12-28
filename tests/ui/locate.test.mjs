// ui.md §13 with no page element: the request that locates images with the option off and on,
// the pose drawn after each outcome of the locate and of the job, the words told, and when it is
// stale.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { instant } from '../../src/oh_my_slam/service/ui/js/format.mjs';
import { MapReads } from '../../src/oh_my_slam/service/ui/js/reads.mjs';
import { locateRequest } from '../../src/oh_my_slam/service/ui/js/compose.mjs';
import { LocatedImage, LocatedImages, imagesOutcome, listLines, locatedLines, locatedOutcome, poseRows, rowOutcome } from '../../src/oh_my_slam/service/ui/js/located.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url), 'utf8'));
const schema = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/api.schema.json', import.meta.url), 'utf8'));
const at = (x) => [[1, 0, 0, x], [0, 0, 1, 2], [0, -1, 0, 1.5], [0, 0, 0, 1]];
const camera = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 };

const located = { name: 'a.jpg', status: 'located', reason: null, T_map_cam: at(1), sigma_pos_m: 0.02, sigma_rot_deg: 0.5, inlier_ratio: 0.6, ambiguity: null, rivals: [], consistent_with_prior: null, height_consistent: null };
const rejected = { ...located, status: 'rejected', reason: 'no_overlap', T_map_cam: null, sigma_pos_m: null, sigma_rot_deg: null };
const queued = { job_id: 'j1', map: 'room', state: 'queued', inputs: null, quality: null, error: null, updated_at: null };
const input = { name: 'a.jpg', status: 'registered', reason: null, detail: null, T_map_cam: at(5), sigma_pos_m: 0.01, sigma_rot_deg: 0.2 };

const AT = (n) => `2026-12-27T10:00:0${n}.000Z`;
// the reads of the map once an answer gave AT(n)
function seen(n) {
  const reads = new MapReads({});
  reads.reset('room');
  reads.saw('room', AT(n));
  return reads;
}
function image(result, job = null) {
  return new LocatedImage({ map: 'room', name: 'a.jpg', camera, body: { map: 'room', updated_at: AT(3), frames: [result], ...(job ? { job } : {}) } });
}
const drawn = (i) => i.pose && [i.pose.T[0][3], i.pose.at, i.pose.from];
const staleAt = (i, n) => i.mark(seen(n)).stale;
const told = (i, stale = false) => locatedLines(texts, i, stale).map((l) => l.text).join(' | ');

test('the request: the map alone with the option off, update_map with it on; no labels, the frame as an update\'s', () => {
  const frame = { name: 'a.jpg', cameraId: 'c1', prior: { trust: 'none' } };
  const given = { cameras: { c1: camera }, height: 1.2, sigma: 0.05 };
  const sent = { cameras: { c1: camera }, frames: [{ name: 'a.jpg', image: 'image0', camera_id: 'c1', prior: { trust: 'none' }, height_above_floor_m: 1.2, height_sigma_m: 0.05 }] };
  assert.deepEqual(locateRequest([frame], { ...given, update: false }), sent);
  assert.deepEqual(locateRequest([frame], { ...given, update: true }), { ...sent, update_map: true });
  // a camera the map holds is named, not sent
  assert.deepEqual(locateRequest([{ name: 'a', cameraId: 'robot', prior: null }], {}), { frames: [{ name: 'a', image: 'image0', camera_id: 'robot' }] });
  // every field is one the schema knows
  const known = (def, doc) => Object.keys(doc).forEach((k) => assert.ok(schema.$defs[def].properties[k], `${def}.${k}`));
  for (const update of [false, true]) {
    const doc = locateRequest([frame, { ...frame, name: 'b.jpg' }], { ...given, update });
    known('LocateRequest', doc);
    doc.frames.forEach((f) => known('LocateFrame', f));
    assert.deepEqual(doc.frames.map((f) => [f.name, f.image]), [['a.jpg', 'image0'], ['b.jpg', 'image1']]);
  }
});

test('located: its pose is drawn, of the instant it was located at, with its sigmas; rejected: nothing is, and why', () => {
  const i = image(located);
  assert.deepEqual(drawn(i), [1, AT(3), 'locate']);
  assert.equal(i.waiting, null);
  assert.match(told(i), /^a\.jpg was located in the map\.$/);
  const r = image(rejected);
  assert.equal(drawn(r), null);
  assert.equal(r.mark(seen(9)), null);
  assert.match(told(r), /could not be located in the map\. The image shows too little/);
  // an answer without its frame draws nothing
  assert.equal(new LocatedImage({ map: 'room', name: 'a', camera, body: { updated_at: AT(3), frames: [] } }).pose, null);
  const rows = Object.fromEntries(poseRows(i.pose, 0.5).map((x) => [x.key, x.text]));
  assert.equal(rows['position x, y, z'], '1.00 m, 2.00 m, 1.50 m ± 0.020 m');
  assert.equal(rows['height above floor'], '1.00 m ± 0.020 m');
  assert.match(rows.heading, /90\.0° ± 0\.5°/);
  assert.equal(poseRows(i.pose).find((x) => x.key === 'height above floor').text, '—');
});

test('every reason of a locate has its plain words, and the texts hold no other', () => {
  const { enum: reasons } = schema.$defs.LocateResult.properties.reason.oneOf.find((x) => x.enum);
  assert.deepEqual(Object.keys(texts.locate_reason).sort(), [...reasons].sort());
  for (const reason of reasons) assert.ok(told(image({ ...rejected, reason })).includes(texts.locate_reason[reason]), reason);
  assert.match(told(image({ ...rejected, reason: 'a_later_reason' })), /a_later_reason/);
});

test('an ambiguity warns in plain words with the distance and the angle to the other place', () => {
  const i = image({ ...located, ambiguity: { pos_m: 2.345, rot_deg: 178.26 } });
  const line = locatedLines(texts, i).find((l) => l.tone === 'warn');
  assert.match(line.text, /another place in the map also fits this image, 2\.35 m and 178\.3° away|2\.34 m and 178\.3° away/);
  assert.doesNotMatch(told(i), /priors file/);
  assert.match(told(image({ ...located, ambiguity: { pos_m: 2, rot_deg: 1, outside_prior: true } })), /does not agree with the pose given/);
});

test('the pose is stale once the map has changed since it was located', () => {
  const i = image(located);
  assert.deepEqual([staleAt(i, 2), staleAt(i, 3), staleAt(i, 4)], [false, false, true]);
  assert.match(told(i, true), /Stale: the map has changed since this pose/);
  assert.doesNotMatch(told(i), /Stale/);
  assert.deepEqual([i.mark(seen(4)).kind, i.mark(seen(4)).name, i.mark(seen(4)).camera, i.mark(seen(4)).uncertain], ['image', 'a.jpg', camera, false]);
});

test('the job commits: its pose is drawn, of the instant of its commit, also for an image the locate rejected; the ambiguity stays the locate\'s', () => {
  for (const result of [{ ...located, ambiguity: { pos_m: 2, rot_deg: 1 } }, rejected]) {
    const i = image(result, queued);
    assert.equal(i.waiting, 'j1');
    assert.match(told(i), /also being added to the map: Queued/);
    i.onJob({ ...queued, job_id: 'other', state: 'committed', updated_at: AT(9), inputs: [input] }); // not its job
    assert.equal(i.waiting, 'j1');
    i.onJob({ ...queued, state: 'registering' });
    assert.deepEqual(drawn(i), result === rejected ? null : [1, AT(3), 'locate']);
    const done = { ...queued, state: 'committed', updated_at: AT(4), inputs: [{ ...input, name: 'b' }, input] };
    i.onJob(done);
    i.onJob(done);
    assert.deepEqual([drawn(i), i.waiting], [[5, AT(4), 'job'], null]);
    assert.deepEqual([staleAt(i, 4), staleAt(i, 5)], [false, true]);
    assert.match(told(i), /a\.jpg was added to the map\..*Registered: /);
    assert.equal(/This is what the location said, before/.test(told(i)), result !== rejected);
  }
  const kept = image(located, { ...queued, state: 'committed', updated_at: AT(4), inputs: [{ ...input, status: 'kept_at_prior', reason: 'no_overlap' }] });
  assert.deepEqual(drawn(kept), [5, AT(4), 'job']);
  assert.match(told(kept), /Kept at its prior/);
});

test('a job that ends without a pose of the image: not added, with why; the pose located stays, the job\'s is never drawn', () => {
  const ends = [
    // the gate rejected it: its input holds the pose it would have committed
    [{ state: 'rejected', inputs: [input], quality: { accepted: false, failed_checks: ['max_residual_m'] } }, /Rejected: the quality gate.*accept_if limit/],
    [{ state: 'failed', error: { code: 'internal', message: 'boom' } }, /Failed: .*internal: boom/],
    [{ state: 'cancelled' }, /Cancelled: /],
    [{ state: 'committed', updated_at: AT(4), inputs: [{ ...input, status: 'rejected', reason: 'blur', T_map_cam: null }] }, /not in the map.*blurred/],
  ];
  for (const [end, why] of ends) {
    const i = image(located, queued);
    i.onJob({ ...queued, ...end });
    assert.deepEqual([drawn(i), i.waiting], [[1, AT(3), 'locate'], null], end.state);
    assert.match(told(i), /^a\.jpg was not added to the map\./);
    assert.match(told(i), why);
    assert.match(told(i), /still the one the image was located at/);
    const r = image(rejected, queued);
    r.onJob({ ...queued, ...end });
    assert.equal(drawn(r), null);
    assert.match(told(r), /not added.*could not be located/);
  }
});

test('a job no longer kept: what became of the image is not known, and the pose stays', () => {
  const i = image(located, queued);
  i.onGone('other', { code: 'job_not_found', message: 'gone' });
  assert.equal(i.waiting, 'j1');
  i.onGone('j1', { code: 'job_not_found', message: 'gone' });
  assert.deepEqual([i.waiting, drawn(i)], [null, [1, AT(3), 'locate']]);
  assert.equal(locatedOutcome(texts, i).tone, 'bad');
  assert.match(told(i), /is not known.*job_not_found: gone/);
});

test('several images: each has its own pose and words, drawn when located; one line tells how many were', () => {
  const names = ['a.jpg', 'b.jpg', 'c.jpg'];
  let added = 0;
  // the answer's order is not relied on: each image finds its own entry
  const several = (job = null, frames = [{ ...rejected, name: 'a.jpg' }, { ...located, name: 'c.jpg', T_map_cam: at(3) }, { ...located, name: 'b.jpg', T_map_cam: at(2) }]) => new LocatedImages({ map: 'room',
    images: names.map((name) => ({ name, camera })), added: () => { added += 1; }, body: { map: 'room', updated_at: AT(3), frames, ...(job ? { job } : {}) } });
  const outcome = (s) => { const { tone, text } = imagesOutcome(texts, s); return [tone, text]; };
  const s = several();
  assert.deepEqual([s.job, s.waiting], [null, null]);
  assert.deepEqual(s.marks(seen(3)).map((m) => [m.id, m.pose.T[0][3], m.stale]), [['b.jpg', 2, false], ['c.jpg', 3, false]]);
  assert.deepEqual(outcome(s), ['warn', '2 of 3 images were located in the map.']);
  assert.deepEqual(s.items.map((i) => locatedOutcome(texts, i).tone), ['bad', 'good', 'good']);
  assert.equal(outcome(several(null, names.map((name) => ({ ...located, name }))))[0], 'good');
  assert.deepEqual(outcome(several(null, names.map((name) => ({ ...rejected, name })))), ['bad', '0 of 3 images were located in the map.']);
  // the part shown: the first image located, then the one last chosen
  assert.equal(s.shown(null).name, 'b.jpg');
  assert.equal(s.shown({ kind: 'image', id: 'a.jpg' }).name, 'a.jpg');
  assert.equal(s.shown({ kind: 'object', id: '3' }).name, 'a.jpg');
  assert.equal(several(null, []).shown(null).name, 'a.jpg');
  // their one job gives each its own pose, once; an image it rejected keeps the located one
  const j = several(queued);
  assert.deepEqual([j.waiting, outcome(j)[1], added], ['j1', '2 of 3 images were located in the map.', 0]);
  const done = { ...queued, state: 'committed', updated_at: AT(4), inputs: [{ ...input, name: 'a.jpg' }, { ...input, name: 'b.jpg', status: 'rejected', reason: 'blur', T_map_cam: null }, { ...input, name: 'c.jpg', T_map_cam: at(7) }] };
  j.onJob(done);
  j.onJob(done);
  assert.deepEqual(j.items.map(drawn), [[5, AT(4), 'job'], [2, AT(3), 'locate'], [7, AT(4), 'job']]);
  assert.deepEqual([j.waiting, outcome(j), added], [null, ['warn', '2 of 3 images were added to the map.'], 1]);
  assert.deepEqual(j.marks(seen(4)).map((m) => m.stale), [false, true, false]);
  // a job that ends without a commit, or can no longer be read
  const r = several(queued);
  r.onJob({ ...queued, state: 'rejected', inputs: done.inputs, quality: { accepted: false, failed_checks: ['max_residual_m'] } });
  assert.equal(outcome(r)[0], 'bad');
  assert.match(outcome(r)[1], /^The images were not added to the map\. Rejected: .*accept_if limit/);
  assert.deepEqual(r.items.map(drawn), [null, [2, AT(3), 'locate'], [3, AT(3), 'locate']]);
  const g = several(queued);
  g.onGone('j1', { code: 'job_not_found', message: 'gone' });
  assert.match(outcome(g)[1], /is not known.*job_not_found: gone/);
  assert.equal(added, 1);
  // the panel's list always says how many were located, and each row whether its image was
  const list = (i) => [listLines(texts, i).map((l) => l.text), i.items.map((x) => rowOutcome(texts, x).text)].flat();
  const said = (i, ...expected) => { const lines = list(i); assert.equal(lines.length, expected.length); expected.forEach((e, k) => assert.match(lines[k], e)); };
  const count = /^2 of 3 images were located in the map\.$/;
  const [out, inn, inc] = [/^a\.jpg could not be located in the map\./, /^b\.jpg was located in the map\.$/, /^c\.jpg was located in the map\.$/];
  said(s, count, out, inn, inc);
  said(several(queued), count, out, inn, inc);
  said(r, count, /^The images were not added to the map\. Rejected: /, /^a\.jpg was neither located in the map nor added to it\. Rejected: /, /^b\.jpg was located in the map, but not added to it\. Rejected: /, /^c\.jpg was located in the map, but not added/);
  said(g, count, /is not known/, out, inn, inc);
  const some = several(queued);
  some.onJob({ ...done, inputs: [{ ...done.inputs[1], name: 'a.jpg' }, done.inputs[1], done.inputs[2]] });
  said(some, count, /^1 of 3 images were added to the map\.$/, /^a\.jpg was neither located.*blurred/, /^b\.jpg was located in the map, but not added.*blurred/, /^c\.jpg was added to the map\.$/);
  // an image alone is told by its own line
  assert.equal(imagesOutcome(texts, new LocatedImages({ map: 'room', images: [{ name: 'a.jpg', camera }], body: { updated_at: AT(3), frames: [located] } })).text, 'a.jpg was located in the map.');
});
