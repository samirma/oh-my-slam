// ui.md §13 with no page element: the request that locates an image with the option off and on,
// the pose drawn after each outcome of the locate and of the job, the words told, and when it is
// stale.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { locateRequest } from '../../src/oh_my_slam/service/ui/js/compose.mjs';
import { LocatedImage, floorOf, locatedLines, locatedOutcome, poseRows } from '../../src/oh_my_slam/service/ui/js/located.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url), 'utf8'));
const schema = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/api.schema.json', import.meta.url), 'utf8'));
const at = (x) => [[1, 0, 0, x], [0, 0, 1, 2], [0, -1, 0, 1.5], [0, 0, 0, 1]];
const camera = { width: 640, height: 480, fx: 500, fy: 500, cx: 320, cy: 240 };

const located = { name: 'a.jpg', status: 'located', reason: null, T_map_cam: at(1), sigma_pos_m: 0.02, sigma_rot_deg: 0.5, inlier_ratio: 0.6, ambiguity: null, rivals: [], consistent_with_prior: null, height_consistent: null };
const rejected = { ...located, status: 'rejected', reason: 'no_overlap', T_map_cam: null, sigma_pos_m: null, sigma_rot_deg: null };
const queued = { job_id: 'j1', map: 'room', state: 'queued', inputs: null, quality: null, error: null, result_version: null };
const input = { name: 'a.jpg', status: 'registered', reason: null, detail: null, T_map_cam: at(5), sigma_pos_m: 0.01, sigma_rot_deg: 0.2 };

function image(result, job = null, added = undefined) {
  return new LocatedImage({ map: 'room', name: 'a.jpg', camera, added, body: { map: 'room', map_version: 3, frames: [result], ...(job ? { job } : {}) } });
}
const drawn = (i) => i.pose && [i.pose.T[0][3], i.pose.version, i.pose.from];
const told = (i, shown = 3) => locatedLines(texts, i, shown).map((l) => l.text).join(' | ');

test('the request: version with the option off, update_map alone with it on; no labels, the frame as an update\'s', () => {
  const frame = { name: 'a.jpg', cameraId: 'c1', prior: { trust: 'none' } };
  const given = { cameras: { c1: camera }, height: 1.2, sigma: 0.05, version: 3 };
  const sent = { cameras: { c1: camera }, frames: [{ name: 'a.jpg', image: 'image0', camera_id: 'c1', prior: { trust: 'none' }, height_above_floor_m: 1.2, height_sigma_m: 0.05 }] };
  assert.deepEqual(locateRequest(frame, { ...given, update: false }), { ...sent, version: 3 });
  assert.deepEqual(locateRequest(frame, { ...given, update: true }), { ...sent, update_map: true });
  // a camera the map holds is named, not sent
  assert.deepEqual(locateRequest({ name: 'a', cameraId: 'robot', prior: null }, { version: 2 }), { frames: [{ name: 'a', image: 'image0', camera_id: 'robot' }], version: 2 });
  // every field is one the schema knows
  const known = (def, doc) => Object.keys(doc).forEach((k) => assert.ok(schema.$defs[def].properties[k], `${def}.${k}`));
  for (const update of [false, true]) {
    const doc = locateRequest(frame, { ...given, update });
    known('LocateRequest', doc);
    known('LocateFrame', doc.frames[0]);
  }
});

test('located: its pose is drawn in the version it was located in, with its sigmas; rejected: nothing is, and why', () => {
  const i = image(located);
  assert.deepEqual(drawn(i), [1, 3, 'locate']);
  assert.equal(i.waiting, null);
  assert.match(told(i), /^a\.jpg was located in version 3\.$/);
  const r = image(rejected);
  assert.equal(drawn(r), null);
  assert.equal(r.staleAt(9), false);
  assert.match(told(r), /could not be located in version 3\. The image shows too little/);
  // an answer without its frame draws nothing
  assert.equal(new LocatedImage({ map: 'room', name: 'a', camera, body: { map_version: 3, frames: [] } }).pose, null);
  const rows = Object.fromEntries(poseRows(i.pose, 0.5).map((x) => [x.key, x.text]));
  assert.equal(rows['position x, y, z'], '1.00 m, 2.00 m, 1.50 m ± 0.020 m');
  assert.equal(rows['height above floor'], '1.00 m ± 0.020 m');
  assert.match(rows.heading, /90\.0° ± 0\.5°/);
  assert.equal(poseRows(i.pose).find((x) => x.key === 'height above floor').text, '—');
  // the floor of another version is not that of the pose
  assert.deepEqual([floorOf({ map_version: 3, floor_z_m: 0.1 }, 3), floorOf({ map_version: 4, floor_z_m: 0.1 }, 3), floorOf(null, 3)], [0.1, null, null]);
});

test('every reason of a locate has its plain words, and the texts hold no other', () => {
  const { enum: reasons } = schema.$defs.LocateResult.properties.reason.oneOf.find((x) => x.enum);
  assert.deepEqual(Object.keys(texts.locate_reason).sort(), [...reasons].sort());
  for (const reason of reasons) assert.ok(told(image({ ...rejected, reason })).includes(texts.locate_reason[reason]), reason);
  assert.match(told(image({ ...rejected, reason: 'a_later_reason' })), /a_later_reason/);
});

test('an ambiguity warns in plain words with the distance and the angle to the other place', () => {
  const i = image({ ...located, ambiguity: { pos_m: 2.345, rot_deg: 178.26 } });
  const line = locatedLines(texts, i, 3).find((l) => l.tone === 'warn');
  assert.match(line.text, /another place in the map also fits this image, 2\.35 m and 178\.3° away|2\.34 m and 178\.3° away/);
  assert.doesNotMatch(told(i), /priors file/);
  assert.match(told(image({ ...located, ambiguity: { pos_m: 2, rot_deg: 1, outside_prior: true } })), /does not agree with the pose given/);
});

test('the pose is stale while another version is shown', () => {
  const i = image(located);
  assert.deepEqual([i.staleAt(3), i.staleAt(4)], [false, true]);
  assert.match(told(i, 4), /Stale: this pose is of version 3, and the view shows version 4/);
  assert.doesNotMatch(told(i, 3), /Stale/);
});

test('the job commits: its pose is drawn, in its version, also for an image the locate rejected; the ambiguity stays the locate\'s', () => {
  for (const result of [{ ...located, ambiguity: { pos_m: 2, rot_deg: 1 } }, rejected]) {
    let added = 0;
    const i = image(result, queued, () => { added += 1; });
    assert.equal(i.waiting, 'j1');
    assert.match(told(i), /also being added to the map: Queued/);
    i.onJob({ ...queued, job_id: 'other', state: 'committed', result_version: 9, inputs: [input] }); // not its job
    assert.equal(i.waiting, 'j1');
    i.onJob({ ...queued, state: 'registering' });
    assert.deepEqual([drawn(i), added], [result === rejected ? null : [1, 3, 'locate'], 0]);
    const done = { ...queued, state: 'committed', result_version: 4, inputs: [{ ...input, name: 'b' }, input] };
    i.onJob(done);
    i.onJob(done);
    assert.deepEqual([drawn(i), i.waiting, added], [[5, 4, 'job'], null, 1]);
    assert.deepEqual([i.staleAt(3), i.staleAt(4)], [true, false]);
    assert.match(told(i, 4), /added to the map: it is in version 4\..*Registered: /);
    assert.equal(/This is what the location in version 3 said/.test(told(i, 4)), result !== rejected);
  }
  const kept = image(located, { ...queued, state: 'committed', result_version: 4, inputs: [{ ...input, status: 'kept_at_prior', reason: 'no_overlap' }] });
  assert.deepEqual(drawn(kept), [5, 4, 'job']);
  assert.match(told(kept, 4), /Kept at its prior/);
});

test('a job that ends without a pose of the image: not added, with why; the pose located stays, the job\'s is never drawn', () => {
  const ends = [
    // the gate rejected it: its input holds the pose it would have committed
    [{ state: 'rejected', inputs: [input], quality: { accepted: false, failed_checks: ['max_residual_m'] } }, /Rejected: the quality gate.*accept_if limit/],
    [{ state: 'failed', error: { code: 'internal', message: 'boom' } }, /Failed: .*internal: boom/],
    [{ state: 'cancelled' }, /Cancelled: /],
    [{ state: 'committed', result_version: 4, inputs: [{ ...input, status: 'rejected', reason: 'blur', T_map_cam: null }] }, /not in the map.*blurred/],
  ];
  for (const [end, why] of ends) {
    const i = image(located, queued);
    i.onJob({ ...queued, ...end });
    assert.deepEqual([drawn(i), i.waiting], [[1, 3, 'locate'], null], end.state);
    assert.match(told(i), /^a\.jpg was not added to the map\./);
    assert.match(told(i), why);
    assert.match(told(i), /still the one located in version 3/);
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
  assert.deepEqual([i.waiting, drawn(i)], [null, [1, 3, 'locate']]);
  assert.equal(locatedOutcome(texts, i).tone, 'bad');
  assert.match(told(i), /is not known.*job_not_found: gone/);
});
