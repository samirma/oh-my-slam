// ui.md §12, the logic of the console's writes: what disables each, the checks of what was typed,
// the request, the split into updates and their sequence, the words of an outcome; and the one
// function that sends a write.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { UPLOAD_CAP_BYTES, UpdateRun, activeJobs, adviceKeys, checkSummary, chooseCameras, frameNames, jobOutcome, multipart, nameProblem, parseHeight, parseLabels,
  parsePriors, priorProblem, runLine, say, splitParts, updateRequest, writeOff } from '../../src/oh_my_slam/service/ui/js/compose.mjs';
import { levelWarning } from '../../src/oh_my_slam/service/ui/js/fields.mjs';
import { send } from '../../src/oh_my_slam/service/ui/js/api.mjs';
import { isWrite, writes } from '../../src/oh_my_slam/service/ui/js/paths.mjs';
import { Loader } from '../../src/oh_my_slam/service/ui/js/load.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url)));
const flush = async () => { for (let i = 0; i < 20; i++) await null; };
const T = [[1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]];

test('what disables a write: no answer, a missing group, the inference server', () => {
  const health = (state, capabilities = ['O1', 'O2', 'O3-jobs', 'O10']) => ({ health: { capabilities, inference: { state } }, down: false });
  for (const w of ['update', 'check', 'remove', 'cancel']) {
    assert.equal(writeOff(w, health('ready')), null, w);
    assert.equal(writeOff(w, { ...health('ready'), down: true }).key, 'off_down');
    assert.equal(writeOff(w, { health: null, down: false }).key, 'off_unknown');
    assert.equal(writeOff(w, health('ready', [])).key, 'off_group');
  }
  assert.equal(writeOff('update', health('degraded')), null);
  for (const s of ['down', 'starting']) assert.deepEqual(writeOff('update', health(s)), { key: 'off_inference', vars: { state: s } });
  assert.equal(writeOff('remove', health('down')), null); // a delete runs no model
  assert.equal(writeOff('check', health('ready', ['O1', 'O3'])).vars.group, 'O10');
});

test('a map name: the service\'s rule, a name taken, one that differs by case alone', () => {
  assert.deepEqual(['', 'a b', '.a', 'x'.repeat(65), 'room', 'ROOM', 'room-2.b_c'].map((n) => nameProblem(n, ['room'])),
    ['name_missing', 'name_invalid', 'name_invalid', 'name_invalid', 'name_taken', 'name_case', null]);
});

test('frame names are the files\', made unique, and new where the map holds them', () => {
  assert.deepEqual(frameNames(['a.jpg', 'a.jpg', 'b']), ['a.jpg', 'a (2).jpg', 'b']);
  assert.deepEqual(frameNames(['a.jpg', 'b'], new Set(['a.jpg', 'a (2).jpg', 'b'])), ['a (3).jpg', 'b (2)']);
});

test('labels and the camera height as typed', () => {
  assert.deepEqual(parseLabels('mug, fire extinguisher\n mug\n'), { labels: ['mug', 'fire extinguisher'], problem: null });
  assert.equal(parseLabels('x'.repeat(65)).problem, 'labels_invalid');
  assert.equal(parseLabels(Array.from({ length: 65 }, (_, i) => `l${i}`).join(',')).problem, 'labels_invalid');
  assert.deepEqual(parseHeight('', ''), { height: null, sigma: null, problem: null });
  assert.deepEqual(parseHeight('0,45', '0.01'), { height: 0.45, sigma: 0.01, problem: null });
  for (const [a, b] of [['0', ''], ['x', ''], ['1', '-1'], ['', '0.1'], ['1', 'x']]) assert.equal(parseHeight(a, b).problem, 'height_invalid', `${a}|${b}`);
});

test('a priors file is checked before it is sent', () => {
  const good = { trust: 'metric', T_map_cam: T, sigma_pos_m: 0.03, odometry_epoch: 1 };
  assert.equal(priorProblem(good), null);
  assert.equal(priorProblem({ trust: 'none' }), null);
  for (const bad of [null, [], { ...good, x: 1 }, { ...good, trust: 'good' }, { trust: 'metric' }, { ...good, T_map_cam: T.slice(1) }, { ...good, sigma_pos_m: -1 }, { ...good, odometry_epoch: 0.5 },
    { ...good, T_map_cam: [[2, 0, 0, 0], ...T.slice(1)] }, { ...good, T_map_cam: [[-1, 0, 0, 0], ...T.slice(1)] }, { ...good, T_map_cam: [...T.slice(0, 3), [0, 0, 1, 1]] }]) assert.ok(priorProblem(bad), JSON.stringify(bad));
  const read = parsePriors(JSON.stringify({ 'a.jpg': good, 'b.jpg': { trust: 'x' } }));
  assert.equal(read.priors.get('a.jpg').trust, 'metric');
  assert.equal(read.problems.length, 1);
  assert.match(read.problems[0], /b\.jpg/);
  for (const t of ['{', '[]', '{}', 'null']) assert.equal(parsePriors(t).problems.length, 1, t);
});

test('the request: frames in order, cameras used only, the height on each frame', async () => {
  const cam = { fx: 1, fy: 1, cx: 1, cy: 1, width: 2, height: 2 };
  const doc = updateRequest([{ name: 'a', cameraId: 'c1', prior: { trust: 'none' } }, { name: 'b', cameraId: 'old', prior: null }], { cameras: { c1: cam, c2: cam }, labels: ['mug'], height: 1.2, sigma: 0.05 });
  assert.deepEqual(doc, { cameras: { c1: cam },
    frames: [{ name: 'a', image: 'image0', camera_id: 'c1', prior: { trust: 'none' }, height_above_floor_m: 1.2, height_sigma_m: 0.05 },
      { name: 'b', image: 'image1', camera_id: 'old', height_above_floor_m: 1.2, height_sigma_m: 0.05 }], labels: ['mug'] });
  assert.deepEqual(updateRequest([{ name: 'a', cameraId: 'old', prior: null }]), { frames: [{ name: 'a', image: 'image0', camera_id: 'old' }] });
  const body = multipart(doc, [new Blob(['x']), new Blob(['yy'])]);
  assert.deepEqual([...body.keys()], ['request', 'image0', 'image1']);
  assert.deepEqual(JSON.parse(body.get('request')), doc);
  assert.equal(await body.get('image1').text(), 'yy');
});

test('cameras by group: a problem is told by its group', () => {
  const groups = [{ key: 'a', width: 4, height: 3 }, { key: 'b', width: 8, height: 6 }];
  const out = chooseCameras(groups, new Map([['a', { mode: 'known', known: 'k' }], ['b', { mode: 'fov', fov: 'x' }]]));
  assert.deepEqual([...out.ids], [['a', 'k']]);
  assert.deepEqual([...out.problems], [['b', 'camera_fov']]);
  assert.deepEqual(out.cameras, {});
});

test('a large set is split in order, under the service\'s cap', () => {
  const mb = 1024 * 1024;
  assert.deepEqual(splitParts([]), []);
  assert.deepEqual(splitParts([mb, mb, mb]), [[0, 1, 2]]);
  const sizes = Array.from({ length: 700 }, () => 2 * mb);
  const parts = splitParts(sizes);
  assert.equal(parts.length, 3);
  assert.deepEqual(parts.flat(), sizes.map((_, i) => i));
  for (const p of parts) assert.ok(p.length * 2 * mb < UPLOAD_CAP_BYTES);
  assert.deepEqual(splitParts([UPLOAD_CAP_BYTES, 1]), [[0], [1]]); // alone: the service refuses it
});

function run(parts, over = {}) {
  const log = [];
  const calls = [];
  const r = new UpdateRun({ map: 'm', isNew: true, parts: parts.map((p) => ({ items: [p], body: async () => p })),
    post: (body, o) => new Promise((resolve, reject) => { calls.push({ body, o, resolve, reject }); o.signal.addEventListener('abort', () => reject(Object.assign(new Error('x'), { name: 'AbortError' }))); }),
    committed: (part) => log.push(part.items[0]), ...over });
  return { r, calls, log };
}
const job = (id, state, more = {}) => ({ job_id: id, map: 'm', state, base_version: null, inputs: [], ...more });

test('the parts are sent one after another, each once the job before it committed', async () => {
  const { r, calls, log } = run(['p1', 'p2']);
  r.start();
  await flush();
  assert.deepEqual([r.phase, r.unsent, calls.length], ['sending', true, 1]);
  calls[0].o.onProgress(50, 100);
  assert.equal(r.sent, 0.5);
  calls[0].resolve(job('j1', 'queued'));
  await flush();
  assert.deepEqual([r.phase, r.unsent, r.active], ['waiting', true, true]);
  r.onJob(job('other', 'committed')); // another job says nothing of this run
  r.onJob(job('j1', 'fusing'));
  assert.equal(calls.length, 1);
  r.onJob(job('j1', 'committed'));
  await flush();
  assert.deepEqual([calls.length, calls[1].body, log], [2, 'p2', ['p1']]);
  calls[1].resolve(job('j2', 'committed', { result_version: 2 })); // ended already when answered
  await flush();
  assert.deepEqual([r.phase, r.active, r.unsent, log], ['done', false, false, ['p1', 'p2']]);
  assert.match(runLine(texts, r, []).text, /created: version 2/);
});

test('a run stops at the first failure, and by the operator', async () => {
  const rejected = run(['p1', 'p2']);
  rejected.r.start();
  await flush();
  rejected.calls[0].resolve(job('j1', 'queued'));
  await flush();
  rejected.r.onJob(job('j1', 'rejected', { quality: { failed_checks: ['hard_limit'] } }));
  await flush();
  assert.deepEqual([rejected.r.phase, rejected.calls.length, rejected.log], ['ended', 1, []]);
  const line = runLine(texts, rejected.r, [], false);
  assert.deepEqual([line.tone, line.advice], ['bad', ['turning']]);
  assert.match(line.text, /^No map m was created\./);

  const refused = run(['p1']);
  refused.r.start();
  await flush();
  refused.calls[0].reject(Object.assign(new Error('taken'), { code: 'camera_conflict' }));
  await flush();
  assert.equal(refused.r.phase, 'failed');
  assert.match(runLine(texts, refused.r, []).text, /refused the update\. camera_conflict: taken/);
  refused.r.error = { code: 'unreachable', message: 'no answer' };
  assert.match(runLine(texts, refused.r, []).text, /may have been received/);

  const cut = run(['p1', 'p2']);
  cut.r.start();
  await flush();
  cut.r.stop();
  await flush();
  assert.deepEqual([cut.r.phase, cut.calls.length], ['stopped', 1]);

  const after = run(['p1', 'p2']);
  after.r.start();
  await flush();
  after.calls[0].resolve(job('j1', 'queued'));
  await flush();
  after.r.stop(); // the job goes on, the second part is not sent
  assert.deepEqual([after.r.phase, after.r.unsent], ['waiting', false]);
  after.r.onJob(job('j1', 'committed'));
  await flush();
  assert.deepEqual([after.r.phase, after.calls.length, after.log], ['stopped', 1, ['p1']]);
  assert.match(runLine(texts, after.r, []).text, /1 more were not sent/);

  const gone = run(['p1']);
  gone.r.start();
  await flush();
  gone.calls[0].resolve(job('j1', 'queued'));
  await flush();
  gone.r.onGone('other', { code: 'job_not_found', message: 'x' });
  assert.equal(gone.r.phase, 'waiting');
  gone.r.onGone('j1', { code: 'job_not_found', message: 'x' });
  assert.equal(gone.r.phase, 'failed');
  assert.match(runLine(texts, gone.r, []).text, /not known/);
});

test('what to try comes from the reasons, the turning camera first unless poses were sent', () => {
  const input = (reason, status = 'rejected') => ({ name: 'a', status, reason });
  assert.deepEqual(adviceKeys([input('no_overlap'), input('blur'), input('few_features'), input('plain')], [], false), ['turning', 'overlap', 'texture', 'blur']);
  assert.deepEqual(adviceKeys([input('no_overlap')], [], true), ['overlap']);
  assert.deepEqual(adviceKeys([input('prior_conflict')], ['prior_frames_rejected'], true), ['priors']);
  assert.deepEqual(adviceKeys([], ['rotation_inconsistent'], false), ['turning', 'camera']);
  assert.deepEqual(adviceKeys([input(null, 'registered')]), []);
  assert.deepEqual(['map', 'camera'].map((t) => adviceKeys([], ['priors_not_level'], true, { tilt_of: t })), [['level_map'], ['level_camera']]);
  assert.deepEqual(adviceKeys([input('rotation_inconsistent')], [], false), ['turning', 'camera']);
  for (const r of ['too_close', 'duplicate', 'unusable_image', 'depth_inconsistent']) {
    const [key] = adviceKeys([input(r)], [], true);
    assert.ok(texts.advice[key], r);
  }
});

test('a job that made no map says so; one of a map that exists does not', () => {
  assert.equal(jobOutcome(job('j', 'rejected'), [{ name: 'other' }]).noMap, true);
  assert.equal(jobOutcome(job('j', 'cancelled'), [{ name: 'm' }]).noMap, false);
  assert.equal(jobOutcome(job('j', 'rejected', { base_version: 3 }), []).noMap, false); // a map deleted since
  assert.equal(jobOutcome(job('j', 'rejected'), null).noMap, false); // the maps are not read yet
  assert.equal(jobOutcome(job('j', 'committed'), []), null);
  assert.equal(jobOutcome(job('j', 'queued'), []), null);
});

test('the check tells the counts, whether it would be accepted, and each image in plain words', () => {
  const dry = (accepted, failed) => ({ quality: { accepted, failed_checks: failed }, frames: [
    { name: 'a', predicted_status: 'registered', predicted_reason: null }, { name: 'b', predicted_status: 'rejected', predicted_reason: 'blur' }] });
  const ok = checkSummary(texts, dry(true, []), { isNew: true, priors: false });
  assert.match(ok.lines[0], /would be accepted\. .*: 1 of 2\.$/);
  assert.deepEqual(ok.advice, ['blur']);
  assert.deepEqual(ok.rows.map((r) => r.text), ['Will be placed in the map', 'Will be rejected: it is blurred']);
  const no = checkSummary(texts, dry(false, ['hard_limit']), { isNew: true, priors: false });
  assert.match(no.lines[0], /no map created/);
  assert.equal(no.lines[1], texts.failed_checks.hard_limit);
  assert.match(checkSummary(texts, dry(false, []), { isNew: false, priors: false }).lines[0], /left as it is/);
  assert.equal(ok.uncertain, null);
  const unsure = dry(true, []);
  for (const f of unsure.frames) f.prediction_uncertain = true;
  unsure.frames[1].predicted_reason = 'rotation_inconsistent';
  const may = checkSummary(texts, unsure, { isNew: true, priors: false });
  assert.match(may.uncertain, /uncertain prediction: 2\. .*full pose check may change whether the update is accepted/);
  assert.deepEqual(may.rows.map((r) => r.text), ['Will be placed in the map (uncertain)', `Will be rejected: ${texts.predicted_reason.rotation_inconsistent} (uncertain)`]);
});

test('priors that are not level: the check and the job say by how much, the limit and what to correct', () => {
  const quality = { accepted: false, failed_checks: ['priors_not_level'], prior_gravity: { angle_deg: 15.23, limit_deg: 10, state: 'tilted', tilt_of: 'camera', up: [-0.26, 0, 0.96], frames: 8, agreeing: 7 } };
  const no = checkSummary(texts, { quality, frames: [] }, { isNew: true, priors: true });
  assert.equal(no.lines[1], texts.failed_checks.priors_not_level);
  assert.equal(no.lines[2], 'The poses sent are 15.2° from level (limit 10.0°), by the gravity 7 of 8 photos show. A map made with them would be tilted.');
  assert.deepEqual(no.advice, ['level_camera']);
  assert.deepEqual(jobOutcome({ ...job('j', 'rejected'), quality, inputs: [] }, []), { noMap: true, advice: ['level_camera'] });
  // a weak estimate beyond the limit warns; one within it, or none, says nothing
  const told = (g) => levelWarning(texts, { prior_gravity: g && { ...quality.prior_gravity, ...g } });
  assert.deepEqual([told({ state: 'weak', agreeing: 3 }).tone, told({}).tone], ['warn', 'error']);
  assert.match(told({ state: 'weak', agreeing: 3 }).text, /only 3 of 8 photos agree/);
  assert.match(levelWarning(texts, { prior_gravity: { angle_deg: 44.981, limit_deg: 10, state: 'unchecked' } }).text, /probably tilted: its first poses are 45\.0° .* \(limit 10\.0°\)/);
  for (const g of [null, { state: 'level', angle_deg: 3 }, { state: 'weak', angle_deg: 10 }]) assert.equal(told(g), null);
  assert.equal(levelWarning(texts, null), null);
});

test('every {name} of a text is filled in by its use', () => {
  assert.equal(say(texts, 'delete_type', { map: '{x}$&' }), 'Type {x}$& to confirm');
  assert.deepEqual(activeJobs({ jobs: [job('a', 'queued'), job('b', 'committed'), { ...job('c', 'fusing'), map: 'n' }] }, 'm').map((j) => j.job_id), ['a']);
  assert.equal(activeJobs(null).length, 0);
});

class FakeRequest {
  constructor(answer) { this.answer = answer; this.upload = {}; }
  open(method, path) { this.asked = [method, path]; }
  send(body) { this.body = body; Object.assign(this, this.answer); queueMicrotask(() => (this.answer.status ? this.onload() : this.onerror())); }
  abort() { this.onabort(); }
}

test('the write function sends the writes of §12 alone and types the errors', async () => {
  const x = new FakeRequest({ status: 202, responseText: '{"job_id":"j"}' });
  const seen = [];
  const answer = send(...writes.update('a/b'), { body: 'B', request: () => x, onProgress: (a, b) => seen.push([a, b]) });
  x.upload.onprogress({ loaded: 1, total: 2 });
  assert.deepEqual(await answer, { status: 202, body: { job_id: 'j' } });
  assert.deepEqual([x.asked, x.body, seen], [['POST', '/api/maps/a%2Fb/updates'], 'B', [[1, 2]]]);
  assert.deepEqual(await send(...writes.deleteMap('m'), { request: () => new FakeRequest({ status: 204, responseText: '' }) }), { status: 204, body: null });
  const error = (status, responseText) => send(...writes.cancelJob('j'), { request: () => new FakeRequest({ status, responseText }) }).then(() => null, (e) => [e.code, e.message, e.status]);
  assert.deepEqual(await error(409, '{"error":{"code":"map_busy","message":"a job"}}'), ['map_busy', 'a job', 409]);
  assert.deepEqual(await error(502, '<html>'), ['http_502', 'HTTP 502', 502]);
  assert.equal((await error(0, ''))[0], 'unreachable');
  const stop = new AbortController();
  const hung = new FakeRequest({});
  hung.send = () => {};
  const cut = send(...writes.check('m'), { request: () => hung, signal: stop.signal });
  stop.abort();
  await assert.rejects(cut, { name: 'AbortError' });
  await assert.rejects(send(...writes.check('m'), { request: () => hung, signal: stop.signal }), { name: 'AbortError' });
  for (const [m, p] of [['POST', '/api/maps/m/revert'], ['POST', '/api/maps/m/locate'], ['POST', '/api/frames/analyse'], ['DELETE', '/api/maps/m/versions'], ['GET', '/api/maps'], ['PUT', '/api/maps/m']]) {
    assert.equal(isWrite(m, p), false, p);
    await assert.rejects(send(m, p, { request: () => assert.fail('sent') }), /never sends/);
  }
});

test('the reads kept of a deleted map are forgotten, the others stay', async () => {
  const loader = new Loader(async (path) => ({ body: path }));
  for (const key of ['m|1|frames', 'n|1|frames']) loader.cache.set(key, { state: 'ok', body: key });
  loader.forget((key) => key.startsWith('m|'));
  assert.deepEqual([...loader.cache.keys()], ['n|1|frames']);
});
