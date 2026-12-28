// The logic of the console's writes (ui.md §12) and of the request that locates an image (§13),
// with no page element: when a write may be sent
// and why not, the checks of what the operator typed, the update request and its parts, the
// run of an update sent in one or several requests, and the plain words of its outcome.

import { cameraOf, typed } from './images.mjs';
import { JOB_ACTIVE, has, levelWarning, listOf, words } from './fields.mjs';

// The service's cap of one request's body (app.UPLOAD_CAP_BYTES), and what the form keeps free
// of it for the multipart headers.
export const UPLOAD_CAP_BYTES = 512 * 1024 * 1024;
const HEADERS_BYTES = 1024 * 1024;
const FRAME_BYTES = 2048; // a frame's JSON with a prior, and its part's headers

// The text `key` of the texts file's `write`, its {names} replaced by `vars`.
export function say(texts, key, vars = {}) {
  return words(texts, 'write', key).replace(/\{(\w+)\}/g, (all, k) => (has(vars, k) ? String(vars[k]) : all));
}

// -- when a write may be sent -----------------------------------------------------------------

// The groups each write needs: one of each inner list in `capabilities`.
const NEEDS = {
  update: [['O1'], ['O3', 'O3-jobs']],
  check: [['O10']],
  remove: [['O2']],
  cancel: [['O3', 'O3-jobs']],
  locate: [['O5']], // it runs no model
};

// Why `write` cannot be sent now, as {key, vars} of `say`, or null: the service does not answer,
// lacks the group, or, for what runs models, its inference server is not ready.
export function writeOff(write, { health, down }) {
  if (down) return { key: 'off_down' };
  if (!health) return { key: 'off_unknown' };
  if (Array.isArray(health.capabilities)) {
    const missing = NEEDS[write].find((any) => !any.some((g) => health.capabilities.includes(g)));
    if (missing) return { key: 'off_group', vars: { group: missing.join(' or ') } };
  }
  const state = health.inference ? health.inference.state : null;
  if ((write === 'update' || write === 'check') && !['ready', 'degraded'].includes(state)) {
    return { key: 'off_inference', vars: { state: state ?? 'unknown' } };
  }
  return null;
}

// The queued and running jobs of map `name` (null: of every map) in a job list's body.
export function activeJobs(body, name = null) {
  return listOf(body, 'jobs').filter((j) => JOB_ACTIVE.includes(j.state) && (name === null || j.map === name));
}

// -- what the operator typed --------------------------------------------------------------------

export const MAP_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/; // service.store.NAME

// Why `name` cannot be a new map's, as a key of `say`, or null. `names`: the maps there are, and
// those a queued or running job is making. A name that differs by case alone is refused: on a
// disk that ignores case (macOS) it is the same map.
export function nameProblem(name, names) {
  if (name === '') return 'name_missing';
  if (!MAP_NAME.test(name)) return 'name_invalid';
  if (names.includes(name)) return 'name_taken';
  return names.some((n) => n.toLowerCase() === name.toLowerCase()) ? 'name_case' : null;
}

// The frames' names: each file's, a repeated one with a number (`a.jpg`, `a (2).jpg`).
export function frameNames(files) {
  const used = new Set();
  return files.map((file) => {
    const dot = file.lastIndexOf('.');
    const [stem, ext] = dot > 0 ? [file.slice(0, dot), file.slice(dot)] : [file, ''];
    let name = file;
    for (let n = 2; used.has(name); n++) name = `${stem} (${n})${ext}`;
    used.add(name);
    return name;
  });
}

// Labels typed one a line or between commas: {labels, problem}, checked as api.schema.json does.
export function parseLabels(text) {
  const labels = [...new Set(String(text ?? '').split(/[\n,]/).map((s) => s.trim()).filter(Boolean))];
  const bad = labels.length > 64 || labels.some((s) => [...s].length > 64);
  return { labels, problem: bad ? 'labels_invalid' : null };
}

// The camera height typed and its sigma: {height, sigma, problem}; null values when left empty.
export function parseHeight(heightText, sigmaText) {
  const blank = (t) => String(t ?? '').trim() === '';
  const height = typed(heightText), sigma = typed(sigmaText);
  const bad = (!blank(heightText) && !(height > 0)) || (!blank(sigmaText) && (sigma === null || sigma < 0)) || (height === null && !blank(sigmaText));
  return { height, sigma, problem: bad ? 'height_invalid' : null };
}

const PRIOR_SIGMAS = ['sigma_pos_m', 'sigma_rot_deg', 'sigma_tilt_deg'];
const PRIOR_FIELDS = ['trust', 'T_map_cam', ...PRIOR_SIGMAS, 'odometry_epoch'];

// What is wrong with a Prior (api.schema.json), in words, or null.
export function priorProblem(p) {
  if (!p || typeof p !== 'object' || Array.isArray(p)) return 'is not an object';
  const extra = Object.keys(p).find((k) => !PRIOR_FIELDS.includes(k));
  if (extra !== undefined) return `has an unknown field ${extra}`;
  if (!['metric', 'drifting', 'none'].includes(p.trust)) return 'needs trust: metric, drifting or none';
  if (p.trust !== 'none' && !has(p, 'T_map_cam')) return `needs T_map_cam with trust ${p.trust}`;
  if (has(p, 'T_map_cam') && !isRigid(p.T_map_cam)) return 'has a T_map_cam that is not a 4 x 4 rigid pose (rows, orthonormal rotation, last row 0 0 0 1)';
  const sigma = PRIOR_SIGMAS.find((k) => has(p, k) && !(typeof p[k] === 'number' && p[k] >= 0));
  if (sigma) return `needs ${sigma} to be a number, 0 or more`;
  if (has(p, 'odometry_epoch') && !(Number.isInteger(p.odometry_epoch) && p.odometry_epoch >= 0)) return 'needs odometry_epoch to be a whole number, 0 or more';
  return null;
}

// Whether T is a rigid 4 x 4 transform, within the service's tolerance (app.ROTATION_TOLERANCE).
function isRigid(T) {
  const near = (a, b) => Math.abs(a - b) <= 1e-3;
  if (!Array.isArray(T) || T.length !== 4 || !T.every((r) => Array.isArray(r) && r.length === 4 && r.every(Number.isFinite))) return false;
  if (!T[3].every((x, i) => near(x, i === 3 ? 1 : 0))) return false;
  const c = [0, 1, 2].map((j) => [T[0][j], T[1][j], T[2][j]]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (![0, 1, 2].every((i) => [0, 1, 2].every((j) => near(dot(c[i], c[j]), i === j ? 1 : 0)))) return false;
  const [a, b, d] = c;
  return dot(a, [b[1] * d[2] - b[2] * d[1], b[2] * d[0] - b[0] * d[2], b[0] * d[1] - b[1] * d[0]]) > 0;
}

// A priors file (a JSON object, image file name -> Prior): {priors: Map, problems: [text]}.
export function parsePriors(text) {
  let doc;
  try {
    doc = JSON.parse(text);
  } catch (exc) {
    return { priors: new Map(), problems: [`it is not JSON (${exc.message})`] };
  }
  if (!doc || typeof doc !== 'object' || Array.isArray(doc)) return { priors: new Map(), problems: ['it is not a JSON object of image names'] };
  const entries = Object.entries(doc);
  const problems = entries.map(([name, p]) => [name, priorProblem(p)]).filter(([, why]) => why).map(([name, why]) => `the prior of ${name} ${why}`);
  if (!entries.length) problems.push('it names no image');
  return { priors: new Map(entries), problems };
}

// -- the request ----------------------------------------------------------------------------------

// The cameras of the groups by their choices: {ids: group key -> camera id, cameras: id -> Camera
// to send, problems: group key -> key of `say`}.
export function chooseCameras(groups, choices) {
  const out = { ids: new Map(), cameras: {}, problems: new Map() };
  for (const g of groups) {
    const c = cameraOf(g, choices.get(g.key));
    if (c.problem) {
      out.problems.set(g.key, c.problem);
    } else {
      out.ids.set(g.key, c.id);
      if (c.camera) out.cameras[c.id] = c.camera;
    }
  }
  return out;
}

// The UpdateRequest (api.md §3-§4) of `frames` {name, cameraId, prior}, in request order, frame i
// with the image part `image<i>`. The camera height goes on each frame, never on the camera, so
// it applies with a camera the map knows too and redefines none.
export function updateRequest(frames, { cameras = {}, labels = [], height = null, sigma = null } = {}) {
  const used = new Set(frames.map((f) => f.cameraId));
  const sent = Object.fromEntries(Object.entries(cameras).filter(([id]) => used.has(id)));
  return {
    ...(Object.keys(sent).length ? { cameras: sent } : {}),
    frames: frames.map((f, i) => ({
      name: f.name, image: `image${i}`, camera_id: f.cameraId,
      ...(f.prior ? { prior: f.prior } : {}),
      ...(height === null ? {} : { height_above_floor_m: height, ...(sigma === null ? {} : { height_sigma_m: sigma }) }),
    })),
    ...(labels.length ? { labels } : {}),
  };
}

// The LocateRequest (api.md §6) of `frames`, made as an update's; with `update` they are also added
// to the map (ui.md §13).
export function locateRequest(frames, { cameras, height, sigma, update }) {
  return { ...updateRequest(frames, { cameras, height, sigma }), ...(update ? { update_map: true } : {}) };
}

// The multipart body (api.md §1) of a request and its images' Blobs, in frame order.
export function multipart(request, blobs) {
  const form = new FormData();
  form.append('request', JSON.stringify(request));
  blobs.forEach((b, i) => form.append(`image${i}`, b, `image${i}`));
  return form;
}

// The images of `sizes` bytes split, in order, into requests under the service's cap: lists of
// indices. An image larger than the cap is alone in its request, which the service refuses.
export function splitParts(sizes, cap = UPLOAD_CAP_BYTES) {
  const room = cap - HEADERS_BYTES;
  const parts = [];
  let total = Infinity;
  sizes.forEach((size, i) => {
    const bytes = size + FRAME_BYTES;
    if (total + bytes > room) {
      parts.push([]);
      total = 0;
    }
    parts.at(-1).push(i);
    total += bytes;
  });
  return parts;
}

// Whether the images of `sizes` bytes go in one request under the service's cap.
export function fitsOne(sizes, cap = UPLOAD_CAP_BYTES) {
  return sizes.reduce((total, size) => total + size + FRAME_BYTES, 0) <= cap - HEADERS_BYTES;
}

// -- a run: one update sent in one or several requests -------------------------------------------

// The parts of an update sent in order, each once the job before it has committed; the run stops
// at the first that does not. `parts` are {items, body()}: body() answers a Promise of what
// `post(body, {signal, onProgress})` sends, whose answer is the Job. The page tells the run what
// its polls read (onJob, onGone). `phase`: 'sending', 'waiting' (for the job), 'done', 'failed' (`error`,
// a request refused or unanswered), 'ended' (`job` ended without a commit) or 'stopped'.
export class UpdateRun {
  constructor({ map, isNew, parts, post, changed = () => {}, committed = () => {} }) {
    Object.assign(this, { map, isNew, parts, post, changed, committed });
    this.at = 0;
    this.phase = 'sending';
    this.sent = 0; // the share of the request sent, 0 to 1
    this.job = null;
    this.jobs = []; // the committed parts' jobs
    this.error = null;
    this.lost = false; // its job is no longer kept: what became of it is not known
    this.stopAfter = false; // the operator asked to send no further part
    this.controller = null;
  }

  get active() {
    return this.phase === 'sending' || this.phase === 'waiting';
  }

  // Whether leaving the page now would leave images unsent.
  get unsent() {
    return this.phase === 'sending' || (this.phase === 'waiting' && !this.stopAfter && this.at + 1 < this.parts.length);
  }

  async start() {
    Object.assign(this, { phase: 'sending', sent: 0, job: null, controller: new AbortController() });
    this.changed();
    const { signal } = this.controller;
    try {
      const body = await this.parts[this.at].body();
      if (signal.aborted) throw Object.assign(new Error('stopped'), { name: 'AbortError' });
      const job = await this.post(body, { signal, onProgress: (sent, total) => {
        const share = total ? Math.floor((sent / total) * 100) / 100 : 0;
        if (share === this.sent) return;
        this.sent = share;
        this.changed();
      } });
      this.phase = 'waiting';
      this.job = job;
      this.onJob(job);
    } catch (exc) {
      if (exc && exc.name === 'AbortError') this.phase = 'stopped';
      else Object.assign(this, { phase: 'failed', error: exc });
    }
    this.changed();
  }

  onJob(job) {
    if (this.phase !== 'waiting' || job.job_id !== this.job.job_id) return;
    this.job = job;
    if (JOB_ACTIVE.includes(job.state)) return;
    if (job.state !== 'committed') {
      this.phase = 'ended';
      return;
    }
    this.jobs.push(job);
    const last = this.at + 1 >= this.parts.length;
    this.phase = last ? 'done' : this.stopAfter ? 'stopped' : 'sending';
    this.committed(this.parts[this.at], job);
    if (this.phase !== 'sending') return;
    this.at += 1;
    this.start();
  }

  // The job the run waits for is no longer kept: what became of it cannot be read.
  onGone(id, error) {
    if (this.phase === 'waiting' && this.job.job_id === id) Object.assign(this, { phase: 'failed', error, lost: true });
  }

  // Send nothing more: an upload is cut, a job already accepted goes on.
  stop() {
    if (this.phase === 'sending') this.controller.abort();
    else this.stopAfter = true;
    this.changed();
  }
}

// -- the outcome in plain words --------------------------------------------------------------------

// The inputs a dry run predicts (api.md §4 DryRunFrame), as input statuses, for the same words as
// a job's.
export function predictedInputs(dry) {
  return listOf(dry, 'frames').map((f) => ({ ...f, status: f.predicted_status, reason: f.predicted_reason, detail: null }));
}

// What a dry run predicts for an image, as one short line of the form (ui.md §12); the jobs view
// tells a job's inputs in full (fields.mjs frameLine).
export function predictedLine(texts, input) {
  const line = words(texts, 'predicted', input.status);
  const full = input.reason ? `${line}: ${words(texts, 'predicted_reason', input.reason)}` : line;
  return input.prediction_uncertain ? say(texts, 'check_uncertain_mark', { line: full }) : full;
}

// How many of `inputs` have each status, as "3 registered, 1 rejected".
export function statusCounts(inputs) {
  const n = new Map();
  for (const i of inputs) n.set(i.status, (n.get(i.status) ?? 0) + 1);
  return [...n].map(([k, v]) => `${v} ${k}`).join(', ');
}

// What to try when frames were not used: keys of the texts file's `advice`, the most general
// first. `inputs` are input statuses, `failed` the failed checks, `priors` whether any frame was
// sent with a prior (null: not known, a job's body does not say); `gravity` the quality report's
// prior_gravity.
export function adviceKeys(inputs, failed = [], priors = null, gravity = null) {
  const reasons = new Set(inputs.filter((i) => i.status !== 'registered').map((i) => i.reason));
  const out = [];
  const unplaced = reasons.has('no_overlap') || reasons.has('rotation_inconsistent') || failed.some((c) => ['hard_limit', 'rotation_inconsistent'].includes(c));
  if (unplaced && priors !== true) out.push('turning');
  if (reasons.has('no_overlap')) out.push('overlap');
  for (const [reason, key] of [['few_features', 'texture'], ['plain', 'texture'], ['blur', 'blur'], ['too_close', 'too_close'],
    ['prior_conflict', 'priors'], ['duplicate', 'duplicate'], ['unusable_image', 'unusable'], ['depth_inconsistent', 'depth']]) {
    if (reasons.has(reason) && !out.includes(key)) out.push(key);
  }
  if (failed.some((c) => ['prior_frames_rejected', 'max_prior_disagreement_deg'].includes(c)) && !out.includes('priors')) out.push('priors');
  if (failed.includes('priors_not_level')) out.push(gravity && gravity.tilt_of === 'camera' ? 'level_camera' : 'level_map');
  if (reasons.has('rotation_inconsistent') || failed.includes('rotation_inconsistent')) out.push('camera');
  return out;
}

// What a job that ended without a commit left, or null for any other: `noMap` when no map of its
// name exists, and the advice keys.
export function jobOutcome(job, maps, priors = null) {
  if (!job || !['rejected', 'cancelled', 'failed'].includes(job.state)) return null;
  const noMap = Array.isArray(maps) && !maps.some((m) => m.name === job.map);
  const advice = job.state === 'rejected' ? adviceKeys(listOf(job, 'inputs'), listOf(job.quality, 'failed_checks'), priors, job.quality && job.quality.prior_gravity) : [];
  return { noMap, advice };
}

// The lines a dry run's answer tells before its table: the counts, whether the update would be
// accepted, and what would refuse it; then the advice keys. `uncertain` warns that the full pose
// check may change that (null: no image's prediction is uncertain).
export function checkSummary(texts, dry, { isNew, priors }) {
  const inputs = predictedInputs(dry);
  const failed = listOf(dry.quality, 'failed_checks');
  const level = levelWarning(texts, dry.quality);
  const accepted = Boolean(dry.quality && dry.quality.accepted);
  const placed = inputs.filter((i) => ['registered', 'provisional'].includes(i.status)).length;
  const count = inputs.filter((i) => i.prediction_uncertain).length;
  return {
    accepted,
    uncertain: count ? say(texts, 'check_uncertain', { count }) : null,
    lines: [say(texts, accepted ? 'check_accepted' : isNew ? 'check_refused_new' : 'check_refused', { placed, of: inputs.length }),
      ...failed.map((c) => words(texts, 'failed_checks', c)), ...(level ? [level.text] : [])],
    advice: adviceKeys(inputs, failed, priors, dry.quality && dry.quality.prior_gravity),
    rows: inputs.map((i) => ({ name: i.name, status: i.status, text: predictedLine(texts, i) })),
  };
}

// One line on where a run is: {tone: 'info' | 'good' | 'bad', text, advice (keys)}.
export function runLine(texts, run, maps, priors) {
  const part = run.parts.length > 1 ? ` ${say(texts, 'run_part', { at: run.at + 1, of: run.parts.length })}` : '';
  const vars = { map: run.map, part, percent: Math.round(run.sent * 100), left: run.parts.length - run.at - 1 };
  const line = (tone, key, more = {}, advice = []) => ({ tone, text: say(texts, key, { ...vars, ...more }).trim(), advice });
  if (run.phase === 'sending') return line('info', run.sent < 1 ? 'run_sending' : 'run_sent');
  if (run.phase === 'waiting') return line('info', 'run_waiting', { state: words(texts, 'job_state', run.job.state) });
  if (run.phase === 'done') {
    return line('good', run.isNew ? 'run_created' : 'run_added', { counts: statusCounts(run.jobs.flatMap((j) => listOf(j, 'inputs'))) });
  }
  if (run.phase === 'stopped') return line('info', run.jobs.length ? 'run_stopped_after' : 'run_stopped');
  if (run.phase === 'failed') {
    const { code, message } = run.error;
    return line('bad', run.lost ? 'run_lost' : code === 'unreachable' ? 'run_unanswered' : 'run_refused', { error: `${code ?? 'error'}: ${message}` });
  }
  const { noMap, advice } = jobOutcome(run.job, maps, priors);
  return line('bad', noMap ? 'run_ended_no_map' : 'run_ended', { state: words(texts, 'job_state', run.job.state),
    error: run.job.error ? `${run.job.error.code}: ${run.job.error.message}` : '' }, advice);
}
