// The input images (ui.md §13), with no page element: the cameras of the images the operator
// located together, from the locate's answer and then from the job that adds them to the map, and
// the plain words of their panel. The pose and the words of an image of a job serve the last cameras too
// (last_camera.mjs).

import { degrees, metres } from './format.mjs';
import { poseAngles } from './geom.mjs';
import { JOB_ACTIVE, listOf, words } from './fields.mjs';
import { say } from './compose.mjs';

// A camera's pose from a locate's result or a job's input, with the updated_at it holds at.
export function poseOf(record, at) {
  return { T: record.T_map_cam, sigmaPos: record.sigma_pos_m, sigmaRot: record.sigma_rot_deg, at };
}

// Whether a job's input has a committed pose, when its job committed (api.md §4).
export function placed(input) {
  return input.status !== 'rejected' && Array.isArray(input.T_map_cam);
}

export class LocatedImage {
  // `body` the Locate answer, `camera` the camera the image was sent with.
  constructor({ map, name, camera, body }) {
    const result = listOf(body, 'frames').find((f) => f.name === name) ?? null;
    const located = Boolean(result) && result.status === 'located' && Array.isArray(result.T_map_cam);
    // `pose` is what is drawn: that of poseOf, `from` 'locate' or 'job'; or null
    Object.assign(this, { map, name, camera, body, result, located, job: null, lost: null,
      pose: located ? { ...poseOf(result, body.updated_at), from: 'locate' } : null });
    if (body.job) {
      this.job = body.job;
      this.onJob(body.job);
    }
  }

  // The id of the job to poll: that of an update still under way.
  get waiting() {
    return this.job && !this.lost && JOB_ACTIVE.includes(this.job.state) ? this.job.job_id : null;
  }

  // The image's own status in its job, or null.
  get input() {
    return listOf(this.job, 'inputs').find((i) => i.name === this.name) ?? null;
  }

  // What the job's poll read. Only a commit that holds a pose for the image moves the camera: the
  // pose a rejected job would have committed (api.md §4) is not one.
  onJob(job) {
    if (!this.job || job.job_id !== this.job.job_id || (this.pose && this.pose.from === 'job')) return;
    this.job = job;
    const { input } = this;
    if (job.state !== 'committed' || !input || !placed(input)) return;
    this.pose = { ...poseOf(input, job.updated_at), from: 'job' };
  }

  // The job is no longer kept: what became of it cannot be read.
  onGone(id, error) {
    if (this.waiting === id) this.lost = error;
  }

  // The camera as the views draw it, or null: stale once the map (`reads`, reads.mjs) has changed
  // since its pose, uncertain when its job kept it at its prior.
  mark(reads) {
    return this.pose && { kind: 'image', id: this.name, name: this.name, pose: this.pose, camera: this.camera, lensKnown: true,
      stale: reads.stale(this.pose.at), uncertain: this.pose.from === 'job' && this.input.status === 'kept_at_prior' };
  }
}

// The images of one locate, which share its answer and its job. `images` lists {name, camera} in
// the order sent; `added` is called once the job has committed any of them.
export class LocatedImages {
  constructor({ map, images, body, added = () => {} }) {
    Object.assign(this, { map, body, added, items: images.map((i) => new LocatedImage({ map, ...i, body })) });
    this.part = this.items.find((i) => i.pose) ?? this.items[0]; // the image whose part is shown
    this.tellAdded();
  }

  get job() {
    return this.items[0].job;
  }

  get waiting() {
    return this.items[0].waiting;
  }

  onJob(job) {
    for (const i of this.items) i.onJob(job);
    this.tellAdded();
  }

  onGone(id, error) {
    for (const i of this.items) i.onGone(id, error);
  }

  tellAdded() {
    if (!this.items.some((i) => i.pose && i.pose.from === 'job')) return;
    this.added();
    this.added = () => {};
  }

  // The image whose part the panel shows: the one last chosen, by the page's selection `select`.
  shown(select) {
    if (select && select.kind === 'image') this.part = this.items.find((i) => i.name === select.id) ?? this.part;
    return this.part;
  }

  marks(reads) {
    return this.items.map((i) => i.mark(reads)).filter(Boolean);
  }
}

const countLocated = (images) => images.items.filter((i) => i.located).length;
const line = (texts, images, n, key, vars = {}) => ({ tone: n === images.items.length ? 'good' : n ? 'warn' : 'bad', text: say(texts, key, { n, of: images.items.length, ...vars }).trim() });

// The one line that tells what came of a locate's images: an image alone by its own line, several
// by how many were located or, once their job has ended, added.
export function imagesOutcome(texts, images) {
  const { items, job, waiting } = images;
  if (items.length === 1) return locatedOutcome(texts, items[0]);
  const { lost } = items[0];
  if (lost) return line(texts, images, 0, 'located_many_job_lost', { error: `${lost.code}: ${lost.message}` });
  if (job && !waiting && job.state !== 'committed') return line(texts, images, 0, 'located_many_not_added', { why: notAdded(texts, { job, input: null }) });
  if (job && !waiting) return line(texts, images, items.filter((i) => i.pose && i.pose.from === 'job').length, 'located_many_added');
  return line(texts, images, countLocated(images), 'located_many_in');
}

// The lines above the list of several images (ui.md §13): how many were located and, once their
// job has ended, what it did.
export function listLines(texts, images) {
  const n = line(texts, images, countLocated(images), 'located_many_in');
  return images.job && !images.waiting ? [n, imagesOutcome(texts, images)] : [n];
}

// The image's own line in that list: whether it was located, also when the job did not add it.
export function rowOutcome(texts, image) {
  const { name, job, pose } = image;
  if (!job || image.waiting || (pose && pose.from === 'job')) return locatedOutcome(texts, image);
  if (image.lost) return locateOutcome(texts, image); // the line above tells the lost job
  return { tone: 'bad', text: say(texts, image.located ? 'located_row_in' : 'located_row_rejected', { name, why: notAdded(texts, image) }).trim() };
}

// What the locate said of an image, whatever its job did: {tone, text}.
function locateOutcome(texts, { name, result, located: found }) {
  const reason = result && result.reason ? words(texts, 'locate_reason', result.reason) : '';
  return { tone: found ? 'good' : 'bad', text: say(texts, found ? 'located_in' : 'located_rejected', { name, reason }).trim() };
}

// The one line that tells what came of an image's locate, or later of its job: {tone, text}.
export function locatedOutcome(texts, image) {
  const { name, job, pose } = image;
  const own = (tone, key, vars = {}) => ({ tone, text: say(texts, key, { name, ...vars }).trim() });
  if (image.lost) return own('bad', 'located_job_lost', { error: `${image.lost.code}: ${image.lost.message}` });
  if (pose && pose.from === 'job') return own('good', 'located_added');
  if (job && !image.waiting) return own('bad', 'located_not_added', { why: notAdded(texts, image) });
  return locateOutcome(texts, image);
}

// Why the job added no image: its state, its error, the image's own status and the failed checks.
function notAdded(texts, { job, input }) {
  return [job.state === 'committed' ? null : words(texts, 'job_state', job.state),
    job.error ? `${job.error.code}: ${job.error.message}` : null,
    input && input.status === 'rejected' ? statusWords(texts, input) : null,
    ...listOf(job.quality, 'failed_checks').map((c) => words(texts, 'failed_checks', c))].filter(Boolean).join(' ');
}

// What became of an image of a job: its status, reason and detail in plain words. A reason
// ("because …") ends the sentence of the status.
export function statusWords(texts, input) {
  return ['status', 'reason', 'detail'].filter((k) => input[k]).map((k) => words(texts, k, input[k])).join(' ').replace(/\. because /, ', because ');
}

// Every line of the image's panel (ui.md §13), the outcome first, as {tone, text}; `stale` as its
// mark's.
export function locatedLines(texts, image, stale = false) {
  const { result, pose, job } = image;
  const out = [locatedOutcome(texts, image)];
  const add = (tone, key, vars = {}) => out.push({ tone, text: say(texts, key, vars) });
  const byJob = pose !== null && pose.from === 'job';
  if (byJob) out.push({ tone: image.input.status === 'registered' ? 'info' : 'warn', text: statusWords(texts, image.input) });
  if (job && !byJob && !image.waiting) {
    if (pose) add('info', 'located_pose_stays');
    else if (result && result.reason) add('info', 'located_rejected', { name: image.name, reason: words(texts, 'locate_reason', result.reason) });
  }
  if (image.waiting) add('info', 'located_adding', { state: words(texts, 'job_state', job.state) });
  if (stale) add('warn', 'located_stale');
  const other = result && result.ambiguity;
  if (other) {
    add('warn', 'located_ambiguous', { distance: metres(other.pos_m), angle: degrees(other.rot_deg) });
    if (other.outside_prior) add('info', 'located_ambiguous_prior');
    if (byJob) add('info', 'located_ambiguous_locate');
  }
  return out;
}

// A camera's pose as rows of a panel (ui.md §6), each value with its sigma beside it (§9 of the
// high-level spec); `floorZ` the summary's floor_z_m, null when it is not known.
export function poseRows({ T, sigmaPos, sigmaRot }, floorZ = null) {
  const a = poseAngles(T, floorZ);
  const pos = ` ± ${metres(sigmaPos)}`;
  const rot = ` ± ${degrees(sigmaRot)}`;
  return [
    ['position x, y, z', `${metres(a.x)}, ${metres(a.y)}, ${metres(a.z)}${pos}`],
    ['height above floor', a.height === null ? metres(null) : `${metres(a.height)}${pos}`],
    ['heading', a.heading === null ? '— (looking within 5° of vertical)' : `${degrees(a.heading)}${rot} counter-clockwise from +x`],
    ['pitch', `${degrees(a.pitch)}${rot} (positive upward)`],
    ['roll', `${degrees(a.roll)}${rot} (0: image horizontal level)`],
  ].map(([key, text]) => ({ key, text, known: true }));
}
