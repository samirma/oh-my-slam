// The input image (ui.md §13), with no page element: the camera of the one image the operator
// located, from the locate's answer and then from the job that adds the image to the map, and the
// plain words of its panel. The pose and the words of an image of a job serve the last camera too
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
  // `body` the Locate answer, `camera` the camera the image was sent with; `added` is called once
  // its job has committed the image.
  constructor({ map, name, camera, body, added = () => {} }) {
    const result = listOf(body, 'frames')[0] ?? null;
    const located = Boolean(result) && result.status === 'located' && Array.isArray(result.T_map_cam);
    // `pose` is what is drawn: that of poseOf, `from` 'locate' or 'job'; or null
    Object.assign(this, { map, name, camera, body, result, added, job: null, lost: null,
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
    this.added();
  }

  // The job is no longer kept: what became of it cannot be read.
  onGone(id, error) {
    if (this.waiting === id) this.lost = error;
  }

  // The camera as the views draw it, or null: stale once the map (`reads`, reads.mjs) has changed
  // since its pose.
  mark(reads) {
    return this.pose && { kind: 'image', id: this.name, name: this.name, pose: this.pose, camera: this.camera, stale: reads.stale(this.pose.at), uncertain: false };
  }
}

// The one line that tells what came of the locate, or later of its job: {tone, text}.
export function locatedOutcome(texts, image) {
  const { name, job, result, pose } = image;
  const line = (tone, key, vars = {}) => ({ tone, text: say(texts, key, { name, ...vars }).trim() });
  if (image.lost) return line('bad', 'located_job_lost', { error: `${image.lost.code}: ${image.lost.message}` });
  if (pose && pose.from === 'job') return line('good', 'located_added');
  if (job && !image.waiting) return line('bad', 'located_not_added', { why: notAdded(texts, image) });
  if (pose) return line('good', 'located_in');
  return line('bad', 'located_rejected', { reason: result && result.reason ? words(texts, 'locate_reason', result.reason) : '' });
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
