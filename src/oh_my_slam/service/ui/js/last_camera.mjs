// The last camera (ui.md §14), with no page element: which image of which job of the selected map
// it is, from the map's job list and that one job; whether it is stale; the plain
// words of the line beside its switch and of its panel.

import { age, instant } from './format.mjs';
import { later, listOf } from './fields.mjs';
import { say } from './compose.mjs';
import { placed, poseOf, statusWords } from './located.mjs';

// The id of the camera as a selection: the one there is, whatever image it is of.
export const LAST = 'last';

const committed = (job, created) => job.state === 'committed' && Boolean(job.updated_at) && !later(created, job.updated_at);

// Whether a job list's entry placed an image: one of its status counts but `rejected`.
const placedOne = (job) => Object.entries(job.statuses || {}).some(([status, n]) => status !== 'rejected' && n > 0);

// Of a job list, the committed job of the map made at `created` (its created_at: an earlier job is
// a deleted map's) that placed an image last, or null.
export function lastUpdate(jobs, created = null) {
  return jobs.filter((j) => committed(j, created) && placedOne(j))
    .reduce((best, j) => (best && !later(j.updated_at, best.updated_at) ? best : j), null);
}

// The image of a job whose camera is shown: the last one it placed, in request order; or null.
export function lastInput(job) {
  return listOf(job, 'inputs').filter(placed).at(-1) ?? null;
}

export class LastCamera {
  constructor() {
    this.on = true; // the operator's switch, for every map and both views
    this.reset();
  }

  // Another map, or the same name made again: nothing of the one before is kept.
  reset() {
    this.list = null; // the map's job list
    this.created = null; // the map's created_at when the list was read
    this.listError = null; // the last failed read of it, until one answers
    this.chosen = null; // the entry of the job whose image is the last
    this.shown = null; // {job, input}: the job read and its image
    this.jobError = null;
  }

  // The map's job list was read. The camera drawn stays until the job chosen now is read; it goes
  // away when its own job has left the list.
  onList(list, created) {
    const before = this.chosen;
    Object.assign(this, { list, created, listError: null, chosen: lastUpdate(listOf(list, 'jobs'), created) });
    if (!before || !this.chosen || before.job_id !== this.chosen.job_id) this.jobError = null;
    if (this.shown && !(this.chosen && listOf(list, 'jobs').some((j) => j.job_id === this.shown.job.job_id))) this.shown = null;
  }

  // The id of the job to read, or null: the one chosen, until it is read.
  get wanted() {
    return this.chosen && !(this.shown && this.shown.job.job_id === this.chosen.job_id) ? this.chosen.job_id : null;
  }

  // A job was read (or `undefined`): it counts when it is the one chosen, its commit in it.
  onJob(job) {
    if (!job || job.job_id !== this.wanted || job.state !== 'committed') return;
    this.shown = { job, input: lastInput(job) };
    this.jobError = null;
  }

  // The camera as the views draw it (as LocatedImage.mark), or null. It is stale while the map is
  // newer than every job of the list it was chosen from, or its newer update is still being read.
  mark(reads) {
    if (!this.on || !this.shown || !this.shown.input) return null;
    const { job, input } = this.shown;
    return { kind: LAST, id: LAST, name: input.name, pose: poseOf(input, job.updated_at),
      stale: this.wanted !== null || listOf(this.list, 'jobs').every((j) => reads.stale(j.updated_at)), uncertain: input.status === 'kept_at_prior' };
  }

  // Why there is no last camera: the first reason that holds, as {key, vars} of `say`.
  get none() {
    const error = this.list ? this.jobError : this.listError;
    if (error) return { key: 'last_unread', vars: { error: `${error.code}: ${error.message}` } };
    if (!this.list || this.wanted) return { key: 'last_reading' };
    if (this.list.truncated) return { key: 'last_none_listed' };
    return { key: listOf(this.list, 'jobs').some((j) => committed(j, this.created)) ? 'last_none_placed' : 'last_none_recent' };
  }
}

// The line beside the switch: the image's name and the update's age, or why there is none.
export function lastLine(texts, last, mark, now = Date.now()) {
  if (!mark) return say(texts, last.none.key, last.none.vars);
  return say(texts, mark.stale ? 'last_line_stale' : 'last_line', { name: mark.name, age: age((now - Date.parse(mark.pose.at)) / 1000) });
}

// The lines of the camera's panel, as {tone, text}.
export function lastLines(texts, last, mark, now = Date.now()) {
  const { input, job } = last.shown;
  const line = (tone, key, vars) => ({ tone, text: say(texts, key, vars) });
  return [{ tone: input.status === 'registered' ? 'info' : 'warn', text: statusWords(texts, input) },
    line('info', 'last_updated', { at: instant(job.updated_at, now) }),
    mark.stale ? line('warn', 'last_stale') : null].filter(Boolean);
}

// A camera on a view, either one: its name there, its state in words beside the dash of its mark.
export function cameraLabel({ name, stale, uncertain }) {
  const more = [uncertain ? 'not confirmed' : null, stale ? 'stale' : null].filter(Boolean).join(', ');
  return more ? `${name} (${more})` : name;
}

// The camera a click selects, as [kind, id], or null: of the input images' nearer than `near(camera)`
// the nearest by `distance(camera)`, in pixels (of two as near, the one drawn on top); the last
// camera only where no input image's is (ui.md §14).
export function pickCamera(cameras, distance, near) {
  const best = (some) => some.map((c) => [distance(c), c]).filter(([d, c]) => d < near(c))
    .reduce((a, b) => (a && a[0] < b[0] ? a : b), null);
  const hit = best(cameras.filter((c) => c.kind !== LAST)) ?? best(cameras.filter((c) => c.kind === LAST));
  return hit && [hit[1].kind, hit[1].id];
}

// One camera of each look, for a legend: input images drawn alike share an entry.
export function drawnAlike(cameras) {
  const look = (c) => [c.kind, c.stale, c.uncertain].join();
  return cameras.filter((c, i) => cameras.findIndex((d) => look(d) === look(c)) === i);
}

// A camera in a legend: what it is, how its mark is drawn (null: solid) and why.
export function cameraWords({ kind, stale, uncertain }) {
  return {
    what: kind === LAST ? "last camera: that of the map's last update" : 'input image: its camera',
    dash: stale && uncertain ? 'dash-dotted' : stale ? 'dashed' : uncertain ? 'dotted' : null,
    why: [uncertain ? 'its pose not confirmed by the images' : null, stale ? 'stale: the map has changed since' : null].filter(Boolean).join('; '),
  };
}
