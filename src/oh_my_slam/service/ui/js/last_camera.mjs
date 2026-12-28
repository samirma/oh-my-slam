// The last cameras (ui.md §14), with no page element: which job of the selected map is its last
// update, from the map's job list and that one job; its images, the newest placed one of each
// camera, which is drawn, and whether they are stale; the plain words of the line beside their
// switch and of their panel. And what both views share of every camera they draw (ui.md §15): its
// name, whether it is written, what a click selects.

import { age, instant, metres } from './format.mjs';
import { has, later, listOf, words } from './fields.mjs';
import { FRUSTUM_M, NOMINAL_LENS, hull, outside } from './geom.mjs';
import { say } from './compose.mjs';
import { placed, poseOf, statusWords } from './located.mjs';

// The kind of the last cameras as a selection, and the id of their panel with no image chosen.
export const LAST = 'last';
export const NONE_CHOSEN = '';

const committed = (job, created) => job.state === 'committed' && Boolean(job.updated_at) && !later(created, job.updated_at);

// Whether a job list's entry placed an image: one of its status counts but `rejected`.
const placedOne = (job) => Object.entries(job.statuses || {}).some(([status, n]) => status !== 'rejected' && n > 0);

// Of a job list, the committed job of the map made at `created` (its created_at: an earlier job is
// a deleted map's) that placed an image last, or null.
export function lastUpdate(jobs, created = null) {
  return jobs.filter((j) => committed(j, created) && placedOne(j))
    .reduce((best, j) => (best && !later(j.updated_at, best.updated_at) ? best : j), null);
}

// The lens of the camera that took an image of a job (ui.md §15), from the map summary's `cameras`:
// the one its camera_id names; for a job without camera_id the map's only camera; null when these
// give none.
export function lensOf(input, cameras) {
  const all = cameras ?? {};
  const ids = has(input, 'camera_id') ? [input.camera_id] : Object.keys(all);
  const lens = ids.length === 1 && has(all, ids[0]) ? all[ids[0]] : null;
  return lens && ['fx', 'fy', 'cx', 'cy', 'width', 'height'].every((k) => Number.isFinite(lens[k])) ? lens : null;
}

// The camera that took an image of a job; those of a job without camera_id count as one's (null).
const cameraOf = (input) => input.camera_id ?? null;

export class LastCameras {
  constructor() {
    this.on = true; // the operator's switch, for every map and both views
    this.reset();
  }

  // Another map, or the same name made again: nothing of the one before is kept.
  reset() {
    this.list = null; // the map's job list
    this.created = null; // the map's created_at when the list was read
    this.listError = null; // the last failed read of it, until one answers
    this.chosen = null; // the entry of the job whose images are the last
    this.job = null; // the job read, whose images are the last
    this.jobError = null;
  }

  // The map's job list was read. The cameras drawn stay until the job chosen now is read; they go
  // away when their own job has left the list.
  onList(list, created) {
    const before = this.chosen;
    Object.assign(this, { list, created, listError: null, chosen: lastUpdate(listOf(list, 'jobs'), created) });
    if (!before || !this.chosen || before.job_id !== this.chosen.job_id) this.jobError = null;
    if (this.job && !(this.chosen && listOf(list, 'jobs').some((j) => j.job_id === this.job.job_id))) this.job = null;
  }

  // The id of the job to read, or null: the one chosen, until it is read.
  get wanted() {
    return this.chosen && !(this.job && this.job.job_id === this.chosen.job_id) ? this.chosen.job_id : null;
  }

  // A job was read (or `undefined`): it counts when it is the one chosen, its commit in it.
  onJob(job) {
    if (!job || job.job_id !== this.wanted || job.state !== 'committed') return;
    this.job = job;
    this.jobError = null;
  }

  // The images of the update in request order, as {id, input, pose}, `pose` null for one that was
  // not placed. The id, that of the selection, holds the job's: the image chosen of one update is
  // none of the next one's.
  get items() {
    return listOf(this.job, 'inputs').map((input, i) => ({ id: `${this.job.job_id}/${i}`, input, pose: placed(input) ? poseOf(input, this.job.updated_at) : null }));
  }

  // The image drawn of each camera, by cameraOf: its newest placed one, the last in request order.
  get newest() {
    return new Map(this.items.filter((i) => i.pose).map((i) => [cameraOf(i.input), i]));
  }

  // The image whose part the panel shows for the selection `id`: the only one, or the one chosen.
  item(id) {
    const { items } = this;
    return items.length === 1 ? items[0] : items.find((i) => i.id === id) ?? null;
  }

  // Whether an image that `job` placed has no lens in the map summary's `cameras`.
  static lacksLens(job, cameras) {
    return listOf(job, 'inputs').some((input) => placed(input) && lensOf(input, cameras) === null);
  }

  // The cameras as the views draw them (as LocatedImage.mark), each at its newest placed image,
  // with the lenses of the summary's `cameras`. They are stale while the map is newer than every
  // job of the list theirs was chosen from, or its newer update is still being read.
  marks(reads, cameras = null) {
    if (!this.on || !this.job) return [];
    const stale = this.wanted !== null || listOf(this.list, 'jobs').every((j) => reads.stale(j.updated_at));
    const shown = [...this.newest.values()];
    return shown.map(({ id, input, pose }) => {
      const lens = lensOf(input, cameras);
      return { kind: LAST, id, name: input.name, pose, camera: lens ?? NOMINAL_LENS, lensKnown: lens !== null,
        stale, uncertain: input.status === 'kept_at_prior', alone: shown.length === 1 };
    });
  }

  // Why there is none: the first reason that holds, as {key, vars} of `say`.
  get none() {
    const error = this.list ? this.jobError : this.listError;
    if (error) return { key: 'last_unread', vars: { error: `${error.code}: ${error.message}` } };
    if (!this.list || this.wanted) return { key: 'last_reading' };
    if (this.list.truncated) return { key: 'last_none_listed' };
    return { key: listOf(this.list, 'jobs').some((j) => committed(j, this.created)) ? 'last_none_placed' : 'last_none_recent' };
  }
}

// The line beside the switch: how many cameras are drawn, how many images the update had when they
// are more, and the update's age; or why there is none.
export function lastLine(texts, last, marks, now = Date.now()) {
  if (!marks.length) return say(texts, last.none.key, last.none.vars);
  const n = marks.length, images = last.items.length;
  const count = say(texts, n === 1 ? 'last_count_one' : 'last_count', { n });
  const cameras = n < images ? say(texts, 'last_count_of', { cameras: count, images }) : count;
  return say(texts, marks[0].stale ? 'last_line_stale' : 'last_line', { cameras, age: age((now - Date.parse(last.job.updated_at)) / 1000) });
}

// The lines at the head of the panel, as {tone, text}.
export function lastLines(texts, last, marks, now = Date.now()) {
  return [{ tone: 'info', text: say(texts, 'last_updated', { at: instant(last.job.updated_at, now) }) },
    marks.some((m) => m.stale) ? { tone: 'warn', text: say(texts, 'last_stale') } : null].filter(Boolean);
}

// An image in the panel's list: its name and status, a rejected one's reason too, and whether its
// camera is `drawn` at it.
export function lastRow(texts, input, drawn) {
  const why = input.status === 'rejected' && input.reason ? `, ${words(texts, 'reason', input.reason)}` : '';
  return `${input.name} · ${input.status}${why}${drawn ? ` · ${say(texts, 'last_drawn')}` : ''}`;
}

// The lines of the part of the panel of `item`, one of the images of `last`, as {tone, text}. Of a
// placed one also which image its camera is drawn at, when that is not the camera's last one sent.
export function lastPartLines(texts, last, { id, input, pose }, marks) {
  const lines = [{ tone: input.status === 'registered' ? 'info' : 'warn', text: statusWords(texts, input) }];
  if (!pose) return lines;
  const add = (tone, key, vars) => lines.push({ tone, text: say(texts, key, vars) });
  const drawn = last.newest.get(cameraOf(input));
  if (drawn.id !== id) add('info', 'last_newer', { name: drawn.input.name });
  else if (last.items.filter((i) => cameraOf(i.input) === cameraOf(input)).at(-1).id !== id) add('warn', 'last_newer_rejected');
  if (marks.some((m) => m.id === drawn.id && !m.lensKnown)) add('warn', 'lens_unknown');
  return lines;
}

// -- every camera of a view, either one ------------------------------------------------------------

// Its name there, its state in words beside the dash of its frustum.
export function cameraLabel({ name, stale, uncertain }) {
  const more = [uncertain ? 'not confirmed' : null, stale ? 'stale' : null].filter(Boolean).join(', ');
  return more ? `${name} (${more})` : name;
}

// The rank of its name among the labels (ui.md §4, §14 Names; geom.mjs placeLabels), or null when
// it is not written: that of the selected camera and of the one under the pointer always is (0);
// then the input images'; of the last ones only one that is alone.
export function cameraRank(camera, ...always) {
  if (always.some((x) => x && x.kind === camera.kind && String(x.id) === String(camera.id))) return 0;
  return camera.kind !== LAST ? 0.2 : camera.alone ? 0.5 : null;
}

const NEAR_PX = 3; // how far outside a frustum's outline a click still is on its line

// The camera a click at (x, y) selects, as [kind, id], or null: one whose frustum as drawn, the
// points `drawn(camera)` of the screen, holds it. An input image's before a last one's, then the one
// whose centre, the mean of those points, is nearest; of two as near, the one drawn on top.
export function pickCamera(cameras, drawn, x, y) {
  const best = (some) => some.map((c) => [drawn(c), c]).filter(([p]) => p.length && outside(hull(p), x, y) <= NEAR_PX)
    .map(([p, c]) => [Math.hypot(...[x, y].map((v, i) => p.reduce((sum, q) => sum + q[i], 0) / p.length - v)), c])
    .reduce((a, b) => (a && a[0] < b[0] ? a : b), null);
  const hit = best(cameras.filter((c) => c.kind !== LAST)) ?? best(cameras.filter((c) => c.kind === LAST));
  return hit && [hit[1].kind, hit[1].id];
}

// The size of every frustum, for a legend.
export const frustumWords = () => `camera frustum: ${metres(FRUSTUM_M)} deep`;

// One camera of each look, for a legend: cameras drawn alike share an entry.
export function drawnAlike(cameras) {
  const look = (c) => [c.kind, c.stale, c.uncertain, c.lensKnown].join();
  return cameras.filter((c, i) => cameras.findIndex((d) => look(d) === look(c)) === i);
}

// A camera in a legend: what it is and how its frustum is drawn, with why.
export function cameraWords({ kind, stale, uncertain, lensKnown }) {
  const dash = stale && uncertain ? 'dash-dotted' : stale ? 'dashed' : uncertain ? 'dotted' : null;
  const why = [uncertain ? 'its pose not confirmed by the images' : null, stale ? 'stale: the map has changed since' : null].filter(Boolean).join('; ');
  return [kind === LAST ? "last camera, at its newest placed image of the map's last update: its frustum, filled" : 'input image: the frustum of its camera, edges only',
    dash ? `${dash}: ${why}` : null, lensKnown ? null : 'its lens is not known, a nominal one is drawn'].filter(Boolean).join('; ');
}
