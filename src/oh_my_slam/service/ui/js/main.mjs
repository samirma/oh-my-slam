// The operator console's page (specs/ui.md): the selection (map, view, item) kept in
// the URL's fragment, the status bar, the pickers and the views. Every read goes through
// api.mjs `get`, under the limits of load.mjs; every write (ui.md §12) and the locate (§13)
// through its `send`, only from a control the operator uses.

import { get, ReadError, send } from './api.mjs';
import { Cancelled, LIMITS, Loader, PollSet } from './load.mjs';
import { MapReads } from './reads.mjs';
import { paths, writes } from './paths.mjs';
import { readFragment, writeFragment } from './fragment.mjs';
import * as fmt from './format.mjs';
import { button, fill, h } from './dom.mjs';
import { JOB_ACTIVE, downBanner, entryExtra, has, jobEnded, later, levelWarning, listOf, mapLine, mapsShown, weakScale } from './fields.mjs';
import { birdseyeImage } from './images.mjs';
import { PlanView } from './plan.mjs';
import { View3d } from './view3d.mjs';
import { renderJobs, renderService, renderSide } from './panels.mjs';
import { UpdateRun, runLine, say, writeOff } from './compose.mjs';
import { CancelDialog, DeleteDialog, redraw } from './dialogs.mjs';
import { UpdateForm } from './update_form.mjs';
import { LocateForm } from './locate_form.mjs';
import { imagesOutcome } from './located.mjs';
import { LAST, LastCameras, NONE_CHOSEN } from './last_camera.mjs';

const LIGHT_POLLS = 5; // the polls kept at once: the reference session's light reads (ui.md §9)
const VIEW_GROUPS = { plan: null, '3d': 'O6', jobs: null, service: null };
const MAP_VIEWS = ['plan', '3d']; // the views that show the map

export class App {
  constructor() {
    // a polled read waits in the queue while the page is hidden (ui.md §9)
    this.loader = new Loader(get, { hidden: () => typeof document !== 'undefined' && Boolean(document.hidden) });
    this.texts = {};
    this.state = { map: null, view: 'plan', select: null, job: null };
    this.health = null;
    this.healthError = null; // the last health poll's error, until one answers
    this.downSince = null; // when the service stopped answering
    this.maps = null;
    this.mapsBody = null; // the map list's body, its unknown fields shown in the service view
    this.mapsError = null;
    this.summary = null;
    this.summaryError = null;
    this.jobs = null; // the job list
    this.jobsError = null;
    this.jobsAll = true; // every map's jobs, or the selected map's
    this.watched = new Map(); // job id -> Job body (polled while active)
    this.jobErrors = new Map(); // job id -> the last failed read of a watched job, until one answers
    this.jobIds = []; // the watched jobs that have not ended: they share the job polls (syncPollers)
    this.jobReads = new Map(); // job id -> {name, at, period}: the poll that read it last, when, and the job's own period
    this.reads = new MapReads(this.loader, () => this.changed()); // the selected map's heavy reads, and its current state
    this.last = new LastCameras(); // the cameras of the map's last update, and their switch (ui.md §14)
    this.polls = new PollSet({ hidden: () => document.hidden }); // the polls of ui.md §9, by name
    this.rendering = false;
    this.planOptions = { gridParams: null };
    // the writes (ui.md §12)
    this.send = send;
    this.form = null; // the update form, its content kept while the page is open
    this.locateForm = null; // the form that locates images, its content kept too
    this.located = null; // the input images (ui.md §13, located.mjs LocatedImages), or null
    this.adds = new Set(); // the LocatedImages whose job, which adds them to the map, has not ended
    this.modal = null; // the open dialog, or null
    this.activeBody = null; // every map's jobs, read while a dialog is open
    this.run = null; // the update this page sent last (compose.mjs UpdateRun), until dismissed
    this.bar = null; // the notice's upload progress
    this.note = null; // what the last deletion or locate did, {tone, text, image}, until dismissed
    this.cancelled = new Set(); // the jobs this page asked to cancel
    this.mapsEpoch = 0; // counts the deletions: a map list asked before one is dropped
    this.madeAt = new Map(); // map name -> its created_at (madeAgain)
  }

  // -- reads -------------------------------------------------------------------------------

  has(group) {
    return !this.health || !Array.isArray(this.health.capabilities) || this.health.capabilities.includes(group);
  }

  // Why a view is not drawn (ui.md §2 "Capability"): its group is not in the running service's
  // capabilities, also when a link names it, so none of its reads is sent; until health first
  // answers the capabilities are unknown and it waits. null when the view is served.
  viewOff(view) {
    const group = VIEW_GROUPS[view];
    if (!group) return null;
    if (!this.health && !this.healthError) return 'Waiting for the service\'s capabilities (health)…';
    return this.has(group) ? null : `This view needs ${group}, which this service does not serve (capabilities): it is disabled.`;
  }

  // A heavy read of the selected map (ui.md §9), sent when it is due (reads.mjs): 'objects',
  // 'grid', 'birdseye', 'birdseyePng', 'points' or 'closer' (the closer look's points), with its
  // parameters. A custom grid is a read of its own, beside the default one.
  read(kind, params = null, ready = true) {
    const { map } = this.state;
    if (!map) return this.reads.held(kind);
    const points = kind === 'points' || kind === 'closer';
    return this.reads.want(kind === 'grid' && params ? 'custom grid' : kind, points ? paths.points(map, params) : paths[kind](map, params), {
      ready, ...(points ? { spacing: LIMITS.pointsSpacingMs } : {}),
      ...(kind === 'birdseyePng' ? { as: 'blob', decode: birdseyeImage } : {}) });
  }

  // The entry of a map in the map list, or null: a map is listed once it has a commit.
  entry(map) {
    return (this.maps || []).find((m) => m.name === map) ?? null;
  }

  // The selected map's summary as a read, stale once the map has changed since; null for none yet.
  summaryRead() {
    const body = this.summary && this.summary.map === this.state.map ? this.summary : null;
    return body && { state: 'ok', body, at: body.updated_at, stale: has(body, 'updated_at') && this.reads.stale(body.updated_at) };
  }

  // -- the last cameras (ui.md §14) --------------------------------------------------------------

  // Whether they can be known: they are read from the jobs.
  get lastServed() {
    return this.has('O3') || this.has('O3-jobs');
  }

  // Whether the selected map has no commit yet: the map list was read and does not name it.
  get uncommitted() {
    return Boolean(this.state.map && this.maps && !this.entry(this.state.map));
  }

  // Whether their reads are wanted: their switch is on and a view that draws them is open, on a map.
  get lastOpen() {
    return this.last.on && this.lastServed && MAP_VIEWS.includes(this.state.view) && this.reads.current !== null;
  }

  // The cameras to draw: those of the last update, each at its newest placed image.
  get lastCameras() {
    const summary = this.summaryRead();
    return this.lastServed ? this.last.marks(this.reads, summary && summary.body.cameras) : [];
  }

  // The line beside the switch opens their panel, with an image alone selected; again, it closes it.
  openLast() {
    const { select } = this.state;
    this.state.select = select && select.kind === LAST ? null : this.lastChoice;
    this.changed();
  }

  // Their selection with no image chosen by the operator: the only one, or none of several.
  get lastChoice() {
    const only = this.last.item(NONE_CHOSEN);
    return { kind: LAST, id: only ? only.id : NONE_CHOSEN };
  }

  // The job of the last update is taken once it is read, and so is a summary that can tell the
  // lenses: one of before its commit lacks a camera new to the map. Until then the cameras of the
  // update before stay, stale. A summary that cannot be read is not waited for. An open panel moves
  // on with them.
  takeLast(job = this.watched.get(this.last.wanted)) {
    if (!job || job.job_id !== this.last.wanted) return;
    const read = this.summaryRead();
    const behind = !read || (has(read.body, 'updated_at') && later(job.updated_at, read.at));
    if (behind && !this.summaryError && LastCameras.lacksLens(job, read && read.body.cameras)) return;
    const before = this.last.job;
    this.last.onJob(job);
    const { select } = this.state;
    if (this.last.job !== before && select && select.kind === LAST) this.state.select = this.lastChoice;
  }

  switchLast(on) {
    this.last.on = on;
    if (!on && this.state.select && this.state.select.kind === LAST) this.state.select = null;
    this.syncPollers();
    this.changed();
  }

  // The cameras a view draws, in drawing order: the input images' (`withImages`) over the last ones.
  cameras(withImages) {
    return [...this.lastCameras, ...(withImages && this.located ? this.located.marks(this.reads) : [])];
  }

  // -- selection ---------------------------------------------------------------------------

  selectMap(name) {
    if (name === this.state.map) return;
    this.loader.cancel();
    this.reads.reset(name);
    this.last.reset();
    Object.assign(this.state, { map: name, select: null });
    this.summary = null;
    this.summaryError = null;
    this.clearLocated();
    this.planOptions.gridParams = null;
    if (!this.jobsAll) this.jobs = null; // the previous map's jobs
    // the views drop what they hold of the previous map and fit the new one
    if (this.plan) this.plan.reset();
    if (this.view3d) this.view3d.reset();
    this.sawEntry();
    this.syncPollers();
    this.changed();
  }

  // What the map list says of the selected map: its current state.
  sawEntry() {
    const e = this.entry(this.state.map);
    if (e) this.reads.saw(e.name, e.updated_at);
  }

  // Choose an item: chosen again in a list or a view it is deselected.
  select(kind, id) {
    const same = this.state.select && this.state.select.kind === kind && String(this.state.select.id) === String(id);
    this.state.select = same ? null : { kind, id: String(id) };
    this.changed();
  }

  setView(view) {
    if (!VIEW_GROUPS.hasOwnProperty(view)) return;
    this.leaveView(view);
    this.state.view = view;
    this.syncPollers();
    this.changed();
  }

  showJob(id) {
    this.state.job = id;
    this.leaveView('jobs');
    this.state.view = 'jobs';
    this.syncPollers();
    this.changed();
  }

  // Heavy reads are sent only for the part that is open (ui.md §9): moving to another view, the
  // reads the closed one queued are never sent (the open one asks again for those it shows).
  leaveView(view) {
    if (view !== this.state.view) this.reads.closeAll();
  }

  // -- polls (ui.md §9): health and the map list always, the summary of the map shown, one job
  // list (the jobs view's, an open dialog's, or the selected map's for its last cameras), the jobs
  // watched while active, and the last cameras' until it is read; at most LIGHT_POLLS of them, the
  // watched jobs taking turns in what the others leave

  syncPollers() {
    const want = new Map();
    // every polled read is marked so: it waits in the queue while the page is hidden
    const poll = (path) => this.loader.light(path, { poll: true });
    want.set('health', { key: 'health', read: () => poll(paths.health()), ok: (b) => this.onHealth(b), err: (e) => this.onHealthError(e) });
    want.set('maps', { key: this.mapsEpoch ? `maps|${this.mapsEpoch}` : 'maps', read: () => poll(paths.maps()), ok: (b) => this.onMaps(b), err: (e) => { this.mapsError = e; this.changed(); } });
    const { map, view } = this.state;
    if (map && this.reads.current !== null) {
      want.set('summary', { key: `summary|${map}`, read: () => poll(paths.summary(map)), ok: (b) => this.onSummary(b), err: (e) => { this.summaryError = e; this.takeLast(); this.changed(); } });
    }
    // a dialog needs every map's active jobs (ui.md §12), whatever else is open
    if (view === 'jobs' || this.modal || this.lastOpen) {
      const filter = this.modal || (view === 'jobs' && this.jobsAll) ? null : map;
      want.set('jobs', { key: `jobs|${filter}`, read: () => poll(paths.jobs(filter, 50)), ok: (b) => this.onJobs(b, filter), err: (e) => this.onJobsError(e, filter) });
    }
    const watch = new Set();
    if (this.summary && this.summary.running_job && this.summary.map === map) watch.add(this.summary.running_job);
    if (view === 'jobs' && this.state.job) watch.add(this.state.job);
    if (this.run && this.run.phase === 'waiting') watch.add(this.run.job.job_id);
    for (const images of this.adds) watch.add(images.waiting);
    if (this.lastOpen && this.last.wanted) watch.add(this.last.wanted); // it has ended: read once
    this.jobIds = [...watch].filter((id) => !jobEnded(this.watched.get(id), this.jobErrors.get(id)));
    const jobs = this.jobIds.length;
    const free = LIGHT_POLLS - want.size;
    // the polls of the watched jobs keep their names whatever job is watched, and so their spacing
    for (let k = 0; k < Math.min(free, jobs); k += 1) {
      const name = `job:${k}`;
      let id = null; // the job asked last
      const kept = (fn) => (x) => { if (this.jobIds.includes(id)) fn(x); }; // else its answer is dropped
      want.set(name, {
        key: name,
        read: (at) => { id = this.readJob(name, at); return id === null ? Promise.reject(new Cancelled()) : poll(paths.job(id)); },
        backoff: false, // each job has its own (readJob): one that fails slows no other
        ok: kept((b) => { this.jobReads.get(id).period = LIMITS.pollMs; this.jobErrors.delete(id); this.watched.set(id, b); this.onJob(b); }),
        err: kept((e) => { const r = this.jobReads.get(id); r.period = Math.min(r.period * 2, LIMITS.maxPollMs); this.onJobError(id, e); }),
      });
    }
    // a read polled anew (a new map or filter, or its part reopened): its spacing holds
    this.polls.sync(want);
  }

  // The watched job that poll `name` reads at `at`: the one read longest ago of those whose own
  // period has passed (2 s, doubled by each failed read of the job up to 30 s, whichever poll
  // sent it; at 2 s the poll's own reads are spaced already); null for none.
  readJob(name, at) {
    const last = (id) => this.jobReads.get(id) || { name, at: -Infinity, period: LIMITS.pollMs };
    const due = this.jobIds.filter((id) => at - last(id).at >= last(id).period
      || (last(id).name === name && last(id).period === LIMITS.pollMs));
    if (!due.length) return null;
    const id = due.reduce((a, b) => (last(b).at < last(a).at ? b : a));
    this.jobReads.set(id, { name, at, period: last(id).period });
    return id;
  }

  onHealth(b) {
    this.health = b;
    this.healthError = null;
    this.downSince = null;
    this.changed();
  }

  // every failed health read shows its code and message in the service view and the status bar
  // (ui.md §10 Feedback); no answer at all also starts the "not answering" banner (§3)
  onHealthError(e) {
    this.healthError = e;
    if (e.code === 'unreachable' && this.downSince === null) this.downSince = Date.now();
    this.changed();
  }

  onMaps(b) {
    this.maps = b.maps;
    this.mapsBody = b;
    this.mapsError = null;
    for (const m of b.maps) if (this.madeAgain(m)) this.startAgain(m.name);
    const first = this.reads.current === null;
    if (!this.state.map && this.maps.length === 1) this.selectMap(this.maps[0].name);
    else this.sawEntry();
    if (first && this.reads.current !== null) this.syncPollers();
    this.changed();
  }

  onJobs(b, filter) {
    if (filter === null) this.activeBody = b;
    if (filter === (this.jobsAll ? null : this.state.map)) this.jobs = b;
    this.jobsError = null;
    const { map } = this.state;
    for (const j of listOf(b, 'jobs')) if (j.map === map && this.reads.current !== null) this.reads.saw(map, j.updated_at);
    if (map && filter === map) {
      this.last.onList(b, this.madeAt.get(map));
      this.takeLast(); // when it was read already
      this.syncPollers();
    }
    this.changed();
  }

  onJobsError(e, filter) {
    if (this.state.view === 'jobs' || this.modal) this.jobsError = e;
    if (filter !== null && filter === this.state.map) this.last.listError = e;
    this.changed();
  }

  onSummary(b) {
    if (b.map !== this.state.map) return;
    if (this.madeAgain({ name: b.map, created_at: b.created_at })) {
      const e = this.entry(b.map);
      if (e) Object.assign(e, { created_at: b.created_at, updated_at: b.updated_at }); // the list has the earlier map's
      this.startAgain(b.map);
      return;
    }
    const job = this.summary && this.summary.running_job;
    this.summary = b;
    this.summaryError = null;
    this.reads.saw(b.map, b.updated_at);
    this.takeLast();
    if (job !== b.running_job) this.syncPollers();
    this.changed();
  }

  onJob(b) {
    this.takeLast(b);
    if (this.run) this.run.onJob(b);
    this.followLocated((images) => images.onJob(b));
    // a watched job that committed: the views move on (ui.md §7 "Active jobs")
    if (b.map === this.state.map && this.reads.current !== null) this.reads.saw(b.map, b.updated_at);
    if (!JOB_ACTIVE.includes(b.state)) this.syncPollers();
    this.changed();
  }

  // A failed read of a watched job: the last body is kept beside the error, and the job stays
  // polled (its spacing grows, and returns to 2 s at the first success, ui.md §9) until it ends
  // or is no longer kept (job_not_found).
  onJobError(id, e) {
    this.jobErrors.set(id, e);
    if (id === this.last.wanted) this.last.jobError = e;
    const got = this.watched.get(id);
    if (!got || typeof got.state !== 'string') this.watched.set(id, { error: e, job_id: id });
    if (jobEnded(this.watched.get(id), e)) {
      if (this.run) this.run.onGone(id, e);
      this.followLocated((images) => images.onGone(id, e));
      this.syncPollers();
    }
    this.changed();
  }

  // -- writes (ui.md §12): each from a control the operator used ------------------------------

  get down() {
    return this.downSince !== null;
  }

  openModal(owner) {
    if (this.modal) return;
    this.modal = owner;
    this.activeBody = null; // read anew: the dialog warns of the jobs active now
    this.jobsError = null;
    owner.modal.open();
    this.syncPollers();
    owner.refresh();
  }

  closedModal(owner) {
    if (this.modal !== owner) return;
    this.modal = null;
    this.syncPollers();
    this.changed();
  }

  openForm(isNew) {
    if (this.modal || (!isNew && !this.state.map)) return;
    this.form ||= new UpdateForm(this);
    this.openModal(this.form.open(isNew, isNew ? null : this.state.map));
  }

  openLocate() {
    if (this.modal || !this.state.map) return;
    this.locateForm ||= new LocateForm(this);
    this.openModal(this.locateForm.open(this.state.map));
  }

  openDelete() {
    const entry = this.entry(this.state.map);
    if (entry && !this.modal) this.openModal(new DeleteDialog(this, entry));
  }

  openCancel(job) {
    if (!this.modal) this.openModal(new CancelDialog(this, job));
  }

  // The form again after an update that failed, with what it still holds.
  reopenForm() {
    const { map } = this.run;
    const exists = this.entry(map) !== null;
    if (exists) this.selectMap(map);
    this.openForm(!exists);
  }

  sendCheck(map, body, options) {
    return this.send(...writes.check(map), { body, ...options }).then((r) => r.body);
  }

  // -- the input images (ui.md §13) -------------------------------------------------------------

  sendLocate(map, body, options) {
    return this.send(...writes.locate(map), { body, ...options }).then((r) => r.body);
  }

  // A locate answered: its images take the place of those before, and their panel is in the plan
  // and 3-D views. Images located in a map no longer chosen are told, not drawn.
  showLocated(images) {
    this.clearLocated();
    this.note = { ...imagesOutcome(this.texts, images), image: true };
    if (images.waiting) this.adds.add(images);
    if (images.job) {
      this.watched.set(images.job.job_id, images.job);
      this.state.job = images.job.job_id; // the one the jobs view opens
    }
    if (images.map === this.state.map) {
      this.reads.saw(images.map, images.body.updated_at);
      this.located = images;
      if (!MAP_VIEWS.includes(this.state.view)) this.setView('plan');
    }
    if (images.job) this.onJob(images.job); // it may have ended already
    this.syncPollers();
    this.changed();
  }

  clearLocated() {
    this.located = null;
    if (this.note && this.note.image) this.note = null;
    if (this.state.select && this.state.select.kind === 'image') this.state.select = null;
  }

  // What a poll read of a job that adds images, until the job ends: also of images no longer
  // drawn, whose form a commit empties. The notice tells only what became of those drawn.
  followLocated(tell) {
    for (const images of this.adds) {
      tell(images);
      if (images.waiting) continue;
      this.adds.delete(images);
      if (images === this.located) this.note = { ...imagesOutcome(this.texts, images), image: true };
    }
  }

  // Send an update in its parts and follow it: its job in the jobs view, its map once a part has
  // committed.
  startRun({ map, isNew, parts, priors, committed }) {
    if (this.run && this.run.active) return;
    this.note = null;
    this.run = new UpdateRun({ map, isNew, parts,
      post: (body, options) => this.send(...writes.update(map), { body, ...options }).then((r) => r.body),
      changed: () => this.runChanged(),
      committed: (part) => {
        committed(part);
        this.selectMap(map);
      } });
    this.run.priors = priors;
    this.run.start();
  }

  runChanged() {
    const { run } = this;
    if (!run) return; // no longer followed
    const id = run.phase === 'sending' || !run.job ? null : run.job.job_id;
    if (id && run.shown !== id) {
      run.shown = id;
      this.watched.set(id, run.job);
      if (this.modal && this.modal === this.form) this.form.modal.close();
      this.showJob(id);
    }
    this.syncPollers();
    this.changed();
  }

  // Whether a job can still be cancelled by this page: it is active and was not asked already.
  cancellable(job) {
    return JOB_ACTIVE.includes(job.state) && !this.cancelled.has(job.job_id);
  }

  async cancelJob(id) {
    const { body } = await this.send(...writes.cancelJob(id));
    this.cancelled.add(id);
    this.watched.set(id, body);
    this.onJob(body);
  }

  // Delete a map; one that no longer exists is gone all the same.
  async deleteMap(name) {
    let key = 'deleted';
    try {
      await this.send(...writes.deleteMap(name));
    } catch (exc) {
      if (exc.code !== 'map_not_found') throw exc;
      key = 'deleted_before';
    }
    this.forgetMap(name);
    if (this.run && !this.run.active) this.run = null;
    this.note = { tone: 'good', text: say(this.texts, key, { map: name }) };
    this.changed();
  }

  // Nothing read from a deleted map is kept.
  forgetMap(name) {
    this.maps = (this.maps || []).filter((m) => m.name !== name);
    this.madeAt.delete(name);
    if (this.state.map === name) this.selectMap(null);
    this.dropMapList();
  }

  // A map list asked before now is of before a deletion: its answer is dropped.
  dropMapList() {
    this.mapsEpoch += 1;
    this.syncPollers();
  }

  // Whether a map list entry or a summary is of another map than the one its name had so far: a
  // map keeps its created_at, so another client has deleted that one and made this one.
  madeAgain({ name, created_at: at }) {
    const before = this.madeAt.get(name);
    if (at) this.madeAt.set(name, at);
    return Boolean(at && before && at !== before);
  }

  // Nothing read from the earlier map of the name is kept, the cameras drawn included. When it was
  // the one selected, the new one is shown and the operator is told.
  startAgain(name) {
    if (this.state.map === name) {
      this.state.map = null;
      this.selectMap(name);
      this.note = { tone: 'warn', text: say(this.texts, 'made_again', { map: name }) };
    }
    this.dropMapList();
    this.changed();
  }

  // -- rendering ---------------------------------------------------------------------------

  changed() {
    if (this.rendering) return;
    this.rendering = true;
    requestAnimationFrame(() => {
      this.rendering = false;
      this.render();
    });
  }

  get fragment() {
    return writeFragment({ ...this.state, lastCamera: this.last.on });
  }

  render() {
    history.replaceState(null, '', this.fragment || location.pathname);
    const view = document.getElementById('view');
    const side = document.getElementById('side');
    guard(document.getElementById('top'), () => this.renderPickers());
    // the status bar and the banner are drawn anew: a control of theirs keeps the focus
    const status = document.getElementById('status');
    const banner = document.getElementById('banner');
    keepFocus([status, banner], () => {
      guard(status, () => this.renderStatus());
      guard(banner, () => this.renderBanner());
    });
    guard(document.getElementById('notice'), () => this.renderNotice());
    this.renderActions();
    if (this.modal) this.modal.refresh();
    this.renderTabs();
    // while the service does not answer, what is on the screen stays, marked stale (ui.md §3)
    document.getElementById('main').classList.toggle('stale', this.downSince !== null);
    keepFocus([view, side], () => {
      const v = this.state.view;
      const off = this.viewOff(v);
      if (off) {
        fill(view, h('p', { class: 'muted' }, off));
        fill(side, '');
      } else if (this.nothingToShow(v)) {
        this.emptyPane ||= h('div', { class: 'empty-pane' });
        if (view.firstChild !== this.emptyPane) fill(view, this.emptyPane);
        guard(this.emptyPane, () => this.renderEmpty(this.emptyPane));
        fill(side, '');
      } else if (MAP_VIEWS.includes(v)) {
        const widget = v === 'plan' ? (this.plan ||= new PlanView(this)) : (this.view3d ||= new View3d(this));
        if (view.firstChild !== widget.root) fill(view, widget.root);
        guard(widget.note || view, () => widget.update());
        guard(side, () => renderSide(this, side));
      } else if (v === 'jobs') {
        guard(view, () => renderJobs(this, view, side));
      } else {
        guard(view, () => renderService(this, view, side));
      }
    });
  }

  renderPickers() {
    const picker = document.getElementById('map-picker');
    const now = Date.now();
    const maps = mapsShown(this.maps, document.getElementById('map-filter').value);
    const options = [{ value: '', text: this.maps === null ? (this.mapsError ? `map list: ${this.mapsError.code}` : 'loading maps…') : maps.length ? 'choose a map' : 'no map' }]
      .concat(maps.map((m) => ({ value: m.name, text: mapLine(m, now) })));
    if (this.state.map && !maps.some((m) => m.name === this.state.map)) options.push({ value: this.state.map, text: this.state.map });
    setOptions(picker, options, this.state.map || '');
    // a failed map list read: its code and message beside the picker, the last list kept
    const err = document.getElementById('map-error');
    err.hidden = !this.mapsError;
    fill(err, this.mapsError ? `map list: ${this.mapsError.code}: ${this.mapsError.message}${this.maps ? ' (the list shown is the last one read)' : ''}` : '');
  }

  renderStatus() {
    const el = document.getElementById('status');
    const now = Date.now();
    const parts = [];
    const summary = this.summaryRead();
    const s = summary && summary.body;
    if (this.state.map) {
      parts.push(h('span', { class: 'name' }, this.state.map));
      if (s) {
        // each part from the fields the summary holds: a removed field leaves its part out
        if (has(s, 'updated_at')) {
          parts.push(h('span', { class: summary.stale ? 'stale' : '' }, `last commit ${fmt.instant(s.updated_at, now)}`,
            summary.stale ? h('span', { class: 'stale-mark' }, ' newer state loading (stale)') : null));
        }
        if (has(s, 'scale_source') || has(s, 'scale_sigma_rel')) {
          const weak = weakScale(s);
          parts.push(h('span', { class: `scale${weak ? ' weak' : ''}`, title: 'scale_source and scale_sigma_rel of the map' },
            `scale ${s.scale_source ?? '—'} ± ${fmt.percent(s.scale_sigma_rel)}`, weak ? ' — weak' : ''));
        }
        const level = levelWarning(this.texts, s);
        if (level) parts.push(h('span', { class: 'weak', title: level.text }, `poses ${level.angle} off level — map tilted?`));
        if (has(s, 'floor_z_m')) {
          // the summary has no floor sigma: the default grid's header gives it once it is read
          const grid = this.reads.held('grid');
          const floorSigma = grid.at === s.updated_at && has(grid.body, 'floor_sigma_m') ? ` ± ${fmt.metres(grid.body.floor_sigma_m)}` : '';
          parts.push(h('span', {}, `floor z ${fmt.metres(s.floor_z_m)}${s.floor_z_m === null ? '' : floorSigma}`));
        }
        const counts = [has(s, 'frames') ? `${s.frames} keyframes${has(s, 'provisional_frames') ? ` (${s.provisional_frames} provisional)` : ''}` : null,
          has(s, 'objects') ? `${s.objects} objects` : null].filter(Boolean);
        if (counts.length) parts.push(h('span', {}, counts.join(' · ')));
        if (s.running_job) {
          const j = this.watched.get(s.running_job);
          parts.push(h('span', {}, 'job ', h('a', { href: '#', 'data-key': 'status-job', onclick: (e) => { e.preventDefault(); this.showJob(s.running_job); } }, s.running_job),
            j && j.state ? ` ${j.state} ${fmt.percent(j.progress)}${j.eta_s ? `, about ${fmt.seconds(j.eta_s)} left` : ''}` : ''));
        }
      } else if (this.summaryError) {
        parts.push(h('span', { class: 'error' }, `${this.summaryError.code}: ${this.summaryError.message}`));
      } else if (this.uncommitted) {
        parts.push(h('span', { class: 'muted' }, 'nothing committed yet: its first job is in the jobs view'));
      } else {
        parts.push(h('span', { class: 'loading' }, 'loading…'));
      }
    }
    if (this.downSince !== null) {
      parts.push(h('span', { class: 'stale-mark' }, 'service not answering'));
    } else if (this.healthError) {
      parts.push(h('span', { class: 'error' }, `health: ${this.healthError.code}: ${this.healthError.message}`));
    } else if (this.health) {
      const inf = this.health.inference || {};
      parts.push(h('span', {}, `service ${this.health.service ?? '—'} · inference ${inf.state ?? '—'}`));
    }
    fill(el, parts);
  }

  renderBanner() {
    const el = document.getElementById('banner');
    const down = downBanner(this.downSince);
    el.hidden = !down;
    fill(el, down);
  }

  // Why each control that opens a dialog is disabled, or null (ui.md §12), by its id.
  whyOff() {
    const off = (write) => { const r = writeOff(write, this); return r && r.key !== 'off_inference' ? say(this.texts, r.key, r.vars) : null; };
    const busy = this.run && this.run.active ? say(this.texts, 'off_run') : null;
    const none = !this.entry(this.state.map) ? say(this.texts, 'off_no_map') : null;
    return { 'new-map': off('update') || busy, 'add-images': off('update') || busy || none, 'locate-image': off('locate') || busy || none, 'delete-map': off('remove') || none };
  }

  renderActions() {
    const why = this.whyOff();
    for (const [id, reason] of Object.entries(why)) {
      const b = document.getElementById(id);
      b.disabled = reason !== null;
      b.title = reason ?? '';
    }
    const note = document.getElementById('actions-note');
    const text = why['new-map'] ?? '';
    note.hidden = text === '';
    if (note.textContent !== text) fill(note, text);
  }

  // What became of the operator's last request: the update being sent or followed, a deletion, or
  // images located.
  renderNotice() {
    const el = document.getElementById('notice');
    const { note } = this; // told first: it is the newer, an update being followed comes back after
    const run = note ? null : this.run;
    const line = note ?? (run ? runLine(this.texts, run, this.maps, run.priors) : null);
    el.hidden = !line;
    const more = run && run.active && !run.stopAfter && run.at + 1 < run.parts.length;
    const t = (k) => say(this.texts, k);
    const dismiss = (k) => button(t(k), () => { if (this.note) this.note = null; else this.run = null; this.syncPollers(); this.changed(); }, { 'data-key': 'notice-dismiss' });
    redraw(el, [line, run ? [run.phase, more, run.at, run.job && run.job.job_id] : null], () => (!line ? [] : [
      h('span', { class: line.tone }, line.text),
      run && run.phase === 'sending' ? (this.bar = h('progress', { max: '1', 'aria-label': t('progress_label') })) : null,
      run && run.phase === 'sending' ? button(t('stop'), () => run.stop(), { 'data-key': 'notice-stop' }) : null,
      run && run.phase === 'waiting' && more ? button(t('stop_after'), () => run.stop(), { 'data-key': 'notice-stop-after' }) : null,
      run && run.job ? button(t('show_job'), () => this.showJob(run.job.job_id), { 'data-key': 'notice-job' }) : null,
      run && run.jobs.length ? button(t('show_map'), () => { this.selectMap(run.map); this.setView('plan'); }, { 'data-key': 'notice-map' }) : null,
      run && ['failed', 'ended', 'stopped'].includes(run.phase) ? button(t('reopen'), () => this.reopenForm(), { 'data-key': 'notice-reopen' }) : null,
      run && run.phase === 'waiting' && !more ? dismiss('unfollow') : null,
      run && run.active ? null : dismiss('dismiss')]));
    if (run && this.bar) this.bar.value = run.sent; // moves without the notice being told again
  }

  // Whether view `v` shows a map and none is chosen: the map list is read, and holds none or
  // several.
  nothingToShow(v) {
    return MAP_VIEWS.includes(v) && !this.state.map && Array.isArray(this.maps);
  }

  // In place of an empty view: that there is no map, or none chosen, and the way to make one.
  renderEmpty(el) {
    const none = !this.maps.length;
    const off = this.whyOff()['new-map'];
    redraw(el, [none, off], () => [h('p', {}, say(this.texts, none ? 'no_map_yet' : 'no_map_chosen')),
      button(document.getElementById('new-map').textContent, () => this.openForm(true), { 'data-key': 'empty-new-map', class: 'primary', disabled: off !== null }),
      off ? h('p', { class: 'muted' }, off) : null]);
  }

  renderTabs() {
    for (const b of document.querySelectorAll('#tabs button')) {
      const v = b.dataset.view;
      b.setAttribute('aria-pressed', String(v === this.state.view));
      const group = VIEW_GROUPS[v];
      b.disabled = Boolean(group && !this.has(group));
      b.title = b.disabled ? `${group} is not served by this service` : '';
    }
  }

  // -- start -------------------------------------------------------------------------------

  applyFragment() {
    const f = readFragment(location.hash);
    if (f.map && f.map !== this.state.map) this.selectMap(f.map);
    this.last.on = f.lastCamera;
    if (f.view) {
      this.leaveView(f.view);
      this.state.view = f.view;
    }
    this.state.select = f.select;
    this.state.job = f.job;
    this.syncPollers();
    this.changed();
  }

  async start() {
    try {
      this.texts = (await get('texts.json')).body;
    } catch (exc) {
      this.texts = {};
    }
    document.getElementById('map-picker').addEventListener('change', (e) => e.target.value && this.selectMap(e.target.value));
    document.getElementById('map-filter').addEventListener('input', () => this.changed());
    for (const b of document.querySelectorAll('#tabs button')) b.addEventListener('click', () => this.setView(b.dataset.view));
    document.getElementById('new-map').addEventListener('click', () => this.openForm(true));
    document.getElementById('add-images').addEventListener('click', () => this.openForm(false));
    document.getElementById('locate-image').addEventListener('click', () => this.openLocate());
    document.getElementById('delete-map').addEventListener('click', () => this.openDelete());
    window.addEventListener('beforeunload', (e) => { if ((this.run && this.run.unsent) || (this.locateForm && this.locateForm.busy)) e.preventDefault(); });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) return;
      this.loader.wake();
      this.polls.wake();
    });
    window.addEventListener('hashchange', () => {
      if (location.hash !== this.fragment) this.applyFragment();
    });
    this.applyFragment();
  }
}

// A map list entry's unknown fields (fields.mjs), as the picker writes them.
export { entryExtra };

// Run a part's rendering; a body the part cannot draw (a field it needs was removed) leaves the
// rest of the page working and says so in that part (ui.md §3 "Later minors").
function guard(el, render) {
  try {
    render();
  } catch (exc) {
    console.error(exc);
    if (!el) return;
    for (const old of el.querySelectorAll(':scope > .render-error')) old.remove();
    el.append(h('p', { class: 'error render-error' }, `This part could not be drawn from its body: ${exc && exc.message}`));
  }
}

// Options of a <select>, rebuilt only when they changed (a rebuilt list loses the keyboard).
function setOptions(select, options, value) {
  const sig = JSON.stringify(options);
  if (select.dataset.sig !== sig) {
    select.dataset.sig = sig;
    fill(select, options.map((o) => h('option', { value: o.value }, o.text)));
  }
  select.value = value;
}

// Re-render containers keeping the focused control focused (by its data-key).
function keepFocus(containers, render) {
  const active = document.activeElement;
  const key = active && active.dataset ? active.dataset.key : null;
  render();
  if (key && !containers.some((c) => c.contains(active))) {
    for (const c of containers) {
      const again = c.querySelector(`[data-key="${CSS.escape(key)}"]`);
      if (again) {
        again.focus();
        break;
      }
    }
  }
}

export { ReadError };

if (typeof document !== 'undefined') {
  const app = new App();
  window.omsConsole = app;
  app.start();
}
