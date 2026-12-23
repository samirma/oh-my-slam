// The operator console's page (specs/ui.md): the selection (map, version, view, item) kept in
// the URL's fragment, the status bar, the pickers and the views. Every read goes through
// api.mjs `get`, under the limits of load.mjs; every write (ui.md §12) through its `send`, only
// from a control the operator uses.

import { get, ReadError, send } from './api.mjs';
import { Cancelled, LIMITS, Loader, PollSet, Spacer } from './load.mjs';
import { paths, writes } from './paths.mjs';
import { readFragment, writeFragment } from './fragment.mjs';
import * as fmt from './format.mjs';
import { button, fill, h } from './dom.mjs';
import { JOB_ACTIVE, committedVersion, downBanner, entryExtra, has, jobEnded, levelWarning, mapLine, mapsShown, versionOptions, versionsNote, weakScale } from './fields.mjs';
import { PlanView } from './plan.mjs';
import { View3d } from './view3d.mjs';
import { renderJobs, renderService, renderSide, renderVersions } from './panels.mjs';
import { UpdateRun, runLine, say, writeOff } from './compose.mjs';
import { CancelDialog, DeleteDialog, redraw } from './dialogs.mjs';
import { UpdateForm } from './update_form.mjs';

const LIGHT_POLLS = 5; // the polls kept at once (ui.md §9: light polls in total per 2 s)
const IMAGES_KEPT = 20; // keyframe images kept (each a stored image, read when its panel opens)
const VIEW_GROUPS = { plan: null, '3d': 'O6', jobs: null, versions: 'O2', service: null };

export class App {
  constructor() {
    // a polled read waits in the queue while the page is hidden (ui.md §9)
    this.loader = new Loader(get, { hidden: () => typeof document !== 'undefined' && Boolean(document.hidden) });
    this.texts = {};
    this.state = { map: null, follow: true, pinned: null, shown: null, compare: null, view: 'plan', select: null, job: null };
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
    this.pose = null;
    this.poseError = null;
    this.gone = null; // a pinned version no longer kept
    this.results = new Map(); // key -> {state, body, error}
    this.images = new Map(); // `${map}|${frame}` -> {state, body, error}: keyframe images, per keyframe
    this.lastGood = new Map(); // kind -> {map, version, body}: what a panel shows while loading
    this.polls = new PollSet({ hidden: () => document.hidden }); // the polls of ui.md §9, by name
    this.versionSpacer = new Spacer(LIMITS.contentSpacingMs);
    this.versionsSpacer = new Spacer(LIMITS.contentSpacingMs); // the versions read at a new latest
    this.versionsAt = null; // {map, version}: the latest version the versions read is asked at
    this.rendering = false;
    this.planOptions = { gridParams: null };
    // the writes (ui.md §12)
    this.send = send;
    this.form = null; // the update form, its content kept while the page is open
    this.modal = null; // the open dialog, or null
    this.activeBody = null; // every map's jobs, read while a dialog is open
    this.run = null; // the update this page sent last (compose.mjs UpdateRun), until dismissed
    this.bar = null; // the notice's upload progress
    this.note = null; // what the last deletion did, until dismissed
    this.cancelled = new Set(); // the jobs this page asked to cancel
    this.mapsEpoch = 0; // counts the deletions: a map list asked before one is dropped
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

  key(kind, version, extra = '') {
    return `${this.state.map}|${kind}|${version}|${extra}`;
  }

  // A heavy read of `kind` at `version` (default: the version shown): {state, body, error},
  // asked once and kept per version (ui.md §9).
  want(kind, version = this.state.shown, extra = null) {
    if (!this.state.map || !version) return { state: 'none' };
    const key = this.key(kind, version, extra ? JSON.stringify(extra) : '');
    const got = this.results.get(key);
    if (got) return got;
    const map = this.state.map;
    const as = kind === 'birdseyePng' ? 'blob' : 'json';
    const path = kind === 'grid' ? paths.grid(map, version, extra)
      : kind === 'points' ? paths.points(map, version, extra.min, extra.max, extra.voxel, extra.maxPoints)
        : paths[kind](map, version);
    const entry = { state: 'loading' };
    this.results.set(key, entry);
    this.loader.heavy(path, { as, key, version, space: this.spaceOf(kind, version, extra) }).then((body) => {
      if (this.results.get(key) !== entry) return;
      this.results.set(key, { state: 'ok', body });
      this.changed();
    }, (exc) => {
      if (this.results.get(key) !== entry) return;
      if (exc instanceof Cancelled) {
        this.results.delete(key);
      } else {
        this.results.set(key, { state: 'error', error: exc });
        if (exc.code === 'version_gone' && version === this.state.shown) this.versionGone(version);
      }
      this.changed();
    });
    return entry;
  }

  // The spacing of a heavy read (ui.md §9): while the console follows, a read of the version it
  // follows is sent no sooner than 5 s after the same read of the previous version (30 s for
  // the points reads, the overview and the closer look together), whenever it reaches the head
  // of the queue; a pinned version and the one compared are read when asked.
  spaceOf(kind, version, extra = null) {
    if (!this.state.follow || version === this.state.compare) return null;
    const points = kind === 'points';
    const group = points ? `${this.state.map}|points` : `${this.state.map}|${kind}|${extra ? JSON.stringify(extra) : ''}`;
    return { group, ms: points ? LIMITS.pointsSpacingMs : LIMITS.contentSpacingMs };
  }

  // A keyframe's stored image (ui.md §9): the same in every version that holds the keyframe
  // (api.md §10), so it is read once, at the version shown when its panel opens, and kept per
  // keyframe: never read again because the version shown changed. A read never sent (dropped
  // with its version) or answered version_gone is asked again; a failed one when the panel
  // opens again (select). At most IMAGES_KEPT images are kept, the oldest dropped first.
  frameImage(frame) {
    const { map, shown } = this.state;
    if (!map || !shown) return { state: 'none' };
    const id = `${map}|${frame}`;
    const got = this.images.get(id);
    if (got) return got;
    const entry = { state: 'loading' };
    this.images.set(id, entry);
    for (const old of this.images.keys()) {
      if (this.images.size <= IMAGES_KEPT) break;
      this.images.delete(old);
    }
    const key = `${map}|frameImage|${JSON.stringify({ frame })}`;
    this.loader.heavy(paths.frameImage(map, shown, frame), { as: 'blob', key, version: shown }).then((body) => {
      if (this.images.get(id) !== entry) return;
      this.images.set(id, { state: 'ok', body });
      this.changed();
    }, (exc) => {
      if (this.images.get(id) !== entry) return;
      if (exc instanceof Cancelled || exc.code === 'version_gone') {
        this.images.delete(id);
        if (exc.code === 'version_gone' && shown === this.state.shown) this.versionGone(shown);
      } else {
        this.images.set(id, { state: 'error', error: exc });
      }
      this.changed();
    });
    return entry;
  }

  // As `want` for the version shown, but while it loads (or failed) the last answer of the
  // same kind for this map is given, marked stale (ui.md §3).
  shown(kind, extra = null) {
    const r = this.want(kind, this.state.shown, extra);
    const tag = `${kind}|${extra ? JSON.stringify(extra) : ''}`;
    if (r.state === 'ok') {
      this.lastGood.set(tag, { map: this.state.map, version: this.state.shown, body: r.body });
      return { ...r, version: this.state.shown, stale: false };
    }
    const prev = this.lastGood.get(tag);
    if (prev && prev.map === this.state.map) return { ...r, body: prev.body, version: prev.version, stale: true };
    return { ...r, version: this.state.shown, stale: false };
  }

  // A job read once (not polled): the job that added a keyframe (ui.md §6); null until it
  // answers, {error} when it is no longer kept.
  jobOnce(id) {
    if (this.watched.has(id)) return this.watched.get(id);
    this.watched.set(id, null);
    this.loader.light(paths.job(id)).then((b) => { this.watched.set(id, b); this.changed(); },
      (e) => { if (e instanceof Cancelled) this.watched.delete(id); else this.watched.set(id, { error: e, job_id: id }); this.changed(); });
    return null;
  }

  // The version the versions read is asked at: the latest, moving to a new latest at most every
  // 5 s (ui.md §9), the read kept per version as the other heavy reads.
  versionsVersion() {
    const latest = this.latestOf(this.state.map) || this.state.shown;
    if (!this.versionsAt || this.versionsAt.map !== this.state.map || this.versionsAt.version === null) {
      this.versionsAt = { map: this.state.map, version: latest };
      if (latest) this.versionsSpacer.last = Date.now();
    } else if (latest && latest !== this.versionsAt.version) {
      this.versionsSpacer.run(() => {
        this.versionsAt = { map: this.state.map, version: this.latestOf(this.state.map) || this.state.shown };
        this.changed();
      });
    }
    return this.versionsAt.version;
  }

  // Following, with a newer latest version than the one shown: until the views move to it
  // (at most every 5 s, ui.md §9) they show the earlier version, marked stale.
  behind() {
    const latest = this.latestOf(this.state.map);
    return Boolean(this.state.follow && this.state.shown && latest && latest > this.state.shown);
  }

  staleText() {
    return this.behind() ? `Showing version ${this.state.shown} (stale): version ${this.latestOf(this.state.map)} is newer and loads within 5 s.` : null;
  }

  latestOf(map) {
    const e = (this.maps || []).find((m) => m.name === map);
    return e ? e.latest_version : null;
  }

  // -- selection ---------------------------------------------------------------------------

  selectMap(name) {
    if (name === this.state.map) return;
    this.loader.cancel();
    this.results.clear();
    this.images.clear();
    this.lastGood.clear();
    this.versionSpacer.cancel();
    this.versionsSpacer.cancel();
    this.versionsAt = null;
    Object.assign(this.state, { map: name, shown: null, pinned: null, follow: true, compare: null, select: null });
    this.summary = null;
    this.summaryError = null;
    this.pose = null;
    this.poseError = null;
    this.gone = null;
    this.planOptions.gridParams = null;
    if (!this.jobsAll) this.jobs = null; // the previous map's jobs
    // the views drop what they hold of the previous map and fit the new one
    if (this.plan) this.plan.reset();
    if (this.view3d) this.view3d.reset();
    this.syncVersion();
    this.syncPollers();
    this.changed();
  }

  // The version to show: the pinned one, else the latest (moving to a new latest at most every
  // 5 s, ui.md §9).
  syncVersion() {
    const latest = this.latestOf(this.state.map);
    if (!this.state.follow) {
      if (this.state.shown !== this.state.pinned) this.setShown(this.state.pinned);
      return;
    }
    if (!latest || latest === this.state.shown) return;
    if (this.state.shown === null) {
      this.versionSpacer.last = Date.now();
      this.setShown(latest);
    } else {
      this.versionSpacer.run(() => this.setShown(this.latestOf(this.state.map)));
    }
  }

  setShown(n) {
    if (!n || n === this.state.shown) return;
    this.state.shown = n;
    this.gone = null;
    const keep = new Set([n, this.state.compare].filter(Boolean));
    this.loader.retain(keep);
    for (const k of [...this.results.keys()]) {
      const v = Number(k.split('|')[2]);
      if (!keep.has(v) && !k.includes('|versions|')) this.results.delete(k);
    }
    this.syncPollers();
    this.changed();
  }

  follow() {
    this.state.follow = true;
    this.state.pinned = null;
    this.gone = null;
    this.versionSpacer.cancel();
    this.setShown(this.latestOf(this.state.map));
    this.changed();
  }

  // A pinned console stays on its version: a move to a new latest queued while following is
  // dropped, so it never changes the version shown behind the picker (ui.md §3).
  pin(n) {
    this.state.follow = false;
    this.state.pinned = n;
    this.versionSpacer.cancel();
    this.setShown(n);
    this.changed();
  }

  compare(n) {
    this.state.compare = n || null;
    this.loader.retain(new Set([this.state.shown, this.state.compare].filter(Boolean)));
    this.changed();
  }

  versionGone(n) {
    if (this.state.follow) {
      this.state.shown = null;
      this.syncVersion();
      return;
    }
    this.gone = n;
    this.changed();
  }

  // Choose an item: chosen again in a list or a view it is deselected (`toggle`); a link opens
  // it whatever was chosen before.
  select(kind, id, { toggle = true } = {}) {
    const same = this.state.select && this.state.select.kind === kind && String(this.state.select.id) === String(id);
    this.state.select = same && toggle ? null : { kind, id: String(id) };
    // the image of a keyframe no longer selected is not sent, and one in flight is dropped with
    // its answer (ui.md §9)
    const keep = this.state.select && this.state.select.kind === 'keyframe' ? JSON.stringify({ frame: this.state.select.id }) : null;
    this.loader.drop((j) => typeof j.key === 'string' && j.key.includes('|frameImage|') && !j.key.endsWith(`|${keep}`), { running: true });
    // a keyframe's panel opened: an image whose read failed is read again
    const img = keep ? this.images.get(`${this.state.map}|${this.state.select.id}`) : null;
    if (img && img.state === 'error') this.images.delete(`${this.state.map}|${this.state.select.id}`);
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
  // reads the closed one queued are never sent (the open one asks again for those it shows);
  // the versions read of the version picker, always open, stays.
  leaveView(view) {
    if (view === this.state.view) return;
    this.loader.drop((j) => typeof j.key === 'string' && !j.key.includes('|versions|'));
  }

  // Show version `n` of map `map` (a job's version link, ui.md §7): that map selected first when
  // it is not the one shown, then the version pinned, in the plan view.
  showVersion(map, n) {
    if (map && map !== this.state.map) this.selectMap(map);
    this.pin(n);
    this.setView('plan');
  }

  // -- polls (ui.md §9): health and the map list always, the summary of the map shown, the
  // job list in the jobs view, the jobs watched while active, the last pose in the plan view; at
  // most LIGHT_POLLS of them, the watched jobs taking turns in what the others leave

  syncPollers() {
    const want = new Map();
    // every polled read is marked so: it waits in the queue while the page is hidden
    const poll = (path) => this.loader.light(path, { poll: true });
    want.set('health', { key: 'health', read: () => poll(paths.health()), ok: (b) => this.onHealth(b), err: (e) => this.onHealthError(e) });
    want.set('maps', { key: this.mapsEpoch ? `maps|${this.mapsEpoch}` : 'maps', read: () => poll(paths.maps()), ok: (b) => this.onMaps(b), err: (e) => { this.mapsError = e; this.changed(); } });
    const { map, shown, view } = this.state;
    if (map && shown) {
      want.set('summary', { key: `summary|${map}|${shown}`, read: () => poll(paths.summary(map, shown)), ok: (b) => this.onSummary(b), err: (e) => this.onSummaryError(e, shown) });
    }
    // a dialog needs every map's active jobs (ui.md §12), whatever the jobs view is filtered to
    if (view === 'jobs' || this.modal) {
      const filter = this.jobsAll || this.modal ? null : map;
      want.set('jobs', { key: `jobs|${filter}`, read: () => poll(paths.jobs(filter, 50)), ok: (b) => this.onJobs(b, filter), err: (e) => { this.jobsError = e; this.changed(); } });
    }
    const watch = new Set();
    if (this.summary && this.summary.running_job && this.summary.map === map) watch.add(this.summary.running_job);
    if (view === 'jobs' && this.state.job) watch.add(this.state.job);
    if (this.run && this.run.phase === 'waiting') watch.add(this.run.job.job_id);
    this.jobIds = [...watch].filter((id) => !jobEnded(this.watched.get(id), this.jobErrors.get(id)));
    const jobs = this.jobIds.length;
    // a dialog over the plan view reads the job list: a watched job then takes the pose's place
    const pose = map && view === 'plan' && this.has('O5') && this.planOverlay('pose') && !(want.has('jobs') && jobs);
    const free = LIGHT_POLLS - want.size - (pose ? 1 : 0);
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
    if (pose) {
      want.set('pose', { key: `pose|${map}`, read: () => poll(paths.pose(map)), ok: (b) => { this.pose = b; this.poseError = null; this.changed(); }, err: (e) => { this.pose = null; this.poseError = e; this.changed(); } });
    }
    // a read polled anew (a new version, map or filter, or its part reopened): its spacing holds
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

  planOverlay(name) {
    return this.plan ? this.plan.overlays[name] : true;
  }

  // The last pose is polled and has not answered yet (ui.md §10 "Feedback": a read in progress
  // shows in its panel).
  poseLoading() {
    return Boolean(this.state.map) && this.state.view === 'plan' && this.has('O5') && Boolean(this.planOverlay('pose'))
      && this.pose === null && this.poseError === null;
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
    if (!this.state.map && this.maps.length === 1) this.selectMap(this.maps[0].name);
    else this.syncVersion();
    this.changed();
  }

  onJobs(b, filter) {
    if (filter === null) this.activeBody = b;
    if (filter === (this.jobsAll ? null : this.state.map)) this.jobs = b;
    this.jobsError = null;
    this.changed();
  }

  onSummary(b) {
    if (b.map !== this.state.map) return;
    const job = this.summary && this.summary.running_job;
    this.summary = b;
    this.summaryError = null;
    if (this.state.follow && b.latest_version > (this.state.shown || 0) && this.maps) {
      const e = this.maps.find((m) => m.name === b.map);
      if (e) e.latest_version = Math.max(e.latest_version, b.latest_version);
      this.syncVersion();
    }
    if (job !== b.running_job) this.syncPollers();
    this.changed();
  }

  onSummaryError(e, version) {
    this.summaryError = e;
    if (e.code === 'version_gone' && version === this.state.shown) this.versionGone(version);
    this.changed();
  }

  onJob(b) {
    // a watched job that committed a version of the map shown: while following, the views move
    // to it (ui.md §7 "Active jobs"), within the 5 s spacing of a new version's reads (§9)
    const map = this.maps && this.maps.find((m) => m.name === b.map);
    const committed = committedVersion(b);
    if (map && committed !== null && committed > (map.latest_version || 0)) map.latest_version = committed;
    if (map && b.map === this.state.map && this.state.follow) this.syncVersion();
    if (this.run) this.run.onJob(b);
    if (!JOB_ACTIVE.includes(b.state)) this.syncPollers();
    this.changed();
  }

  // A failed read of a watched job: the last body is kept beside the error, and the job stays
  // polled (its spacing grows, and returns to 2 s at the first success, ui.md §9) until it ends
  // or is no longer kept (job_not_found).
  onJobError(id, e) {
    this.jobErrors.set(id, e);
    const got = this.watched.get(id);
    if (!got || typeof got.state !== 'string') this.watched.set(id, { error: e, job_id: id });
    if (jobEnded(this.watched.get(id), e)) {
      if (this.run) this.run.onGone(id, e);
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

  openDelete() {
    const entry = (this.maps || []).find((m) => m.name === this.state.map);
    if (entry && !this.modal) this.openModal(new DeleteDialog(this, entry));
  }

  openCancel(job) {
    if (!this.modal) this.openModal(new CancelDialog(this, job));
  }

  // The form again after an update that failed, with what it still holds.
  reopenForm() {
    const { map } = this.run;
    const exists = this.latestOf(map) !== null;
    if (exists) this.selectMap(map);
    this.openForm(!exists);
  }

  sendCheck(map, body, options) {
    return this.send(...writes.check(map), { body, ...options }).then((r) => r.body);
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
    this.note = say(this.texts, key, { map: name });
    this.changed();
  }

  // Nothing read from a deleted map is kept: a new map of its name starts at version 1 again.
  forgetMap(name) {
    this.maps = (this.maps || []).filter((m) => m.name !== name);
    this.mapsEpoch += 1;
    if (this.state.map === name) this.selectMap(null);
    this.loader.forget((key) => String(key).startsWith(`${name}|`));
    this.syncPollers();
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

  render() {
    history.replaceState(null, '', writeFragment({
      map: this.state.map, version: this.state.follow ? 'latest' : this.state.pinned,
      view: this.state.view, select: this.state.select, job: this.state.job,
    }) || location.pathname);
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
      } else if (v === 'plan' || v === '3d') {
        const widget = v === 'plan' ? (this.plan ||= new PlanView(this)) : (this.view3d ||= new View3d(this));
        if (view.firstChild !== widget.root) fill(view, widget.root);
        guard(widget.note || view, () => widget.update());
        guard(side, () => renderSide(this, side));
      } else if (v === 'jobs') {
        guard(view, () => renderJobs(this, view, side));
      } else if (v === 'versions') {
        guard(view, () => renderVersions(this, view, side));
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

    const vp = document.getElementById('version-picker');
    const versions = this.state.map && this.has('O2') ? this.want('versions', this.versionsVersion()) : { state: 'none' };
    const vopts = versionOptions(versions.state === 'ok' ? versions.body : null,
      { latest: this.latestOf(this.state.map), follow: this.state.follow, pinned: this.state.pinned, now });
    setOptions(vp, vopts, this.state.follow ? 'follow' : String(this.state.pinned));
    vp.disabled = !this.state.map;
    vp.title = this.has('O2') ? '' : 'versions (O2) are not served by this service';
    // its versions read in progress, or failed with its code and message (ui.md §10 "Feedback")
    const note = versionsNote(versions);
    const vnote = document.getElementById('version-note');
    vnote.hidden = !note;
    vnote.className = note ? note.cls : '';
    fill(vnote, note ? note.text : '');
  }

  renderStatus() {
    const el = document.getElementById('status');
    const now = Date.now();
    const parts = [];
    const s = this.summary && this.summary.map === this.state.map ? this.summary : null;
    if (this.state.map) {
      parts.push(h('span', { class: 'name' }, this.state.map));
      if (s) {
        // each part from the fields the summary holds: a removed field leaves its part out
        const versions = this.results.get(this.key('versions', this.versionsVersion(), ''));
        const info = versions && versions.state === 'ok' && Array.isArray(versions.body.versions) ? versions.body.versions.find((v) => v.version === s.map_version) : null;
        if (has(s, 'map_version')) {
          const latest = s.map_version === s.latest_version;
          const stale = s.map_version !== this.state.shown;
          parts.push(h('span', { class: stale ? 'stale' : '' }, `version ${s.map_version}`,
            has(s, 'latest_version') ? h('span', { class: 'muted' }, latest ? ' (latest)' : ` (latest is ${s.latest_version})`) : null,
            info ? h('span', { class: 'muted' }, ` · ${info.kind ?? '—'} · ${fmt.instant(info.created_at, now)}`)
              : has(s, 'created_at') ? h('span', { class: 'muted' }, ` · ${fmt.instant(s.created_at, now)}`) : null,
            this.state.follow && this.latestOf(this.state.map) > s.map_version ? h('span', { class: 'stale-mark' }, ' newer version loading') : null));
        }
        if (has(s, 'scale_source') || has(s, 'scale_sigma_rel')) {
          const weak = weakScale(s);
          parts.push(h('span', { class: `scale${weak ? ' weak' : ''}`, title: 'scale_source and scale_sigma_rel of this version' },
            `scale ${s.scale_source ?? '—'} ± ${fmt.percent(s.scale_sigma_rel)}`, weak ? ' — weak' : ''));
        }
        const level = levelWarning(this.texts, s);
        if (level) parts.push(h('span', { class: 'weak', title: level.text }, `poses ${level.angle} off level — map tilted?`));
        if (has(s, 'floor_z_m')) {
          // the summary has no floor sigma: the default grid's header gives it once it is read
          const grid = this.results.get(this.key('grid', s.map_version, ''));
          const floorSigma = grid && grid.state === 'ok' && has(grid.body, 'floor_sigma_m') ? ` ± ${fmt.metres(grid.body.floor_sigma_m)}` : '';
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
      } else if (this.maps && !this.latestOf(this.state.map)) {
        parts.push(h('span', { class: 'muted' }, 'no committed version yet: its first job is in the jobs view'));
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
    const items = [];
    const down = downBanner(this.downSince);
    if (down) items.push(h('span', {}, down));
    if (this.gone) {
      items.push(h('span', {}, ` Version ${this.gone} is no longer kept (version_gone). `),
        button(`Show the latest version (v${this.latestOf(this.state.map) ?? '?'})`, () => this.follow(), { 'data-key': 'banner-latest' }));
    }
    el.hidden = !items.length;
    fill(el, items);
  }

  // Why each control that opens a dialog is disabled, or null (ui.md §12), by its id.
  whyOff() {
    const off = (write) => { const r = writeOff(write, this); return r && r.key !== 'off_inference' ? say(this.texts, r.key, r.vars) : null; };
    const busy = this.run && this.run.active ? say(this.texts, 'off_run') : null;
    const none = !this.state.map || this.latestOf(this.state.map) === null ? say(this.texts, 'off_no_map') : null;
    return { 'new-map': off('update') || busy, 'add-images': off('update') || busy || none, 'delete-map': off('remove') || none };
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

  // What became of the operator's last write: the update being sent or followed, or a deletion.
  renderNotice() {
    const el = document.getElementById('notice');
    const { note } = this; // told first: it is the newer, an update being followed comes back after
    const run = note ? null : this.run;
    const line = note ? { tone: 'good', text: note } : run ? runLine(this.texts, run, this.maps, run.priors) : null;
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
      run && run.jobs.length ? button(t('show_map'), () => { this.selectMap(run.map); this.follow(); this.setView('plan'); }, { 'data-key': 'notice-map' }) : null,
      run && ['failed', 'ended', 'stopped'].includes(run.phase) ? button(t('reopen'), () => this.reopenForm(), { 'data-key': 'notice-reopen' }) : null,
      run && run.phase === 'waiting' && !more ? dismiss('unfollow') : null,
      run && run.active ? null : dismiss('dismiss')]));
    if (run && this.bar) this.bar.value = run.sent; // moves without the notice being told again
  }

  // Whether view `v` shows a map and none is chosen: the map list is read, and holds none or
  // several.
  nothingToShow(v) {
    return ['plan', '3d', 'versions'].includes(v) && !this.state.map && Array.isArray(this.maps);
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
    if (f.version === 'latest' || f.version === null) {
      if (!this.state.follow) this.follow();
    } else if (f.version !== this.state.pinned) {
      this.pin(f.version);
    }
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
    document.getElementById('version-picker').addEventListener('change', (e) => {
      if (e.target.value === 'follow') this.follow();
      else this.pin(Number(e.target.value));
    });
    for (const b of document.querySelectorAll('#tabs button')) b.addEventListener('click', () => this.setView(b.dataset.view));
    document.getElementById('new-map').addEventListener('click', () => this.openForm(true));
    document.getElementById('add-images').addEventListener('click', () => this.openForm(false));
    document.getElementById('delete-map').addEventListener('click', () => this.openDelete());
    window.addEventListener('beforeunload', (e) => { if (this.run && this.run.unsent) e.preventDefault(); });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) return;
      this.loader.wake();
      this.polls.wake();
    });
    window.addEventListener('hashchange', () => {
      const now = writeFragment({ map: this.state.map, version: this.state.follow ? 'latest' : this.state.pinned, view: this.state.view, select: this.state.select, job: this.state.job });
      if (location.hash !== now) this.applyFragment();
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
