// The console's load on the service (ui.md §9), with the clock and the request function given,
// so Node's test runner checks every limit against a fake clock and a fake request function:
// * at most 4 requests in flight, heavy reads (a version's content) one at a time;
// * a heavy read's answer kept per key, never asked twice while it is kept;
// * light reads polled at most every 2 s, never while the page is hidden, the period doubling
//   after a failure up to 30 s and back to 2 s at the first success;
// * a spacing (5 s for a new version's reads, 30 s for points) between two runs of a task,
//   and a points read held at its version until its 30 s pass (VersionHold);
// * a heavy read of a followed new version sent no sooner than its spacing after the read of
//   the same kind for the previous version (`space`), whenever it reaches the head of the queue;
// * a polled read never sent while the page is hidden, even when it waited in the queue;
// * when the selection changes, the reads of the previous one are cancelled (or their answers
//   dropped).

export const LIMITS = Object.freeze({
  inFlight: 4,
  pollMs: 2000,
  maxPollMs: 30000,
  contentSpacingMs: 5000,
  pointsSpacingMs: 30000,
});

export const realClock = {
  now: () => Date.now(),
  setTimeout: (fn, ms) => setTimeout(fn, ms),
  clearTimeout: (id) => clearTimeout(id),
};

export class Cancelled extends Error {
  constructor() {
    super('cancelled: the selection changed');
    this.name = 'Cancelled';
  }
}

export class Loader {
  // send(path, {signal, as}) answers a Promise of {body} (api.mjs get); `hidden()` whether the
  // page is hidden (a polled read waits for it to show again: wake)
  constructor(send, { limits = LIMITS, clock = realClock, hidden = () => false } = {}) {
    this.send = send;
    this.limits = limits;
    this.clock = clock;
    this.hidden = hidden;
    this.spaced = new Map(); // space group -> {at, version}: the last heavy read sent under it
    this.timer = null;
    this.timerAt = null;
    this.queue = [];
    this.running = new Set();
    this.cache = new Map(); // key -> {body, version}
    this.pending = new Map(); // key -> Promise of a heavy read asked and not answered
    this.generation = 0;
    this.sent = []; // every path sent, in order (the tests and the raw-body panel read it)
  }

  get inFlight() {
    return this.running.size;
  }

  get heavyInFlight() {
    let n = 0;
    for (const j of this.running) if (j.heavy) n++;
    return n;
  }

  // A light read: sent once a slot is free; a polled one (`poll`) only while the page shows.
  light(path, { as = 'json', poll = false } = {}) {
    return this._enqueue({ path, as, heavy: false, poll });
  }

  // A heavy read, kept under `key` (default: the path) with the `version` it belongs to: the
  // kept answer is given again without a request. With `space` {group, ms} (a read of a followed
  // version, ui.md §9) it is sent no sooner than `ms` after the last read sent under `group` for
  // another version.
  heavy(path, { as = 'json', key = path, version = null, space = null } = {}) {
    if (this.cache.has(key)) return Promise.resolve(this.cache.get(key).body);
    if (this.pending.has(key)) return this.pending.get(key);
    const p = this._enqueue({ path, as, heavy: true, version, key, space }).then((body) => {
      this.cache.set(key, { body, version });
      return body;
    }).finally(() => this.pending.delete(key));
    this.pending.set(key, p);
    return p;
  }

  isKept(key) {
    return this.cache.has(key);
  }

  // Keep only the answers of these versions (the one shown and the one compared); answers kept
  // with no version stay. Heavy reads of another version still queued are dropped (their
  // promises reject with Cancelled): they belong to a selection that changed.
  retain(versions) {
    for (const [key, entry] of this.cache) {
      if (entry.version !== null && !versions.has(entry.version)) this.cache.delete(key);
    }
    this.drop((j) => j.version !== null && j.version !== undefined && !versions.has(j.version));
  }

  // Heavy reads still queued that `match({key, version, path})` are never sent: their promises
  // reject with Cancelled (a selection that changed, ui.md §9). With `running`, those in flight
  // are aborted too and their answers dropped (also Cancelled).
  drop(match, { running = false } = {}) {
    for (const job of this.queue.filter((j) => j.heavy && match(j))) {
      this.queue.splice(this.queue.indexOf(job), 1);
      job.reject(new Cancelled());
    }
    if (!running) return;
    for (const job of this.running) {
      if (!job.heavy || !match(job)) continue;
      job.dropped = true;
      job.controller.abort();
    }
  }

  // Kept answers whose key `match(key)` are dropped: what they were read from is gone (a deleted
  // map, whose name a new map may take with the same version numbers).
  forget(match) {
    for (const key of [...this.cache.keys()]) if (match(key)) this.cache.delete(key);
  }

  // The page shows again: the polled reads that waited are sent.
  wake() {
    this._pump();
  }

  // The selection changed: queued reads are dropped and those in flight aborted; their
  // promises reject with Cancelled.
  cancel() {
    this.generation++;
    for (const job of this.queue.splice(0)) job.reject(new Cancelled());
    for (const job of this.running) job.controller.abort();
  }

  _enqueue(job) {
    return new Promise((resolve, reject) => {
      this.queue.push({ ...job, resolve, reject, generation: this.generation, controller: new AbortController() });
      this._pump();
    });
  }

  // The milliseconds `job` still waits for its spacing (0: it may be sent now).
  spaceWait(job, now = this.clock.now()) {
    if (!job.space) return 0;
    const last = this.spaced.get(job.space.group);
    if (!last || last.version === job.version) return 0;
    return Math.max(0, last.at + job.space.ms - now);
  }

  _pump() {
    const hidden = this.hidden();
    let wait = null;
    while (this.running.size < this.limits.inFlight) {
      const heavyBusy = this.heavyInFlight > 0;
      const now = this.clock.now();
      const i = this.queue.findIndex((j) => {
        if (j.poll && hidden) return false; // nothing is polled while the page is hidden
        if (!j.heavy) return true;
        if (heavyBusy) return false;
        const w = this.spaceWait(j, now);
        if (w > 0) wait = wait === null ? w : Math.min(wait, w);
        return w === 0;
      });
      if (i < 0) break;
      const [job] = this.queue.splice(i, 1);
      this._run(job);
    }
    if (wait === null) return;
    const at = this.clock.now() + wait;
    if (this.timer !== null && this.timerAt <= at) return;
    if (this.timer !== null) this.clock.clearTimeout(this.timer);
    this.timerAt = at;
    this.timer = this.clock.setTimeout(() => {
      this.timer = null;
      this._pump();
    }, wait);
  }

  _run(job) {
    this.running.add(job);
    this.sent.push(job.path);
    if (job.space) this.spaced.set(job.space.group, { at: this.clock.now(), version: job.version });
    const current = () => job.generation === this.generation && !job.dropped;
    this.send(job.path, { signal: job.controller.signal, as: job.as }).then(
      (r) => (current() ? job.resolve(r.body) : job.reject(new Cancelled())),
      (exc) => job.reject(current() && !(exc && exc.name === 'AbortError') ? exc : new Cancelled()),
    ).finally(() => {
      this.running.delete(job);
      this._pump();
    });
  }
}

// A light read polled (ui.md §9): `read(at)`, `at` the time it starts, answers a Promise; `onResult(body)` and
// `onError(exc)` get its outcome. It runs at most once per period, not while `hidden()`, the
// period doubling after a failure up to the maximum and back at the first success. A Cancelled
// read is neither. A read still in flight when the poller stops (the selection changed: another
// version, map or filter, ui.md §9 "In flight") has its answer dropped: neither callback runs.
// With `backoff` false a failure leaves the period: the read spaces what it asks itself.
export class Poller {
  constructor(read, onResult, onError, { clock = realClock, hidden = () => false, limits = LIMITS, backoff = true } = {}) {
    Object.assign(this, { read, onResult, onError, clock, hidden, limits, backoff });
    this.period = limits.pollMs;
    this.timer = null;
    this.lastStart = null;
    this.busy = false;
    this.active = false;
  }

  // Start polling. `prev`, the poller this one replaces (the same read at a new version, map or
  // filter, or reopened; a poller or its {lastStart, period}), passes on its last start and
  // period: the read is still sent at most once a period.
  start(prev = null) {
    this.active = true;
    if (prev && prev.lastStart !== null) {
      this.lastStart = prev.lastStart;
      this.period = prev.period;
      this._schedule(Math.max(0, this.lastStart + this.period - this.clock.now()));
    } else {
      this._schedule(0);
    }
  }

  stop() {
    this.active = false;
    if (this.timer !== null) this.clock.clearTimeout(this.timer);
    this.timer = null;
  }

  // The page became visible again: poll now, if the period allows.
  wake() {
    if (!this.active || this.busy) return;
    const wait = this.lastStart === null ? 0 : Math.max(0, this.lastStart + this.period - this.clock.now());
    this._schedule(wait);
  }

  _schedule(ms) {
    if (this.timer !== null) this.clock.clearTimeout(this.timer);
    this.timer = this.clock.setTimeout(() => this._tick(), ms);
  }

  _tick() {
    this.timer = null;
    if (!this.active) return;
    if (this.hidden()) return; // wake() starts it again
    this.busy = true;
    this.lastStart = this.clock.now();
    Promise.resolve().then(() => this.read(this.lastStart)).then(
      (body) => {
        this.period = this.limits.pollMs;
        if (this.active) this.onResult(body);
      },
      (exc) => {
        if (!(exc instanceof Cancelled) && this.active) {
          if (this.backoff) this.period = Math.min(this.period * 2, this.limits.maxPollMs);
          this.onError(exc);
        }
      },
    ).finally(() => {
      this.busy = false;
      if (this.active) this._schedule(Math.max(0, this.lastStart + this.period - this.clock.now()));
    });
  }
}

// The page's polls (ui.md §9), by name: `sync(want)` (name -> {key, read, ok, err, backoff}) starts the
// polls wanted and stops the others. A read polled anew under a name it was polled under before
// (a new version, map or filter, or a part closed and opened again: the jobs view left and
// entered, the last-pose overlay switched off and on) starts from that name's last start and
// period, so it is still sent at most once a period.
export class PollSet {
  constructor({ clock = realClock, hidden = () => false, limits = LIMITS } = {}) {
    this.options = { clock, hidden, limits };
    this.pollers = new Map(); // name -> {key, poller}
    this.ended = new Map(); // name -> {lastStart, period} of the last poll stopped under it
  }

  sync(want) {
    for (const [name, p] of this.pollers) {
      const w = want.get(name);
      if (!w || w.key !== p.key) {
        p.poller.stop();
        this.pollers.delete(name);
        this.ended.set(name, { lastStart: p.poller.lastStart, period: p.poller.period });
      }
    }
    for (const [name, w] of want) {
      if (this.pollers.has(name)) continue;
      const poller = new Poller(w.read, w.ok, w.err, { ...this.options, backoff: w.backoff });
      this.pollers.set(name, { key: w.key, poller });
      poller.start(this.ended.get(name));
      this.ended.delete(name);
    }
  }

  // The page became visible again (Poller.wake).
  wake() {
    for (const p of this.pollers.values()) p.poller.wake();
  }
}

// A read that follows the version shown but moves to a new version at most every `spacingMs`
// (ui.md §9: points at most every 30 s while following). `pick(map, shown)` answers {version,
// wait}: the version to read now, and while that lags behind `shown` the milliseconds until it
// may move (0 otherwise). A new map, or `reset()` (a new region asked), reads `shown` at once.
export class VersionHold {
  constructor(spacingMs, { clock = realClock } = {}) {
    this.spacingMs = spacingMs;
    this.clock = clock;
    this.at = null; // {map, version, at}: the version last moved to, and when
  }

  pick(map, shown) {
    const now = this.clock.now();
    if (this.at !== null && this.at.map === map && this.at.version !== shown) {
      const wait = this.at.at + this.spacingMs - now;
      if (wait > 0) return { version: this.at.version, wait };
    }
    if (this.at === null || this.at.map !== map || this.at.version !== shown) this.at = { map, version: shown, at: now };
    return { version: shown, wait: 0 };
  }

  reset() {
    this.at = null;
  }
}

// A task run at most once every `spacingMs`: `run(fn)` runs it now when the spacing allows,
// else once when it does (the last fn asked wins).
export class Spacer {
  constructor(spacingMs, { clock = realClock } = {}) {
    this.spacingMs = spacingMs;
    this.clock = clock;
    this.last = null;
    this.timer = null;
    this.next = null;
  }

  delay() {
    return this.last === null ? 0 : Math.max(0, this.last + this.spacingMs - this.clock.now());
  }

  run(fn) {
    const wait = this.delay();
    if (wait === 0 && this.timer === null) {
      this.last = this.clock.now();
      fn();
      return true;
    }
    this.next = fn;
    if (this.timer === null) {
      this.timer = this.clock.setTimeout(() => {
        this.timer = null;
        const f = this.next;
        this.next = null;
        this.last = this.clock.now();
        f();
      }, wait);
    }
    return false;
  }

  cancel() {
    if (this.timer !== null) this.clock.clearTimeout(this.timer);
    this.timer = null;
    this.next = null;
  }
}
