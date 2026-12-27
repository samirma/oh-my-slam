// The console's load on the service (ui.md §9), with the clock and the request function given,
// so Node's test runner checks every limit against a fake clock and a fake request function:
// * at most 4 requests in flight, heavy reads (a map's content) one at a time;
// * light reads polled at most every 2 s, never while the page is hidden, the period doubling
//   after a failure up to 30 s and back to 2 s at the first success;
// * a heavy read sent again after a commit no sooner than its spacing (5 s, 30 s for points)
//   after it was last sent, whenever it reaches the head of the queue;
// * a polled read never sent while the page is hidden, even when it waited in the queue;
// * when the selection changes, the reads of the previous one are cancelled (or their answers
//   dropped).
// Which heavy reads are kept, and when they are sent again: reads.mjs.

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
    this.sentAt = new Map(); // key of a heavy read -> when it was last sent
    this.timer = null;
    this.timerAt = null;
    this.queue = [];
    this.running = new Set();
    this.generation = 0;
    this.sent = []; // every path sent, in order (the tests read it)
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

  // A heavy read, named by its `key`. With `spacing` (a read sent again after a commit, ui.md §9)
  // it is sent no sooner than that many ms after the last one sent under the same key.
  heavy(path, { as = 'json', key = path, spacing = 0 } = {}) {
    return this._enqueue({ path, as, heavy: true, key, spacing });
  }

  // Whether the heavy read `key` still waits in the queue.
  queued(key) {
    return this.queue.some((j) => j.heavy && j.key === key);
  }

  // Heavy reads still queued that `match({key, path})` are never sent: their promises
  // reject with Cancelled (a selection that changed, ui.md §9).
  drop(match) {
    for (const job of this.queue.filter((j) => j.heavy && match(j))) {
      this.queue.splice(this.queue.indexOf(job), 1);
      job.reject(new Cancelled());
    }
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
    if (!job.spacing || !this.sentAt.has(job.key)) return 0;
    return Math.max(0, this.sentAt.get(job.key) + job.spacing - now);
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
    if (job.heavy) this.sentAt.set(job.key, this.clock.now());
    const current = () => job.generation === this.generation;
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
// map or filter, ui.md §9 "In flight") has its answer dropped: neither callback runs.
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

  // Start polling. `prev`, the poller this one replaces (the same read of a new map or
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
// (a new map or filter, or a part closed and opened again, as the jobs view left and
// entered) starts from that name's last start and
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
