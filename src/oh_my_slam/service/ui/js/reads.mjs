// The heavy reads of the selected map (ui.md §3 "Current state", §9), with no page element: the
// answer kept of each, which instant of the map is the current one, what is stale, and when a
// read is sent again.

import { Cancelled, LIMITS } from './load.mjs';
import { later } from './fields.mjs';

const NOTHING = Object.freeze({ state: 'none', body: null, at: null, stale: false });

export class MapReads {
  // `changed()` is called after each answer
  constructor(loader, changed = () => {}) {
    Object.assign(this, { loader, changed });
    this.reset(null);
  }

  // Another map, or the same name made again: nothing of the one before is kept.
  reset(map) {
    this.map = map;
    this.current = null; // the latest updated_at any answer about the map gave
    this.updated = null; // the latest one an update made: the write of a label makes one too
    this.listed = null; // the one known when the last job list was asked for: every update until then is in `updated`
    this.slots = new Map(); // read name -> {path, state, body, at (its updated_at), asked, error}
  }

  // An answer about `map` gave this `updated_at` (null: none).
  saw(map, at) {
    if (map !== null && map === this.map && later(at, this.current)) this.current = at;
  }

  // A job of `map` gave this `updated_at` (null: it has not committed). It says nothing of a map
  // that is not known to have a state: that of a deleted map's job is not one.
  sawUpdate(map, at) {
    if (map !== this.map || this.current === null) return;
    if (later(at, this.updated)) this.updated = at;
    this.saw(map, at);
  }

  // Whether the map has changed by what may be an update: a job list tells.
  get unlisted() {
    return later(this.current, this.listed);
  }

  // Whether what was read at `at` is no longer the map's current state.
  stale(at) {
    return later(this.current, at);
  }

  // The read `name` as a panel draws it: {state, body, at, stale, error}, `body` the last answer,
  // also while the next one loads or when it failed.
  held(name) {
    const e = this.slots.get(name);
    return e ? { state: e.state, body: e.body, at: e.at, error: e.error, stale: e.body !== null && this.stale(e.at) } : NOTHING;
  }

  // As `held`, once the read is sent when it is due: never answered yet, answered with an earlier
  // state than the current one, or with another `path` (the points of other bounds). One that
  // failed is sent again after the next commit. `spacing` holds between two sends of a name
  // (ui.md §9); `ready` false sends nothing yet; `decode` makes the body from what was sent.
  want(name, path, { as = 'json', spacing = LIMITS.contentSpacingMs, ready = true, decode = (x) => x } = {}) {
    if (this.map === null || this.current === null) return NOTHING;
    const e = this.slots.get(name);
    if (!e && !ready) return { ...NOTHING, state: 'loading' };
    if (ready && this.due(name, e, path)) this.send(name, e, path, { as, spacing: e ? spacing : 0, decode });
    return this.held(name);
  }

  due(name, e, path) {
    if (!e) return true;
    // one still queued is replaced by the read wanted now
    if (e.state === 'loading') return e.path !== path && this.loader.queued(this.key(name));
    return e.path !== path || (e.state === 'error' ? later(this.current, e.asked) : this.stale(e.at));
  }

  key(name) {
    return `${this.map}|${name}`;
  }

  send(name, before, path, { as, spacing, decode }) {
    const { map } = this;
    const key = this.key(name);
    const entry = { path, state: 'loading', body: before ? before.body : null, at: before ? before.at : null, asked: this.current, error: null };
    this.slots.set(name, entry);
    this.loader.drop((j) => j.key === key);
    const end = (what) => (value) => {
      if (this.slots.get(name) !== entry) return; // another map, or replaced meanwhile
      what(value);
      this.changed();
    };
    this.loader.heavy(path, { as, key, spacing }).then(decode).then(end((body) => {
      const at = (body && body.updated_at) || entry.asked;
      this.saw(map, at);
      Object.assign(entry, { state: 'ok', body, at });
    }), end((exc) => {
      if (!(exc instanceof Cancelled)) Object.assign(entry, { state: 'error', error: exc });
      // never sent: what was kept before stays, and it is asked again when wanted
      else if (before && (before.body !== null || before.state === 'error')) this.slots.set(name, { ...before, state: before.state === 'loading' ? 'ok' : before.state });
      else this.slots.delete(name);
    }));
  }

  // Reads no longer open (ui.md §9): those still queued are never sent; with `forget`, their
  // answers go too, and the next one is sent at once.
  close(names, { forget = false } = {}) {
    const keys = new Set(names.map((n) => this.key(n)));
    this.loader.drop((j) => keys.has(j.key));
    if (forget) for (const n of names) this.slots.delete(n);
  }

  // Every read still queued is dropped: another view is opened, which asks for those it shows.
  closeAll() {
    this.close([...this.slots.keys()]);
  }
}
