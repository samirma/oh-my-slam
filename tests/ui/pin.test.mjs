// ui.md §3 version picker: pinned mode stays on the chosen version, and the console never changes
// version silently. A move to a new latest queued while following (at most every 5 s, ui.md §9)
// is dropped when the operator pins a version, whichever version that is.
import test from 'node:test';
import assert from 'node:assert/strict';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { Spacer, LIMITS } from '../../src/oh_my_slam/service/ui/js/load.mjs';

class Clock {
  constructor() { this.t = 0; this.timers = []; this.next = 1; }
  now() { return this.t; }
  setTimeout(fn, ms) { const id = this.next++; this.timers.push({ id, at: this.t + ms, fn }); return id; }
  clearTimeout(id) { this.timers = this.timers.filter((x) => x.id !== id); }
  advance(ms) {
    const end = this.t + ms;
    for (;;) {
      this.timers.sort((a, b) => a.at - b.at);
      const due = this.timers[0];
      if (!due || due.at > end) break;
      this.timers.shift();
      this.t = due.at;
      due.fn();
    }
    this.t = end;
  }
}

function following(clock) {
  globalThis.document = { hidden: false };
  globalThis.requestAnimationFrame = () => {};
  const app = new App();
  app.syncPollers = () => {}; // the polls are not under test
  app.versionSpacer = new Spacer(LIMITS.contentSpacingMs, { clock });
  app.maps = [{ name: 'm', latest_version: 3 }];
  Object.assign(app.state, { map: 'm', follow: true, shown: null });
  app.syncVersion(); // the first version is shown at once
  assert.equal(app.state.shown, 3);
  clock.t = app.versionSpacer.last; // the spacing counts from the first version shown
  // a new latest within 5 s: the move is queued
  app.maps = [{ name: 'm', latest_version: 4 }];
  app.syncVersion();
  assert.equal(app.state.shown, 3);
  assert.notEqual(app.versionSpacer.timer, null);
  return app;
}

for (const [what, n] of [['an earlier version', 2], ['the version shown', 3]]) {
  test(`pinning ${what} while a move to the latest is queued stays on it`, () => {
    const clock = new Clock();
    try {
      const app = following(clock);
      app.pin(n);
      assert.equal(app.versionSpacer.timer, null);
      clock.advance(LIMITS.contentSpacingMs * 2);
      assert.equal(app.state.shown, n);
      assert.equal(app.state.pinned, n);
      assert.equal(app.state.follow, false);
      // a newer latest while pinned moves nothing either
      app.maps = [{ name: 'm', latest_version: 5 }];
      app.syncVersion();
      clock.advance(LIMITS.contentSpacingMs * 2);
      assert.equal(app.state.shown, n);
      // following again moves to the latest at once
      app.follow();
      assert.equal(app.state.shown, 5);
    } finally {
      delete globalThis.document;
    }
  });
}
