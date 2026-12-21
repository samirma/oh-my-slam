// ui.md §9 Heavy reads: a keyframe's image is the same in every version that holds the keyframe
// (api.md §10). It is read only when the keyframe's panel opens, kept per keyframe, and never
// read again because the version shown changed. Against a fake fetch.
import test from 'node:test';
import assert from 'node:assert/strict';
import { App } from '../../src/oh_my_slam/service/ui/js/main.mjs';
import { Loader } from '../../src/oh_my_slam/service/ui/js/load.mjs';
import { ReadError } from '../../src/oh_my_slam/service/ui/js/api.mjs';

const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };

class FakeSend {
  constructor() { this.calls = []; }
  send(path) {
    return new Promise((resolve, reject) => this.calls.push({ path, resolve: (body) => resolve({ body }), reject }));
  }
  images() { return this.calls.filter((c) => c.path.includes('/frames/image')); }
}

function setup() {
  globalThis.document = { hidden: false };
  globalThis.requestAnimationFrame = () => {};
  const send = new FakeSend();
  const app = new App();
  app.loader = new Loader((p, o) => send.send(p, o));
  app.syncPollers = () => {}; // the polls are not under test: only the image reads are sent
  Object.assign(app.state, { map: 'm', shown: 3 });
  return { app, send };
}

function teardown() {
  delete globalThis.document;
}

test("a keyframe's image is read once and kept across new versions (follow and pin)", async () => {
  const { app, send } = setup();
  try {
    assert.equal(app.frameImage('a').state, 'loading');
    assert.equal(app.frameImage('a').state, 'loading'); // asked once
    assert.deepEqual(send.images().map((c) => c.path), ['/api/maps/m/frames/image?version=3&frame=a']);
    const blob = { image: 'a' };
    send.images()[0].resolve(blob);
    await flush();
    assert.equal(app.frameImage('a').state, 'ok');
    assert.equal(app.frameImage('a').body, blob);
    // following moves to new versions, then the operator pins an earlier one: no read again
    app.setShown(4);
    app.setShown(5);
    app.pin(4);
    const r = app.frameImage('a');
    assert.equal(r.state, 'ok');
    assert.equal(r.body, blob);
    assert.equal(send.images().length, 1);
    // another keyframe's panel: read at the version shown then
    app.frameImage('b');
    assert.deepEqual(send.images().map((c) => c.path).slice(1), ['/api/maps/m/frames/image?version=4&frame=b']);
    // another map: its images are its own
    app.selectMap('n');
    assert.equal(app.images.size, 0);
  } finally {
    teardown();
  }
});

test('an image read never sent is asked again; a failed one when its panel opens again', async () => {
  const { app, send } = setup();
  try {
    assert.equal(app.frameImage('none-yet').state, 'loading');
    app.state.map = null;
    assert.equal(app.frameImage('a').state, 'none');
    app.state.map = 'm';
    // a heavy read is in flight: the next one waits in the queue, and a new version drops it
    app.frameImage('a');
    assert.equal(send.images().length, 1);
    app.setShown(4);
    await flush();
    assert.equal(app.images.has('m|a'), false);
    app.frameImage('a');
    send.images()[0].resolve({});
    await flush();
    assert.deepEqual(send.images().map((c) => c.path).slice(1), ['/api/maps/m/frames/image?version=4&frame=a']);
    // a failed read keeps its code and message until the panel opens again
    send.images()[1].reject(new ReadError('internal', 'no image'));
    await flush();
    const failed = app.frameImage('a');
    assert.equal(failed.state, 'error');
    assert.equal(failed.error.code, 'internal');
    app.setShown(5);
    assert.equal(app.frameImage('a').state, 'error'); // not read again for a new version
    assert.equal(send.images().length, 2);
    app.select('keyframe', 'a');
    assert.equal(app.frameImage('a').state, 'loading');
    assert.equal(send.images().length, 3);
    // a keyframe no longer selected: its queued read is not sent, and the one in flight is
    // dropped with its answer (ui.md §9 "In flight")
    app.frameImage('b');
    app.select('keyframe', 'a'); // closed
    await flush();
    assert.equal(app.images.has('m|b'), false);
    send.images()[2].resolve({ late: true }); // a fetch that answers although aborted
    await flush();
    assert.equal(app.images.has('m|a'), false); // the answer of the previous selection is dropped
    assert.equal(app.loader.isKept('m|frameImage|{"frame":"a"}'), false);
    // version_gone: the version is told gone, and the image is read at the version shown next
    app.select('keyframe', 'a');
    app.pin(5);
    app.frameImage('a');
    await flush();
    send.images()[3].reject(new ReadError('version_gone', 'gone'));
    await flush();
    assert.equal(app.gone, 5);
    assert.equal(app.images.has('m|a'), false);
    // an answer for an entry no longer kept is not used
    app.frameImage('c');
    app.images.clear();
    send.images()[4].resolve({});
    await flush();
    assert.equal(app.images.size, 0);
    app.frameImage('d');
    app.images.clear();
    send.images()[5].reject(new ReadError('internal', 'late'));
    await flush();
    assert.equal(app.images.size, 0);
  } finally {
    teardown();
  }
});

test('at most 20 keyframe images are kept, the oldest dropped first', () => {
  const { app } = setup();
  try {
    for (let i = 0; i < 22; i++) app.frameImage(`f${i}`);
    assert.equal(app.images.size, 20);
    assert.equal(app.images.has('m|f0'), false);
    assert.equal(app.images.has('m|f1'), false);
    assert.equal(app.images.has('m|f21'), true);
  } finally {
    teardown();
  }
});
