// ui.md §10 "Keyboard": the plan and 3-D views are used without a pointer. The keys' effects are
// pure functions of the view (geom.mjs planKey, mat.mjs orbitKey), tested here; the page's other
// controls are buttons, selects, inputs, links and summaries, reached by Tab (tests/browser).
import test from 'node:test';
import assert from 'node:assert/strict';
import * as g from '../../src/oh_my_slam/service/ui/js/geom.mjs';
import { orbitEye, orbitKey } from '../../src/oh_my_slam/service/ui/js/mat.mjs';

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test('the plan view pans, zooms about its centre, fits and acts at its centre by key', () => {
  const view = { cx: 1, cy: 2, scale: 25, width: 800, height: 600 };
  const step = g.PAN_PX / view.scale;
  close(g.planKey(view, 'ArrowLeft').view.cx, 1 - step);
  close(g.planKey(view, 'ArrowRight').view.cx, 1 + step);
  close(g.planKey(view, 'ArrowUp').view.cy, 2 + step); // +y is up on the screen
  close(g.planKey(view, 'ArrowDown').view.cy, 2 - step);
  for (const [key, factor] of [['+', 1.25], ['=', 1.25], ['-', 0.8]]) {
    const v = g.planKey(view, key).view;
    close(v.scale, view.scale * factor);
    // the centre stays where it was: the map point under it does not move
    const [x, y] = g.screenToMap(v, 400, 300);
    close(x, 1);
    close(y, 2);
  }
  assert.deepEqual(g.planKey(view, '0'), { fit: true });
  assert.deepEqual(g.planKey(view, 'Enter'), { at: [400, 300] });
  assert.deepEqual(g.planKey(view, ' '), { at: [400, 300] });
  assert.equal(g.planKey(view, 'Tab'), null); // Tab moves the focus on, as everywhere
  assert.equal(g.planKey(view, 'a'), null);
});

test('a point placed by Enter after arrows is the map point the cross shows', () => {
  let view = { cx: 0, cy: 0, scale: 50, width: 640, height: 480 };
  for (const key of ['ArrowRight', 'ArrowRight', 'ArrowUp', '+']) view = g.planKey(view, key).view;
  const at = g.planKey(view, 'Enter').at;
  const [x, y] = g.screenToMap(view, ...at);
  close(x, 2 * g.PAN_PX / 50);
  close(y, g.PAN_PX / 50);
});

test('the 3-D view orbits with z up, pans with Shift and zooms by key', () => {
  const o = { target: [1, 2, 0.5], yaw: 30, pitch: 20, distance: 10 };
  assert.equal(orbitKey(o, 'ArrowLeft').yaw, 35);
  assert.equal(orbitKey(o, 'ArrowRight').yaw, 25);
  assert.equal(orbitKey(o, 'ArrowUp').pitch, 25);
  assert.equal(orbitKey(o, 'ArrowDown').pitch, 15);
  assert.equal(orbitKey({ ...o, pitch: 88 }, 'ArrowUp').pitch, 89.9);
  assert.equal(orbitKey({ ...o, pitch: -88 }, 'ArrowDown').pitch, -89.9);
  close(orbitKey(o, '+').distance, 8);
  close(orbitKey(o, '=').distance, 8);
  close(orbitKey(o, '-').distance, 12.5);
  assert.equal(orbitKey({ ...o, distance: 0.21 }, '+').distance, 0.2);
  assert.equal(orbitKey(o, 'x'), null);
  assert.equal(orbitKey(o, 'x', true), null);
  assert.equal(orbitKey(o, 'ArrowNowhere', true), null);
  // Shift: the target moves along the screen's right and the forward on the ground, z kept
  const eye = orbitEye(o.target, o.yaw, o.pitch, o.distance);
  const fwd = [o.target[0] - eye[0], o.target[1] - eye[1]];
  const n = Math.hypot(...fwd);
  const right = orbitKey(o, 'ArrowRight', true).target;
  const up = orbitKey(o, 'ArrowUp', true).target;
  const left = orbitKey(o, 'ArrowLeft', true).target;
  const down = orbitKey(o, 'ArrowDown', true).target;
  close((up[0] - o.target[0]) * fwd[0] / n + (up[1] - o.target[1]) * fwd[1] / n, o.distance / 10);
  close((down[0] - o.target[0]) * fwd[0] / n + (down[1] - o.target[1]) * fwd[1] / n, -o.distance / 10);
  // right is forward turned clockwise seen from above: (f_y, -f_x)
  close((right[0] - o.target[0]) * fwd[1] / n - (right[1] - o.target[1]) * fwd[0] / n, o.distance / 10);
  close(left[0] + right[0], 2 * o.target[0]);
  for (const t of [right, up, left, down]) assert.equal(t[2], o.target[2]);
});
