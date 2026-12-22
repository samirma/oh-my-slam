// The 3-D view (ui.md §5): the fused points of one points read over the summary's bounds, the
// keyframes as frustums, the objects as boxes, the floor and the map axes, in hand-written
// WebGL 2 (README "Operator console"). z is kept up.

import * as g from './geom.mjs';
import * as fmt from './format.mjs';
import { FOVY_DEG, fitOrbit, lookAt, multiply, orbitEye, orbitKey, perspective, project } from './mat.mjs';
import { button, fill, h } from './dom.mjs';
import { boundsOf, colourOf, has, listOf, textColour } from './fields.mjs';
import { PALETTE } from './plan.mjs';
import { LIMITS, VersionHold } from './load.mjs';

const VS = `#version 300 es
uniform mat4 uViewProj;
uniform float uSize;
in vec3 aPos;
in vec3 aColour;
out vec3 vColour;
out float vZ;
void main() {
  gl_Position = uViewProj * vec4(aPos, 1.0);
  gl_PointSize = uSize;
  vColour = aColour;
  vZ = aPos.z;
}`;
const FS = `#version 300 es
precision mediump float;
uniform float uClip;
in vec3 vColour;
in float vZ;
out vec4 colour;
void main() {
  if (vZ > uClip) discard;
  colour = vec4(vColour, 1.0);
}`;
const GREY = [0.55, 0.55, 0.55];
const FRUSTUM_M = 0.25; // a keyframe's frustum depth
const FRUSTUM_SMALL_M = 0.15; // a provisional keyframe's
const HEIGHT_SPAN_M = 2.0;
const SELECT_MARGIN_M = 0.05; // the selected box's second outline, this far outside it // the height colouring runs over 0-2 m above floor_z_m
const POINT_PX = { min: 1, max: 8, start: 3 }; // the points' size on the screen, in CSS pixels
const COLOUR_WORDS = {
  rgb: 'colour: each point\'s rgb',
  object: 'colour: its object\'s display color, mid-grey for points of no object',
  height: `colour: height above floor_z_m, 0 m (dark violet) to ${HEIGHT_SPAN_M.toFixed(2)} m (yellow)`,
};

export class View3d {
  constructor(app) {
    this.app = app;
    this.colourMode = 'rgb';
    this.showStruck = false;
    this.show = { cameras: true, boxes: true, labels: true }; // the layers over the points
    this.pointPx = POINT_PX.start;
    this.uploaded = { points: null, closer: null }; // what each point mesh was filled from
    this.clip = null; // metres; null: the default (highest camera + 0.3 m)
    this.orbit = null;
    this.closer = null; // {centre}
    // the overview and the closer look each read points of a new version at most every 30 s
    this.pointsHold = new VersionHold(LIMITS.pointsSpacingMs);
    this.closerHold = new VersionHold(LIMITS.pointsSpacingMs);
    this.drawn = { points: null, closer: null }; // {map, version, body}: the points read drawn
    this.build();
    this.gl = this.canvas.getContext('webgl2', { antialias: true });
    if (this.gl) this.initGl();
  }

  // Another map is selected: nothing of the previous one stays, and the view is fitted to the new
  // one's bounds once they are read. A new version of the same map keeps the view (ui.md §5).
  reset() {
    this.d = null;
    this.orbit = null;
    this.vp = null;
    this.clip = null;
    this.closer = null;
    this.drawn = { points: null, closer: null };
    this.uploaded = { points: null, closer: null };
    for (const m of Object.values(this.buffers || {})) m.count = 0;
  }

  build() {
    this.canvas = h('canvas', { tabindex: '0', 'data-key': '3d-canvas', 'aria-label': '3-D view: drag or arrows to orbit, shift-drag or shift-arrows to pan, wheel or + and - to zoom' });
    this.labels = h('canvas', { class: 'labels', 'aria-hidden': 'true' });
    this.colourSelect = h('select', { 'data-key': '3d-colour', 'aria-label': 'Colour points by', onchange: (e) => { this.colourMode = e.target.value; this.uploadPoints(true); this.refresh(); } },
      [['rgb', 'rgb'], ['object', 'object'], ['height', 'height above floor']].map(([v, t]) => h('option', { value: v }, t)));
    this.clipInput = h('input', { type: 'range', min: '0', max: '1', step: '0.01', 'data-key': '3d-clip', 'aria-label': 'Clip height', oninput: (e) => { this.clip = Number(e.target.value); this.draw(); this.renderInfo(); } });
    this.sizeText = h('span', { class: 'muted' }, ` ${this.pointPx} px`);
    this.sizeInput = h('input', { type: 'range', min: String(POINT_PX.min), max: String(POINT_PX.max), step: '1', value: String(this.pointPx), 'data-key': '3d-point-size', 'aria-label': 'Point size in pixels', oninput: (e) => this.setPointSize(Number(e.target.value)) });
    const layer = (k, text) => h('label', {}, h('input', { type: 'checkbox', checked: this.show[k], 'data-key': `3d-show-${k}`, onchange: (e) => this.setShown(k, e.target.checked) }), ` ${text}`);
    this.info = h('div', { class: 'readout' });
    this.note = h('div', { class: 'readout' });
    this.root = h('div', { class: 'view3d' },
      h('div', { class: 'toolbar' },
        h('label', {}, 'Points colour ', this.colourSelect),
        h('label', {}, 'Point size ', this.sizeInput, this.sizeText),
        h('label', {}, 'Clip above ', this.clipInput),
        layer('cameras', 'cameras'), layer('boxes', 'object boxes'), layer('labels', 'object labels'),
        h('label', {}, h('input', { type: 'checkbox', 'data-key': '3d-struck', onchange: (e) => { this.showStruck = e.target.checked; this.uploadLines(); this.refresh(); } }), ' struck objects'),
        button('Top view', () => { if (this.orbit) { this.orbit.pitch = 89.9; this.orbit.yaw = -90; this.draw(); } }, { 'data-key': '3d-top' }),
        button('Fit', () => { this.orbit = null; this.draw(); }, { 'data-key': '3d-fit' }),
        button('Closer look (1 m at 1 cm)', () => this.closerLook(), { 'data-key': '3d-closer' }),
        button('Clear closer look', () => { this.dropCloser(); this.closer = null; this.app.changed(); }, { 'data-key': '3d-closer-clear' })),
      h('div', { class: 'stage' }, this.canvas, this.labels),
      this.note, this.info, this.legend = h('div', { class: 'legend' }));
    this.bindInput();
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }

  setShown(layer, on) {
    this.show[layer] = on;
    this.uploadLines();
    this.refresh();
  }

  setPointSize(px) {
    this.pointPx = Math.max(POINT_PX.min, Math.min(POINT_PX.max, px));
    fill(this.sizeText, ` ${this.pointPx} px`);
    this.draw();
  }

  // A toggle changed what is drawn: drawn again, with its legend (ui.md §10 "Legends").
  refresh() {
    if (!this.d) return;
    this.draw();
    this.renderInfo();
  }

  initGl() {
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    const p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    this.prog = p;
    this.loc = { vp: gl.getUniformLocation(p, 'uViewProj'), size: gl.getUniformLocation(p, 'uSize'), clip: gl.getUniformLocation(p, 'uClip'), pos: gl.getAttribLocation(p, 'aPos'), col: gl.getAttribLocation(p, 'aColour') };
    this.buffers = { points: this.mesh(), closer: this.mesh(), lines: this.mesh() };
    gl.enable(gl.DEPTH_TEST);
  }

  mesh() {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    const pos = gl.createBuffer(), col = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, pos);
    gl.enableVertexAttribArray(this.loc.pos);
    gl.vertexAttribPointer(this.loc.pos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, col);
    gl.enableVertexAttribArray(this.loc.col);
    gl.vertexAttribPointer(this.loc.col, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    return { vao, pos, col, count: 0 };
  }

  fillMesh(m, xyz, rgb) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, m.pos);
    gl.bufferData(gl.ARRAY_BUFFER, xyz, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.col);
    gl.bufferData(gl.ARRAY_BUFFER, rgb, gl.STATIC_DRAW);
    m.count = xyz.length / 3;
  }

  // -- data ---------------------------------------------------------------------------------

  pointsParams() {
    // a summary without bounds_m has no box to read the overview over: no points, the rest drawn
    const b = boundsOf(this.summary());
    if (!b) return null;
    return { min: b[0], max: b[1], voxel: g.overviewVoxel(b), maxPoints: g.OVERVIEW_MAX_POINTS };
  }

  summary() {
    const a = this.app;
    return a.summary && a.summary.map === a.state.map ? a.summary : null;
  }

  update() {
    const a = this.app;
    const params = this.pointsParams();
    this.d = {
      frames: a.shown('frames'),
      objects: a.has('O8') ? a.shown('objects') : { state: 'off' },
      points: params && a.has('O6') ? this.pointsRead('points', this.pointsHold, params, this.boxReady()) : { state: params ? 'off' : 'none' },
      closer: this.closer ? this.pointsRead('closer', this.closerHold, this.closerParams()) : null,
    };
    if (!this.gl) {
      fill(this.note, h('span', { class: 'error' }, 'This browser has no WebGL 2: the 3-D view cannot be drawn. The other views work.'));
      return;
    }
    this.uploadPoints(false);
    this.uploadLines();
    this.draw();
    this.renderInfo();
  }

  // Whether the overview's box (the summary's bounds_m) is the version shown's: after the views
  // move to a new version, the summary polled until then is the previous version's, whose
  // bounds would make a read the new version's own bounds repeat (ui.md §9: points at most
  // every 30 s). A summary without map_version is taken as the version shown's.
  boxReady() {
    const s = this.summary();
    return !s || !has(s, 'map_version') || s.map_version === this.app.state.shown;
  }

  // A points read (`slot`: the overview or the closer look); a new version's again at most
  // every 30 s (ui.md §9, `hold`): until then the earlier version's, marked stale. While its box
  // is not yet the version shown's (`ready` false) nothing is read and the hold is not moved, so
  // a new version and its new box make one read.
  pointsRead(slot, hold, params, ready = true) {
    const a = this.app;
    if (!ready) return this.drawnPoints(slot);
    const { wait } = hold.pick(a.state.map, a.state.shown);
    if (wait > 0) {
      if (!this.retry) this.retry = setTimeout(() => { this.retry = null; a.changed(); }, wait);
      return this.drawnPoints(slot);
    }
    const r = a.want('points', a.state.shown, params);
    if (r.state === 'ok') this.drawn[slot] = { map: a.state.map, version: a.state.shown, body: r.body };
    const drawn = this.drawn[slot];
    // while a new version of this map loads, or when its read failed: the earlier points, stale
    if (r.state !== 'ok' && drawn && drawn.map === a.state.map) return { ...r, body: drawn.body, stale: drawn.version !== a.state.shown, version: drawn.version };
    return { ...r, stale: false, version: a.state.shown };
  }

  // The points already drawn, marked stale when of another version: never a second read of the
  // earlier version (whose answer may no longer be kept) nor a read of the new one.
  drawnPoints(slot) {
    const a = this.app;
    const drawn = this.drawn[slot];
    if (drawn && drawn.map === a.state.map) return { state: 'ok', body: drawn.body, stale: drawn.version !== a.state.shown, version: drawn.version };
    return { state: 'loading', stale: false, version: a.state.shown };
  }

  closerParams() {
    const b = g.closerBox(this.closer.centre);
    return { min: b.min, max: b.max, voxel: b.voxel, maxPoints: g.OVERVIEW_MAX_POINTS };
  }

  closerLook() {
    const sel = this.app.state.select;
    let centre = this.orbit ? this.orbit.target : null;
    if (sel && sel.kind === 'object') {
      const o = this.objects().find((x) => String(x.id) === sel.id);
      if (o) centre = o.centre_m;
    } else if (sel && sel.kind === 'keyframe') {
      const f = this.frames().find((x) => x.name === sel.id);
      if (f) centre = g.position(f.T_map_cam);
    }
    if (!centre) return;
    // one such box at a time: the previous one is dropped
    this.dropCloser();
    this.closer = { centre: centre.map((v) => Math.round(v * 1000) / 1000) };
    // a new box is a new region: read at the version shown at once
    this.closerHold.reset();
    this.drawn.closer = null;
    this.app.changed();
  }

  // The closer look's box is no longer open (cleared or replaced, ui.md §5, §9): its answers are
  // dropped and its reads still queued never sent.
  dropCloser() {
    const closer = (k) => typeof k === 'string' && k.includes('|points|') && k.includes('"voxel":0.01');
    for (const k of [...this.app.results.keys()]) if (closer(k)) this.app.results.delete(k);
    this.app.loader.drop((j) => closer(j.key));
  }

  frames() {
    return listOf(this.d && this.d.frames && this.d.frames.body, 'frames');
  }

  objects() {
    return listOf(this.d && this.d.objects && this.d.objects.body, 'objects');
  }

  pointArrays(body) {
    const xyz = g.decodeBinary(body.xyz).data;
    const n = xyz.length / 3;
    const rgb = new Float32Array(n * 3);
    const floor = (this.summary() && this.summary().floor_z_m) || 0;
    if (this.colourMode === 'rgb') {
      const c = g.decodeBinary(body.rgb).data;
      for (let i = 0; i < n * 3; i++) rgb[i] = c[i] / 255;
    } else if (this.colourMode === 'object') {
      const ids = g.decodeBinary(body.object_id).data;
      const colours = new Map(this.objects().map((o) => [o.id, objectRgb(o)]));
      for (let i = 0; i < n; i++) rgb.set(colours.get(ids[i]) || GREY, i * 3);
    } else {
      for (let i = 0; i < n; i++) rgb.set(g.scaleColour((xyz[i * 3 + 2] - floor) / HEIGHT_SPAN_M).map((v) => v / 255), i * 3);
    }
    return [xyz, rgb];
  }

  uploadPoints(force) {
    if (!this.d || !this.gl) return;
    for (const slot of ['points', 'closer']) {
      const body = this.d[slot] && this.d[slot].body;
      if (!body) { // none of this map or this box: nothing of another one stays on the screen
        this.buffers[slot].count = 0;
        this.uploaded[slot] = null;
        continue;
      }
      // filled from these very bodies: two maps can have equal versions and object counts
      const from = [body, this.colourMode, this.colourMode === 'object' ? this.d.objects && this.d.objects.body : null,
        this.colourMode === 'height' ? this.summary() && this.summary().floor_z_m : null];
      const was = this.uploaded[slot];
      if (!force && was && from.every((v, i) => v === was[i])) continue;
      this.uploaded[slot] = from;
      this.fillMesh(this.buffers[slot], ...this.pointArrays(body));
    }
  }

  uploadLines() {
    const [xyz, rgb] = lineArrays(this.summary(), this.frames(), this.objects(), {
      select: this.app.state.select, plan: this.app.plan, showStruck: this.showStruck, closer: this.closer, cameras: this.show.cameras, boxes: this.show.boxes });
    if (this.gl) this.fillMesh(this.buffers.lines, new Float32Array(xyz), new Float32Array(rgb));
  }

  // -- drawing ------------------------------------------------------------------------------

  // The fit to the bounds (ui.md §5): the whole box in the view of `aspect` (width / height).
  defaultOrbit(aspect) {
    const s = this.summary();
    if (!s) return null;
    // a summary without bounds_m: the default box of the plan view
    const [lo, hi] = boundsOf(s) || [[-5, -5, 0], [5, 5, 0]];
    return fitOrbit(lo, hi, aspect);
  }

  clipHeight() {
    if (this.clip !== null) return this.clip;
    const def = g.defaultClip(this.frames());
    return def === null ? 1e9 : def;
  }

  viewProj(w, hgt) {
    const o = this.orbit;
    const eye = orbitEye(o.target, o.yaw, o.pitch, o.distance);
    return multiply(perspective(FOVY_DEG, w / hgt, Math.max(o.distance / 1000, 0.01), o.distance * 20 + 100), lookAt(eye, o.target, [0, 0, 1]));
  }

  draw() {
    if (!this.gl || !this.d) return;
    const cv = this.canvas;
    const w = cv.clientWidth, hgt = cv.clientHeight;
    if (!w || !hgt) return;
    this.orbit ||= this.defaultOrbit(w / hgt);
    const dpr = window.devicePixelRatio || 1;
    for (const c of [cv, this.labels]) {
      if (c.width !== Math.round(w * dpr) || c.height !== Math.round(hgt * dpr)) {
        c.width = Math.round(w * dpr);
        c.height = Math.round(hgt * dpr);
      }
    }
    const gl = this.gl;
    gl.viewport(0, 0, cv.width, cv.height);
    gl.clearColor(0x1d / 255, 0x20 / 255, 0x27 / 255, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const ctx = this.labels.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    if (!this.orbit) return; // the map's bounds are not read yet: an empty stage
    gl.useProgram(this.prog);
    const vp = this.viewProj(w, hgt);
    this.vp = vp;
    gl.uniformMatrix4fv(this.loc.vp, false, vp);
    // the clip hides points only (ui.md §5): cameras, boxes and references stay
    for (const [name, mode, size, clip] of [['points', gl.POINTS, this.pointPx * dpr, this.clipHeight()],
      ['closer', gl.POINTS, (this.pointPx + 0.5) * dpr, this.clipHeight()], ['lines', gl.LINES, 1, 1e9]]) {
      const m = this.buffers[name];
      if (!m.count) continue;
      gl.uniform1f(this.loc.size, size);
      gl.uniform1f(this.loc.clip, clip);
      gl.bindVertexArray(m.vao);
      gl.drawArrays(mode, 0, m.count);
    }
    gl.bindVertexArray(null);
    if (this.show.labels) this.drawLabels(ctx, w, hgt);
  }

  drawLabels(ctx, w, hgt) {
    ctx.font = '12px system-ui, sans-serif';
    for (const o of this.objects()) {
      // a record without centre_m (a later minor removed it) has no label; the rest do
      if ((o.state === 'struck' && !this.showStruck) || !Array.isArray(o.centre_m)) continue;
      const p = project(this.vp, o.centre_m, w, hgt);
      if (!p || p[2] > 1) continue;
      const text = `${o.label} #${o.id}${o.state === 'struck' ? ' (struck)' : o.state === 'moved' ? ' (moved)' : ''}`;
      ctx.lineWidth = 3;
      ctx.strokeStyle = PALETTE.bg;
      ctx.strokeText(text, p[0] + 4, p[1] - 4);
      // in its display colour, lightened when needed to 4.5:1 on the page (ui.md §10)
      ctx.fillStyle = textColour(colourOf(o) || g.rgbOf(PALETTE.fused));
      ctx.fillText(text, p[0] + 4, p[1] - 4);
    }
  }

  renderInfo() {
    const d = this.d;
    const notes = [];
    for (const [name, r] of [['points', d.points], ['keyframes', d.frames], ['objects', d.objects], ['closer look', d.closer]]) {
      if (!r) continue;
      if (r.state === 'loading') notes.push(h('span', { class: 'loading' }, `${name}: loading… `));
      if (r.state === 'error') notes.push(h('span', { class: 'error' }, `${name}: ${r.error.code}: ${r.error.message} `));
      if (r.state === 'off') notes.push(h('span', { class: 'muted' }, `${name}: not served by this service (capabilities) `));
      if (r.stale) notes.push(h('span', { class: 'stale-mark' }, `${name}: showing version ${r.version} (stale) `));
    }
    const behind = this.app.staleText();
    if (behind) notes.push(h('span', { class: 'stale-mark' }, `${behind} `));
    fill(this.note, notes);
    const p = d.points && d.points.body;
    const def = g.defaultClip(this.frames());
    const s = this.summary();
    const b = boundsOf(s);
    if (b) {
      const range = g.clipRange(b);
      this.clipInput.min = String(range.min);
      this.clipInput.max = String(range.max);
      this.clipInput.value = String(this.clipHeight() > 1e8 ? this.clipInput.max : this.clipHeight());
    }
    fill(this.info, p ? `map_version ${p.map_version} · ${p.xyz.shape[0]} points · voxel_m ${fmt.metres(p.voxel_m)} · truncated ${p.truncated} · ` +
      `clip above ${fmt.metres(this.clipHeight() > 1e8 ? null : this.clipHeight())}${this.clip === null && def !== null ? ' (highest camera + 0.3 m)' : ''}` +
      (d.closer && d.closer.body ? ` · closer look: ${d.closer.body.xyz.shape[0]} points at ${fmt.metres(d.closer.body.voxel_m)}` : '') +
      ` · ${COLOUR_WORDS[this.colourMode]}` : '');
    this.renderLegend();
  }

  // Every layer that is on, with its units (ui.md §10).
  renderLegend() {
    const items = legend3d({
      colourMode: this.colourMode, colourBy: this.app.plan ? this.app.plan.colourBy : 'pose_state',
      floor: this.summary() ? this.summary().floor_z_m : null, clip: this.clipHeight() > 1e8 ? null : this.clipHeight(),
      struck: this.showStruck, closer: Boolean(this.closer), ...this.show,
    });
    fill(this.legend, items.map(([colour, text]) => {
      const mark = h('span', { class: 'swatch', 'aria-hidden': 'true' });
      if (colour) mark.style.background = colour;
      return h('span', { class: 'item' }, mark, text);
    }));
  }

  // -- input --------------------------------------------------------------------------------

  pick(sx, sy) {
    if (!this.vp) return null;
    const w = this.canvas.clientWidth, hgt = this.canvas.clientHeight;
    let best = null, bestD = 12;
    // what is hidden is not picked
    for (const f of this.show.cameras ? this.frames() : []) {
      if (!Array.isArray(f.T_map_cam)) continue;
      const p = project(this.vp, g.position(f.T_map_cam), w, hgt);
      if (p && Math.hypot(p[0] - sx, p[1] - sy) < bestD) { best = ['keyframe', f.name]; bestD = Math.hypot(p[0] - sx, p[1] - sy); }
    }
    for (const o of this.show.boxes || this.show.labels ? this.objects() : []) {
      if ((o.state === 'struck' && !this.showStruck) || !Array.isArray(o.centre_m)) continue;
      const p = project(this.vp, o.centre_m, w, hgt);
      if (p && Math.hypot(p[0] - sx, p[1] - sy) < bestD) { best = ['object', o.id]; bestD = Math.hypot(p[0] - sx, p[1] - sy); }
    }
    return best;
  }

  bindInput() {
    const cv = this.canvas;
    let drag = null;
    cv.addEventListener('pointerdown', (e) => {
      cv.setPointerCapture(e.pointerId);
      drag = { x: e.offsetX, y: e.offsetY, orbit: this.orbit && { ...this.orbit, target: [...this.orbit.target] }, pan: e.shiftKey || e.button === 2, moved: false };
    });
    cv.addEventListener('pointermove', (e) => {
      if (!drag || !drag.orbit) return;
      const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
      const o = drag.orbit;
      if (drag.pan) {
        const k = o.distance / this.canvas.clientHeight;
        const yaw = o.yaw * Math.PI / 180;
        // screen right is (-sin yaw, cos yaw); dragging down moves the target forward, along
        // (-cos yaw, -sin yaw)
        const rx = -Math.sin(yaw), ry = Math.cos(yaw);
        this.orbit = { ...o, target: [o.target[0] - (dx * rx + dy * Math.cos(yaw)) * k,
          o.target[1] - (dx * ry + dy * Math.sin(yaw)) * k, o.target[2]] };
      } else {
        this.orbit = { ...o, yaw: o.yaw - dx * 0.4, pitch: Math.max(-89.9, Math.min(89.9, o.pitch + dy * 0.4)) };
      }
      this.draw();
    });
    cv.addEventListener('pointerup', (e) => {
      if (drag && !drag.moved) {
        const hit = this.pick(e.offsetX, e.offsetY);
        if (hit) this.app.select(hit[0], hit[1]);
      }
      drag = null;
    });
    cv.addEventListener('contextmenu', (e) => e.preventDefault());
    cv.addEventListener('wheel', (e) => {
      if (!this.orbit) return;
      e.preventDefault();
      this.orbit = { ...this.orbit, distance: Math.max(0.2, this.orbit.distance * Math.exp(e.deltaY * 0.0015)) };
      this.draw();
    }, { passive: false });
    cv.addEventListener('keydown', (e) => {
      if (!this.orbit) return;
      const next = orbitKey(this.orbit, e.key, e.shiftKey);
      if (!next) return;
      e.preventDefault();
      this.orbit = next;
      this.draw();
    });
  }
}

// The 3-D view's line vertices [xyz, rgb] (ui.md §5): the floor squares and axes, keyframe
// frustums, object boxes and the closer-look cube. A record that lacks a field it needs (a later
// minor removed it) is left out and the rest drawn; a summary without bounds_m has no floor
// squares (ui.md §3 "Later minors").
export function lineArrays(s, frames, objects, { select = null, plan = null, showStruck = false, closer = null, cameras = true, boxes = true } = {}) {
  const xyz = [], rgb = [];
  const record = (draw) => {
    const px = [], pc = [];
    try {
      draw((a, b, c) => { px.push(...a, ...b); pc.push(...c, ...c); });
    } catch (exc) {
      console.warn('not drawn:', exc && exc.message);
      return;
    }
    for (let i = 0; i < px.length; i++) { xyz.push(px[i]); rgb.push(pc[i]); }
  };
  const floor = s && typeof s.floor_z_m === 'number' ? s.floor_z_m : 0;
  // the floor at floor_z_m as 1 m squares, and the axes at the origin
  const bounds = boundsOf(s);
  if (bounds) record((seg) => {
    const [lo, hi] = bounds;
    const x0 = Math.floor(lo[0]), x1 = Math.ceil(hi[0]), y0 = Math.floor(lo[1]), y1 = Math.ceil(hi[1]);
    const fc = [0.3, 0.33, 0.38];
    for (let x = x0; x <= x1 && x1 - x0 < 400; x++) seg([x, y0, floor], [x, y1, floor], fc);
    for (let y = y0; y <= y1 && y1 - y0 < 400; y++) seg([x0, y, floor], [x1, y, floor], fc);
  });
  record((seg) => {
    seg([0, 0, 0], [1, 0, 0], [1, 0.36, 0.36]);
    seg([0, 0, 0], [0, 1, 0], [0.3, 0.85, 0.4]);
    seg([0, 0, 0], [0, 0, 1], [0.35, 0.55, 1]);
  });
  const cams = (s && s.cameras) || {};
  for (const f of cameras ? frames : []) record((seg) => {
    const cam = cams[f.camera_id];
    if (!cam) return;
    // told apart by shape as well as colour (ui.md §10): a provisional keyframe's frustum is
    // smaller, a kept_at_prior one open (its image rectangle and one ray to its middle), a
    // depth-suspect one crossed
    const fr = g.frustum(cam, f.T_map_cam, f.pose_state === 'provisional' ? FRUSTUM_SMALL_M : FRUSTUM_M);
    const selected = select && select.kind === 'keyframe' && select.id === f.name;
    const hex = selected ? PALETTE.select : plan ? plan.keyframeColour(f, plan.categories()) : PALETTE[f.pose_state] || PALETTE.fused;
    const c = g.rgbOf(hex).map((v) => v / 255);
    // the selected keyframe: a second image rectangle beyond its frustum, its shape as well as
    // its colour (ui.md §10)
    if (selected) {
      const outer = g.frustum(cam, f.T_map_cam, (f.pose_state === 'provisional' ? FRUSTUM_SMALL_M : FRUSTUM_M) * 1.3);
      for (let i = 0; i < 4; i++) seg(outer.corners[i], outer.corners[(i + 1) % 4], c);
    }
    if (f.pose_state === 'kept_at_prior') {
      seg(fr.centre, [0, 1, 2].map((i) => fr.corners.reduce((acc, k) => acc + k[i] / 4, 0)), c);
    } else {
      for (const k of fr.corners) seg(fr.centre, k, c);
    }
    for (let i = 0; i < 4; i++) seg(fr.corners[i], fr.corners[(i + 1) % 4], c);
    if (f.depth_suspect_version !== undefined && f.depth_suspect_version !== null) {
      seg(fr.corners[0], fr.corners[2], c);
      seg(fr.corners[1], fr.corners[3], c);
    }
  });
  for (const o of boxes ? objects : []) record((seg) => {
    if (o.state === 'struck' && !showStruck) return;
    const selected = select && select.kind === 'object' && select.id === String(o.id);
    const c = selected ? g.rgbOf(PALETTE.select).map((v) => v / 255) : objectRgb(o);
    const k = g.boxCorners(o);
    const partial = g.partialEdges(o);
    // told apart by dash as well as colour (ui.md §10): the end faces of an axis whose extent is
    // partial dashed, a struck box's edges dotted and its partial end faces dash-dotted, a moved
    // object's dashed arrow from moved_from_m to centre_m
    g.BOX_EDGES.forEach(([i, j], e) => {
      const pattern = g.edgePattern(o.state === 'struck', partial[e]);
      if (pattern) for (const [p, q] of g.dashes3d(k[i], k[j], ...pattern)) seg(p, q, c);
      else seg(k[i], k[j], c);
    });
    // the selected box: a second outline about it, its shape as well as its colour
    if (selected) {
      const outer = g.boxCorners(g.grownBox(o, SELECT_MARGIN_M));
      for (const [i, j] of g.BOX_EDGES) seg(outer[i], outer[j], c);
    }
    if (o.state === 'moved' && Array.isArray(o.moved_from_m)) for (const [p, q] of g.movedArrow3d(o.moved_from_m, o.centre_m)) seg(p, q, c);
  });
  if (closer) record((seg) => {
    const k = g.boxCorners({ centre_m: closer.centre, size_m: [1, 1, 1], yaw_deg: 0 });
    for (const [i, j] of g.BOX_EDGES) seg(k[i], k[j], [0.35, 0.82, 1]);
  });
  return [xyz, rgb];
}

// An object's display color as 0-1 [r, g, b]; a record without `color` drawn in the fused
// keyframe white.
export function objectRgb(o) {
  return (colourOf(o) || g.rgbOf(PALETTE.fused)).map((v) => v / 255);
}

// The 3-D view's legend entries [colour or null, text] (ui.md §10: every layer that is on, with
// its units).
export function legend3d({ colourMode = 'rgb', colourBy = 'pose_state', floor = null, clip = null, struck = false, closer = false, cameras = true, boxes = true, labels = true } = {}) {
  const out = [[null, `points: ${COLOUR_WORDS[colourMode] || colourMode}; clip above ${fmt.metres(clip)}`]];
  if (cameras && colourBy === 'pose_state') {
    out.push([PALETTE.fused, `keyframe fused: frustum ${fmt.metres(FRUSTUM_M)} deep`],
      [PALETTE.provisional, `provisional: smaller frustum, ${fmt.metres(FRUSTUM_SMALL_M)} deep`],
      [PALETTE.kept_at_prior, 'kept_at_prior: open frustum (image rectangle, one ray)']);
  } else if (cameras) {
    out.push([null, `keyframes coloured by ${colourBy}, as in the plan view; provisional smaller, kept_at_prior open`]);
  }
  if (cameras) out.push([null, 'depth suspect: frustum rectangle crossed']);
  if (cameras || boxes) out.push([PALETTE.select, `selected: a second outline (box ${fmt.metres(SELECT_MARGIN_M)} outside, frustum rectangle beyond)`]);
  if (boxes) out.push([null, 'objects: box of size_m (m) about centre_m, turned by yaw_deg, in its display color'],
    [null, 'extent partial: the end faces of that axis dashed (the box may reach farther)'],
    [null, 'moved object: dashed arrow from moved_from_m to centre_m, label "(moved)"']);
  if (labels) out.push([null, 'object label: its label and #id at centre_m']);
  if (struck && (boxes || labels)) out.push([null, 'struck object (shown): box edges dotted, a partial axis\'s end faces dash-dotted, label "(struck)"']);
  out.push(
    ['#4d5461', `floor at floor_z_m ${fmt.metres(floor)}: 1 m squares`],
    ['#ff5c5c', 'x axis, 1 m'], ['#4cd964', 'y axis, 1 m'], ['#598cff', 'z axis (up), 1 m']);
  if (closer) out.push([PALETTE.pose, 'closer look: 1 m cube, points at voxel_m 0.010 m']);
  return out;
}
