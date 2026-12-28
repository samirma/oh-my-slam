// The 3-D view (ui.md §5): the fused points of one points read over the summary's bounds, the
// cameras as frustums (§15), the objects as boxes, the floor and the map axes, in hand-written
// WebGL 2 (README "Operator console"). z is kept up.

import * as g from './geom.mjs';
import * as fmt from './format.mjs';
import { FOVY_DEG, fitOrbit, lookAt, multiply, orbitEye, orbitKey, perspective, project, projectSolid } from './mat.mjs';
import { button, fill, h } from './dom.mjs';
import { boundsOf, colourOf, listOf, textColour } from './fields.mjs';
import { cameraLabel, cameraRank, cameraWords, drawnAlike, frustumWords, pickCamera } from './last_camera.mjs';
import { LastSwitch } from './last_switch.mjs';
import { CAMERAS, PALETTE } from './plan.mjs';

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
// The cameras' frustums: lines uWidth pixels wide, each a quad of two triangles spread on the screen
// about the line from aPos to aOther (its side aSide, 0 for a face), an end nearer than the near
// plane moved to it along the line.
const CAMERA_VS = `#version 300 es
uniform mat4 uViewProj;
uniform vec2 uHalf;
uniform float uWidth;
in vec3 aPos;
in vec3 aOther;
in float aSide;
in vec4 aColour;
out vec4 vColour;
void main() {
  vColour = aColour;
  vec4 a = uViewProj * vec4(aPos, 1.0);
  if (aSide != 0.0) {
    vec4 b = uViewProj * vec4(aOther, 1.0);
    float da = a.z + a.w, db = b.z + b.w;
    if (da <= 0.0 && db <= 0.0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
    vec4 p = da < 0.0 ? mix(a, b, da / (da - db)) : a;
    vec4 q = db < 0.0 ? mix(b, a, db / (db - da)) : b;
    vec2 d = (q.xy / q.w - p.xy / p.w) * uHalf;
    float len = length(d);
    if (len > 0.0) p.xy += vec2(-d.y, d.x) / len * aSide * uWidth / 2.0 / uHalf * p.w;
    a = p;
  }
  gl_Position = a;
}`;
const CAMERA_FS = `#version 300 es
precision mediump float;
uniform float uOpacity;
uniform vec4 uEdge;
in vec4 vColour;
out vec4 colour;
void main() {
  colour = vec4(mix(vColour.rgb, uEdge.rgb, uEdge.a), vColour.a * uOpacity);
}`;
const CAMERA_FLOATS = 11; // of a vertex: aPos, aOther, aSide, aColour
const CAMERA_LINE_PX = 2; // on an edge of the background's colour, a pixel on each side
const FACE_OPACITY = 0.4; // of a face, in shares of the plan's fill: a frustum is seen through several
const HIDDEN_OPACITY = 0.4; // of what other things hide of a frustum
const GREY = [0.55, 0.55, 0.55];
const HEIGHT_SPAN_M = 2.0; // the height colouring runs over 0-2 m above floor_z_m
const SELECT_MARGIN_M = 0.05; // the selected box's second outline, this far outside it
const POINT_PX = { min: 1, max: 8, start: 3 }; // the points' size on the screen, in CSS pixels
const NO_CLIP = 1e9; // metres: above every point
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
    this.show = { image: true, boxes: true, labels: true }; // the layers over the points
    this.pointPx = POINT_PX.start;
    this.uploaded = { points: null, closer: null }; // what each point mesh was filled from
    this.clip = null; // metres; null: the map's full height, the default
    this.orbit = null;
    this.closer = null; // {centre}
    this.hover = null; // {kind, id}: the item under the pointer; a camera's name is then written
    this.build();
    this.gl = this.canvas.getContext('webgl2', { antialias: true });
    if (this.gl) this.initGl();
  }

  // Another map is selected: nothing of the previous one stays, and the view is fitted to the new
  // one's bounds once they are read. A commit of the same map keeps the view (ui.md §5).
  reset() {
    this.d = null;
    this.orbit = null;
    this.vp = null;
    this.clip = null;
    this.closer = null;
    this.hover = null;
    this.uploaded = { points: null, closer: null };
    for (const m of Object.values(this.buffers || {})) m.count = 0;
  }

  build() {
    this.canvas = h('canvas', { tabindex: '0', 'data-key': '3d-canvas', 'aria-label': '3-D view: drag or arrows to orbit, shift-drag or shift-arrows to pan, wheel or + and - to zoom' });
    this.labels = h('canvas', { class: 'labels', 'aria-hidden': 'true' });
    this.colourSelect = h('select', { 'data-key': '3d-colour', 'aria-label': 'Colour points by', onchange: (e) => { this.colourMode = e.target.value; this.uploadPoints(true); this.refresh(); } },
      [['rgb', 'rgb'], ['object', 'object'], ['height', 'height above floor']].map(([v, t]) => h('option', { value: v }, t)));
    this.clipInput = h('input', { type: 'range', min: '0', max: '1', step: '0.01', 'data-key': '3d-clip', 'aria-label': 'Clip height', oninput: (e) => { this.clip = g.clipAt(Number(e.target.value), Number(e.target.max)); this.draw(); this.renderInfo(); } });
    this.sizeText = h('span', { class: 'muted' }, ` ${this.pointPx} px`);
    this.sizeInput = h('input', { type: 'range', min: String(POINT_PX.min), max: String(POINT_PX.max), step: '1', value: String(this.pointPx), 'data-key': '3d-point-size', 'aria-label': 'Point size in pixels', oninput: (e) => this.setPointSize(Number(e.target.value)) });
    const layer = (k, text) => h('label', {}, h('input', { type: 'checkbox', checked: this.show[k], 'data-key': `3d-show-${k}`, onchange: (e) => this.setShown(k, e.target.checked) }), ` ${text}`);
    this.last = new LastSwitch(this.app, '3d');
    this.info = h('div', { class: 'readout' });
    this.note = h('div', { class: 'readout' });
    this.root = h('div', { class: 'view3d' },
      h('div', { class: 'toolbar' },
        h('label', {}, 'Points colour ', this.colourSelect),
        h('label', {}, 'Point size ', this.sizeInput, this.sizeText),
        h('label', {}, 'Clip above ', this.clipInput),
        layer('image', 'input images'), layer('boxes', 'object boxes'), layer('labels', 'object labels'), this.last.root,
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
    const program = (vs, fs) => {
      const p = gl.createProgram();
      gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      return p;
    };
    const p = this.prog = program(VS, FS);
    this.loc = { vp: gl.getUniformLocation(p, 'uViewProj'), size: gl.getUniformLocation(p, 'uSize'), clip: gl.getUniformLocation(p, 'uClip'), pos: gl.getAttribLocation(p, 'aPos'), col: gl.getAttribLocation(p, 'aColour') };
    this.buffers = { points: this.mesh(), closer: this.mesh(), lines: this.mesh(), cameras: this.cameraMesh(program(CAMERA_VS, CAMERA_FS)) };
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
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

  // The frustums' own mesh: interleaved vertices (cameraVertices), the faces before the lines.
  cameraMesh(prog) {
    const gl = this.gl;
    const vao = gl.createVertexArray(), data = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, data);
    let at = 0;
    for (const [name, size] of [['aPos', 3], ['aOther', 3], ['aSide', 1], ['aColour', 4]]) {
      const loc = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 4 * CAMERA_FLOATS, 4 * at);
      at += size;
    }
    gl.bindVertexArray(null);
    const loc = Object.fromEntries(['uViewProj', 'uHalf', 'uWidth', 'uOpacity', 'uEdge'].map((k) => [k, gl.getUniformLocation(prog, k)]));
    return { prog, loc, vao, data, faces: 0, count: 0 };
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
    const s = this.app.summaryRead();
    return s && s.body;
  }

  update() {
    const a = this.app;
    const params = this.pointsParams();
    this.last.update();
    this.d = {
      objects: a.has('O8') ? a.read('objects') : { state: 'off' },
      // the overview's box is the summary's bounds: after a commit it waits for the new summary, so
      // that the new state and its new bounds make one read (ui.md §9)
      points: params && a.has('O6') ? a.read('points', params, !a.summaryRead().stale) : { state: params ? 'off' : 'none' },
      closer: this.closer ? a.read('closer', this.closerParams()) : null,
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
    }
    if (!centre) return;
    // one such box at a time: the previous one is dropped
    this.dropCloser();
    this.closer = { centre: centre.map((v) => Math.round(v * 1000) / 1000) };
    this.app.changed();
  }

  // The closer look's box is no longer open (cleared or replaced, ui.md §5, §9): its answers are
  // dropped and its reads still queued never sent.
  dropCloser() {
    this.app.reads.close(['closer'], { forget: true });
  }

  // The cameras to draw (ui.md §13, §14), the last ones under the input images'.
  cameras() {
    return this.app.cameras(this.show.image);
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
      // filled from these very bodies: two maps can have equal instants and object counts
      const from = [body, this.colourMode, this.colourMode === 'object' ? this.d.objects && this.d.objects.body : null,
        this.colourMode === 'height' ? this.summary() && this.summary().floor_z_m : null];
      const was = this.uploaded[slot];
      if (!force && was && from.every((v, i) => v === was[i])) continue;
      this.uploaded[slot] = from;
      this.fillMesh(this.buffers[slot], ...this.pointArrays(body));
    }
  }

  uploadLines() {
    if (!this.gl) return;
    const fillLines = (mesh, [xyz, rgb]) => this.fillMesh(mesh, new Float32Array(xyz), new Float32Array(rgb));
    const { select } = this.app.state;
    fillLines(this.buffers.lines, lineArrays(this.summary(), this.objects(), {
      select, showStruck: this.showStruck, closer: this.closer, boxes: this.show.boxes }));
    const { faces, lines } = cameraVertices(this.cameras(), select);
    const gl = this.gl;
    const mesh = this.buffers.cameras;
    gl.bindBuffer(gl.ARRAY_BUFFER, mesh.data);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([...faces, ...lines]), gl.STATIC_DRAW);
    mesh.faces = faces.length / CAMERA_FLOATS;
    mesh.count = mesh.faces + lines.length / CAMERA_FLOATS;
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
    // the clip hides points only (ui.md §5): the camera, boxes and references stay
    const clip = this.clip === null ? NO_CLIP : this.clip;
    for (const [name, mode, size, top] of [['points', gl.POINTS, this.pointPx * dpr, clip],
      ['closer', gl.POINTS, (this.pointPx + 0.5) * dpr, clip], ['lines', gl.LINES, 1, NO_CLIP]]) {
      const m = this.buffers[name];
      if (!m.count) continue;
      gl.uniform1f(this.loc.size, size);
      gl.uniform1f(this.loc.clip, top);
      gl.bindVertexArray(m.vao);
      gl.drawArrays(mode, 0, m.count);
    }
    this.drawCameras(vp, w, hgt, dpr);
    gl.bindVertexArray(null);
    ctx.font = '12px system-ui, sans-serif';
    if (this.show.labels) this.drawLabels(ctx, w, hgt);
    this.drawCameraLabels(ctx, w, hgt);
  }

  // The frustums over what is drawn already: what other things hide of them first, fainter, then
  // the rest. They hide nothing themselves.
  drawCameras(vp, w, hgt, dpr) {
    const { gl } = this;
    const { prog, loc, vao, faces, count } = this.buffers.cameras;
    if (!count) return;
    gl.useProgram(prog);
    gl.uniformMatrix4fv(loc.uViewProj, false, vp);
    gl.uniform2f(loc.uHalf, w / 2 * dpr, hgt / 2 * dpr);
    gl.bindVertexArray(vao);
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    const edge = g.rgbOf(PALETTE.bg).map((v) => v / 255);
    for (const [depth, opacity] of [[gl.GREATER, HIDDEN_OPACITY], [gl.LEQUAL, 1]]) {
      gl.depthFunc(depth);
      gl.uniform1f(loc.uOpacity, opacity);
      gl.uniform4f(loc.uEdge, ...edge, 0);
      if (faces) gl.drawArrays(gl.TRIANGLES, 0, faces);
      for (const [width, own] of [[CAMERA_LINE_PX + 2, 1], [CAMERA_LINE_PX, 0]]) {
        gl.uniform4f(loc.uEdge, ...edge, own);
        gl.uniform1f(loc.uWidth, width * dpr);
        gl.drawArrays(gl.TRIANGLES, faces, count - faces);
      }
    }
    gl.depthFunc(gl.LESS);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  // The corners of a camera's frustum on the screen, with where the view's near plane cuts it.
  onScreen(camera, w, hgt) {
    const f = g.frustum(camera.camera, camera.pose.T);
    return projectSolid(this.vp, [f.apex, ...f.corners], g.frustumEdges(f), w, hgt);
  }

  // The cameras' names; where they would overlap, the one of the lowest rank is kept (ui.md §4).
  drawCameraLabels(ctx, w, hgt) {
    const labels = this.cameras().map((c) => ({ text: cameraLabel(c), at: g.position(c.pose.T), colour: CAMERAS[c.kind].colour, rank: cameraRank(c, this.app.state.select, this.hover) }))
      .filter((l) => l.rank !== null).map((l) => ({ ...l, p: project(this.vp, l.at, w, hgt) })).filter((l) => l.p && l.p[2] <= 1);
    const boxes = labels.map((l) => ({ x: l.p[0], y: l.p[1], w: ctx.measureText(l.text).width, h: 13, rank: l.rank }));
    for (const i of g.placeLabels(boxes)) this.drawLabel(ctx, w, hgt, labels[i].at, labels[i].text, labels[i].colour);
  }

  // A text beside a point of the map, on an edge of the background's colour.
  drawLabel(ctx, w, hgt, at, text, colour) {
    const p = project(this.vp, at, w, hgt);
    if (!p || p[2] > 1) return;
    ctx.lineWidth = 3;
    ctx.strokeStyle = PALETTE.bg;
    ctx.strokeText(text, p[0] + 4, p[1] - 4);
    ctx.fillStyle = colour;
    ctx.fillText(text, p[0] + 4, p[1] - 4);
  }

  drawLabels(ctx, w, hgt) {
    for (const o of this.objects()) {
      // a record without centre_m (a later minor removed it) has no label; the rest do
      if ((o.state === 'struck' && !this.showStruck) || !Array.isArray(o.centre_m)) continue;
      const text = `${o.label} #${o.id}${o.state === 'struck' ? ' (struck)' : o.state === 'moved' ? ' (moved)' : ''}`;
      // in its display colour, lightened when needed to 4.5:1 on the page (ui.md §10)
      this.drawLabel(ctx, w, hgt, o.centre_m, text, textColour(colourOf(o) || g.rgbOf(PALETTE.mark)));
    }
  }

  renderInfo() {
    const d = this.d;
    const notes = [];
    for (const [name, r] of [['points', d.points], ['objects', d.objects], ['closer look', d.closer]]) {
      if (!r) continue;
      if (r.state === 'loading') notes.push(h('span', { class: 'loading' }, `${name}: loading… `));
      if (r.state === 'error') notes.push(h('span', { class: 'error' }, `${name}: ${r.error.code}: ${r.error.message} `));
      if (r.state === 'off') notes.push(h('span', { class: 'muted' }, `${name}: not served by this service (capabilities) `));
      if (r.stale) notes.push(h('span', { class: 'stale-mark' }, `${name}: as of ${fmt.instant(r.at)} (stale) `));
    }
    fill(this.note, notes);
    const p = d.points && d.points.body;
    const b = boundsOf(this.summary());
    if (b) {
      const range = g.clipRange(b);
      this.clipInput.min = String(range.min);
      this.clipInput.max = String(range.max);
      this.clipInput.value = String(this.clip === null ? range.max : this.clip);
    }
    fill(this.info, p ? `${p.xyz.shape[0]} points · voxel_m ${fmt.metres(p.voxel_m)} · truncated ${p.truncated} · ` +
      clipText(this.clip) +
      (d.closer && d.closer.body ? ` · closer look: ${d.closer.body.xyz.shape[0]} points at ${fmt.metres(d.closer.body.voxel_m)}` : '') +
      ` · ${COLOUR_WORDS[this.colourMode]}` : '');
    this.renderLegend();
  }

  // Every layer that is on, with its units (ui.md §10).
  renderLegend() {
    const items = legend3d({
      colourMode: this.colourMode,
      floor: this.summary() ? this.summary().floor_z_m : null, clip: this.clip,
      struck: this.showStruck, closer: Boolean(this.closer), ...this.show,
      cameras: this.cameras(),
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
    const camera = pickCamera(this.cameras(), (c) => this.onScreen(c, w, hgt), sx, sy);
    if (camera) return camera;
    for (const o of this.show.boxes || this.show.labels ? this.objects() : []) {
      if ((o.state === 'struck' && !this.showStruck) || !Array.isArray(o.centre_m)) continue;
      const p = project(this.vp, o.centre_m, w, hgt);
      if (p && Math.hypot(p[0] - sx, p[1] - sy) < bestD) { best = ['object', o.id]; bestD = Math.hypot(p[0] - sx, p[1] - sy); }
    }
    return best;
  }

  // The item under the pointer (none when it left): a camera's name is written while it is there.
  setHover(hit) {
    const name = (x) => (x ? `${x.kind}:${x.id}` : '');
    const before = name(this.hover);
    this.hover = hit && { kind: hit[0], id: String(hit[1]) };
    if (name(this.hover) !== before) this.draw();
  }

  bindInput() {
    const cv = this.canvas;
    let drag = null;
    cv.addEventListener('pointerdown', (e) => {
      cv.setPointerCapture(e.pointerId);
      drag = { x: e.offsetX, y: e.offsetY, orbit: this.orbit && { ...this.orbit, target: [...this.orbit.target] }, pan: e.shiftKey || e.button === 2, moved: false };
    });
    cv.addEventListener('pointermove', (e) => {
      if (!drag) this.setHover(this.pick(e.offsetX, e.offsetY));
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
    cv.addEventListener('pointerleave', () => this.setHover(null));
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

// Line vertices [xyz, rgb] drawn record by record: one that lacks a field it needs (a later minor
// removed it) is left out and the rest drawn (ui.md §3 "Later minors"). `record(draw)`: `draw(seg)`
// adds segments by `seg(from, to, colour)`.
function lineList() {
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
  return { lines: [xyz, rgb], record };
}

// The cameras' frustums (ui.md §15) as the vertices of triangles, {faces, lines}, CAMERA_FLOATS
// numbers each, every place in map coordinates: nothing here is of a view. A last camera's is
// filled; the edges are dashed when stale or `kept_at_prior`; a selected one has a second image
// rectangle beyond.
export function cameraVertices(cameras, select = null) {
  const faces = [], lines = [];
  const rgb = (hex) => g.rgbOf(hex).map((v) => v / 255);
  for (const c of cameras) {
    const { colour, fill: opacity } = CAMERAS[c.kind];
    const line = (a, b, hex) => {
      for (const [p, q, side] of [[a, b, 1], [a, b, -1], [b, a, -1], [a, b, -1], [b, a, -1], [b, a, 1]]) lines.push(...p, ...q, side, ...rgb(hex), 1);
    };
    const f = g.frustum(c.camera, c.pose.T);
    const [k0, k1, k2, k3] = f.corners;
    if (opacity) {
      const triangles = [...g.rectangleSides(f).map(([a, b]) => [f.apex, a, b]), [k0, k1, k2], [k0, k2, k3]];
      for (const p of triangles.flat()) faces.push(...p, ...p, 0, ...rgb(colour), opacity * FACE_OPACITY);
    }
    const dash = g.cameraDash(c, g.CAMERA_DASH_3D);
    for (const [a, b] of g.frustumEdges(f)) for (const [p, q] of dash ? g.dashes3d(a, b, ...dash) : [[a, b]]) line(p, q, colour);
    if (select && select.kind === c.kind && select.id === String(c.id)) {
      for (const [a, b] of g.rectangleSides(g.frustum(c.camera, c.pose.T, g.FRUSTUM_M * g.SELECTED_FAR))) line(a, b, PALETTE.select);
    }
  }
  return { faces, lines };
}

// The 3-D view's line vertices [xyz, rgb] (ui.md §5): the floor squares and axes, the
// object boxes and the closer-look cube; a summary without bounds_m has no floor squares.
export function lineArrays(s, objects, { select = null, showStruck = false, closer = null, boxes = true } = {}) {
  const { lines, record } = lineList();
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
  return lines;
}

// An object's display color as 0-1 [r, g, b]; a record without `color` is drawn
// white.
export function objectRgb(o) {
  return (colourOf(o) || g.rgbOf(PALETTE.mark)).map((v) => v / 255);
}

// The clip in words (ui.md §5): null hides nothing.
function clipText(clip) {
  return clip === null ? 'clip off: full height' : `clip above ${fmt.metres(clip)}`;
}

// The 3-D view's legend entries [colour or null, text] (ui.md §10: every layer that is on, with
// its units).
export function legend3d({ colourMode = 'rgb', floor = null, clip = null, struck = false, closer = false, cameras = [], boxes = true, labels = true } = {}) {
  const out = [[null, `points: ${COLOUR_WORDS[colourMode] || colourMode}; ${clipText(clip)}`]];
  for (const c of drawnAlike(cameras)) {
    out.push([CAMERAS[c.kind].colour, cameraWords(c)]);
  }
  if (cameras.length) out.push([null, `${frustumWords()}; fainter where something hides it`]);
  if (cameras.length > 1) out.push([null, 'a camera name that would overlap another is left out: zoom in or select the camera']);
  if (cameras.length || boxes) out.push([PALETTE.select, `selected: a second outline (box ${fmt.metres(SELECT_MARGIN_M)} outside, a camera's second image rectangle beyond)`]);
  if (boxes) out.push([null, 'objects: box of size_m (m) about centre_m, turned by yaw_deg, in its display color'],
    [null, 'extent partial: the end faces of that axis dashed (the box may reach farther)'],
    [null, 'moved object: dashed arrow from moved_from_m to centre_m, label "(moved)"']);
  if (labels) out.push([null, 'object label: its label and #id at centre_m']);
  if (struck && (boxes || labels)) out.push([null, 'struck object (shown): box edges dotted, a partial axis\'s end faces dash-dotted, label "(struck)"']);
  out.push(
    ['#4d5461', `floor at floor_z_m ${fmt.metres(floor)}: 1 m squares`],
    ['#ff5c5c', 'x axis, 1 m'], ['#4cd964', 'y axis, 1 m'], ['#598cff', 'z axis (up), 1 m']);
  if (closer) out.push([PALETTE.measure, 'closer look: 1 m cube, points at voxel_m 0.010 m']);
  return out;
}
