// The plan view (ui.md §4): the version seen from above, map +x right and +y up, on a base
// layer (the bird's-eye image or a grid layer) with the overlays drawn at their map positions.

import * as g from './geom.mjs';
import * as fmt from './format.mjs';
import { button, fill, h } from './dom.mjs';
import { boundsOf, categoriesOf, gridEcho, listOf, pointerText, textColour } from './fields.mjs';

export const PALETTE = {
  bg: '#1d2027',
  unknown: '#2b2f3a', free: '#f1f3f6', occupied: '#e5484d', drop: '#845ef7', pattern: '#7a8291',
  fused: '#ffffff', provisional: '#ffcf5c', kept_at_prior: '#ff9d6b', pose: '#5ad1ff',
  select: '#5ad1ff', ghost: '#a9b0bb', axisX: '#ff5c5c', axisY: '#4cd964',
  region: '#7ee787', passage: '#ffcf5c', narrow: '#ff9d6b', leaf: '#d2a8ff', intrudes: '#ff5c5c',
  frontier: '#79c0ff', surface: '#e3b341',
};
export const CATEGORICAL = ['#5ad1ff', '#ffcf5c', '#ff9d6b', '#7ee787', '#d2a8ff', '#ff7b72', '#79c0ff', '#f2cc60'];
const BASES = [['image', "bird's-eye image"], ['state', 'grid: state'], ['height', 'grid: height_m'], ['observations', 'grid: observations']];
const OVERLAYS = [['keyframes', 'keyframes'], ['sigma', 'keyframe sigma circles'], ['order', 'order of addition'],
  ['pose', 'last pose'], ['objects', 'objects'], ['struck', 'struck objects'], ['surfaces', 'surfaces'],
  ['regions', 'regions'], ['passages', 'passages'], ['frontiers', 'frontiers'], ['origin', 'origin and axes'],
  ['scalebar', 'scale bar'], ['metre', '1 m lines']];
// the capability group each overlay needs; without it the overlay is disabled, with the reason
const OVERLAY_GROUPS = { pose: 'O5', objects: 'O8', struck: 'O8', surfaces: 'O8', regions: 'O6', passages: 'O6', frontiers: 'O6' };
const GRID_FORM = [['cell_m', 'cell_m (m)'], ['z_min', 'z_min (m)'], ['z_max', 'z_max (m)'],
  ['footprint_radius_m', 'footprint_radius_m (m)'], ['height_cap_m', 'height_cap_m (m)']];

export class PlanView {
  constructor(app) {
    this.app = app;
    this.base = 'image';
    this.overlays = Object.fromEntries(OVERLAYS.map(([k]) => [k, !['sigma', 'order', 'struck', 'metre'].includes(k)]));
    this.colourBy = 'pose_state';
    this.view = null;
    this.fitted = null; // the map whose bounds the view was fitted to
    this.fittedReal = false; // whether that fit used the map's bounds_m (not the default box)
    this.measuring = false;
    this.marks = [];
    this.pointer = null;
    this.hover = null; // {kind, id}: the item under the pointer, its label always drawn
    this.labels = []; // the labels of the drawing under way, placed at its end
    // kept per body, never by a map's name and version: a map deleted and made again has both equal
    this.layers = new WeakMap(); // grid body -> its layers' canvases by kind
    this.decoded = new WeakMap(); // grid body -> its decoded layers
    this.images = new WeakMap(); // bird's-eye PNG (Blob) -> its bitmap, null while it is decoded
    this.build();
  }

  // Another map is selected: nothing of the previous one stays (its points measured included), and
  // the view is fitted to the new one once its bounds are read.
  reset() {
    this.d = null;
    this.view = null;
    this.fitted = null;
    this.fittedReal = false;
    this.marks = [];
    this.hover = null;
    fill(this.readout, '');
  }

  build() {
    const a = this.app;
    this.canvas = h('canvas', { tabindex: '0', 'aria-label': 'Plan view: arrows pan, + and - zoom, 0 fits the map, Enter or Space selects or measures at the centre', 'data-key': 'plan-canvas' });
    this.baseSelect = h('select', { 'data-key': 'plan-base', 'aria-label': 'Base layer', onchange: (e) => this.setBase(e.target.value) },
      BASES.map(([v, t]) => h('option', { value: v }, t)));
    this.colourSelect = h('select', { 'data-key': 'plan-colour', 'aria-label': 'Colour keyframes by', onchange: (e) => { this.colourBy = e.target.value; a.changed(); } },
      [['pose_state', 'pose_state'], ['camera_id', 'camera_id'], ['added_version', 'added_version']].map(([v, t]) => h('option', { value: v }, t)));
    this.compareSelect = h('select', { 'data-key': 'plan-compare', 'aria-label': 'Compare with version', onchange: (e) => a.compare(Number(e.target.value) || null) });
    this.measureButton = button('Measure', () => { this.measuring = !this.measuring; this.marks = []; a.changed(); }, { 'data-key': 'plan-measure', 'aria-pressed': 'false' });
    this.overlayInputs = {};
    this.overlayReasons = {};
    const checks = OVERLAYS.map(([k, t]) => h('label', {}, this.overlayInputs[k] = h('input', {
      type: 'checkbox', checked: this.overlays[k], 'data-key': `plan-ov-${k}`,
      onchange: (e) => { this.overlays[k] = e.target.checked; a.syncPollers(); a.changed(); },
    }), ` ${t}`, this.overlayReasons[k] = h('span', { class: 'muted' })));
    this.gridInputs = Object.fromEntries(GRID_FORM.map(([k]) => [k, h('input', { type: 'number', step: 'any', 'data-key': `grid-${k}`, 'aria-label': k })]));
    this.discSelect = h('select', { 'data-key': 'grid-blind_disc', 'aria-label': 'blind_disc' },
      ['', 'full', 'footprint', 'none'].map((v) => h('option', { value: v }, v || 'blind_disc (default)')));
    this.echo = h('span', { class: 'muted' });
    this.readout = h('div', { class: 'readout', 'aria-live': 'off' });
    this.measureOut = h('div', { class: 'readout' });
    this.compareOut = h('div', { class: 'readout' });
    this.legend = h('div', { class: 'legend' });
    this.note = h('div', { class: 'readout' });
    this.root = h('div', { class: 'plan' },
      h('div', { class: 'toolbar' },
        h('label', {}, 'Base ', this.baseSelect),
        h('label', {}, 'Keyframe colour ', this.colourSelect),
        h('label', {}, 'Compare with ', this.compareSelect),
        this.measureButton,
        button('Fit', () => { this.view = null; a.changed(); }, { 'data-key': 'plan-fit' })),
      h('fieldset', { class: 'toolbar' }, h('legend', {}, 'Overlays'), checks),
      h('div', { class: 'stage' }, this.canvas),
      this.note, this.readout, this.measureOut, this.compareOut, this.legend,
      h('fieldset', { class: 'toolbar' }, h('legend', {}, 'Grid parameters (one read when applied)'),
        GRID_FORM.map(([k, t]) => h('label', {}, `${t} `, this.gridInputs[k])), this.discSelect,
        button('Apply', () => this.applyGrid(), { 'data-key': 'grid-apply' }),
        button('Default grid', () => { a.planOptions.gridParams = null; a.changed(); }, { 'data-key': 'grid-default' }),
        this.echo));
    this.bindInput();
    new ResizeObserver(() => this.draw()).observe(this.canvas);
  }

  // The base layer changes (ui.md §4). The bird's-eye reads are heavy reads of the image layer:
  // once it is closed, those still queued are never sent (ui.md §9); it asks again when reopened.
  setBase(base) {
    if (this.base === 'image' && base !== 'image') this.app.loader.drop((j) => isBirdseyeKey(j.key));
    this.base = base;
    this.app.changed();
  }

  applyGrid() {
    const params = {};
    for (const [k] of GRID_FORM) {
      const v = this.gridInputs[k].value.trim();
      if (v !== '') params[k] = Number(v);
    }
    if (this.discSelect.value) params.blind_disc = this.discSelect.value;
    // at most one custom set at a time (ui.md §9): the previous one is dropped
    const old = this.app.planOptions.gridParams;
    if (old) {
      const custom = (k) => typeof k === 'string' && k.includes('|grid|') && k.endsWith(JSON.stringify(old));
      for (const k of [...this.app.results.keys()]) if (custom(k)) this.app.results.delete(k);
      this.app.loader.drop((j) => custom(j.key)); // its read still queued is never sent
    }
    this.app.planOptions.gridParams = Object.keys(params).length ? params : null;
    this.app.changed();
  }

  // -- data ---------------------------------------------------------------------------------

  data() {
    const a = this.app;
    const out = { summary: a.summary && a.summary.map === a.state.map ? a.summary : null };
    out.frames = a.shown('frames');
    out.objects = a.has('O8') ? a.shown('objects') : { state: 'off' };
    out.grid = a.has('O6') ? a.shown('grid', a.planOptions.gridParams) : { state: 'off' };
    if (this.base === 'image') {
      out.birdseye = a.shown('birdseye');
      out.png = a.shown('birdseyePng');
    }
    // the versions read the compare picker lists (that of the version picker, kept per version)
    if (a.state.map && a.has('O2')) out.versions = a.want('versions', a.versionsVersion());
    if (a.state.compare) {
      out.cframes = a.want('frames', a.state.compare);
      out.cobjects = a.has('O8') ? a.want('objects', a.state.compare) : { state: 'off' };
    }
    return out;
  }

  update() {
    const a = this.app;
    this.baseSelect.value = this.base;
    for (const opt of this.baseSelect.options) {
      opt.disabled = opt.value !== 'image' && !a.has('O6');
      opt.title = opt.disabled ? 'the grid (O6) is not served by this service' : '';
    }
    for (const [k, group] of Object.entries(OVERLAY_GROUPS)) {
      const off = !a.has(group);
      this.overlayInputs[k].disabled = off;
      this.overlayReasons[k].textContent = off ? ` (not served: ${group} is not in capabilities)` : '';
    }
    this.d = this.data();
    const versions = this.d.versions;
    const list = versions && versions.state === 'ok' ? listOf(versions.body, 'versions').map((v) => v.version).filter((v) => v !== a.state.shown) : [];
    const sig = JSON.stringify(list);
    if (this.compareSelect.dataset.sig !== sig) {
      this.compareSelect.dataset.sig = sig;
      fill(this.compareSelect, h('option', { value: '' }, 'no comparison'), [...list].reverse().map((v) => h('option', { value: String(v) }, `v${v}`)));
    }
    this.compareSelect.value = a.state.compare ? String(a.state.compare) : '';
    this.compareSelect.disabled = !a.has('O2');
    this.measureButton.setAttribute('aria-pressed', String(this.measuring));
    this.draw();
    this.renderTexts();
  }

  renderTexts() {
    const d = this.d;
    const notes = [];
    // every read the view shows, each told while in progress (ui.md §10 "Feedback")
    for (const [name, r] of [['keyframes', d.frames], ['objects', d.objects], ['grid', d.grid], ["bird's-eye metadata", d.birdseye], ["bird's-eye", d.png], ['versions (compare)', d.versions]]) {
      if (!r) continue;
      if (r.state === 'loading') notes.push(h('span', { class: 'loading' }, `${name}: loading… `));
      if (r.state === 'error') notes.push(h('span', { class: 'error' }, `${name}: ${r.error.code}: ${r.error.message} `));
      if (r.state === 'off') notes.push(h('span', { class: 'muted' }, `${name}: not served by this service (capabilities) `));
      if (r.stale) notes.push(h('span', { class: 'stale-mark' }, `${name}: showing version ${r.version} (stale) `));
    }
    const pe = this.app.poseError;
    // a map with no recorded pose is no failure: told as an empty list is (ui.md §10 "Feedback")
    if (this.overlays.pose && pe && pe.code === 'no_pose') notes.push(h('span', { class: 'muted' }, 'last pose: none recorded for this map '));
    else if (this.overlays.pose && pe) notes.push(h('span', { class: 'error' }, `last pose: ${pe.code}: ${pe.message} `));
    else if (this.overlays.pose && this.app.poseLoading()) notes.push(h('span', { class: 'loading' }, 'last pose: loading… '));
    const behind = this.app.staleText();
    if (behind) notes.push(h('span', { class: 'stale-mark' }, `${behind} `));
    const versions = [d.frames, d.objects, d.grid].filter((r) => r && r.body).map((r) => r.body.map_version);
    if (versions.length) notes.push(h('span', { class: 'muted' }, `map_version ${[...new Set(versions)].join(', ')}`));
    fill(this.note, notes);
    const grid = d.grid && d.grid.body;
    fill(this.echo, grid ? `Grid shown: ${gridEcho(grid)}` : '');
    this.renderMeasure();
    this.renderCompare();
    this.renderLegend();
  }

  renderMeasure() {
    if (!this.measuring) return fill(this.measureOut, '');
    if (this.marks.length < 2) return fill(this.measureOut, `Measuring: click ${2 - this.marks.length} point(s) on the plan, or move the cross at its centre with the arrows and press Enter.`);
    const s = this.d.summary;
    const m = g.measure(this.marks[0], this.marks[1], s ? s.scale_sigma_rel : null);
    fill(this.measureOut, `distance ${fmt.metres(m.distance)} ± ${fmt.metres(m.sigma)} (scale), bearing ${fmt.degrees(m.bearing)} counter-clockwise from +x`);
  }

  comparison() {
    const d = this.d;
    if (!d.cframes || d.cframes.state !== 'ok' || !d.frames.body) return null;
    return g.compareFrames(listOf(d.frames.body, 'frames'), listOf(d.cframes.body, 'frames'));
  }

  renderCompare() {
    const a = this.app;
    if (!a.state.compare) return fill(this.compareOut, '');
    const c = this.comparison();
    if (!c) return fill(this.compareOut, h('span', { class: 'loading' }, `version ${a.state.compare}: loading…`));
    fill(this.compareOut, `Against version ${a.state.compare}: ${c.common} keyframes in both, ${c.moved} moved by more than 0.01 m or 0.1°; ` +
      `position change median ${fmt.metres(c.medianPos)}, max ${fmt.metres(c.maxPos)}; rotation change median ${fmt.degrees(c.medianRot)}, max ${fmt.degrees(c.maxRot)}.`);
  }

  renderLegend() {
    const items = [];
    const swatch = (draw) => {
      const c = h('canvas', { width: '28', height: '14' });
      const ctx = c.getContext('2d');
      if (ctx) draw(ctx);
      return c;
    };
    const rect = (colour, pattern) => swatch((ctx) => {
      ctx.fillStyle = colour;
      ctx.fillRect(0, 0, 28, 14);
      if (pattern === 'dots') { ctx.fillStyle = PALETTE.pattern; for (let x = 2; x < 28; x += 4) for (let y = 2; y < 14; y += 4) ctx.fillRect(x, y, 1, 1); }
      if (pattern === 'hatch' || pattern === 'cross') {
        ctx.strokeStyle = pattern === 'cross' ? PALETTE.bg : PALETTE.pattern;
        for (let x = -14; x < 28; x += 4) { ctx.beginPath(); ctx.moveTo(x, 14); ctx.lineTo(x + 14, 0); ctx.stroke(); if (pattern === 'cross') { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + 14, 14); ctx.stroke(); } }
      }
    });
    const item = (mark, text) => items.push(h('span', { class: 'item' }, mark, text));
    if (this.base === 'state') {
      item(rect(PALETTE.unknown), 'unknown');
      item(rect(PALETTE.free), 'free, floor observed');
      item(rect(PALETTE.free, 'dots'), 'free by rule');
      item(rect(PALETTE.free, 'hatch'), 'free, floor not observed');
      item(rect(PALETTE.occupied), 'occupied');
      item(rect(PALETTE.drop, 'cross'), 'drop');
    } else if (this.base === 'height' || this.base === 'observations') {
      const bar = swatch((ctx) => { for (let x = 0; x < 28; x++) { const [r, gg, b] = g.scaleColour(x / 27); ctx.fillStyle = `rgb(${r},${gg},${b})`; ctx.fillRect(x, 0, 1, 14); } });
      const grid = this.d.grid && this.d.grid.body;
      if (this.base === 'height') {
        item(bar, `height_m 0 to ${grid ? fmt.metres(grid.height_cap_m) : 'height_cap_m'} above floor_z_m`);
        item(rect(PALETTE.drop, 'cross'), 'drop (below the floor, cross hatch)');
      } else {
        item(bar, `observations 0 to ${grid ? this.maxObs(grid) : 'max'} frames`);
      }
    } else {
      const meta = this.d.birdseye && this.d.birdseye.body;
      const A = meta && Array.isArray(meta.pixel_to_map) ? meta.pixel_to_map : null;
      item(rect(PALETTE.bg), `bird's-eye image (as the service draws it)${A ? `, ${fmt.metres(g.pixelSize(A))} per image pixel` : ''}`);
    }
    const mark = (colour, hollow, small) => swatch((ctx) => { ctx.beginPath(); ctx.arc(14, 7, small ? 3 : 4.5, 0, 2 * Math.PI); ctx.lineWidth = 2; ctx.strokeStyle = PALETTE.bg; ctx.stroke(); if (hollow) { ctx.strokeStyle = colour; ctx.lineWidth = 1.5; ctx.stroke(); } else { ctx.fillStyle = colour; ctx.fill(); } });
    if (this.overlays.keyframes) {
      if (this.colourBy === 'pose_state') {
        item(mark(PALETTE.fused), 'keyframe fused');
        item(mark(PALETTE.provisional, false, true), 'provisional');
        item(mark(PALETTE.kept_at_prior, true), 'kept_at_prior (hollow)');
      } else {
        for (const [v, c] of this.categories()) item(mark(c), `${this.colourBy} ${v}`);
      }
      item(swatch((ctx) => { ctx.strokeStyle = PALETTE.fused; ctx.beginPath(); ctx.moveTo(9, 2); ctx.lineTo(19, 12); ctx.moveTo(19, 2); ctx.lineTo(9, 12); ctx.stroke(); }), 'depth suspect (cross)');
      item(swatch((ctx) => { ctx.strokeStyle = PALETTE.fused; ctx.beginPath(); ctx.moveTo(10, 7); ctx.lineTo(26, 7); ctx.stroke(); }), 'heading tick (direction of view)');
      item(swatch((ctx) => { ctx.strokeStyle = PALETTE.select; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(14, 7, 6, 0, 2 * Math.PI); ctx.stroke(); }), 'selected');
    }
    if (this.overlays.sigma) item(swatch((ctx) => { ctx.setLineDash([3, 3]); ctx.strokeStyle = PALETTE.fused; ctx.beginPath(); ctx.arc(14, 7, 6, 0, 2 * Math.PI); ctx.stroke(); }), 'keyframe sigma_pos_m: circle radius (m)');
    if (this.overlays.order) item(swatch((ctx) => { ctx.strokeStyle = PALETTE.ghost; ctx.beginPath(); ctx.moveTo(2, 12); ctx.lineTo(26, 2); ctx.stroke(); }), 'order of addition per camera (not a trajectory: frames carry no time)');
    if (this.overlays.pose) item(mark(PALETTE.pose, true), 'last recorded pose, ring with a heading tick: name, age (s), sigmas (m, °); dashed when located in another version');
    const sides = (dash) => swatch((ctx) => { ctx.lineWidth = 2; ctx.setLineDash(dash); ctx.strokeStyle = PALETTE.fused; ctx.beginPath(); ctx.moveTo(2, 7); ctx.lineTo(26, 7); ctx.stroke(); });
    if (this.overlays.objects) {
      item(sides(g.PLAN_DASH.solid), 'object footprint (size_m about centre_m, yaw_deg) in its colour; arrow: moved from moved_from_m');
      item(sides(g.PLAN_DASH.partial), 'side of an axis whose extent is partial (dashed)');
    }
    if (this.overlays.objects && this.overlays.struck) {
      item(sides(g.PLAN_DASH.struck), 'struck object (dotted)');
      item(sides(g.PLAN_DASH.struckPartial), 'struck object, side of a partial axis (dash-dot)');
    }
    if (this.overlays.surfaces) item(rect(PALETTE.surface), 'support surface polygon_m, its height_m (m)');
    if (this.overlays.regions) item(rect(PALETTE.region), 'region polygon_m (dashed): id, area_m2 (m²), coverage_share (%)');
    if (this.overlays.passages) item(rect(PALETTE.passage), 'passage between jambs_m: door solid, opening dashed, narrow thick and orange; dot: centre_m; arrow: normal_deg; label: width_m; ?: to an unobserved side; leaf polygon_m (red: intrudes)');
    if (this.overlays.frontiers) item(rect(PALETTE.frontier), 'frontier at centre_m: length_m (m)');
    if (this.app.state.compare) item(mark(PALETTE.ghost, true), `version ${this.app.state.compare} (ghost, dashed grey): keyframe circle, provisional smaller, kept_at_prior square; objects thinner with the same dashes; line: moved keyframe`);
    if (this.overlays.origin) item(swatch((ctx) => { ctx.lineWidth = 2; ctx.strokeStyle = PALETTE.axisX; ctx.beginPath(); ctx.moveTo(4, 11); ctx.lineTo(24, 11); ctx.stroke(); ctx.strokeStyle = PALETTE.axisY; ctx.beginPath(); ctx.moveTo(4, 11); ctx.lineTo(4, 1); ctx.stroke(); }), 'map origin: x red, y green, each 1 m long');
    if (this.overlays.scalebar) item(swatch((ctx) => { ctx.strokeStyle = PALETTE.fused; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(3, 10); ctx.lineTo(25, 10); ctx.moveTo(3, 6); ctx.lineTo(3, 13); ctx.moveTo(25, 6); ctx.lineTo(25, 13); ctx.stroke(); }), 'scale bar, its length in metres');
    if (this.overlays.metre) item(swatch((ctx) => { ctx.strokeStyle = PALETTE.ghost; ctx.beginPath(); ctx.moveTo(14, 0); ctx.lineTo(14, 14); ctx.moveTo(0, 7); ctx.lineTo(28, 7); ctx.stroke(); }), '1 m lines, 1 m apart (from 8 px per metre)');
    if (['objects', 'surfaces', 'regions', 'passages', 'frontiers', 'order'].some((k) => this.overlays[k])) items.push(h('span', { class: 'item' }, 'a label that would overlap another is left out: zoom in, point at the item or select it'));
    if (this.measuring) item(swatch((ctx) => { ctx.strokeStyle = PALETTE.pose; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(4, 7); ctx.lineTo(24, 7); ctx.stroke(); }), 'measured line; the cross at the centre is where Enter or Space places a point');
    fill(this.legend, items);
  }

  maxObs(grid) {
    return g.maxOf(this.layer(grid, 'raw').observations.data);
  }

  categories() {
    return categoriesOf(listOf(this.d.frames && this.d.frames.body, 'frames'), this.colourBy, CATEGORICAL);
  }

  // -- layers -------------------------------------------------------------------------------

  layer(grid, kind) {
    if (kind === 'raw') {
      if (!this.decoded.has(grid)) {
        const L = grid.layers;
        this.decoded.set(grid, { state: g.decodeBinary(L.state), observations: g.decodeBinary(L.observations), height: g.decodeBinary(L.height_m), floor: g.decodeBinary(L.floor_observed) });
      }
      return this.decoded.get(grid);
    }
    if (!this.layers.has(grid)) this.layers.set(grid, new Map());
    const drawn = this.layers.get(grid);
    if (drawn.has(kind)) return drawn.get(kind);
    const raw = this.layer(grid, 'raw');
    const [rows, cols] = grid.shape;
    const K = g.layerScale(rows * cols);
    const c = document.createElement('canvas');
    c.width = cols * K;
    c.height = rows * K;
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(c.width, c.height);
    const rgb = (hex) => g.rgbOf(hex);
    const C = { unknown: rgb(PALETTE.unknown), free: rgb(PALETTE.free), occupied: rgb(PALETTE.occupied), drop: rgb(PALETTE.drop), pattern: rgb(PALETTE.pattern), bg: rgb(PALETTE.bg) };
    const maxObs = kind === 'observations' ? Math.max(1, this.maxObs(grid)) : 1;
    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const i = row * cols + col;
        const st = raw.state.data[i], fo = raw.floor.data[i];
        for (let b = 0; b < K; b++) {
          for (let a2 = 0; a2 < K; a2++) {
            let colour = null;
            if (kind === 'state') {
              colour = C[g.stateTexel(st, fo, K, a2, b)];
            } else if (kind === 'height') {
              const v = raw.height.data[i];
              if (!Number.isNaN(v)) colour = v < 0 ? C[g.dropTexel(K, a2, b)] : g.scaleColour(v / grid.height_cap_m);
            } else {
              const v = raw.observations.data[i];
              if (v > 0) colour = g.scaleColour(v / maxObs);
            }
            if (!colour) continue;
            const px = ((rows - 1 - row) * K + b) * c.width + col * K + a2;
            img.data.set([colour[0], colour[1], colour[2], 255], px * 4);
          }
        }
      }
    }
    ctx.putImageData(img, 0, 0);
    const out = { canvas: c, K };
    drawn.set(kind, out);
    return out;
  }

  bitmap(png) {
    if (this.images.has(png)) return this.images.get(png);
    this.images.set(png, null);
    createImageBitmap(png).then((bmp) => {
      this.images.set(png, bmp);
      this.draw();
    }, () => {});
    return null;
  }

  // -- drawing ------------------------------------------------------------------------------

  draw() {
    const cv = this.canvas;
    const w = cv.clientWidth, hgt = cv.clientHeight;
    if (!w || !hgt) return;
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(hgt * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(hgt * dpr);
    }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = PALETTE.bg;
    ctx.fillRect(0, 0, w, hgt);
    this.labels = [];
    const d = this.d;
    if (!d) return;
    const s = d.summary;
    // Fit once per map, and once more when its real bounds arrive after a fit to the default box.
    const real = s ? boundsOf(s) : null;
    if (s && (!this.view || this.fitted !== `${s.map}` || (real && !this.fittedReal))) {
      this.view = g.fitView(real || [[-5, -5, 0], [5, 5, 0]], w, hgt);
      this.fitted = `${s.map}`;
      this.fittedReal = Boolean(real);
    }
    if (!this.view) return;
    this.view = { ...this.view, width: w, height: hgt };
    ctx.imageSmoothingEnabled = false;
    safely(() => this.drawBase(ctx));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const o = this.overlays;
    const list = (r, name) => (r && r.body && Array.isArray(r.body[name]) ? r.body[name] : null);
    const grid = d.grid && d.grid.body;
    // each overlay drawn on its own: a record it cannot draw is left out, not the view (ui.md §3)
    if (o.metre) safely(() => this.drawMetreLines(ctx));
    if (o.regions && list(d.grid, 'regions')) this.drawRegions(ctx, grid);
    if (o.surfaces && list(d.objects, 'surfaces')) this.drawSurfaces(ctx, d.objects.body.surfaces);
    if (o.frontiers && list(d.grid, 'frontiers')) this.drawFrontiers(ctx, grid);
    if (o.passages && list(d.grid, 'passages')) this.drawPassages(ctx, grid);
    if (o.objects && list(d.cobjects, 'objects')) this.drawObjects(ctx, d.cobjects.body.objects, true);
    if (o.objects && list(d.objects, 'objects')) this.drawObjects(ctx, d.objects.body.objects, false);
    const frames = list(d.frames, 'frames') || [];
    if (o.order) safely(() => this.drawOrder(ctx, frames));
    if (o.keyframes && list(d.cframes, 'frames')) safely(() => this.drawCompare(ctx, d.cframes.body.frames));
    if (o.keyframes) this.drawKeyframes(ctx, frames);
    if (o.pose && this.app.pose) safely(() => this.drawPose(ctx, this.app.pose));
    if (o.origin) this.drawOrigin(ctx);
    if (o.scalebar) this.drawScaleBar(ctx);
    this.drawLabels(ctx);
    if (this.measuring) this.drawMeasure(ctx);
  }

  drawBase(ctx) {
    const d = this.d, v = this.view;
    const dpr = window.devicePixelRatio || 1;
    if (this.base === 'image') {
      if (!d.birdseye || !d.birdseye.body || !d.png || !d.png.body) return;
      const bmp = this.bitmap(d.png.body);
      if (!bmp) return;
      // screen = S(A [u v 1]): the pixel (u, v) centre lands on its map point
      ctx.setTransform(...g.imageTransform(v, d.birdseye.body.pixel_to_map).map((x) => x * dpr));
      ctx.drawImage(bmp, -0.5, -0.5);
      return;
    }
    const grid = d.grid && d.grid.body;
    if (!grid) return;
    const { canvas, K } = this.layer(grid, this.base);
    ctx.setTransform(...g.gridTransform(v, grid, K).map((x) => x * dpr));
    ctx.drawImage(canvas, 0, 0);
  }

  S(x, y) {
    return g.mapToScreen(this.view, x, y);
  }

  // a path stroked with an edge of the opposite lightness (ui.md §10)
  stroke(ctx, path, colour, width = 1.5, dash = []) {
    ctx.setLineDash(dash);
    ctx.lineWidth = width + 2;
    ctx.strokeStyle = PALETTE.bg;
    ctx.stroke(path);
    ctx.lineWidth = width;
    ctx.strokeStyle = colour;
    ctx.stroke(path);
    ctx.setLineDash([]);
  }

  // A label at (x, y), drawn at the end of the drawing (drawLabels). `rank` 0 is always drawn; of
  // the others that would overlap, the lowest rank wins, then the first.
  label(text, x, y, colour = PALETTE.fused, rank = 0) {
    this.labels.push({ text, x, y, colour, rank });
  }

  // The rank of an item's label: the selected one and the one under the pointer always show.
  rank(kind, id, rank) {
    const hover = this.hover && this.hover.kind === kind && this.hover.id === String(id);
    return hover || this.isSelected(kind, id) ? 0 : rank;
  }

  // The labels, those that would overlap one drawn left out (ui.md §4): text in its colour,
  // lightened when needed to 4.5:1 on the page (ui.md §10), with a dark edge.
  drawLabels(ctx) {
    ctx.font = '12px system-ui, sans-serif';
    ctx.lineWidth = 3;
    const boxes = this.labels.map((l) => ({ x: l.x, y: l.y - 10, w: ctx.measureText(l.text).width, h: 13, rank: l.rank }));
    for (const i of g.placeLabels(boxes)) {
      const { text, x, y, colour } = this.labels[i];
      ctx.strokeStyle = PALETTE.bg;
      ctx.strokeText(text, x, y);
      ctx.fillStyle = textColour(colour);
      ctx.fillText(text, x, y);
    }
  }

  poly(points, close = true) {
    const p = new Path2D();
    points.forEach(([x, y], i) => {
      const [sx, sy] = this.S(x, y);
      if (i) p.lineTo(sx, sy); else p.moveTo(sx, sy);
    });
    if (close) p.closePath();
    return p;
  }

  isSelected(kind, id) {
    const sel = this.app.state.select;
    return Boolean(sel && sel.kind === kind && sel.id === String(id));
  }

  drawMetreLines(ctx) {
    const v = this.view;
    if (v.scale < 8) return;
    const [x0, y1] = g.screenToMap(v, 0, 0), [x1, y0] = g.screenToMap(v, v.width, v.height);
    const p = new Path2D();
    for (let x = Math.ceil(x0); x <= x1; x++) { const [sx] = this.S(x, 0); p.moveTo(sx, 0); p.lineTo(sx, v.height); }
    for (let y = Math.ceil(y0); y <= y1; y++) { const [, sy] = this.S(0, y); p.moveTo(0, sy); p.lineTo(v.width, sy); }
    // light lines with a dark edge, as every line over a base layer (ui.md §10)
    this.stroke(ctx, p, 'rgba(169,176,187,0.6)', 1);
  }

  drawRegions(ctx, grid) {
    for (const r of grid.regions) safely(() => {
      const sel = this.isSelected('region', r.id);
      this.stroke(ctx, this.poly(r.polygon_m), sel ? PALETTE.select : PALETTE.region, sel ? 3 : 1.5, [6, 3]);
      const c = g.polygonCentre(r.polygon_m);
      const [sx, sy] = this.S(c[0], c[1]);
      this.label(`region ${r.id} · ${fmt.squareMetres(r.area_m2)} · ${fmt.percent(r.coverage_share)}`, sx, sy, PALETTE.region, this.rank('region', r.id, 2));
    });
  }

  drawSurfaces(ctx, surfaces) {
    for (const s of surfaces) safely(() => {
      const sel = this.isSelected('surface', s.id);
      this.stroke(ctx, this.poly(s.polygon_m), sel ? PALETTE.select : PALETTE.surface, sel ? 3 : 1.5);
      const [sx, sy] = this.S(...s.polygon_m[0]);
      this.label(`surface ${s.id} · ${fmt.metres(s.height_m)}`, sx + 3, sy - 3, PALETTE.surface, this.rank('surface', s.id, 4));
    });
  }

  drawFrontiers(ctx, grid) {
    for (const f of grid.frontiers) safely(() => {
      const [sx, sy] = this.S(...f.centre_m);
      const p = new Path2D();
      p.arc(sx, sy, this.isSelected('frontier', f.id) ? 7 : 5, 0, 2 * Math.PI);
      this.stroke(ctx, p, PALETTE.frontier, 2);
      this.label(`frontier ${f.id} · ${fmt.metres(f.length_m)}`, sx + 7, sy + 4, PALETTE.frontier, this.rank('frontier', f.id, 5));
    });
  }

  // an arrow from map point `from` to `to`: a line with a head at `to`
  arrow(from, to) {
    const p = this.poly([from, to], false);
    const [tx, ty] = this.S(...to), [sx, sy] = this.S(...from);
    const ang = Math.atan2(ty - sy, tx - sx);
    p.moveTo(tx, ty); p.lineTo(tx - 7 * Math.cos(ang - 0.4), ty - 7 * Math.sin(ang - 0.4));
    p.moveTo(tx, ty); p.lineTo(tx - 7 * Math.cos(ang + 0.4), ty - 7 * Math.sin(ang + 0.4));
    return p;
  }

  drawPassages(ctx, grid) {
    for (const p of grid.passages) safely(() => {
      const sel = this.isSelected('passage', p.id);
      for (const leaf of p.leaves || []) {
        safely(() => this.stroke(ctx, this.poly(leaf.polygon_m), leaf.intrudes ? PALETTE.intrudes : PALETTE.leaf, leaf.intrudes ? 2.5 : 1.5, leaf.intrudes ? [] : [3, 2]));
      }
      const colour = sel ? PALETTE.select : p.narrow ? PALETTE.narrow : PALETTE.passage;
      // door solid, opening dashed; a narrow passage thicker
      this.stroke(ctx, this.poly(p.jambs_m, false), colour, p.narrow || sel ? 4 : 2.5, p.kind === 'door' ? [] : [5, 3]);
      const [cx, cy] = p.centre_m;
      const [sx, sy] = this.S(cx, cy);
      const dot = new Path2D();
      dot.arc(sx, sy, 3, 0, 2 * Math.PI);
      this.stroke(ctx, dot, colour, 1.5);
      if (typeof p.normal_deg === 'number') {
        const a = p.normal_deg * Math.PI / 180;
        this.stroke(ctx, this.arrow([cx, cy], [cx + 0.4 * Math.cos(a), cy + 0.4 * Math.sin(a)]), colour, 1.5);
      }
      const unobserved = Array.isArray(p.regions) && p.regions[1] === null;
      if (unobserved) this.label('?', sx - 12, sy + 4, colour);
      this.label(`${p.kind ?? 'passage'} ${p.id} · ${fmt.metres(p.width_m)}${p.narrow ? ' · narrow' : ''}${unobserved ? ' · to an unobserved side' : ''}`, sx + 6, sy - 6, colour, this.rank('passage', p.id, 1));
    });
  }

  drawObjects(ctx, objects, ghost) {
    for (const o of objects) safely(() => {
      if (o.state === 'struck' && !this.overlays.struck) return;
      const sel = !ghost && this.isSelected('object', o.id);
      const colour = ghost ? PALETTE.ghost : sel ? PALETTE.select : Array.isArray(o.color) ? `rgb(${o.color.join(',')})` : PALETTE.fused;
      // told apart by dash (ui.md §10): partial sides dashed, struck sides dotted, a struck
      // record's partial sides dash-dotted; a ghost thinner and grey with the same dashes
      const struck = o.state === 'struck';
      for (const [p0, p1, axis] of g.footprintSides(o)) {
        const partial = Boolean(o.extent_seen && o.extent_seen[axis] === 'partial');
        this.stroke(ctx, this.poly([p0, p1], false), colour, sel ? 3 : ghost ? 1 : 2, g.sideDash(struck, partial));
      }
      if (ghost) return;
      if (o.state === 'moved' && Array.isArray(o.moved_from_m)) {
        // an arrow from where it was to where it is
        this.stroke(ctx, this.arrow(o.moved_from_m.slice(0, 2), o.centre_m.slice(0, 2)), colour, 1.5, [4, 2]);
      }
      const [sx, sy] = this.S(o.centre_m[0], o.centre_m[1]);
      this.label(`${o.label ?? 'object'} #${o.id}${o.state === 'struck' ? ' (struck)' : o.state === 'moved' ? ' (moved)' : ''}`, sx + 4, sy - 4, colour, this.rank('object', o.id, 3));
    });
  }

  keyframeColour(f, cats) {
    if (this.colourBy === 'pose_state') return PALETTE[f.pose_state] || PALETTE.fused;
    return cats.get(String(f[this.colourBy])) || PALETTE.fused;
  }

  drawKeyframes(ctx, frames) {
    const floor = this.d.summary ? this.d.summary.floor_z_m : null;
    const cats = this.categories();
    for (const f of frames) safely(() => {
      const [x, y] = g.position(f.T_map_cam);
      const [sx, sy] = this.S(x, y);
      const colour = this.keyframeColour(f, cats);
      const sel = this.isSelected('keyframe', f.name);
      const ang = g.poseAngles(f.T_map_cam, floor);
      if (this.overlays.sigma && typeof f.sigma_pos_m === 'number') {
        const c = new Path2D();
        c.arc(sx, sy, Math.max(f.sigma_pos_m * this.view.scale, 1), 0, 2 * Math.PI);
        this.stroke(ctx, c, colour, 1, [3, 3]);
      }
      if (ang.heading !== null) {
        const t = new Path2D();
        const a = ang.heading * Math.PI / 180;
        t.moveTo(sx, sy);
        t.lineTo(sx + 12 * Math.cos(a), sy - 12 * Math.sin(a));
        this.stroke(ctx, t, colour, 1.5);
      }
      const r = f.pose_state === 'provisional' ? 3 : sel ? 6 : 4.5;
      const m = new Path2D();
      m.arc(sx, sy, r, 0, 2 * Math.PI);
      if (f.pose_state === 'kept_at_prior') {
        this.stroke(ctx, m, colour, 1.8);
      } else {
        ctx.lineWidth = 2;
        ctx.strokeStyle = PALETTE.bg;
        ctx.stroke(m);
        ctx.fillStyle = colour;
        ctx.fill(m);
      }
      if (f.depth_suspect_version !== undefined && f.depth_suspect_version !== null) {
        const x2 = new Path2D();
        x2.moveTo(sx - 6, sy - 6); x2.lineTo(sx + 6, sy + 6); x2.moveTo(sx + 6, sy - 6); x2.lineTo(sx - 6, sy + 6);
        this.stroke(ctx, x2, colour, 1.5);
      }
      if (sel) {
        const ring = new Path2D();
        ring.arc(sx, sy, 10, 0, 2 * Math.PI);
        this.stroke(ctx, ring, PALETTE.select, 2);
        this.label(f.name, sx + 12, sy - 8, PALETTE.select);
      }
    });
  }

  drawOrder(ctx, frames) {
    const byCam = new Map();
    for (const f of frames) {
      if (!byCam.has(f.camera_id)) byCam.set(f.camera_id, []);
      byCam.get(f.camera_id).push(g.position(f.T_map_cam).slice(0, 2));
    }
    for (const [cam, pts] of byCam) {
      if (pts.length < 2) continue;
      this.stroke(ctx, this.poly(pts, false), PALETTE.ghost, 1, [2, 3]);
      // labelled as an order of addition, not a trajectory: frames carry no time
      const [sx, sy] = this.S(...pts[0]);
      this.label(`${cam}: order of addition (not a trajectory)`, sx + 6, sy + 14, PALETTE.ghost, 5);
    }
  }

  drawCompare(ctx, other) {
    const c = this.comparison();
    for (const f of other) safely(() => {
      const [sx, sy] = this.S(...g.position(f.T_map_cam).slice(0, 2));
      // its pose_state told by shape (ui.md §10): provisional smaller, kept_at_prior a square
      const mark = g.ghostMark(f.pose_state);
      const m = new Path2D();
      if (mark.shape === 'square') m.rect(sx - mark.size, sy - mark.size, 2 * mark.size, 2 * mark.size);
      else m.arc(sx, sy, mark.size, 0, 2 * Math.PI);
      this.stroke(ctx, m, PALETTE.ghost, 1, [2, 2]);
    });
    for (const p of c ? c.pairs : []) {
      if (p.moved) this.stroke(ctx, this.poly([p.from.slice(0, 2), p.to.slice(0, 2)], false), PALETTE.ghost, 1.5);
    }
  }

  drawPose(ctx, pose) {
    const [x, y] = g.position(pose.T_map_cam);
    const [sx, sy] = this.S(x, y);
    const stale = pose.map_version !== this.app.state.shown;
    const ring = new Path2D();
    ring.arc(sx, sy, 8, 0, 2 * Math.PI);
    const ang = g.poseAngles(pose.T_map_cam);
    if (ang.heading !== null) {
      const a = ang.heading * Math.PI / 180;
      ring.moveTo(sx + 8 * Math.cos(a), sy - 8 * Math.sin(a));
      ring.lineTo(sx + 18 * Math.cos(a), sy - 18 * Math.sin(a));
    }
    this.stroke(ctx, ring, PALETTE.pose, 2, stale ? [3, 3] : []);
    const age = fmt.age((Date.now() - Date.parse(pose.recorded_at)) / 1000);
    this.label(`last pose ${pose.name} · ${age} ago · ± ${fmt.metres(pose.sigma_pos_m)}, ${fmt.degrees(pose.sigma_rot_deg)} · located in v${pose.map_version}${stale ? ' (stale)' : ''}`, sx + 12, sy + 16, PALETTE.pose);
  }

  drawOrigin(ctx) {
    const [ox, oy] = this.S(0, 0);
    const [xx, xy] = this.S(1, 0);
    const [yx, yy] = this.S(0, 1);
    const px = new Path2D(); px.moveTo(ox, oy); px.lineTo(xx, xy);
    const py = new Path2D(); py.moveTo(ox, oy); py.lineTo(yx, yy);
    this.stroke(ctx, px, PALETTE.axisX, 2);
    this.stroke(ctx, py, PALETTE.axisY, 2);
    this.label('x', xx + 3, xy + 4, PALETTE.axisX);
    this.label('y', yx + 3, yy - 3, PALETTE.axisY);
  }

  drawScaleBar(ctx) {
    const v = this.view;
    const target = 120 / v.scale;
    const nice = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100].find((n) => n >= target * 0.5) || 100;
    const len = nice * v.scale;
    const p = new Path2D();
    p.moveTo(16, v.height - 16); p.lineTo(16 + len, v.height - 16);
    p.moveTo(16, v.height - 21); p.lineTo(16, v.height - 11);
    p.moveTo(16 + len, v.height - 21); p.lineTo(16 + len, v.height - 11);
    this.stroke(ctx, p, PALETTE.fused, 2);
    this.label(fmt.metres(nice), 20, v.height - 24);
  }

  drawMeasure(ctx) {
    // a cross at the centre: where Enter or Space places the next point (ui.md §10, Keyboard)
    const [cx, cy] = [this.view.width / 2, this.view.height / 2];
    const cross = new Path2D();
    cross.moveTo(cx - 8, cy); cross.lineTo(cx + 8, cy); cross.moveTo(cx, cy - 8); cross.lineTo(cx, cy + 8);
    this.stroke(ctx, cross, PALETTE.pose, 1);
    if (!this.marks.length) return;
    const p = this.poly(this.marks, false);
    for (const [x, y] of this.marks) {
      const [sx, sy] = this.S(x, y);
      p.moveTo(sx + 4, sy);
      p.arc(sx, sy, 4, 0, 2 * Math.PI);
    }
    this.stroke(ctx, p, PALETTE.pose, 2);
  }

  // -- input --------------------------------------------------------------------------------

  pick(sx, sy) {
    const d = this.d;
    const [x, y] = g.screenToMap(this.view, sx, sy);
    let best = null, bestD = 9;
    // a list or a record field a later minor removed is skipped; the rest can still be picked
    // (ui.md §3 "Later minors")
    const near = (p, radius) => {
      const [px, py] = this.S(...p.centre_m);
      return Math.hypot(px - sx, py - sy) < radius;
    };
    for (const f of listOf(d.frames && d.frames.body, 'frames')) safely(() => {
      const [fx, fy] = this.S(...g.position(f.T_map_cam).slice(0, 2));
      const dist = Math.hypot(fx - sx, fy - sy);
      if (dist < bestD) { best = ['keyframe', f.name]; bestD = dist; }
    });
    if (best) return best;
    const objects = d.objects && d.objects.body;
    const grid = d.grid && d.grid.body;
    const tests = [
      ...listOf(objects, 'objects').map((o) => () => (o.state === 'struck' && !this.overlays.struck ? false : inside(g.footprint(o), x, y)) && ['object', o.id]),
      ...listOf(grid, 'passages').map((p) => () => near(p, 10) && ['passage', p.id]),
      ...listOf(grid, 'frontiers').map((f) => () => near(f, 8) && ['frontier', f.id]),
      ...listOf(objects, 'surfaces').map((s) => () => inside(s.polygon_m, x, y) && ['surface', s.id]),
      ...listOf(grid, 'regions').map((r) => () => inside(r.polygon_m, x, y) && ['region', r.id]),
    ];
    for (const t of tests) {
      let hit = null;
      safely(() => { hit = t(); });
      if (hit) return hit;
    }
    return null;
  }

  // The item under the pointer (none when it left), its label drawn whatever it overlaps.
  setHover(hit) {
    const next = hit ? { kind: hit[0], id: String(hit[1]) } : null;
    const same = next && this.hover ? next.kind === this.hover.kind && next.id === this.hover.id : next === this.hover;
    if (same) return;
    this.hover = next;
    this.draw();
  }

  showPointer(sx, sy) {
    if (!this.view || !this.d) return;
    this.setHover(this.pick(sx, sy));
    const [x, y] = g.screenToMap(this.view, sx, sy);
    let cell = null;
    const grid = this.d && this.d.grid && this.d.grid.body;
    if (grid) {
      try {
        const rc = g.mapToCell(grid, x, y);
        if (rc) {
          const raw = this.layer(grid, 'raw');
          const i = rc[0] * grid.shape[1] + rc[1];
          cell = { row: rc[0], col: rc[1], state: raw.state.data[i], observations: raw.observations.data[i], height: raw.height.data[i], floor: raw.floor.data[i] };
        }
      } catch {
        cell = null; // a grid without the layers the readout needs
      }
    }
    fill(this.readout, pointerText(x, y, cell));
  }

  bindInput() {
    const cv = this.canvas;
    const pointers = new Map();
    let drag = null, moved = false, pinch = null;
    cv.addEventListener('pointerdown', (e) => {
      cv.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
      moved = false;
      if (pointers.size === 2) {
        const [p, q] = [...pointers.values()];
        pinch = { d: Math.hypot(p[0] - q[0], p[1] - q[1]), view: this.view };
      } else {
        drag = { x: e.offsetX, y: e.offsetY, view: this.view };
      }
    });
    cv.addEventListener('pointermove', (e) => {
      this.showPointer(e.offsetX, e.offsetY);
      if (!pointers.has(e.pointerId) || !this.view) return;
      pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
      if (pinch && pointers.size === 2) {
        const [p, q] = [...pointers.values()];
        const dd = Math.hypot(p[0] - q[0], p[1] - q[1]);
        this.view = g.zoomAt(pinch.view, dd / pinch.d, (p[0] + q[0]) / 2, (p[1] + q[1]) / 2);
        moved = true;
        this.draw();
      } else if (drag) {
        const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
        this.view = { ...drag.view, width: this.view.width, height: this.view.height, cx: drag.view.cx - dx / drag.view.scale, cy: drag.view.cy + dy / drag.view.scale };
        this.draw();
      }
    });
    const up = (e) => {
      pointers.delete(e.pointerId);
      if (pointers.size < 2) pinch = null;
      if (drag && !moved && this.view) this.click(e.offsetX, e.offsetY);
      drag = null;
    };
    cv.addEventListener('pointerup', up);
    cv.addEventListener('pointerleave', () => this.setHover(null));
    cv.addEventListener('pointercancel', (e) => { pointers.delete(e.pointerId); drag = null; pinch = null; });
    cv.addEventListener('wheel', (e) => {
      if (!this.view) return;
      e.preventDefault();
      this.view = g.zoomAt(this.view, Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY);
      this.draw();
    }, { passive: false });
    cv.addEventListener('keydown', (e) => {
      if (!this.view) return;
      const act = g.planKey(this.view, e.key);
      if (!act) return;
      e.preventDefault();
      if (act.at) {
        this.click(...act.at);
      } else {
        this.view = act.fit ? null : act.view;
        this.draw();
        // the readout follows the centre, where Enter or Space acts
        if (this.view) this.showPointer(this.view.width / 2, this.view.height / 2);
      }
    });
  }

  click(sx, sy) {
    if (this.measuring) {
      if (this.marks.length >= 2) this.marks = [];
      this.marks.push(g.screenToMap(this.view, sx, sy));
      this.app.changed();
      return;
    }
    const hit = this.pick(sx, sy);
    if (hit) this.app.select(hit[0], hit[1]);
  }
}

// Run a drawing step; a record missing a field it needs is not drawn, the rest is (ui.md §3).
function safely(draw) {
  try {
    draw();
  } catch (exc) {
    console.warn('not drawn:', exc && exc.message);
  }
}

// The key of a bird's-eye read (metadata or image) of App.want: `${map}|birdseye|...`.
export function isBirdseyeKey(key) {
  return typeof key === 'string' && /\|birdseye(Png)?\|/.test(key);
}

function inside(poly, x, y) {
  let c = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}
