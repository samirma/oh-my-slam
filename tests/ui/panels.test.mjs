// ui.md §3 and §4, logic of the panels: unknown fields kept and removed ones tolerated ("Later
// minors"), the raw body ("Raw body"), the status bar's weak scale and the banner while the
// service does not answer ("Status bar"), the grid's echo and the pointer's readout (§4).
import test from 'node:test';
import assert from 'node:assert/strict';
import { cellOf, columns, downBanner, gridEcho, has, joinPresent, pointerText, rawText, rows, weakScale } from '../../src/oh_my_slam/service/ui/js/fields.mjs';

test('a removed field has no row, a known one keeps its own text, an unknown one its raw value', () => {
  const job = { schema: 'oms/2.99', state: 'committed', progress: 1, brand_new: [1, 2] };
  const r = rows(job, ['state', 'progress', 'eta_s', 'created_at'], ['schema'], { state: (v) => `<${v}>`, progress: () => { throw new Error('x'); } });
  assert.deepEqual(r.map((x) => [x.key, x.text, x.known]), [['state', '<committed>', true], ['progress', '1', true], ['brand_new', '[1,2]', false]]);
  assert.ok(has(job, 'state') && !has(job, 'eta_s') && !has(null, 'state'));
});

test('table columns: removed fields lose their column, unknown fields get one by name', () => {
  const records = [{ id: 2, kind: 'door', created_at: 'x', extra_field: 'new' }, { id: 1, kind: 'door' }];
  const cols = columns(records, [{ key: 'id', head: 'id' }, { key: 'kind' }, { key: 'frames', head: 'frames' },
    { head: 'actions', cell: () => 'act' }], ['created_at']);
  assert.deepEqual(cols.map((c) => c.head ?? c.key), ['id', 'kind', 'actions', 'extra_field']);
  assert.equal(cols[3].unknown, true);
  assert.equal(cellOf(cols[0], records[0]), '2');
  assert.equal(cellOf(cols[3], records[0]), 'new');
  assert.equal(cellOf(cols[3], records[1]), '—'); // a record without the field
  assert.equal(cellOf(cols[2], records[1]), 'act');
  // a cell that cannot be drawn from what the record holds falls back to the raw value
  assert.equal(cellOf({ key: 'kind', cell: (v) => v.kind.nope.deeper }, { kind: 'door' }), 'door');
  assert.equal(cellOf({ cell: () => { throw new Error('x'); } }, {}), '—');
  assert.deepEqual(columns(null, [{ key: 'a' }]), []);
});

test('a list item text leaves out what a record no longer holds', () => {
  assert.equal(joinPresent('f1', undefined, 'fused', null, '', NaN), 'f1 · fused');
  assert.equal(joinPresent(), '');
});

test('the raw body is the JSON as it came, schema included, long arrays shortened', () => {
  const body = { schema: 'oms/2.20', map: 'm', layers: { state: { dtype: 'uint8', shape: [10, 100], data: 'A'.repeat(1000) } } };
  const text = rawText(body);
  assert.ok(text.includes('"schema": "oms/2.20"'));
  assert.ok(text.includes('<1000 characters>'));
  assert.ok(!text.includes('A'.repeat(100)));
  // a short binary array is written whole
  assert.ok(rawText({ v: { dtype: 'float32', shape: [1], data: 'AAAAAA==' } }).includes('"AAAAAA=="'));
  assert.deepEqual(JSON.parse(rawText({ schema: 'oms/2.20', a: [1, null] })), { schema: 'oms/2.20', a: [1, null] });
});

test('the raw body shortens nothing but a binary array: a long message, name or label stays whole', () => {
  const long = 'x'.repeat(1000);
  const body = { schema: 'oms/2.20', message: long, name: long, label: long, data: long,
    nested: { data: long, dtype: 'uint8' }, list: [long] };
  assert.deepEqual(JSON.parse(rawText(body)), body);
});

test('the scale is weak when monocular or above 10 %', () => {
  assert.equal(weakScale({ scale_source: 'monocular', scale_sigma_rel: 0.01 }), true);
  assert.equal(weakScale({ scale_source: 'metric_priors', scale_sigma_rel: 0.11 }), true);
  assert.equal(weakScale({ scale_source: 'metric_priors', scale_sigma_rel: 0.10 }), false);
  assert.equal(weakScale({ scale_source: 'metric_priors' }), false);
  assert.equal(weakScale(null), false);
});

test('the banner says since when the service does not answer, and that the screen is stale', () => {
  assert.equal(downBanner(null), null);
  const since = Date.parse('2026-12-20T10:00:00Z');
  const text = downBanner(since, since + 75000);
  assert.match(text, /does not answer since \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \(1 min ago\)/);
  assert.match(text, /stale/);
});

test("the grid's echo names the parameters its header holds", () => {
  const grid = { cell_m: 0.05, z_band_m: [0.1, 1.8], floor_z_m: -1.2, floor_sigma_m: 0.02, height_cap_m: 2, blind_disc: 'full' };
  assert.equal(gridEcho(grid), 'cell_m 0.050 m · z_band_m [0.10, 1.80] m · floor_z_m -1.20 m · floor_sigma_m 0.020 m · height_cap_m 2.00 m · blind_disc full');
  assert.equal(gridEcho({ cell_m: 0.1, blind_disc: null }), 'cell_m 0.10 m · blind_disc —');
});

test("the pointer's readout: map x and y as lengths (two decimals, three below 0.1 m), then the cell in words", () => {
  assert.equal(pointerText(1.234, -0.0001), 'x 1.23 m, y 0.000 m');
  assert.equal(pointerText(0.0456, -0.0994), 'x 0.046 m, y -0.099 m'); // below 0.1 m: three decimals (ui.md §10)
  assert.equal(pointerText(-0.1, 12.345), 'x -0.10 m, y 12.35 m');
  assert.equal(pointerText(-2.5, 3, { row: 4, col: 7, state: 2, observations: 1, height: 0.453, floor: 3 }),
    'x -2.50 m, y 3.00 m · cell [4, 7]: occupied, 1 observation, height_m 0.45 m, drop (floor below the floor height)');
  assert.equal(pointerText(0, 0, { row: 0, col: 0, state: 1, observations: 0, height: NaN, floor: 2 }),
    'x 0.000 m, y 0.000 m · cell [0, 0]: free, 0 observations, height_m —, free by rule');
  assert.match(pointerText(0, 0, { row: 0, col: 0, state: 9, observations: 3, height: null, floor: 7 }), /state 9, 3 observations, height_m —, floor_observed 7$/);
});

// ui.md §7 "Quality report", "Active jobs"; §10 "Legends", "Numbers"
import { readFileSync as readText } from 'node:fs';
import * as fieldsModule from '../../src/oh_my_slam/service/ui/js/fields.mjs';
import { QUALITY_FIELDS, QUALITY_LISTS, later, qualityReport } from '../../src/oh_my_slam/service/ui/js/fields.mjs';
import { nested } from '../../src/oh_my_slam/service/ui/js/format.mjs';
import { INPUT_KNOWN, JOB_KNOWN } from '../../src/oh_my_slam/service/ui/js/panels.mjs';
import { legend3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';

const uiTexts = JSON.parse(readText(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url)));
const schemaDefs = JSON.parse(readText(new URL('../../specs/api.schema.json', import.meta.url))).$defs;

test('the console knows every field the schema gives a job and an input status', () => {
  const inputs = Object.keys(schemaDefs.InputStatus.properties).filter((k) => !['name', 'T_map_cam'].includes(k));
  assert.deepEqual([...INPUT_KNOWN].sort(), inputs.sort());
  assert.deepEqual([...JOB_KNOWN].sort(), Object.keys(schemaDefs.Job.properties).sort());
});

test('values holding records are written field by field, each with its unit', () => {
  assert.equal(nested('gauge_shift', { translation_m: 0.012, rotation_deg: 0.25, scale_ratio: 1.001 }),
    'translation_m 0.012 m, rotation_deg 0.3°, scale_ratio 1.001');
  assert.equal(nested('suspect_keyframes', [{ name: 'k1', contradicted_by: [{ name: 'f2', agree_ratio_keyframe: 0.25, agree_ratio_frame: null }] }]),
    '(name k1, contradicted_by (name f2, agree_ratio_keyframe 25.0 %, agree_ratio_frame —))');
  assert.equal(nested('height_inconsistent', ['a', 'b']), 'a, b');
  assert.equal(nested('replaced', []), 'none');
  assert.equal(nested('centre_m', [1, 2, 3]), '[1.00, 2.00, 3.00] m');
  assert.equal(nested('overlap', 0.5), '50.0 %');
  assert.equal(nested('prior_scale', null), '—');
});

test('the quality report: accepted and failed_checks first, every field with its unit, its lists as tables', () => {
  const known = Object.keys(schemaDefs.Quality.properties);
  assert.deepEqual(new Set([...QUALITY_FIELDS, ...QUALITY_LISTS, 'accepted', 'failed_checks']), new Set(known));
  const q = {
    scale_ratio_vs_prev: 1.0, gauge_shift: { translation_m: 0.004, rotation_deg: 0.05, scale_ratio: 1 },
    max_displacement_m: 0.12, max_displacement_deg: null, prior_residuals: null,
    previous_residuals: { median_m: 0.01, max_m: 0.02, median_deg: 0.1, max_deg: 0.2, count: 3 },
    rejected_share: 0.25, low_confidence_share: 0, rebuilt: false, prior_disagreement_deg: 1.25,
    accepted: false, failed_checks: ['max_rejected_share'], reregistered: [], height_inconsistent: ['f3'],
    floor_inconsistent: [], drift_correction: null,
    rotation_pairs: [{ a: 'f1', b: 'f2', inliers: 80, overlap: 0.6, measured_deg: 10, committed_deg: 10.5, difference_deg: 0.5 }],
    depth_pairs: [], suspect_keyframes: [], scale_check: null,
    prior_scale: { value: 1, sigma: null, applied: false, evidence_count: 0 }, replaced: [], a_later_field: 7,
  };
  const r = qualityReport(q, uiTexts);
  assert.deepEqual(r.head.map((x) => x.key), ['accepted', 'failed_checks']);
  assert.equal(r.head[0].text, 'false');
  assert.ok(r.head[1].text.startsWith('max_rejected_share: '));
  assert.ok(r.head[1].text.length > 'max_rejected_share: '.length + 3, 'the check in plain words');
  const text = Object.fromEntries(r.fields.map((x) => [x.key, x.text]));
  assert.equal(text.max_displacement_m, '0.12 m');
  assert.equal(text.max_displacement_deg, '—');
  assert.equal(text.rejected_share, '25.0 %');
  assert.equal(text.prior_disagreement_deg, '1.3°');
  assert.equal(text.gauge_shift, 'translation_m 0.004 m, rotation_deg 0.1°, scale_ratio 1');
  assert.equal(text.previous_residuals, 'median_m 0.010 m, max_m 0.020 m, median_deg 0.1°, max_deg 0.2°, count 3');
  assert.equal(text.a_later_field, '7');
  assert.ok(!r.fields.find((x) => x.key === 'a_later_field').known);
  assert.ok(!r.fields.some((x) => QUALITY_LISTS.includes(x.key) || ['accepted', 'failed_checks'].includes(x.key)));
  assert.deepEqual(r.tables.map((t) => t.name), QUALITY_LISTS);
  const rot = r.tables.find((t) => t.name === 'rotation_pairs');
  assert.deepEqual(rot.head, ['a', 'b', 'inliers', 'overlap', 'measured_deg', 'committed_deg', 'difference_deg']);
  assert.deepEqual(rot.rows, [['f1', 'f2', '80', '60.0 %', '10.0°', '10.5°', '0.5°']]);
  assert.deepEqual(r.tables.find((t) => t.name === 'height_inconsistent').rows, [['f3']]);
  assert.deepEqual(r.tables.find((t) => t.name === 'replaced').rows, []);
});

test('of two instants the later is told by time, not by text; no instant is never the later', () => {
  assert.equal(later('2026-12-27T10:00:01.000Z', '2026-12-27T10:00:00.999Z'), true);
  assert.equal(later('2026-12-27T10:00:01.000Z', '2026-12-27T10:00:01.000Z'), false);
  assert.equal(later('2026-12-27T10:00:01Z', '2026-12-27T10:00:01.500Z'), false);
  assert.equal(later('2026-12-27T10:00:01Z', null), true);
  assert.deepEqual([later(null, '2026-12-27T10:00:01Z'), later(null, null)], [false, false]);
});

test('the 3-D legend names every layer drawn, with its units, and the closer look while on', () => {
  const plain = legend3d({ floor: 0.02, clip: 2.4, cameras: [{ kind: 'image', camera: {}, lensKnown: true, stale: false, uncertain: false }] });
  const all = plain.map(([, t]) => t).join(' | ');
  for (const want of ['clip above 2.40 m', 'camera frustum: 0.25 m deep', 'size_m (m)', 'floor_z_m 0.020 m: 1 m squares', 'x axis, 1 m', 'y axis, 1 m', 'z axis (up), 1 m']) {
    assert.ok(all.includes(want), want);
  }
  assert.ok(!all.includes('closer look'));
  assert.ok(legend3d({ closer: true }).some(([, t]) => t.includes('closer look: 1 m cube')));
  // struck and moved objects are told apart by dash in 3-D as well, and the legend says how
  assert.ok(all.includes('moved object: dashed arrow from moved_from_m to centre_m'));
  assert.ok(!all.includes('struck object'));
  assert.ok(legend3d({ struck: true }).some(([, t]) => t.includes('struck object (shown): box edges dotted')));
  assert.ok(legend3d({ colourMode: 'height' })[0][1].includes('height above floor_z_m'));
  assert.ok(legend3d({ clip: null })[0][1].includes('clip off: full height'));
});

test("an input's body link: state and reason in plain words, then every other field with its unit", () => {
  const { bodyLinkText } = fieldsModule;
  const state = Object.keys(uiTexts.body_link_state)[0];
  const reason = Object.keys(uiTexts.body_link_reason)[0];
  const text = bodyLinkText(uiTexts, { from: 'f1', state, reason, baseline_m: 0.12, sigma_m: 0.004, rotation_deg: 1.25, rotation_residual_deg: null });
  assert.equal(text, `${state} — ${uiTexts.body_link_state[state]}; reason ${reason} — ${uiTexts.body_link_reason[reason]}; ` +
    'from f1; baseline_m 0.12 m; sigma_m 0.004 m; rotation_deg 1.3°; rotation_residual_deg —');
  assert.equal(bodyLinkText(uiTexts, { state: 'a_later_state', reason: null }), 'a_later_state — a_later_state');
});

test('a list, the bounds or a color a later minor removed reads as absent, never as an error', async () => {
  const { boundsOf, colourOf, listOf, jobEnded } = await import('../../src/oh_my_slam/service/ui/js/fields.mjs');
  assert.deepEqual(listOf({ passages: [1] }, 'passages'), [1]);
  assert.deepEqual(listOf({}, 'passages'), []);
  assert.deepEqual(listOf(null, 'passages'), []);
  assert.deepEqual(listOf({ passages: 'x' }, 'passages'), []);
  assert.deepEqual(boundsOf({ bounds_m: { min: [0, 1, 2], max: [3, 4, 5] } }), [[0, 1, 2], [3, 4, 5]]);
  assert.equal(boundsOf({}), null);
  assert.equal(boundsOf(null), null);
  assert.equal(boundsOf({ bounds_m: { min: [0, 1, 2] } }), null);
  assert.equal(boundsOf({ bounds_m: { min: [0, 'a', 2], max: [3, 4, 5] } }), null);
  assert.deepEqual(colourOf({ color: [1, 2, 3] }), [1, 2, 3]);
  assert.equal(colourOf({}), null);
  assert.equal(colourOf(null), null);
  assert.equal(colourOf({ color: [1, 2] }), null);
  // a watched job ends on a terminal state or job_not_found, never on another failed read
  assert.equal(jobEnded(null), false);
  assert.equal(jobEnded({ state: 'registering' }), false);
  assert.equal(jobEnded({ state: 'committed' }), true);
  assert.equal(jobEnded({ state: 'failed', error: { code: 'internal' } }), true);
  assert.equal(jobEnded({ state: 'running' }, { code: 'job_not_found' }), true);
  assert.equal(jobEnded({ error: { code: 'internal' }, job_id: 'j' }), false);
  assert.equal(jobEnded({ error: { code: 'job_not_found' }, job_id: 'j' }), true);
  assert.equal(jobEnded({ state: 'fusing' }, { code: 'unreachable' }), false);
});
