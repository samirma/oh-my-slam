// ui.md §11 "Logic": number formats (§10), the fragment (§3), panel rows with unknown fields
// and enum values (§3 "Later minors", §7), and the texts file.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as fmt from '../../src/oh_my_slam/service/ui/js/format.mjs';
import { readFragment, writeFragment } from '../../src/oh_my_slam/service/ui/js/fragment.mjs';
import { PAGE_BG, SIGMA_OF, contrast, contribution, frameLine, inputColumns, inputText, inputsWith, jobDuration, orderJobs, parseColour, rows, textColour, withSigma, words } from '../../src/oh_my_slam/service/ui/js/fields.mjs';

const texts = JSON.parse(readFileSync(new URL('../../src/oh_my_slam/service/ui/texts.json', import.meta.url)));

test('numbers carry their unit, and a null is a dash, never 0', () => {
  assert.equal(fmt.metres(1.234), '1.23 m');
  assert.equal(fmt.metres(0.0456), '0.046 m');
  assert.equal(fmt.metres(-0.05), '-0.050 m');
  assert.equal(fmt.metres(0), '0.000 m');
  assert.equal(fmt.metres(null), '—');
  assert.equal(fmt.metres(undefined), '—');
  assert.equal(fmt.metres(NaN), '—');
  assert.equal(fmt.degrees(12.345), '12.3°');
  assert.equal(fmt.degrees(null), '—');
  assert.equal(fmt.percent(0.0512), '5.1 %');
  assert.equal(fmt.percent(null), '—');
  assert.equal(fmt.seconds(1.234), '1.23 s');
  assert.equal(fmt.seconds(42.25), '42.3 s');
  assert.equal(fmt.seconds(null), '—');
  assert.equal(fmt.squareMetres(3.14159), '3.14 m²');
  assert.equal(fmt.squareMetres(null), '—');
  assert.equal(fmt.count(0), '0');
  assert.equal(fmt.count(null), '—');
  assert.equal(fmt.age(5.9), '5 s');
  assert.equal(fmt.age(125), '2 min');
  assert.equal(fmt.age(7300), '2 h');
  assert.equal(fmt.age(200000), '2 d');
  assert.equal(fmt.age(-3), '0 s');
  assert.equal(fmt.age(null), '—');
});

test('instants are local time with an age', () => {
  const iso = '2026-01-02T03:04:05Z';
  const text = fmt.instant(iso, Date.parse(iso) + 90000);
  assert.match(text, /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(1 min ago\)$/);
  assert.equal(fmt.instant(null), '—');
  assert.equal(fmt.instant('not a time'), 'not a time');
});

test('a value is formatted by its field name', () => {
  assert.equal(fmt.byName('sigma_pos_m', 0.012), '0.012 m');
  assert.equal(fmt.byName('area_m2', 2), '2.00 m²');
  assert.equal(fmt.byName('yaw_deg', 3), '3.0°');
  assert.equal(fmt.byName('scale_sigma_rel', 0.1), '10.0 %');
  assert.equal(fmt.byName('coverage_share', 0.5), '50.0 %');
  assert.equal(fmt.byName('eta_s', 3), '3.00 s');
  assert.equal(fmt.byName('inliers', 120), '120');
  assert.equal(fmt.byName('centre_m', [1, 0.05, 2]), '[1.00, 0.050, 2.00] m');
  assert.equal(fmt.byName('angles_deg', [1, 2]), '[1.0, 2.0]°');
  assert.equal(fmt.byName('shape', [2, 3]), '[2,3]');
  assert.equal(fmt.byName('label', 'cup'), 'cup');
  assert.equal(fmt.byName('accepted', false), 'false');
  assert.equal(fmt.byName('anything', null), '—');
  assert.equal(fmt.byName('details', { a: 1 }), '{"a":1}');
});

test('the fragment is written and read back, whatever the names hold', () => {
  for (const map of ['home', 'a&b', 'x#y', 'dir/name', 'with space', 'Küche-ü', 'é=1']) {
    const sel = { map, view: '3d', select: { kind: 'object', id: 'f&#/ é:1' }, job: 'j&1', lastCamera: false };
    const back = readFragment(writeFragment(sel));
    assert.deepEqual(back, sel);
  }
  assert.equal(writeFragment({}), '');
  assert.equal(writeFragment({ map: 'm', view: 'plan' }), '#map=m&view=plan');
});

test("the last camera's switch goes with the link while it is off; absent or of another value, it is on", () => {
  assert.equal(writeFragment({ map: 'm', lastCamera: true }), '#map=m');
  assert.equal(writeFragment({ map: 'm', lastCamera: false }), '#map=m&last_camera=off');
  for (const [hash, on] of [['#map=m&last_camera=off', false], ['#last_camera=off', false], ['#map=m', true], ['', true], ['#map=m&last_camera=', true], ['#map=m&last_camera=on', true], ['#map=m&last_camera=OFF', true], ['#map=m&last_camera=%E0%A4%A', true]]) {
    assert.equal(readFragment(hash).lastCamera, on, hash);
  }
});

test('a link of before, with a version of the map, still opens the map', () => {
  for (const v of ['latest', '7']) {
    assert.deepEqual(readFragment(`#map=m&version=${v}&view=3d&select=object:4`), { map: 'm', view: '3d', select: { kind: 'object', id: '4' }, job: null, lastCamera: true });
  }
  // a view the console no longer has: the map all the same, in the view that opens by default
  assert.deepEqual(readFragment('#map=m&version=2&view=versions'), { map: 'm', view: null, select: null, job: null, lastCamera: true });
});

test('unknown keys and values a fragment cannot hold are ignored', () => {
  // a kind the console does not know, or one of the two cameras, which are not part of a link (§13, §14)
  for (const kind of ['keyframe', 'image', 'last']) {
    assert.equal(readFragment(`#map=m&select=${kind}:f1`).select, null);
    assert.equal(writeFragment({ map: 'm', select: { kind, id: 'f1' } }), '#map=m');
  }
  const got = readFragment('#foo=1&map=m&view=nowhere&select=nokind&job=&bad=%E0%A4%A&broken');
  assert.deepEqual(got, { map: 'm', view: null, select: null, job: null, lastCamera: true });
  assert.deepEqual(readFragment(''), { map: null, view: null, select: null, job: null, lastCamera: true });
  assert.deepEqual(readFragment(null).map, null);
  assert.equal(readFragment('#map=%E0%A4%A').map, null);
});

test('an unknown field and an unknown enum value are shown, not dropped', () => {
  const r = rows({ name: 'f', sigma_pos_m: 0.02, brand_new: { x: 1 }, schema: 'oms/2.99' }, ['name', 'sigma_pos_m', 'gone'], ['schema']);
  assert.deepEqual(r.map((x) => [x.key, x.text, x.known]), [['name', 'f', true], ['sigma_pos_m', '0.020 m', true], ['brand_new', '{"x":1}', false]]);
  assert.deepEqual(rows(null), []);
  assert.equal(words(texts, 'status', 'registered'), texts.status.registered);
  assert.equal(words(texts, 'status', 'teleported'), 'teleported');
  assert.equal(words(texts, 'no_such_field', 'x'), 'x');
  assert.equal(words(texts, 'status', null), '—');
  const line = frameLine(texts, { status: 'kept_at_prior', reason: 'no_overlap', detail: 'no_image_pose' });
  assert.ok(line.includes(texts.status.kept_at_prior) && line.includes(texts.reason.no_overlap) && line.includes(texts.detail.no_image_pose));
  assert.equal(frameLine(texts, { status: 'registered', reason: null, detail: null }), `${texts.status.registered} ${texts.contribution.registered}`);
  assert.equal(frameLine(texts, { status: 'teleported' }), 'teleported');
});

test('an estimate is written with its uncertainty beside it, never alone', () => {
  const o = { id: 3, centre_m: [1, 2, 0.5], sigma_centre_m: 0.04, label: 'cup' };
  const r = rows(o, ['id', 'centre_m', 'sigma_centre_m']);
  assert.equal(r.find((x) => x.key === 'centre_m').text, '[1.00, 2.00, 0.50] m ± 0.040 m');
  assert.equal(r.find((x) => x.key === 'sigma_centre_m').text, '0.040 m');
  assert.equal(withSigma({ scale_source: 'metric_priors', scale_sigma_rel: 0.02 }, 'scale_source'), 'metric_priors ± 2.0 %');
  assert.equal(withSigma({ floor_z_m: -0.5, floor_sigma_m: 0.02 }, 'floor_z_m'), '-0.50 m ± 0.020 m');
  assert.equal(withSigma({ height_above_floor_m: 1.2, height_sigma_m: null }, 'height_above_floor_m'), '1.20 m ± —');
  // no sigma in the body, or no estimate: the value alone, as it is
  assert.equal(withSigma({ floor_z_m: -0.5 }, 'floor_z_m'), '-0.50 m');
  assert.equal(withSigma({ centre_m: null, sigma_centre_m: 0.1 }, 'centre_m'), '—');
  assert.equal(withSigma({ label: 'cup' }, 'label'), 'cup');
  assert.ok(Object.values(SIGMA_OF).every((k) => /sigma/.test(k)));
  // oms/2.20: a surface's height and outline, a passage's width and jambs (ui.md §6)
  const sf = { id: 2, height_m: 0.75, sigma_height_m: 0.012, polygon_m: [[0, 0], [1, 0], [1, 1]], sigma_polygon_m: 0.03 };
  assert.equal(withSigma(sf, 'height_m'), '0.75 m ± 0.012 m');
  assert.ok(withSigma(sf, 'polygon_m').endsWith(' ± 0.030 m'));
  const ps = { width_m: 0.9, sigma_width_m: 0.02, jambs_m: [[4, 1.5], [4, 2.4]], sigma_jambs_m: 0.04 };
  assert.equal(withSigma(ps, 'width_m'), '0.90 m ± 0.020 m');
  assert.ok(withSigma(ps, 'jambs_m').endsWith(' ± 0.040 m'));
  assert.equal(withSigma({ width_m: 0.9 }, 'width_m'), '0.90 m');  // an earlier minor's passage
});

test('nested lengths, angles and nulls keep their formats: a polygon, jambs, a passage\'s regions, a pose', () => {
  assert.equal(fmt.byName('polygon_m', [[0, 0.05], [1.234, 2]]), '[[0.000, 0.050], [1.23, 2.00]] m');
  assert.equal(fmt.byName('jambs_m', [[4, 1.5], [4, null]]), '[[4.00, 1.50], [4.00, —]] m');
  assert.equal(fmt.byName('regions', [1, null]), '[1, —]');
  assert.equal(fmt.byName('turns_deg', [[1.25, 2], [null]]), '[[1.3, 2.0], [—]]°');
  assert.equal(fmt.byName('shape', [2, 3]), '[2,3]'); // a flat list of plain numbers as it is
  assert.equal(fmt.byName('mixed', [1, 'a']), '[1,"a"]');
  const T = [[0, -1, 0, 0.05], [1, 0, 0, 1.234], [0, 0, 1, -2], [0, 0, 0, 1]];
  assert.equal(fmt.byName('T_map_cam', T), 'R [[0.000, -1.000, 0.000], [1.000, 0.000, 0.000], [0.000, 0.000, 1.000]] · t [0.050, 1.23, -2.00] m');
  assert.equal(fmt.transform(null), '—');
  assert.equal(fmt.transform([1, 2]), '[1,2]');
  assert.equal(fmt.nested('T_map_cam', T), fmt.transform(T));
  // in a panel's rows: a record's lists and records written by their units, never as JSON
  const passage = { id: 1, jambs_m: [[4, 1.5], [4, 2.4]], sigma_jambs_m: 0.04, regions: [2, null], leaves: [{ polygon_m: [[0, 0], [0.5, 0.05]], intrudes: false }] };
  const text = Object.fromEntries(rows(passage, Object.keys(passage)).map((r) => [r.key, r.text]));
  assert.equal(text.jambs_m, '[[4.00, 1.50], [4.00, 2.40]] m ± 0.040 m');
  assert.equal(text.regions, '[2, —]');
  assert.equal(text.leaves, '(polygon_m [[0.000, 0.000], [0.50, 0.050]] m, intrudes false)');
});

test('the plain words of an input say what happened to the frame and what it contributes', () => {
  const c = (status, reason = null, detail = null) => contribution({ status, reason, detail });
  assert.equal(c('registered'), 'registered');
  assert.equal(c('provisional'), 'provisional');
  assert.equal(c('registered', null, 'floor_not_judged'), 'content_withheld');
  assert.equal(c('provisional', null, 'floor_not_judged'), 'content_withheld');
  assert.equal(c('kept_at_prior', 'no_overlap', 'no_image_pose'), 'kept_at_prior');
  assert.equal(c('kept_at_prior', 'blur'), 'kept_at_prior');
  assert.equal(c('kept_at_prior', 'too_close'), 'too_close'); // the too-close exception
  assert.equal(c('kept_at_prior', 'too_close', 'loose_image_pose'), 'kept_at_prior');
  assert.equal(c('kept_at_prior', 'too_close', 'conflict_unsupported'), 'conflict_unsupported');
  assert.equal(c('kept_at_prior', 'no_overlap', 'conflict_unsupported'), 'conflict_unsupported');
  assert.equal(c('rejected', 'duplicate'), 'rejected');
  assert.equal(c('teleported'), null);
  assert.equal(contribution(null), null);
  for (const k of ['registered', 'provisional', 'content_withheld', 'kept_at_prior', 'too_close', 'conflict_unsupported', 'rejected']) {
    assert.ok(typeof texts.contribution[k] === 'string' && texts.contribution[k], k);
  }
  // a conflicting prior: the line never says it counts for free cells
  const line = frameLine(texts, { status: 'kept_at_prior', reason: 'too_close', detail: 'conflict_unsupported' });
  assert.ok(line.endsWith(texts.contribution.conflict_unsupported));
  assert.ok(!/counts only|only free-by-rule/.test(line.replace(texts.contribution.conflict_unsupported, '')));
  assert.ok(texts.contribution.too_close.includes('metric'));
  // an input's fields in a panel: a body link in plain words, the rest by their units
  assert.equal(inputText(texts, 'stereo_scale', { scale: 1.02, sigma_rel: 0.031 }), 'scale 1.02, sigma_rel 3.1 %');
  assert.ok(inputText(texts, 'body_link', { state: 'used', rotation_deg: 1.26 }).includes('rotation_deg 1.3°'));
  assert.equal(inputText(texts, 'body_link', null), '—');
  assert.equal(inputText(texts, 'sigma_pos_m', 0.012), '0.012 m');
});

test("a job's inputs: every field any input holds, its pose included, filtered by status in request order", () => {
  const inputs = [{ name: 'a', status: 'registered', T_map_cam: [] }, { name: 'b', status: 'rejected', reason: 'blur' }, { name: 'c', status: 'registered', new_x: 1 }];
  assert.deepEqual(inputColumns(inputs), ['name', 'status', 'T_map_cam', 'reason', 'new_x']);
  assert.deepEqual(inputsWith(inputs, 'registered').map((i) => i.name), ['a', 'c']);
  assert.deepEqual(inputsWith(inputs, '').map((i) => i.name), ['a', 'b', 'c']);
  assert.deepEqual(inputColumns(null), []);
  assert.deepEqual(inputColumns([null, 3]), []);
});

test('the job list: active jobs first, then the newest; a duration until now while it runs', () => {
  const jobs = [
    { job_id: 'old', state: 'committed', created_at: '2026-12-20T10:00:00Z' },
    { job_id: 'new', state: 'failed', created_at: '2026-12-20T12:00:00Z' },
    { job_id: 'run', state: 'registering', created_at: '2026-12-20T09:00:00Z' },
    { job_id: 'bad', state: 'queued', created_at: 'not a time' },
  ];
  assert.deepEqual(orderJobs(jobs).map((j) => j.job_id), ['run', 'bad', 'new', 'old']);
  assert.deepEqual(orderJobs(null), []);
  const start = Date.parse('2026-12-20T10:00:00Z');
  assert.equal(jobDuration({ created_at: '2026-12-20T10:00:00Z', ended_at: '2026-12-20T10:00:12.5Z' }), 12.5);
  assert.equal(jobDuration({ created_at: '2026-12-20T10:00:00Z', ended_at: null }, start + 3000), 3);
});

test('a label is written with 4.5:1 on the page, in its object\'s hue', () => {
  const objectColours = readFileSync(new URL('../../src/oh_my_slam/segmentation/colors.py', import.meta.url), 'utf8')
    .match(/PALETTE_HEX = \(([^)]*)\)/)[1].match(/#[0-9a-f]{6}/gi);
  assert.ok(objectColours.length >= 10 && objectColours.includes('#4363d8'));
  for (const c of [...objectColours, '#000000', '#1d2027', 'rgb(67, 99, 216)', [10, 20, 30], 'nonsense', null]) {
    const out = parseColour(textColour(c));
    assert.ok(contrast(out, PAGE_BG) >= 4.5, `${c} -> ${out}`);
  }
  // a colour that already reads is kept; one that does not keeps its hue, lightened
  assert.equal(textColour('#ffe119'), 'rgb(255,225,25)');
  const blue = parseColour(textColour('#4363d8'));
  assert.ok(blue[2] > blue[0] && blue[2] > blue[1]);
  assert.deepEqual(parseColour('rgb(1,2,3)'), [1, 2, 3]);
  assert.deepEqual(parseColour([1, 2]), null);
  assert.equal(parseColour(7), null);
});
