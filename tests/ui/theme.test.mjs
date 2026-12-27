// ui.md §10 "Theme", "Grid states", "Layout": the page's colours and contrasts (WCAG), and the
// width from which a view and its detail panel stand side by side.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { PALETTE } from '../../src/oh_my_slam/service/ui/js/plan.mjs';
import { legend3d } from '../../src/oh_my_slam/service/ui/js/view3d.mjs';

const css = readFileSync(new URL('../../src/oh_my_slam/service/ui/style.css', import.meta.url), 'utf8');
const vars = Object.fromEntries([...css.matchAll(/--([a-z-]+):\s*(#[0-9a-f]{6})/gi)].map((m) => [m[1], m[2].toLowerCase()]));

// a rule's declarations, by its selector as written
function rule(selector) {
  const i = css.indexOf(`${selector} {`);
  assert.ok(i >= 0, `no rule ${selector}`);
  return css.slice(i, css.indexOf('}', i));
}

function luminance(hex) {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

function contrast(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

const atLeast = (a, b, min, what) => assert.ok(contrast(a, b) >= min, `${what}: ${a} on ${b} is ${contrast(a, b).toFixed(2)}:1 < ${min}:1`);

test('the page is dark on #1d2027, the background of the display colours', () => {
  assert.equal(vars.bg, '#1d2027');
  assert.equal(PALETTE.bg, '#1d2027');
  assert.match(rule('html, body'), /background:\s*var\(--bg\)/);
  assert.match(rule('html, body'), /color:\s*var\(--text\)/);
  assert.match(css, /color-scheme:\s*dark/);
});

test('text has 4.5:1 on every background it is written on; controls and legend marks 3:1', () => {
  // the backgrounds text is written on: the page, a panel, a pressed or selected button, a
  // flagged table row and the banner
  const backgrounds = { page: vars.bg, panel: vars.panel, pressed: '#3b4458', flag: '#3a2a1f', banner: '#4a2a12' };
  for (const [where, bg] of Object.entries(backgrounds)) assert.ok(css.includes(bg), `${where} ${bg} is not in style.css`);
  for (const [where, bg] of Object.entries(backgrounds)) atLeast(vars.text, bg, 4.5, `text on ${where}`);
  for (const name of ['muted', 'accent', 'weak', 'bad']) {
    for (const where of ['page', 'panel', 'flag']) atLeast(vars[name], backgrounds[where], 4.5, `--${name} on ${where}`);
  }
  // controls: their border and the focus ring
  assert.match(rule('button, select, input'), /border:\s*1px solid var\(--control\)/);
  for (const where of ['page', 'panel']) {
    atLeast(vars.control, backgrounds[where], 3, `control border on ${where}`);
    atLeast(vars.focus, backgrounds[where], 3, `focus ring on ${where}`);
  }
  // legend marks: edged in the control colour, and every mark colour of the plan view
  assert.match(rule('.legend canvas'), /border:\s*1px solid var\(--control\)/);
  const marks = Object.entries(PALETTE).filter(([k]) => !['bg', 'unknown'].includes(k));
  for (const [k, c] of marks) atLeast(c, vars.bg, 3, `legend mark ${k}`);
  // the two cameras' marks: their names are text, their colours no other mark's and no object's (§13, §14)
  const objects = readFileSync(new URL('../../src/oh_my_slam/segmentation/colors.py', import.meta.url), 'utf8');
  for (const mark of ['image', 'last']) {
    atLeast(PALETTE[mark], vars.bg, 4.5, `${mark} camera's name`);
    assert.ok(!Object.entries(PALETTE).some(([k, c]) => k !== mark && c === PALETTE[mark]), mark);
    assert.ok(!objects.includes(PALETTE[mark]), mark);
    assert.ok(rule(`.${mark}-panel`).includes(PALETTE[mark]), mark);
  }
  // the 3-D legend's swatches are edged in the text colour
  assert.match(rule('.swatch'), /border:\s*1px solid var\(--text\)/);
  assert.ok(legend3d().every(([c, text]) => (c === null || /^#[0-9a-f]{6}$/i.test(c)) && typeof text === 'string'));
});

test('nothing is dimmed: a stale or disabled part keeps the contrasts of its colours', () => {
  // opacity or a filter would blend text and marks into the page below 4.5:1 and 3:1
  assert.doesNotMatch(css, /opacity\s*:/);
  assert.doesNotMatch(css, /filter\s*:/);
  assert.match(rule('.main.stale'), /outline:\s*2px dashed var\(--weak\)/);
  assert.match(rule('.stale'), /text-decoration:\s*underline dashed var\(--weak\)/);
  // a disabled control keeps the control border (3:1), dashed, and muted text (4.5:1)
  const disabled = rule('button:disabled, select:disabled, input:disabled');
  assert.match(disabled, /border-style:\s*dashed/);
  assert.doesNotMatch(disabled, /border-color/);
  assert.match(disabled, /color:\s*var\(--muted\)/);
  const scripts = ['main.mjs', 'plan.mjs', 'view3d.mjs', 'panels.mjs'].map((f) =>
    readFileSync(new URL(`../../src/oh_my_slam/service/ui/js/${f}`, import.meta.url), 'utf8')).join('\n');
  assert.doesNotMatch(scripts, /\.style\.opacity|globalAlpha/);
});

test('unknown, free and occupied grid cells differ pairwise by 3:1', () => {
  const states = [PALETTE.unknown, PALETTE.free, PALETTE.occupied];
  for (let i = 0; i < 3; i++) for (let j = i + 1; j < 3; j++) atLeast(states[i], states[j], 3, `grid states ${i}, ${j}`);
});

test('from 1280 px a view and its detail panel stand together; below, the panel is stacked under', () => {
  assert.match(rule('.main'), /grid-template-columns:\s*minmax\(0, 1fr\) \d+px/);
  const narrow = css.match(/@media \(max-width: (\d+)px\) \{ \.main \{ grid-template-columns: minmax\(0, 1fr\); \} \}/);
  assert.ok(narrow, 'no single-column rule');
  assert.equal(Number(narrow[1]), 1279);
  const page = readFileSync(new URL('../../src/oh_my_slam/service/ui/index.html', import.meta.url), 'utf8');
  assert.ok(page.indexOf('id="view"') < page.indexOf('id="side"'), 'the detail panel follows the view');
});
