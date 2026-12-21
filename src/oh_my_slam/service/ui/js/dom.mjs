import { cellOf, rawText } from './fields.mjs';

// Page elements. Names, labels and messages come from clients: they are inserted as text
// nodes, never as markup (ui.md §10).

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = String(v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'value') el.value = v;
    else if (k === 'checked') el.checked = Boolean(v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  append(el, children);
  return el;
}

export function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function fill(el, ...children) {
  el.replaceChildren();
  return append(el, children);
}

// A table: header row and body rows, each cell a value or an element.
export function table(head, rows, { cls = 'grid', rowProps = () => ({}) } = {}) {
  return h('table', { class: cls },
    h('thead', {}, h('tr', {}, head.map((c) => h('th', { scope: 'col' }, c)))),
    h('tbody', {}, rows.map((r, i) => h('tr', rowProps(r, i), r.cells.map((c) => h('td', {}, c))))));
}

// A key-value list of rows (fields.mjs rows): unknown fields marked as such.
export function fieldList(rows) {
  if (!rows.length) return h('p', { class: 'empty' }, 'No fields.');
  return h('dl', { class: 'fields' }, rows.map((r) => [
    h('dt', { class: r.known ? '' : 'unknown', title: r.known ? null : 'a field this console does not know' }, r.key),
    h('dd', {}, r.text),
  ]));
}

// A <details> whose open state outlives the re-rendering of its panel (keyed by `key`); a
// re-rendered panel would otherwise close it at the next poll.
const opened = new Map();
export function keptDetails(key, defaultOpen, props, summary, ...children) {
  const d = h('details', { ...props, open: opened.has(key) ? opened.get(key) : defaultOpen },
    h('summary', { 'data-key': key }, summary), children);
  d.addEventListener('toggle', () => opened.set(key, d.open));
  return d;
}

// The body a panel was drawn from (ui.md §3 "Raw body"), `schema` included; for a record of a
// list, the record and then the whole body. Written only while open (long base64 arrays
// shortened to their first characters and length).
export function rawBody(body, { key = 'raw', record = undefined, title = 'Raw body' } = {}) {
  const out = h('div', {});
  const write = () => {
    if (out.firstChild) return;
    if (record !== undefined) append(out, [h('p', { class: 'muted' }, 'The record:'), h('pre', {}, rawText(record))]);
    append(out, [record !== undefined ? h('p', { class: 'muted' }, 'The body it was drawn from:') : null, h('pre', {}, rawText(body))]);
  };
  const d = keptDetails(`raw-${key}`, false, { class: 'raw' }, title, out);
  if (d.open) write();
  d.addEventListener('toggle', () => { if (d.open) write(); });
  return d;
}

// A table of records by columns (fields.mjs `columns`): unknown fields in columns of their own,
// removed fields without one.
export function recordTable(records, cols, { rowProps = () => ({}) } = {}) {
  return h('table', { class: 'grid' },
    h('thead', {}, h('tr', {}, cols.map((c) => h('th', { scope: 'col', class: c.unknown ? 'unknown' : null, title: c.unknown ? 'a field this console does not know' : null }, c.head ?? c.key ?? '')))),
    h('tbody', {}, records.map((r, i) => h('tr', rowProps(r, i), cols.map((c) => h('td', {}, cellOf(c, r)))))));
}

export function button(label, onclick, props = {}) {
  return h('button', { type: 'button', onclick, ...props }, label);
}
