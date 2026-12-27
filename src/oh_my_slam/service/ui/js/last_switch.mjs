// The switch of the last camera (ui.md §14), one for both views: a check box in each, and beside it
// the line that names the camera and opens its panel, or says why there is none.

import { button, fill, h } from './dom.mjs';
import { say } from './compose.mjs';
import { LAST, lastLine } from './last_camera.mjs';

export class LastSwitch {
  constructor(app, view) {
    this.app = app;
    this.input = h('input', { type: 'checkbox', 'data-key': `${view}-last`, onchange: (e) => app.switchLast(e.target.checked) });
    this.open = button('', () => app.select(LAST, LAST), { 'data-key': `${view}-last-open` });
    this.why = h('span', { class: 'muted' });
    this.root = h('span', { class: 'last-switch', role: 'group', 'aria-label': say(app.texts, 'last_title') },
      h('label', {}, this.input, ` ${say(app.texts, 'last_switch')}`), this.open, this.why);
  }

  update() {
    const { app } = this;
    const { lastCamera: mark, last, lastServed: served, state: { map, select } } = app;
    this.input.checked = last.on;
    this.input.disabled = !served;
    const line = !served ? say(app.texts, 'off_group', { group: 'O3 or O3-jobs' }) : !last.on || !map ? ''
      : app.uncommitted ? say(app.texts, 'last_none_yet') : lastLine(app.texts, last, mark);
    this.open.hidden = !mark;
    this.open.setAttribute('aria-pressed', String(Boolean(select) && select.kind === LAST));
    this.why.hidden = Boolean(mark);
    for (const [el, text] of [[this.open, mark ? line : ''], [this.why, mark ? '' : line]]) if (el.textContent !== text) fill(el, text);
  }
}
