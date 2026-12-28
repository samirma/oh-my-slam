// The switch of the last cameras (ui.md §14), one for both views: a check box in each, and beside it
// the line that counts them and opens their panel, or says why there is none.

import { button, fill, h } from './dom.mjs';
import { say } from './compose.mjs';
import { LAST, lastLine } from './last_camera.mjs';

export class LastSwitch {
  constructor(app, view) {
    this.app = app;
    this.input = h('input', { type: 'checkbox', 'data-key': `${view}-last`, onchange: (e) => app.switchLast(e.target.checked) });
    this.open = button('', () => app.openLast(), { 'data-key': `${view}-last-open` });
    this.why = h('span', { class: 'muted' });
    this.root = h('span', { class: 'last-switch', role: 'group', 'aria-label': say(app.texts, 'last_title') },
      h('label', {}, this.input, ` ${say(app.texts, 'last_switch')}`), this.open, this.why);
  }

  update() {
    const { app } = this;
    const { lastCameras: marks, last, lastServed: served, state: { map, select } } = app;
    this.input.checked = last.on;
    this.input.disabled = !served;
    const line = !served ? say(app.texts, 'off_group', { group: 'O3 or O3-jobs' }) : !last.on || !map ? ''
      : app.uncommitted ? say(app.texts, 'last_none_yet') : lastLine(app.texts, last, marks);
    const any = marks.length > 0;
    this.open.hidden = !any;
    this.open.setAttribute('aria-pressed', String(Boolean(select) && select.kind === LAST));
    this.why.hidden = any;
    for (const [el, text] of [[this.open, any ? line : ''], [this.why, any ? '' : line]]) if (el.textContent !== text) fill(el, text);
  }
}
