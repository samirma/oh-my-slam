// The form that makes a map or adds images to one (ui.md §12): what it shares with the one that
// locates an image is in image_form.mjs. Its content outlives the dialog, so an update refused or
// rejected is corrected and sent again.

import * as fmt from './format.mjs';
import { append, button, fill, h } from './dom.mjs';
import { redraw } from './dialogs.mjs';
import { byFileName } from './images.mjs';
import { ImageForm, megabytes } from './image_form.mjs';
import { activeJobs, checkSummary, multipart, nameProblem, parseLabels, runLine, say, splitParts, updateRequest, writeOff } from './compose.mjs';
import { words } from './fields.mjs';

export class UpdateForm extends ImageForm {
  constructor(app) {
    super(app);
    this.isNew = true;
  }

  // -- content -----------------------------------------------------------------------------------

  clear() {
    super.clear();
    Object.assign(this.text, { name: '', labels: '' });
    this.reversed = false;
    this.last = null; // what the footer tells: 'check' or 'run', the later of the two
    this.check = null; // the last check: {edits, dry} or {edits, error}
  }

  // Request order is meaning (api.md §3): the natural order of the file names, or its reverse.
  sort() {
    this.items.sort((a, b) => byFileName(a.file.name, b.file.name) * (this.reversed ? -1 : 1));
    this.changedContent();
  }

  // The images', the map's name and the labels.
  gather() {
    const g = super.gather();
    const labels = parseLabels(this.text.labels);
    const bad = this.isNew ? nameProblem(this.text.name, this.takenMaps()) : null;
    return { ...g, labels: labels.labels, target: this.isNew ? this.text.name : this.map,
      problems: [bad ? this.t(bad, { name: this.text.name }) : null, ...g.problems, labels.problem ? this.t(labels.problem) : null].filter(Boolean) };
  }

  // The names a new map cannot take: the maps there are and those an active job makes.
  takenMaps() {
    return [...new Set([...(this.app.maps || []).map((m) => m.name), ...activeJobs(this.app.activeBody).map((j) => j.map)])];
  }

  // -- sending -----------------------------------------------------------------------------------

  // The requests of what `gather` gave, in order: {items, body()}; the upright copies are made
  // first, since the split goes by the sizes sent.
  async parts(g, signal) {
    const blobs = [];
    const items = this.items;
    for (const [k, item] of items.entries()) {
      if (g.turned[k] && !item.turned) this.tell(this.t('step_turning', { n: k + 1, of: items.length }));
      blobs.push(await this.blobOf(item, g.turned[k]));
      if (signal.aborted) throw Object.assign(new Error('stopped'), { name: 'AbortError' });
    }
    return splitParts(blobs.map((b) => b.size)).map((index) => ({
      items: index.map((k) => items[k]),
      body: async () => multipart(updateRequest(index.map((k) => g.frames[k]), g), index.map((k) => blobs[k])),
    }));
  }

  // Check first (api.md §4, dry run): the first request only, since a later one is judged against
  // the map the first would make.
  async runCheck() {
    if (this.busy || this.reason('check')) return;
    const g = this.gather();
    const edits = this.edits;
    this.busy = new AbortController();
    this.check = null;
    this.last = 'check';
    const { signal } = this.busy;
    try {
      const parts = await this.parts(g, signal);
      this.tell(this.t('step_sending', { percent: 0 }));
      const dry = await this.app.sendCheck(g.target, await parts[0].body(), { signal, onProgress: (sent, total) => {
        const percent = total ? Math.floor((sent / total) * 10) * 10 : 0;
        const step = percent < 100 ? this.t('step_sending', { percent }) : this.t('step_checking');
        if (step !== this.step) this.tell(step);
      } });
      this.check = { edits, dry, isNew: this.isNew, priors: g.posed, of: parts.length, count: parts[0].items.length };
    } catch (exc) {
      this.check = exc && exc.name === 'AbortError' ? null : { edits, error: exc };
    }
    this.busy = null;
    this.tell('');
    this.reveal(this.el.result);
  }

  // Send the update: the page follows it (main.mjs App.startRun), and the images of each part
  // leave the form once its job has committed.
  async submit() {
    if (this.busy || this.reason('update')) return;
    const g = this.gather();
    this.busy = new AbortController();
    try {
      const parts = await this.parts(g, this.busy.signal);
      this.busy = null;
      this.step = '';
      this.last = 'run';
      this.check = null; // the job's own result replaces the prediction, which could contradict it
      this.app.startRun({ map: g.target, isNew: this.isNew, parts, priors: g.posed, committed: (part) => this.sentPart(g.target, part) });
    } catch (exc) {
      this.last = 'check';
      this.check = exc && exc.name === 'AbortError' ? null : { edits: this.edits, error: exc };
      this.busy = null;
      this.tell('');
      this.reveal(this.el.result);
    }
  }

  // A part's job has committed: its images are in the map, the others are to be added to it.
  sentPart(map, part) {
    if (this.items.every((i) => part.items.includes(i))) {
      this.clear();
      return;
    }
    this.isNew = false;
    this.map = map;
    this.remove(part.items);
  }

  // Why `write` ('check' or 'update') cannot be sent now, or null.
  reason(write, g = this.gather()) {
    const { app } = this;
    const off = writeOff(write, app);
    if (off) return this.t(off.key, off.vars);
    if (this.busy) return this.step || this.t('off_busy');
    if (app.run && app.run.active) return this.t('off_run');
    const why = this.contentReason(g);
    if (why || (write === 'check' && app.activeBody)) return why;
    return this.jobsReason(g.target);
  }

  // -- the dialog --------------------------------------------------------------------------------

  open(isNew, map = null) {
    if (isNew !== this.isNew) this.edited();
    this.isNew = isNew;
    this.setMap(map);
    this.told = null; // the failure the body has shown
    return this.openModal();
  }

  held() {
    return super.held() || Boolean(this.app.run && this.app.run.phase === 'sending');
  }

  // The fields once; `refresh` draws what depends on them.
  build() {
    const t = (k, v) => this.t(k, v);
    const part = (props = {}) => h('div', props);
    this.el = { outcome: part(), status: part({ class: 'dialog-status', id: 'form-status', role: 'status', 'aria-live': 'polite' }), name: part(), note: part(), list: part({ class: 'images' }), cameras: part(), priors: part({ role: 'status' }), jobs: part(), problems: part(), result: part(), actions: part({ class: 'dialog-actions' }) };
    this.nameField = this.field('name', { autocapitalize: 'off', maxlength: '64' });
    const order = h('select', { 'data-key': 'form-order', onchange: (e) => { this.reversed = e.target.value === 'reversed'; this.sort(); } },
      h('option', { value: 'natural' }, t('order_natural')), h('option', { value: 'reversed' }, t('order_reversed')));
    order.value = this.reversed ? 'reversed' : 'natural';
    this.checkButton = button(t('check_go'), () => this.runCheck(), { 'data-key': 'form-check', 'aria-describedby': 'form-status' });
    this.sendButton = button('', () => this.submit(), { 'data-key': 'form-send', class: 'primary', 'aria-describedby': 'form-status' });
    this.stopButton = button(t('stop'), () => { if (this.busy) this.busy.abort(); else if (this.app.run) this.app.run.stop(); }, { 'data-key': 'form-stop' });
    this.clearButton = button(t('clear'), () => { this.clear(); this.build(); this.refresh(); }, { 'data-key': 'form-clear' });
    this.closeButton = button(t('close_form'), () => this.modal.close(), { 'data-key': 'form-close' });
    append(this.el.actions, [this.checkButton, this.sendButton, this.stopButton, this.clearButton, this.closeButton]);
    this.bar = h('progress', { max: '1', 'aria-label': t('progress_label') });
    fill(this.modal.foot, this.el.status, this.bar, this.el.actions);
    fill(this.modal.body, this.el.outcome,
      this.isNew ? h('section', {}, h('label', {}, t('name_label'), ' ', this.nameField), h('p', { class: 'muted' }, t('name_help')), this.el.name) : null,
      h('section', {}, h('h3', {}, t('images_title')), h('label', { class: 'drop' }, t('images_label'), ' ', this.imagePicker({ multiple: true })),
        h('label', {}, t('order_label'), ' ', order), h('p', { class: 'muted' }, t('order_help')), this.el.note, this.el.result, this.el.list),
      h('section', {}, h('h3', {}, t('camera_title')), h('p', { class: 'muted' }, t('camera_help')), this.el.cameras,
        this.heightPart(t('height_title'), t('height_help'))),
      h('section', {}, h('h3', {}, t('priors_title')), h('p', {}, t('priors_turning')), h('p', { class: 'muted' }, t('priors_help')),
        this.priorsPicker(), this.el.priors),
      h('section', {}, h('label', {}, t('labels_label'), this.field('labels', { rows: '2' })), h('p', { class: 'muted' }, t('labels_help'))),
      this.el.jobs, this.el.problems);
  }

  refresh() {
    if (!this.modal) return;
    const { app, el } = this;
    const g = this.gather();
    const run = app.run && app.run.map === g.target ? app.run : null;
    const sending = Boolean(app.run && app.run.phase === 'sending');
    fill(this.modal.title, this.isNew ? this.t('title_new') : this.t('title_add', { map: this.map }));
    const told = run && run.phase !== 'done' ? runLine(app.texts, run, app.maps, run.priors) : null;
    redraw(el.outcome, told, () => (told ? [h('p', { class: told.tone === 'bad' ? 'error' : '' }, told.text), adviceList(app.texts, told.advice)] : []));
    this.bar.hidden = !sending;
    this.bar.value = sending ? app.run.sent : 0;
    const nameBad = this.isNew && this.text.name !== '' ? nameProblem(this.text.name, this.takenMaps()) : null;
    const there = nameBad ? this.sameMap() : null;
    redraw(el.name, [nameBad, nameBad ? this.text.name : '', there], () => (nameBad ? [h('p', { class: 'error' }, this.t(nameBad, { name: this.text.name })),
      there ? button(this.t('name_add_instead', { name: there }), () => this.addInstead(there), { 'data-key': 'form-add-instead' }) : null] : []));
    this.nameField.setAttribute('aria-invalid', String(Boolean(nameBad)));
    this.refreshImages(g);
    this.refreshCameras(el.cameras, g);
    this.refreshPriors(el.priors, g, this.t('priors_some'));
    this.refreshJobs(el.jobs, g.target);
    const update = this.reason('update', g), check = this.reason('check', g);
    this.refreshProblems(el.problems, g);
    this.refreshCheck();
    this.refreshStatus(told, update, check);
    const failure = told && told.tone === 'bad' ? told.text : null;
    if (failure && failure !== this.told) this.reveal(el.outcome);
    this.told = failure;
    fill(this.sendButton, this.t(this.isNew ? 'send_new' : 'send_add'));
    this.sendButton.disabled = update !== null;
    this.checkButton.disabled = check !== null;
    this.stopButton.hidden = !this.busy && !sending;
    this.clearButton.disabled = Boolean(this.busy) || sending;
    this.closeButton.disabled = Boolean(this.busy) || sending;
  }

  // The footer's lines, in sight beside the buttons whatever is scrolled: what goes on or came of
  // the last action, then why a button is disabled.
  refreshStatus(told, update, check) {
    const c = this.check;
    let now = null;
    if (this.busy) now = { tone: 'info', text: this.step || this.t('off_busy') };
    else if (this.last === 'run' && told) now = told;
    else if (this.last === 'check' && c && c.error) now = { tone: 'bad', text: `${c.error.code ?? 'error'}: ${c.error.message}` };
    else if (this.last === 'check' && c && !this.current()) now = { tone: 'info', text: this.t('check_stale') };
    else if (this.last === 'check' && c) {
      const s = checkSummary(this.app.texts, c.dry, c);
      now = { tone: !s.accepted ? 'bad' : !s.uncertain && s.rows.every((r) => r.status === 'registered') ? 'good' : 'warn', text: s.lines[0], warn: s.uncertain };
    }
    const running = this.busy || (this.app.run && this.app.run.phase === 'sending');
    const why = running ? [] : [...new Set([update, check && check !== update ? `${this.t('check_go')}: ${check}` : null])].filter(Boolean);
    redraw(this.el.status, [now && [now.tone, now.text, now.warn], why], () => [now ? h('p', { class: now.tone }, now.text) : null, now && now.warn ? h('p', { class: 'warn' }, now.warn) : null, why.map((x) => h('p', { class: 'muted' }, x))]);
  }

  // The map that has the name typed, or one that differs only by case (`nameProblem`); null when
  // there is none, or a job is still making it.
  sameMap() {
    const name = this.text.name;
    const names = (this.app.maps || []).map((m) => m.name).filter((n) => this.app.latestOf(n));
    return names.find((n) => n === name) ?? names.find((n) => n.toLowerCase() === name.toLowerCase()) ?? null;
  }

  // A new map's name is one there is: the same content, added to that map.
  addInstead(name) {
    this.app.selectMap(name);
    this.modal.close();
    this.app.openForm(false);
  }

  refreshImages(g) {
    const { app, el } = this;
    const bytes = this.items.reduce((n, i) => n + (i.turned && this.upright ? i.turned : i.file).size, 0);
    const parts = splitParts(this.items.map((i) => i.file.size)).length;
    const busy = Boolean(this.busy) || Boolean(app.run && app.run.active);
    redraw(el.note, [this.items.length, bytes, parts, g.turned, this.upright, this.refused, busy], () => [
      this.refusedNote(),
      this.items.length ? h('p', {}, this.t('images_count', { count: this.items.length, size: megabytes(bytes) }), ' ',
        button(this.t('images_clear'), () => this.remove(this.items), { 'data-key': 'form-images-clear', disabled: busy })) : h('p', { class: 'empty' }, this.t('images_none')),
      parts > 1 ? h('p', { class: 'warn' }, this.t('images_parts', { parts })) : null,
      this.uprightNote(g)]);
    const status = this.current() && this.check.dry ? new Map(checkSummary(app.texts, this.check.dry, this.check).rows.map((r) => [r.name, r])) : new Map();
    // a name being typed redraws nothing: its field has it already
    redraw(el.list, [this.items.map((i, k) => [i.url, g.given[k]]), g.turned, g.prior.map((p) => p && p.trust), [...status.values()], busy], () => (this.items.length
      ? h('ol', {}, this.items.map((item, k) => this.imageRow(item, k, g, busy, status.get(g.names[k])))) : []));
  }

  // Whether the last check speaks of the content as it is.
  current() {
    return Boolean(this.check) && this.check.edits === this.edits;
  }

  refreshCheck() {
    const { texts } = this.app;
    const c = this.check;
    redraw(this.el.result, c ? [c.edits, this.current(), c.error ? c.error.message : null] : null, () => {
      if (!c) return [];
      if (c.error) return h('p', { class: 'error' }, `${c.error.code ?? 'error'}: ${c.error.message}`);
      if (!this.current()) return h('p', { class: 'muted' }, this.t('check_stale'));
      const s = checkSummary(texts, c.dry, c);
      const p = c.dry.predicted_s || {};
      return [h('h3', {}, this.t('check_title')), s.lines.map((l) => h('p', { class: s.accepted ? '' : 'warn' }, l)), s.uncertain ? h('p', { class: 'warn' }, s.uncertain) : null, adviceList(texts, s.advice),
        c.of > 1 ? h('p', { class: 'warn' }, this.t('check_first_part', { count: c.count })) : null,
        h('p', { class: 'muted' }, this.t('check_note', { seconds: fmt.seconds((p.registration ?? 0) + (p.fusion ?? 0)), source: c.dry.scale_source ?? '—', sigma: fmt.percent(c.dry.scale_sigma_rel) }))];
    });
  }
}

export function adviceList(texts, keys) {
  return keys.length ? h('div', { class: 'advice' }, h('p', {}, say(texts, 'advice_title')), h('ul', {}, keys.map((k) => h('li', {}, words(texts, 'advice', k))))) : null;
}
