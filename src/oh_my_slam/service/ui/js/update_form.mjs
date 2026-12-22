// The form that makes a map or adds images to one (ui.md §12): one dialog whose content outlives
// it, so an update refused or rejected is corrected and sent again. What it computes is in
// images.mjs and compose.mjs.

import * as fmt from './format.mjs';
import { append, button, fill, h, keptDetails } from './dom.mjs';
import { Modal, jobList, redraw } from './dialogs.mjs';
import { byFileName, cameraGroups, focalFrom35, fovFromFocal, imageInfo, knownCameras, proposeCamera, sizeSent } from './images.mjs';
import { activeJobs, checkSummary, chooseCameras, frameNames, multipart, nameProblem, parseHeight, parseLabels, parsePriors, runLine, say, splitParts, updateRequest, writeOff } from './compose.mjs';
import { listOf, words } from './fields.mjs';

const HEAD_BYTES = 256 * 1024; // enough for the headers of nearly every image

export class UpdateForm {
  constructor(app) {
    this.app = app;
    this.isNew = true;
    this.map = null; // the map images are added to
    this.clear();
    this.modal = null;
    this.busy = null; // an AbortController while a check runs, or images are prepared
    this.step = '';
  }

  // -- content -----------------------------------------------------------------------------------

  clear() {
    for (const i of this.items || []) URL.revokeObjectURL(i.url);
    this.items = []; // {file, info, url, turned: the upright copy once made}
    this.refused = []; // files that could not be added, with why
    this.reversed = false;
    this.upright = true;
    this.rename = false;
    this.choices = new Map(); // camera group key -> choice (images.mjs proposeCamera)
    this.priors = null; // {file, priors, problems}
    this.text = { name: '', labels: '', height: '', sigma: '' };
    this.last = null; // what the footer tells: 'check' or 'run', the later of the two
    this.check = null; // the last check: {edits, dry} or {edits, error}
    this.edited();
  }

  // The content changed: a check no longer speaks of it.
  edited() {
    this.edits = (this.edits || 0) + 1;
    this.agreed = false;
  }

  t(key, vars) {
    return say(this.app.texts, key, vars);
  }

  async add(files) {
    const known = new Set(this.items.map((i) => fileKey(i.file)));
    this.refused = [];
    for (const file of files) {
      if (known.has(fileKey(file))) continue;
      known.add(fileKey(file));
      try {
        let info = imageInfo(new Uint8Array(await file.slice(0, HEAD_BYTES).arrayBuffer()));
        if (!info) info = imageInfo(new Uint8Array(await file.arrayBuffer()));
        if (!info) throw new Error('no size in its headers');
        if (info.problem) throw new Error(words(this.app.texts, 'image_problem', info.problem));
        this.items.push({ file, info, url: URL.createObjectURL(file), turned: null });
      } catch (exc) {
        this.refused.push(`${file.name}: ${exc.message}`);
      }
    }
    this.sort();
  }

  // Request order is meaning (api.md §3): the natural order of the file names, or its reverse.
  sort() {
    this.items.sort((a, b) => byFileName(a.file.name, b.file.name) * (this.reversed ? -1 : 1));
    this.edited();
    this.refresh();
  }

  remove(items) {
    for (const i of items) URL.revokeObjectURL(i.url);
    this.items = this.items.filter((i) => !items.includes(i));
    this.edited();
    this.refresh();
  }

  // The names the map holds, from its keyframes read (once per version, ui.md §9).
  taken() {
    const latest = this.isNew ? null : this.app.latestOf(this.map);
    const r = latest ? this.app.want('frames', latest) : null;
    return new Set(r && r.state === 'ok' ? listOf(r.body, 'frames').map((f) => f.name) : []);
  }

  // Everything the request is made of, and what keeps it from being sent: {frames, items, groups,
  // cameras, ids, labels, height, sigma, problems (texts), ...}.
  gather() {
    const { app } = this;
    const problems = [];
    const files = this.items.map((i) => i.file.name);
    const given = frameNames(files);
    const taken = this.taken();
    const clash = given.filter((n) => taken.has(n)).length;
    const names = this.rename ? frameNames(files, taken) : given;
    const prior = given.map((n) => (this.priors ? this.priors.priors.get(n) ?? null : null));
    // a pose of the priors file is that of the pixels as stored: such an image is never turned
    const turned = this.items.map((i, k) => this.upright && !(prior[k] && prior[k].T_map_cam) && i.info.orientation !== 1);
    const sizes = this.items.map((i, k) => sizeSent(i.info, turned[k]));
    const groups = cameraGroups(this.items.map((i, k) => ({ width: sizes[k][0], height: sizes[k][1], focal35: i.info.focal35 })));
    const cameras = this.knownCameras();
    // a choice the operator did not make follows what is known (the map's cameras may load later)
    for (const g of groups) if (!(this.choices.get(g.key) || {}).chosen) this.choices.set(g.key, proposeCamera(g, cameras));
    const chosen = chooseCameras(groups, this.choices);
    const labels = parseLabels(this.text.labels);
    const height = parseHeight(this.text.height, this.text.sigma);
    if (this.isNew) {
      const bad = nameProblem(this.text.name, this.takenMaps());
      if (bad) problems.push(this.t(bad, { name: this.text.name }));
    }
    if (!this.items.length) problems.push(this.t('images_missing'));
    for (const [key, why] of chosen.problems) problems.push(`${key.split('|')[0]}: ${this.t(why)}`);
    if (this.priors) {
      problems.push(...this.priors.problems.slice(0, 5).map((p) => `${this.priors.file}: ${p}`));
      if (!this.priors.problems.length && this.items.length && !prior.some(Boolean)) problems.push(this.t('priors_match_none'));
    }
    if (labels.problem) problems.push(this.t(labels.problem));
    if (height.problem) problems.push(this.t(height.problem));
    const idOf = new Map(groups.flatMap((g) => g.members.map((k) => [k, chosen.ids.get(g.key)])));
    return { problems, names, given, posed: prior.some((p) => p && p.T_map_cam), clash, prior, turned, groups, labels: labels.labels, height: height.height, sigma: height.sigma,
      cameras: chosen.cameras, known: cameras,
      frames: names.map((name, k) => ({ name, cameraId: idOf.get(k), prior: prior[k] })),
      target: this.isNew ? this.text.name : this.map };
  }

  // The names a new map cannot take: the maps there are and those an active job makes.
  takenMaps() {
    return [...new Set([...(this.app.maps || []).map((m) => m.name), ...activeJobs(this.app.activeBody).map((j) => j.map)])];
  }

  knownCameras() {
    const s = this.app.summary;
    return !this.isNew && s && s.map === this.map ? s.cameras || {} : {};
  }

  // -- sending -----------------------------------------------------------------------------------

  // The image as it is sent: the file's bytes, or an upright copy (kept for the next send).
  async blobOf(item, turned) {
    if (!turned) return item.file;
    item.turned ||= await uprightCopy(item.file, sizeSent(item.info, true));
    return item.turned;
  }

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

  // Bring a part of the body into sight: what arrives may be scrolled away.
  reveal(el) {
    if (this.modal && el.children.length) el.scrollIntoView({ block: 'start' });
  }

  tell(step) {
    this.step = step;
    this.refresh();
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
    if (g.problems.length) return g.problems.length === 1 ? g.problems[0] : this.t('off_problems', { first: g.problems[0], more: g.problems.length - 1 });
    if (!app.activeBody) return app.jobsError ? `job list: ${app.jobsError.code}: ${app.jobsError.message}` : this.t('off_jobs');
    if (write === 'update' && !this.agreed && activeJobs(app.activeBody, g.target).length) return this.t('off_agree');
    return null;
  }

  // -- the dialog --------------------------------------------------------------------------------

  open(isNew, map = null) {
    if (isNew !== this.isNew || map !== this.map) {
      this.isNew = isNew;
      this.map = map;
      for (const [key, c] of this.choices) if (c.mode === 'known') this.choices.delete(key); // another map's camera
      this.edited();
    }
    this.modal = new Modal('', { onClose: () => { this.modal = null; this.app.closedModal(this); } });
    this.told = null; // the failure the body has shown
    this.modal.held = () => Boolean(this.busy) || Boolean(this.app.run && this.app.run.phase === 'sending');
    this.build();
    return this;
  }

  // The fields once; `refresh` draws what depends on them.
  build() {
    const t = (k, v) => this.t(k, v);
    const field = (key, props = {}) => h(props.rows ? 'textarea' : 'input', { type: props.rows ? null : 'text', 'data-key': `form-${key}`, autocomplete: 'off', spellcheck: 'false', ...props,
      value: this.text[key], oninput: (e) => { this.text[key] = e.target.value; this.edited(); this.refresh(); } });
    const part = (props = {}) => h('div', props);
    this.el = { outcome: part(), status: part({ class: 'dialog-status', id: 'form-status', role: 'status', 'aria-live': 'polite' }), name: part(), note: part(), list: part({ class: 'images' }), cameras: part(), priors: part({ role: 'status' }), jobs: part(), problems: part(), result: part(), actions: part({ class: 'dialog-actions' }) };
    this.nameField = field('name', { autocapitalize: 'off', maxlength: '64' });
    const pick = h('input', { type: 'file', multiple: true, accept: 'image/jpeg,image/png', 'data-key': 'form-images', onchange: async (e) => { await this.add([...e.target.files]); e.target.value = ''; } });
    const order = h('select', { 'data-key': 'form-order', onchange: (e) => { this.reversed = e.target.value === 'reversed'; this.sort(); } },
      h('option', { value: 'natural' }, t('order_natural')), h('option', { value: 'reversed' }, t('order_reversed')));
    order.value = this.reversed ? 'reversed' : 'natural';
    const priors = h('input', { type: 'file', accept: 'application/json,.json', 'data-key': 'form-priors', onchange: async (e) => {
      const [file] = e.target.files;
      if (file) this.priors = { file: file.name, ...parsePriors(await file.text()) };
      e.target.value = '';
      this.regroup();
    } });
    this.checkButton = button(t('check_go'), () => this.runCheck(), { 'data-key': 'form-check', 'aria-describedby': 'form-status' });
    this.sendButton = button('', () => this.submit(), { 'data-key': 'form-send', class: 'primary', 'aria-describedby': 'form-status' });
    this.stopButton = button(t('stop'), () => { if (this.busy) this.busy.abort(); else if (this.app.run) this.app.run.stop(); }, { 'data-key': 'form-stop' });
    this.clearButton = button(t('clear'), () => { this.clear(); this.build(); this.refresh(); }, { 'data-key': 'form-clear' });
    this.closeButton = button(t('close_form'), () => this.modal.close(), { 'data-key': 'form-close' });
    append(this.el.actions, [this.checkButton, this.sendButton, this.stopButton, this.clearButton, this.closeButton]);
    this.modal.root.ondragover = (e) => e.preventDefault(); // a file dropped anywhere in the dialog
    this.modal.root.ondrop = (e) => { e.preventDefault(); if (!this.busy) this.add([...e.dataTransfer.files]); };
    this.bar = h('progress', { max: '1', 'aria-label': t('progress_label') });
    fill(this.modal.foot, this.el.status, this.bar, this.el.actions);
    fill(this.modal.body, this.el.outcome,
      this.isNew ? h('section', {}, h('label', {}, t('name_label'), ' ', this.nameField), h('p', { class: 'muted' }, t('name_help')), this.el.name) : null,
      h('section', {}, h('h3', {}, t('images_title')), h('label', { class: 'drop' }, t('images_label'), ' ', pick),
        h('label', {}, t('order_label'), ' ', order), h('p', { class: 'muted' }, t('order_help')), this.el.note, this.el.result, this.el.list),
      h('section', {}, h('h3', {}, t('camera_title')), h('p', { class: 'muted' }, t('camera_help')), this.el.cameras,
        keptDetails('form-height-part', false, {}, t('height_title'), h('p', { class: 'muted' }, t('height_help')),
          h('label', {}, t('height_label'), ' ', field('height', { inputmode: 'decimal' })), ' ', h('label', {}, t('sigma_label'), ' ', field('sigma', { inputmode: 'decimal' })))),
      h('section', {}, h('h3', {}, t('priors_title')), h('p', {}, t('priors_turning')), h('p', { class: 'muted' }, t('priors_help')),
        h('label', {}, t('priors_label'), ' ', priors), this.el.priors),
      h('section', {}, h('label', {}, t('labels_label'), field('labels', { rows: '2' })), h('p', { class: 'muted' }, t('labels_help'))),
      this.el.jobs, this.el.problems);
  }

  // The images' cameras are grouped anew (a prior or the turning changes the sizes sent).
  regroup() {
    this.edited();
    this.refresh();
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
    this.refreshCameras(g);
    const have = g.prior.filter(Boolean).length;
    redraw(el.priors, this.priors ? [this.priors.file, have, g.prior.length] : null, () => (this.priors ? [
      h('p', {}, this.t('priors_read', { file: this.priors.file, have, of: g.prior.length }), ' ', button(this.t('priors_remove'), () => { this.priors = null; this.regroup(); }, { 'data-key': 'form-priors-remove' })),
      have && have < g.prior.length ? h('p', { class: 'warn' }, this.t('priors_some')) : null] : []));
    this.refreshJobs(g);
    const update = this.reason('update', g), check = this.reason('check', g);
    redraw(el.problems, g.problems, () => (g.problems.length ? h('ul', { class: 'error' }, g.problems.map((p) => h('li', {}, p))) : []));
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
    const quarter = this.items.filter((i) => i.info.orientation !== 1).length;
    const turnedNow = g.turned.filter(Boolean).length;
    const bytes = this.items.reduce((n, i) => n + (i.turned && this.upright ? i.turned : i.file).size, 0);
    const parts = splitParts(this.items.map((i) => i.file.size)).length;
    const busy = Boolean(this.busy) || Boolean(app.run && app.run.active);
    redraw(el.note, [this.items.length, bytes, parts, quarter, turnedNow, this.upright, g.clash, this.rename, this.refused, busy], () => [
      this.refused.length ? h('div', { class: 'error' }, this.t('images_refused'), h('ul', {}, this.refused.map((r) => h('li', {}, r)))) : null,
      this.items.length ? h('p', {}, this.t('images_count', { count: this.items.length, size: megabytes(bytes) }), ' ',
        button(this.t('images_clear'), () => this.remove(this.items), { 'data-key': 'form-images-clear', disabled: busy })) : h('p', { class: 'empty' }, this.t('images_none')),
      parts > 1 ? h('p', { class: 'warn' }, this.t('images_parts', { parts })) : null,
      quarter ? h('p', {}, this.checkbox('upright', this.t('images_upright', { count: quarter }), () => this.regroup()), ' ', this.t('images_upright_help', { count: turnedNow })) : null,
      g.clash ? h('p', { class: 'warn' }, this.t('names_clash', { count: g.clash }), ' ', this.checkbox('rename', this.t('names_rename'), () => this.regroup())) : null]);
    const status = this.current() && this.check.dry ? new Map(checkSummary(app.texts, this.check.dry, this.check).rows.map((r) => [r.name, r])) : new Map();
    redraw(el.list, [g.names, this.items.map((i) => i.url), g.groups.map((x) => x.key), [...status.values()], busy], () => (this.items.length ? h('ol', {}, this.items.map((item, k) => {
      const s = status.get(g.names[k]);
      return h('li', { class: s && s.status !== 'registered' ? 'flag' : '' },
        h('img', { src: item.url, alt: '', loading: 'lazy', decoding: 'async', width: '72', height: '54' }),
        h('span', { class: 'about' }, h('span', {}, g.names[k]), h('span', { class: 'muted' }, `${sizeSent(item.info, g.turned[k]).join(' × ')} px · ${megabytes(item.file.size)}${g.prior[k] ? ` · prior ${g.prior[k].trust}` : ''}`),
          s ? h('span', { class: 'words' }, s.text) : null),
        button(this.t('image_remove'), () => this.remove([item]), { 'data-key': `form-remove-${k}`, 'aria-label': `${this.t('image_remove')} ${g.names[k]}`, disabled: busy }));
    })) : []));
  }

  checkbox(key, label, then) {
    return h('label', {}, h('input', { type: 'checkbox', checked: this[key], 'data-key': `form-${key}`, onchange: (e) => { this[key] = e.target.checked; then(); } }), ` ${label}`);
  }

  // One camera a group of images: a map's own, the EXIF one, a guessed field of view, or typed.
  refreshCameras(g) {
    redraw(this.el.cameras, g.groups.map((x) => [x.key, x.members.length, this.choices.get(x.key).mode, this.choices.get(x.key).known, knownCameras(x, g.known)]), () => g.groups.map((x) => {
      const c = this.choices.get(x.key);
      const known = knownCameras(x, g.known);
      const id = x.key;
      const choose = (values) => { Object.assign(this.choices.get(id), values, { chosen: true }); this.edited(); this.refresh(); };
      const set = (k) => (e) => choose({ [k]: e.target.value });
      const input = (k, label) => h('label', {}, label, ' ', h('input', { type: 'text', inputmode: 'decimal', autocomplete: 'off', value: c[k], 'data-key': `form-cam-${k}-${id}`, oninput: set(k) }));
      const describe = (k) => { const m = g.known[k]; return this.t('camera_known', { id: k, fx: m.fx.toFixed(1), fov: fmt.degrees(fovFromFocal(m.fx, m.width)) }); };
      const select = h('select', { 'data-key': `form-cam-${id}`, onchange: (e) => {
        const [mode, ...rest] = e.target.value.split(':');
        choose(mode === 'known' ? { mode, known: rest.join(':') } : { mode });
      } }, known.map((k) => h('option', { value: `known:${k}` }, describe(k))),
      x.focal35 ? h('option', { value: 'exif' }, this.t('camera_exif', { f35: x.focal35, fx: focalFrom35(x.focal35, x.width, x.height).toFixed(1) })) : null,
      h('option', { value: 'fov' }, this.t('camera_fov_option')), h('option', { value: 'manual' }, this.t('camera_manual')));
      select.value = c.mode === 'known' ? `known:${c.known}` : c.mode;
      return h('fieldset', {}, h('legend', {}, this.t('camera_group', { count: x.members.length, size: `${x.width} × ${x.height}` })),
        h('label', {}, this.t('camera_label'), ' ', select),
        c.mode === 'fov' ? h('p', { class: 'warn' }, input('fov', this.t('camera_fov_label')), ' ', this.t('camera_guess')) : null,
        c.mode === 'manual' ? h('p', { class: 'numbers' }, input('fx', 'fx (px)'), input('fy', 'fy (px)'), input('cx', 'cx (px)'), input('cy', 'cy (px)'), input('distortion', this.t('camera_distortion_label'))) : null);
    }));
  }

  // The jobs this update would share the worker with, the robot's included (high_level_spec.md §8).
  refreshJobs(g) {
    const jobs = activeJobs(this.app.activeBody);
    const mine = jobs.filter((j) => j.map === g.target);
    redraw(this.el.jobs, [jobs.map((j) => [j.job_id, j.state, j.progress]), mine.length, this.agreed], () => (jobs.length ? [
      h('p', { class: 'warn' }, this.t(mine.length ? 'jobs_mine' : 'jobs_other')), jobList(this.app.texts, jobs),
      mine.length ? this.checkbox('agreed', this.t('jobs_agree'), () => this.refresh()) : null] : []));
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

const fileKey = (f) => `${f.name}|${f.size}|${f.lastModified}`;
const megabytes = (n) => `${(n / 1e6).toFixed(1)} MB`;

// The image drawn as its EXIF orientation says, as a JPEG: the service takes the pixels as they
// are stored, where a phone's portrait photo lies on its side.
async function uprightCopy(file, [width, height]) {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const canvas = h('canvas', { width, height });
  if (bitmap.width === width && bitmap.height === height) canvas.getContext('2d').drawImage(bitmap, 0, 0);
  const right = bitmap.width === width;
  bitmap.close();
  const blob = right ? await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.95)) : null;
  if (!blob) throw new Error(`${file.name}: the browser could not turn it upright; untick "turn upright" to send it as stored`);
  return blob;
}
