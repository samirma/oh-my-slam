// What the update form (ui.md §12) and the form that locates an image (§13) share: a dialog whose
// content outlives it, with images, their names, their orientation, one camera a size, a camera
// height and priors. What it computes is in images.mjs and compose.mjs.

import * as fmt from './format.mjs';
import { button, h, keptDetails } from './dom.mjs';
import { Modal, jobList, redraw } from './dialogs.mjs';
import { cameraGroups, focalFrom35, fovFromFocal, imageInfo, knownCameras, proposeCamera, sizeSent } from './images.mjs';
import { activeJobs, chooseCameras, frameNames, parseHeight, parsePriors, say } from './compose.mjs';
import { words } from './fields.mjs';

const HEAD_BYTES = 256 * 1024; // enough for the headers of nearly every image

export class ImageForm {
  constructor(app) {
    this.app = app;
    this.map = null; // the map images are added to or located in
    this.modal = null;
    this.busy = null; // an AbortController while a request runs, or images are prepared
    this.step = '';
    this.clear();
  }

  // -- content -----------------------------------------------------------------------------------

  clear() {
    for (const i of this.items || []) URL.revokeObjectURL(i.url);
    this.items = []; // {file, info, url, name: the one typed, turned: the upright copy once made}
    this.refused = []; // files that could not be added, with why
    this.upright = true;
    this.choices = new Map(); // camera group key -> choice (images.mjs proposeCamera)
    this.priors = null; // {file, priors, problems}
    this.text = { height: '', sigma: '' };
    this.edited();
  }

  // The content changed: what was agreed to or checked no longer speaks of it.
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
        this.items.push({ file, info, url: URL.createObjectURL(file), name: null, turned: null });
      } catch (exc) {
        this.refused.push(`${file.name}: ${exc.message}`);
      }
    }
    this.sort();
  }

  sort() {
    this.changedContent();
  }

  changedContent() {
    this.edited();
    this.refresh();
  }

  remove(items) {
    for (const i of items) URL.revokeObjectURL(i.url);
    this.items = this.items.filter((i) => !items.includes(i));
    this.changedContent();
  }

  // The images as they are sent (blobOf), in order: the upright copies are made first, since the
  // request limit is judged on the sizes sent.
  async blobs(g, signal) {
    const out = [];
    const { items } = this;
    for (const [k, item] of items.entries()) {
      if (g.turned[k] && !item.turned) this.tell(this.t('step_turning', { n: k + 1, of: items.length }));
      out.push(await this.blobOf(item, g.turned[k]));
      if (signal.aborted) throw Object.assign(new Error('stopped'), { name: 'AbortError' });
    }
    return out;
  }

  // The images as they would be sent, and what keeps them from being sent: {frames, items, groups,
  // cameras, height, sigma, problems (texts), ...}.
  gather() {
    const problems = [];
    const given = frameNames(this.items.map((i) => i.file.name));
    const names = this.items.map((i, k) => (i.name === null ? given[k] : i.name.trim()));
    const prior = given.map((n) => (this.priors ? this.priors.priors.get(n) ?? null : null));
    // a pose of the priors file is that of the pixels as stored: such an image is never turned
    const turned = this.items.map((i, k) => this.upright && !(prior[k] && prior[k].T_map_cam) && i.info.orientation !== 1);
    const sizes = this.items.map((i, k) => sizeSent(i.info, turned[k]));
    const groups = cameraGroups(this.items.map((i, k) => ({ width: sizes[k][0], height: sizes[k][1], focal35: i.info.focal35 })));
    const known = this.knownCameras();
    // a choice the operator did not make follows what is known (the map's cameras may load later),
    // and so does one of a camera the map no longer holds (a map made again under the same name)
    const gone = (c) => c.mode === 'known' && Object.keys(known).length > 0 && !(c.known in known);
    for (const g of groups) {
      const c = this.choices.get(g.key);
      if (!c || !c.chosen || gone(c)) this.choices.set(g.key, proposeCamera(g, known));
    }
    const chosen = chooseCameras(groups, this.choices);
    const height = parseHeight(this.text.height, this.text.sigma);
    if (!this.items.length) problems.push(this.t('images_missing'));
    if (names.includes('')) problems.push(this.t('image_name_missing'));
    else if (new Set(names).size < names.length) problems.push(this.t('image_name_repeated'));
    for (const [key, why] of chosen.problems) problems.push(`${key.split('|')[0]}: ${this.t(why)}`);
    if (this.priors) {
      problems.push(...this.priors.problems.slice(0, 5).map((p) => `${this.priors.file}: ${p}`));
      if (!this.priors.problems.length && this.items.length && !prior.some(Boolean)) problems.push(this.t('priors_match_none'));
    }
    if (height.problem) problems.push(this.t(height.problem));
    const idOf = new Map(groups.flatMap((g) => g.members.map((k) => [k, chosen.ids.get(g.key)])));
    return { problems, given, names, posed: prior.some((p) => p && p.T_map_cam), prior, turned, groups, height: height.height, sigma: height.sigma,
      cameras: chosen.cameras, known,
      frames: names.map((name, k) => ({ name, cameraId: idOf.get(k), prior: prior[k] })) };
  }

  // The cameras the map holds.
  knownCameras() {
    const s = this.app.summary;
    return this.map !== null && s && s.map === this.map ? s.cameras || {} : {};
  }

  // The form is opened on another map: the cameras chosen from the map before are not its own.
  setMap(map) {
    if (map === this.map) return;
    this.map = map;
    for (const [key, c] of this.choices) if (c.mode === 'known') this.choices.delete(key);
    this.edited();
  }

  // The image as it is sent: the file's bytes, or an upright copy (kept for the next send).
  async blobOf(item, turned) {
    if (!turned) return item.file;
    item.turned ||= await uprightCopy(item.file, sizeSent(item.info, true));
    return item.turned;
  }

  // Why the request cannot be sent because of what the form holds, or null.
  contentReason(g) {
    if (!g.problems.length) return null;
    return g.problems.length === 1 ? g.problems[0] : this.t('off_problems', { first: g.problems[0], more: g.problems.length - 1 });
  }

  // Why an update of `map` cannot be sent because of the active jobs (ui.md §12), or null.
  jobsReason(map) {
    const { app } = this;
    if (!app.activeBody) return app.jobsError ? `job list: ${app.jobsError.code}: ${app.jobsError.message}` : this.t('off_jobs');
    return !this.agreed && activeJobs(app.activeBody, map).length ? this.t('off_agree') : null;
  }

  // -- the dialog --------------------------------------------------------------------------------

  openModal() {
    this.modal = new Modal('', { onClose: () => { this.modal = null; this.app.closedModal(this); } });
    this.modal.held = () => this.held();
    this.build();
    this.modal.root.ondragover = (e) => e.preventDefault(); // a file dropped anywhere in the dialog
    this.modal.root.ondrop = (e) => { e.preventDefault(); if (!this.busy) this.add([...e.dataTransfer.files]); };
    return this;
  }

  // While it holds, the dialog cannot be closed.
  held() {
    return Boolean(this.busy);
  }

  // Bring a part of the body into sight: what arrives may be scrolled away.
  reveal(el) {
    if (this.modal && el.children.length) el.scrollIntoView({ block: 'start' });
  }

  tell(step) {
    this.step = step;
    this.refresh();
  }

  field(key, props = {}) {
    return h(props.rows ? 'textarea' : 'input', { type: props.rows ? null : 'text', 'data-key': `form-${key}`, autocomplete: 'off', spellcheck: 'false', ...props,
      value: this.text[key], oninput: (e) => { this.text[key] = e.target.value; this.changedContent(); } });
  }

  checkbox(key, label, then, props = {}) {
    return h('label', {}, h('input', { type: 'checkbox', checked: this[key], 'data-key': `form-${key}`, ...props, onchange: (e) => { this[key] = e.target.checked; then(); } }), ` ${label}`);
  }

  imagePicker(props = {}) {
    return h('input', { type: 'file', accept: 'image/jpeg,image/png', 'data-key': 'form-images', ...props, onchange: async (e) => { await this.add([...e.target.files]); e.target.value = ''; } });
  }

  heightPart(title, help) {
    return keptDetails('form-height-part', false, {}, title, h('p', { class: 'muted' }, help),
      h('label', {}, this.t('height_label'), ' ', this.field('height', { inputmode: 'decimal' })), ' ', h('label', {}, this.t('sigma_label'), ' ', this.field('sigma', { inputmode: 'decimal' })));
  }

  priorsPicker() {
    return h('label', {}, this.t('priors_label'), ' ', h('input', { type: 'file', accept: 'application/json,.json', 'data-key': 'form-priors', onchange: async (e) => {
      const [file] = e.target.files;
      if (file) this.priors = { file: file.name, ...parsePriors(await file.text()) };
      e.target.value = '';
      this.changedContent();
    } }));
  }

  // The files refused, and the turning of photos stored on their side.
  refusedNote() {
    return this.refused.length ? h('div', { class: 'error' }, this.t('images_refused'), h('ul', {}, this.refused.map((r) => h('li', {}, r)))) : null;
  }

  uprightNote(g) {
    const count = this.items.filter((i) => i.info.orientation !== 1).length;
    return count ? h('p', {}, this.checkbox('upright', this.t('images_upright', { count }), () => this.changedContent()), ' ', this.t('images_upright_help', { count: g.turned.filter(Boolean).length })) : null;
  }

  // One image of the list, its name in a field; `status` what a check said of it.
  imageRow(item, k, g, busy, status = null) {
    return h('li', { class: status && status.status !== 'registered' ? 'flag' : '' },
      h('img', { src: item.url, alt: '', loading: 'lazy', decoding: 'async', width: '72', height: '54' }),
      h('span', { class: 'about' },
        h('input', { type: 'text', value: item.name ?? g.names[k], 'data-key': `form-name-${k}`, 'aria-label': this.t('image_name_label', { file: item.file.name }), autocomplete: 'off', spellcheck: 'false', disabled: busy,
          oninput: (e) => { item.name = e.target.value; this.changedContent(); } }),
        h('span', { class: 'muted' }, `${sizeSent(item.info, g.turned[k]).join(' × ')} px · ${megabytes(item.file.size)}${g.prior[k] ? ` · prior ${g.prior[k].trust}` : ''}`),
        status ? h('span', { class: 'words' }, status.text) : null),
      button(this.t('image_remove'), () => this.remove([item]), { 'data-key': `form-remove-${k}`, 'aria-label': `${this.t('image_remove')} ${item.file.name}`, disabled: busy }));
  }

  // One camera a group of images: a map's own, the EXIF one, a guessed field of view, or typed.
  refreshCameras(el, g) {
    redraw(el, g.groups.map((x) => [x.key, x.members.length, this.choices.get(x.key).mode, this.choices.get(x.key).known, knownCameras(x, g.known)]), () => g.groups.map((x) => {
      const c = this.choices.get(x.key);
      const known = knownCameras(x, g.known);
      const id = x.key;
      const choose = (values) => { Object.assign(this.choices.get(id), values, { chosen: true }); this.changedContent(); };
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

  // The priors file read; `some` tells that the images it does not name go without.
  refreshPriors(el, g, some = null) {
    const have = g.prior.filter(Boolean).length;
    redraw(el, this.priors ? [this.priors.file, have, g.prior.length] : null, () => (this.priors ? [
      h('p', {}, this.t('priors_read', { file: this.priors.file, have, of: g.prior.length }), ' ', button(this.t('priors_remove'), () => { this.priors = null; this.changedContent(); }, { 'data-key': 'form-priors-remove' })),
      some && have && have < g.prior.length ? h('p', { class: 'warn' }, some) : null] : []));
  }

  // The jobs an update of `map` would share the worker with, the robot's included
  // (high_level_spec.md §8); none listed while `off`.
  refreshJobs(el, map, off = false) {
    const jobs = off ? [] : activeJobs(this.app.activeBody);
    const mine = jobs.filter((j) => j.map === map);
    redraw(el, [jobs.map((j) => [j.job_id, j.state, j.progress]), mine.length, this.agreed], () => (jobs.length ? [
      h('p', { class: 'warn' }, this.t(mine.length ? 'jobs_mine' : 'jobs_other')), jobList(this.app.texts, jobs),
      mine.length ? this.checkbox('agreed', this.t('jobs_agree'), () => this.refresh()) : null] : []));
  }

  refreshProblems(el, g) {
    redraw(el, g.problems, () => (g.problems.length ? h('ul', { class: 'error' }, g.problems.map((p) => h('li', {}, p))) : []));
  }
}

export const megabytes = (n) => `${(n / 1e6).toFixed(1)} MB`;
const fileKey = (f) => `${f.name}|${f.size}|${f.lastModified}`;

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
