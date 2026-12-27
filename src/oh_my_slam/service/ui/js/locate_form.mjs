// The form that locates one image in the chosen map (ui.md §13), made of the update form's images,
// cameras, height and priors (image_form.mjs). Its one option also sends the image as an update.

import { append, button, fill, h } from './dom.mjs';
import { redraw } from './dialogs.mjs';
import { ImageForm } from './image_form.mjs';
import { locateRequest, multipart, writeOff } from './compose.mjs';
import { LocatedImage } from './located.mjs';

export class LocateForm extends ImageForm {
  clear() {
    super.clear();
    this.adding = false; // "Add this image to the map": the request's update_map
    this.error = null; // the last request's failure, in words
  }

  // One image: another takes its place (one that is refused does not).
  async add(files) {
    await super.add(files.slice(0, 1));
    if (this.items.length > 1) this.remove(this.items.slice(0, -1));
    if (files.length < 2) return;
    this.refused.push(this.t('locate_one_image'));
    this.refresh();
  }

  edited() {
    super.edited();
    this.error = null;
  }

  // The version it is located in: the one shown, or the latest when the image is also added.
  version() {
    return this.adding ? this.app.latestOf(this.map) : this.app.state.shown;
  }

  // Why it cannot be sent now, or null.
  reason(g = this.gather()) {
    const { app } = this;
    const off = writeOff('locate', app) || (this.adding ? writeOff('update', app) : null);
    if (off) return this.t(off.key, off.vars);
    if (this.busy) return this.step || this.t('off_busy');
    if (app.run && app.run.active) return this.t('off_run');
    if (!this.version()) return this.t('off_no_map');
    return this.contentReason(g) ?? (this.adding ? this.jobsReason(this.map) : null);
  }

  // Send it, once: the page shows the answer (main.mjs App.showLocated). After a failure nothing
  // new is drawn and the form keeps its content.
  async submit() {
    if (this.busy || this.reason()) return;
    const g = this.gather();
    const { app, map, adding, edits } = this;
    const [item] = this.items;
    const [frame] = g.frames;
    const request = locateRequest(frame, { ...g, update: adding, version: this.version() });
    this.busy = new AbortController();
    this.error = null;
    let sent = false; // the whole request left the page: it may have been received
    try {
      if (g.turned[0] && !item.turned) this.tell(this.t('step_turning', { n: 1, of: 1 }));
      const blob = await this.blobOf(item, g.turned[0]);
      const { signal } = this.busy;
      if (signal.aborted) throw Object.assign(new Error('stopped'), { name: 'AbortError' });
      this.tell(this.t('step_sending', { percent: 0 }));
      const body = await app.sendLocate(map, multipart(request, [blob]), { signal, onProgress: (n, total) => {
        const percent = total ? Math.floor((n / total) * 10) * 10 : 0;
        sent = percent >= 100;
        const step = sent ? this.t('step_locating') : this.t('step_sending', { percent });
        if (step !== this.step) this.tell(step);
      } });
      this.busy = null;
      this.step = '';
      const camera = g.cameras[frame.cameraId] ?? g.known[frame.cameraId];
      app.showLocated(new LocatedImage({ map, name: frame.name, camera, body, added: () => this.committed(edits) }));
      if (this.done === this.edits) this.committed(edits); // by an earlier job, meanwhile
      if (this.modal) this.modal.close();
    } catch (exc) {
      this.busy = null;
      this.error = this.failure(exc, sent);
      this.tell('');
    }
  }

  // A failure in words. One that left the page without an answer may have started a job.
  failure(exc, sent) {
    const stopped = Boolean(exc) && exc.name === 'AbortError';
    if (stopped && !(sent && this.adding)) return null;
    if (stopped || exc.code === 'unreachable') return this.t(this.adding ? 'locate_unanswered_update' : 'locate_unanswered', { error: exc.message });
    return this.t('locate_refused', { error: `${exc.code ?? 'error'}: ${exc.message}` });
  }

  // A job has committed the content sent as `edits`: the form is emptied, unless the operator
  // has changed it since; one being sent again is once that is answered.
  committed(edits) {
    this.done = edits;
    if (this.edits !== edits || this.busy) return;
    this.clear();
    if (!this.modal) return;
    this.build();
    this.refresh();
  }

  // -- the dialog --------------------------------------------------------------------------------

  open(map) {
    this.setMap(map);
    return this.openModal();
  }

  // The fields once; `refresh` draws what depends on them.
  build() {
    const t = (k, v) => this.t(k, v);
    const part = (props = {}) => h('div', props);
    this.el = { status: part({ class: 'dialog-status', id: 'form-status', role: 'status', 'aria-live': 'polite' }), note: part(), list: part({ class: 'images' }), cameras: part(), priors: part({ role: 'status' }), option: part(), jobs: part(), problems: part(), actions: part({ class: 'dialog-actions' }) };
    this.sendButton = button(t('locate_go'), () => this.submit(), { 'data-key': 'form-send', class: 'primary', 'aria-describedby': 'form-status' });
    this.stopButton = button(t('stop'), () => { if (this.busy) this.busy.abort(); }, { 'data-key': 'form-stop' });
    this.clearButton = button(t('clear'), () => { this.clear(); this.build(); this.refresh(); }, { 'data-key': 'form-clear' });
    this.closeButton = button(t('close_form'), () => this.modal.close(), { 'data-key': 'form-close' });
    append(this.el.actions, [this.sendButton, this.stopButton, this.clearButton, this.closeButton]);
    fill(this.modal.title, t('locate_title', { map: this.map }));
    fill(this.modal.foot, this.el.status, this.el.actions);
    fill(this.modal.body,
      h('section', {}, h('p', { class: 'muted' }, t('locate_help')), h('label', { class: 'drop' }, t('locate_image_label'), ' ', this.imagePicker()), this.el.note, this.el.list),
      h('section', {}, this.el.option, this.el.jobs),
      h('section', {}, h('h3', {}, t('camera_title')), h('p', { class: 'muted' }, t('locate_camera_help')), this.el.cameras, this.heightPart(t('locate_height_title'), t('locate_height_help'))),
      h('section', {}, h('h3', {}, t('locate_prior_title')), h('p', { class: 'muted' }, t('priors_help')), this.priorsPicker(), this.el.priors),
      this.el.problems);
  }

  refresh() {
    if (!this.modal) return;
    const { app, el } = this;
    const g = this.gather();
    const busy = Boolean(this.busy);
    redraw(el.note, [this.refused, this.upright, g.turned, this.items.length], () => [this.refusedNote(), this.uprightNote(g),
      this.items.length ? null : h('p', { class: 'empty' }, this.t('images_none'))]);
    redraw(el.list, [this.items.map((i) => i.url), g.turned, g.prior.map((p) => p && p.trust), busy], () => (this.items.length
      ? h('ul', {}, this.items.map((item, k) => this.imageRow(item, k, g, busy))) : []));
    // the option needs the update's groups: without them it is disabled, with the reason
    const off = writeOff('update', app);
    const missing = off && off.key === 'off_group' ? this.t(off.key, off.vars) : null;
    redraw(el.option, [this.adding, missing, busy, this.version()], () => [
      this.checkbox('adding', this.t('locate_add'), () => this.changedContent(), { disabled: busy || (missing !== null && !this.adding), 'aria-describedby': 'locate-add-help' }),
      h('p', { class: 'muted', id: 'locate-add-help' }, missing ?? this.t(this.adding ? 'locate_add_on' : 'locate_add_off', { version: this.version() ?? '—' }))]);
    this.refreshJobs(el.jobs, this.map, !this.adding);
    this.refreshCameras(el.cameras, g);
    this.refreshPriors(el.priors, g);
    this.refreshProblems(el.problems, g);
    const why = this.reason(g);
    const now = busy ? { tone: 'info', text: this.step || this.t('off_busy') } : this.error ? { tone: 'bad', text: this.error } : null;
    redraw(el.status, [now, busy ? null : why], () => [now ? h('p', { class: now.tone }, now.text) : null, !busy && why ? h('p', { class: 'muted' }, why) : null]);
    this.sendButton.disabled = why !== null;
    this.stopButton.hidden = !busy;
    this.clearButton.disabled = busy;
    this.closeButton.disabled = busy;
  }
}
