// The console's dialogs (ui.md §12): a modal one that holds the focus and gives it back, and the
// two confirmations, of a map's deletion and of a job's cancel. The page's polls go on under an
// open dialog: `refresh` draws what they changed.

import * as fmt from './format.mjs';
import { append, button, fill, h } from './dom.mjs';
import { activeJobs, say, writeOff } from './compose.mjs';
import { words } from './fields.mjs';

let serial = 0;

export class Modal {
  constructor(title, { onClose = () => {} } = {}) {
    const id = `dialog-${serial += 1}`;
    this.title = h('h2', { id }, title);
    this.body = h('div', { class: 'dialog-body' });
    this.foot = h('div', { class: 'dialog-foot' }); // outside what scrolls: always in sight
    this.root = h('dialog', { class: 'dialog', 'aria-labelledby': id }, this.title, this.body, this.foot);
    this.onClose = onClose;
    this.opener = null;
    this.shown = false;
    this.held = () => false; // while it holds, Escape does not close the dialog
    this.root.addEventListener('cancel', (e) => { if (this.held()) e.preventDefault(); });
    this.root.addEventListener('close', () => this.closed());
  }

  // A native modal dialog: the rest of the page is inert, so the focus stays inside; Escape
  // closes it.
  open() {
    this.opener = document.activeElement;
    if (!this.root.isConnected) document.body.append(this.root);
    this.root.showModal();
    this.shown = true;
  }

  // Done at once, not at the close event, which a page in the background gets late (that event
  // is for Escape).
  close() {
    if (this.root.open) this.root.close();
    this.closed();
  }

  // The focus goes back to the control that opened it, drawn anew meanwhile or not (its
  // data-key); to the map picker when that control is gone or disabled.
  closed() {
    if (!this.shown) return;
    this.shown = false;
    this.root.remove();
    const from = this.opener;
    this.opener = null;
    this.onClose();
    const key = from && from.dataset ? from.dataset.key : null;
    const again = from && from.isConnected ? from : key ? document.querySelector(`[data-key="${CSS.escape(key)}"]`) : null;
    (again && !again.disabled ? again : document.getElementById('map-picker')).focus();
  }
}

// Draw `el` anew when `sig` (what it is drawn from) changed, keeping the focus on the control of
// the same data-key, and the caret in it.
export function redraw(el, sig, build) {
  const text = JSON.stringify(sig);
  if (el.dataset.sig === text) return;
  el.dataset.sig = text;
  const active = document.activeElement;
  const key = active && el.contains(active) ? active.dataset.key : null;
  const at = key && active.type === 'text' ? active.selectionStart : null;
  fill(el, build());
  const again = key ? el.querySelector(`[data-key="${CSS.escape(key)}"]`) : null;
  if (!again) return;
  again.focus();
  if (at !== null && again.setSelectionRange) again.setSelectionRange(at, at); // where it was typed in
}

// The queued and running jobs a write would meet, as a list; `mine` those of the map itself.
export function jobList(texts, jobs) {
  return h('ul', {}, jobs.map((j) => h('li', {}, `${j.map}: job ${j.job_id}, ${words(texts, 'job_state', j.state)} ${fmt.percent(j.progress)}${j.eta_s ? `, about ${fmt.seconds(j.eta_s)} left` : ''}`)));
}

// Delete the map `entry` (a map list entry): enabled once its name is typed, and only while no
// job of it is queued or running (the service refuses it then, map_busy).
export class DeleteDialog {
  constructor(app, entry) {
    this.app = app;
    this.entry = entry;
    this.busy = false;
    this.error = null;
    const t = (k, v) => say(app.texts, k, v);
    this.modal = new Modal(t('delete_title', { map: entry.name }), { onClose: () => app.closedModal(this) });
    this.modal.held = () => this.busy;
    this.facts = h('p', {});
    this.jobs = h('div', {});
    this.typed = h('input', { type: 'text', 'data-key': 'delete-name', autocomplete: 'off', autocapitalize: 'off', spellcheck: 'false', oninput: () => this.refresh() });
    this.why = h('p', { class: 'muted', id: 'delete-why', role: 'status' });
    this.failed = h('p', { class: 'error', role: 'alert' });
    this.go = button(t('delete_go'), () => this.run(), { 'data-key': 'delete-go', class: 'danger', 'aria-describedby': 'delete-why' });
    append(this.modal.body, [this.facts, h('p', { class: 'warn' }, t('delete_warning')), this.jobs,
      h('label', {}, t('delete_type', { map: entry.name }), ' ', this.typed)]);
    append(this.modal.foot, [this.why, this.failed,
      h('div', { class: 'dialog-actions' }, this.go, button(t('close_keep_map'), () => this.modal.close(), { 'data-key': 'delete-close' }))]);
  }

  // Why it cannot be deleted now, or null.
  reason() {
    const { app, entry } = this;
    const off = writeOff('remove', app);
    if (off) return say(app.texts, off.key, off.vars);
    if (this.busy) return say(app.texts, 'delete_running');
    if (!app.activeBody) return app.jobsError ? `job list: ${app.jobsError.code}: ${app.jobsError.message}` : say(app.texts, 'off_jobs');
    if (activeJobs(app.activeBody, entry.name).length) return say(app.texts, 'delete_busy');
    return this.typed.value === entry.name ? null : say(app.texts, 'delete_not_typed');
  }

  refresh() {
    const { app } = this;
    const entry = (app.maps || []).find((m) => m.name === this.entry.name) || this.entry;
    fill(this.facts, say(app.texts, 'delete_facts', { map: entry.name, versions: fmt.count(entry.kept_versions), latest: fmt.count(entry.latest_version),
      frames: fmt.count(entry.frames), objects: fmt.count(entry.objects), updated: fmt.instant(entry.updated_at) }));
    const jobs = activeJobs(app.activeBody, entry.name);
    redraw(this.jobs, jobs.map((j) => [j.job_id, j.state, j.progress]), () => (jobs.length ? [h('p', { class: 'warn' }, say(app.texts, 'delete_jobs')), jobList(app.texts, jobs)] : []));
    const why = this.reason();
    if (this.why.textContent !== (why ?? '')) fill(this.why, why ?? '');
    this.go.disabled = why !== null;
    fill(this.failed, this.error ? `${this.error.code ?? 'error'}: ${this.error.message}` : '');
  }

  async run() {
    if (this.reason() !== null) return;
    this.busy = true;
    this.error = null;
    this.refresh();
    try {
      await this.app.deleteMap(this.entry.name);
      this.busy = false;
      this.modal.opener = null; // the delete control, of a map that is gone
      this.modal.close();
    } catch (exc) {
      this.busy = false;
      this.error = exc;
      this.refresh();
    }
  }
}

// Cancel a queued or running job (api.md §4).
export class CancelDialog {
  constructor(app, job) {
    this.app = app;
    this.job = job;
    this.busy = false;
    this.error = null;
    const t = (k, v) => say(app.texts, k, v);
    this.modal = new Modal(t('cancel_title', { job: job.job_id }), { onClose: () => app.closedModal(this) });
    this.modal.held = () => this.busy;
    this.now = h('p', { role: 'status' });
    this.failed = h('p', { class: 'error', role: 'alert' });
    this.go = button(t('cancel_go'), () => this.run(), { 'data-key': 'cancel-go', class: 'danger' });
    append(this.modal.body, [h('p', {}, t('cancel_text', { map: job.map }))]);
    append(this.modal.foot, [this.now, this.failed,
      h('div', { class: 'dialog-actions' }, this.go, button(t('close_keep_job'), () => this.modal.close(), { 'data-key': 'cancel-close' }))]);
  }

  refresh() {
    const { app } = this;
    const job = app.watched.get(this.job.job_id) || this.job;
    const off = writeOff('cancel', app);
    const active = app.cancellable(job);
    const text = off ? say(app.texts, off.key, off.vars) : `${words(app.texts, 'job_state', job.state)}${active ? '' : ` ${say(app.texts, 'cancel_ended')}`}`;
    if (this.now.textContent !== text) fill(this.now, text);
    this.go.disabled = this.busy || off !== null || !active;
    fill(this.failed, this.error ? `${this.error.code ?? 'error'}: ${this.error.message}` : '');
  }

  async run() {
    if (this.busy) return;
    this.busy = true;
    this.error = null;
    this.refresh();
    try {
      await this.app.cancelJob(this.job.job_id);
      this.busy = false;
      this.modal.opener = null; // the cancel control, disabled from now on
      this.modal.close();
    } catch (exc) {
      this.busy = false;
      this.error = exc;
      this.refresh();
    }
  }
}
