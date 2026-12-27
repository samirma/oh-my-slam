// The console's request functions (ui.md §9, §11, §12), the only module that calls the network:
// `get` sends every read, a GET of a route of api.md §2; `send` the writes and the locate that
// the operator asks for (§12, §13), and refuses any other than those of paths.mjs WRITES.

import { isWrite } from './paths.mjs';

export class ReadError extends Error {
  // code and message of the API's error body, or 'unreachable' when the service did not answer
  constructor(code, message, status = null, details = null) {
    super(message);
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

// GET `path`; answers {status, body} with body the parsed JSON, or a Blob when `as` is 'blob'.
// An error body (api.md §9) throws a ReadError with its code and message; no answer throws
// ReadError('unreachable'); an abort throws the AbortError as it is.
export async function get(path, { signal = undefined, as = 'json', fetcher = globalThis.fetch } = {}) {
  let r;
  try {
    r = await fetcher(path, { method: 'GET', signal, cache: 'no-cache', credentials: 'same-origin' });
  } catch (exc) {
    if (exc && exc.name === 'AbortError') throw exc;
    throw new ReadError('unreachable', `the service does not answer (${exc && exc.message})`);
  }
  if (!r.ok) {
    let code = `http_${r.status}`, message = `HTTP ${r.status}`;
    try {
      const doc = await r.json();
      if (doc && doc.error) ({ code, message } = doc.error);
    } catch {
      // not a JSON error body
    }
    throw new ReadError(code, message, r.status);
  }
  return { status: r.status, body: as === 'blob' ? await r.blob() : await r.json() };
}

// A request the operator asked for (ui.md §12, §13): {status, body}, body null when the answer has none
// (204). Errors as `get`'s, an abort throws an AbortError. It goes through XMLHttpRequest because
// `fetch` reports no upload progress: onProgress(sent, total) in bytes.
export function send(method, path, { body = null, signal = undefined, onProgress = null, request = () => new XMLHttpRequest() } = {}) {
  if (!isWrite(method, path)) return Promise.reject(new Error(`the console never sends ${method} ${path}`));
  return new Promise((resolve, reject) => {
    const x = request();
    const aborted = () => Object.assign(new Error('stopped by the operator'), { name: 'AbortError' });
    x.open(method, path);
    if (onProgress && x.upload) x.upload.onprogress = (e) => onProgress(e.loaded, e.total);
    x.onload = () => {
      let doc = null;
      try {
        doc = x.responseText ? JSON.parse(x.responseText) : null;
      } catch {
        // not a JSON body
      }
      if (x.status >= 200 && x.status < 300) return resolve({ status: x.status, body: doc });
      const e = (doc && doc.error) || {};
      return reject(new ReadError(e.code ?? `http_${x.status}`, e.message ?? `HTTP ${x.status}`, x.status, e.details ?? null));
    };
    x.onerror = () => reject(new ReadError('unreachable', 'the service did not answer'));
    x.onabort = () => reject(aborted());
    if (signal) {
      if (signal.aborted) return reject(aborted());
      signal.onabort = () => x.abort(); // a signal serves one request
    }
    return x.send(body);
  });
}
