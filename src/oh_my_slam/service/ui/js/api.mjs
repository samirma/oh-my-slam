// The console's one request function (ui.md §9, §11): every request it sends is a GET of a
// route of api.md §2, through here. No other module of the console calls the network.

export class ReadError extends Error {
  // code and message of the API's error body, or 'unreachable' when the service did not answer
  constructor(code, message, status = null) {
    super(message);
    this.code = code;
    this.status = status;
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
