// What the update form (ui.md §12) reads from an image file in the browser, and the camera it
// proposes from it: the size and EXIF of a JPEG or PNG from its headers, the order of the files,
// the groups of images that share a camera, and the intrinsics of a group. And the place and
// instant a bird's-eye image carries in its own text metadata (ui.md §4).

// {kind, width, height, focal35, orientation, problem} of a JPEG or PNG from its first bytes;
// null when they end before the size (read more). `focal35` is the EXIF 35 mm-equivalent focal
// length or null, `orientation` the EXIF one (1 without), `problem` a key of the texts file's
// `image_problem` for an image the service refuses (api.md §3: 8-bit RGB), else null. A file that
// is neither throws.
export function imageInfo(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (isPng(bytes)) {
    if (bytes.length < 26) return null;
    const depth = bytes[24], colour = bytes[25]; // colour 2 RGB, 3 palette, 6 RGB with alpha
    return { kind: 'png', width: v.getUint32(16), height: v.getUint32(20), focal35: null, orientation: 1,
      problem: depth > 8 || ![2, 3, 6].includes(colour) ? 'not_rgb' : null };
  }
  if (bytes.length < 2 || bytes[0] !== 0xff || bytes[1] !== 0xd8) throw new Error('not a JPEG or PNG image');
  let exif = { focal35: null, orientation: 1 };
  let i = 2;
  while (i + 4 <= bytes.length) {
    if (bytes[i] !== 0xff) throw new Error('malformed JPEG');
    const marker = bytes[i + 1];
    if (marker === 0xff) { i += 1; continue; } // a fill byte
    const length = v.getUint16(i + 2);
    const start = i + 4, end = i + 2 + length;
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) {
      if (start + 6 > bytes.length) return null;
      return { kind: 'jpeg', width: v.getUint16(start + 3), height: v.getUint16(start + 1), ...exif,
        problem: bytes[start] !== 8 || bytes[start + 5] !== 3 ? 'not_rgb' : null };
    }
    if (marker === 0xe1 && end <= bytes.length && ascii(bytes, start, 6) === 'Exif\0\0') exif = exifOf(bytes.subarray(start + 6, end));
    if (length < 2) throw new Error('malformed JPEG');
    i = end;
  }
  return null;
}

const PNG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const isPng = (bytes) => bytes.length >= 8 && PNG.every((b, i) => bytes[i] === b);

// The `tEXt` entries of a PNG, keyword -> text (Latin-1).
export function pngText(bytes) {
  if (!isPng(bytes)) throw new Error('not a PNG image');
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = {};
  for (let i = 8; i + 8 <= bytes.length;) {
    const start = i + 8, end = start + v.getUint32(i);
    if (end > bytes.length) break;
    if (ascii(bytes, i + 4, 4) === 'tEXt') {
      const [key, ...text] = Array.from(bytes.subarray(start, end), (c) => String.fromCharCode(c)).join('').split('\0');
      out[key] = text.join('\0');
    }
    i = end + 4; // the chunk's checksum
  }
  return out;
}

// The bird's-eye PNG (a Blob) as {png, updated_at, pixel_to_map}, the last two from its own text
// metadata (map.md §8): the metadata read may be of another commit (ui.md §4).
export async function birdseyeImage(png) {
  const text = pngText(new Uint8Array(await png.arrayBuffer()));
  return { png, updated_at: text.updated_at ?? null, pixel_to_map: text.pixel_to_map ? JSON.parse(text.pixel_to_map) : null };
}

function ascii(bytes, at, n) {
  return String.fromCharCode(...bytes.subarray(at, at + n));
}

// The orientation (tag 0x0112 of the first IFD) and FocalLengthIn35mmFilm (0xA405 of the Exif
// IFD) of an EXIF block, a TIFF; what it does not hold, or holds broken, is left at its default.
function exifOf(tiff) {
  const out = { focal35: null, orientation: 1 };
  const order = ascii(tiff, 0, 2);
  if (tiff.length < 8 || !['II', 'MM'].includes(order)) return out;
  const v = new DataView(tiff.buffer, tiff.byteOffset, tiff.byteLength);
  const le = order === 'II';
  const tags = (at) => {
    const found = new Map();
    if (at + 2 > tiff.length) return found;
    const n = v.getUint16(at, le);
    for (let k = 0; k < n && at + 14 + 12 * k <= tiff.length; k++) {
      const p = at + 2 + 12 * k;
      found.set(v.getUint16(p, le), v.getUint16(p + 2, le) === 3 ? v.getUint16(p + 8, le) : v.getUint32(p + 8, le));
    }
    return found;
  };
  const first = tags(v.getUint32(4, le));
  const turn = first.get(0x0112);
  if (turn >= 1 && turn <= 8) out.orientation = turn;
  if (first.has(0x8769)) out.focal35 = tags(first.get(0x8769)).get(0xa405) || null;
  return out;
}

const natural = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

// The order of two file names as a person reads them (img2 before img10), always the same.
export function byFileName(a, b) {
  return natural.compare(a, b) || (a < b ? -1 : a > b ? 1 : 0);
}

// The size of an image as it is sent: the service uses the pixels as stored and ignores the EXIF
// orientation (api.md §3 images; `service.cameras.decode_rgb`), so an image the form turns
// `upright` has its sides swapped where the orientation is a quarter turn.
export function sizeSent(info, upright) {
  const swap = upright && info.orientation >= 5;
  return swap ? [info.height, info.width] : [info.width, info.height];
}

// The images grouped by the camera they need, in the order first met: one per size and EXIF focal
// length (a phone's lenses give one size with several focal lengths). `images` are
// {width, height, focal35} as sent; each group {key, width, height, focal35, members (indices)}.
export function cameraGroups(images) {
  const groups = new Map();
  images.forEach(({ width, height, focal35 }, i) => {
    const key = `${width}x${height}|${focal35 ?? ''}`;
    if (!groups.has(key)) groups.set(key, { key, width, height, focal35, members: [] });
    groups.get(key).members.push(i);
  });
  return [...groups.values()];
}

export const DEFAULT_FOV_DEG = 60; // a guess, as tools/evaluate's for a capture without EXIF
export const FOV_LIMITS = [10, 170];
const SAME_FOCAL = 0.05; // relative: a known camera this near the EXIF focal length is the same one

// The focal length in pixels from the EXIF 35 mm-equivalent one, on the long side as
// tools/evaluate/evaluate.py `camera_of`, and from a horizontal field of view; and back.
export const focalFrom35 = (f35, width, height) => (f35 / 36) * Math.max(width, height);
export const focalFromFov = (deg, width) => width / 2 / Math.tan((deg * Math.PI) / 360);
export const fovFromFocal = (fx, width) => (Math.atan(width / 2 / fx) * 360) / Math.PI;

// The map's cameras (`cameras` of its summary) an image of this size can use, by id.
export function knownCameras(group, cameras) {
  return Object.keys(cameras || {}).filter((id) => cameras[id].width === group.width && cameras[id].height === group.height);
}

// The choice the form starts from: the map's camera of that size, unless the EXIF focal length
// says it is another lens; else the EXIF one; else a guessed field of view.
export function proposeCamera(group, cameras = {}) {
  const known = knownCameras(group, cameras);
  const f = group.focal35 ? focalFrom35(group.focal35, group.width, group.height) : null;
  const off = (id) => Math.abs(cameras[id].fx / f - 1);
  const id = f === null ? known[0] : known.filter((k) => off(k) <= SAME_FOCAL).sort((a, b) => off(a) - off(b))[0];
  const fx = Math.round((f ?? focalFromFov(DEFAULT_FOV_DEG, group.width)) * 10) / 10;
  return { mode: id !== undefined ? 'known' : f === null ? 'fov' : 'exif', known: id ?? known[0] ?? null, fov: String(DEFAULT_FOV_DEG),
    fx: String(fx), fy: String(fx), cx: String(group.width / 2), cy: String(group.height / 2), distortion: '' };
}

// A number typed in a field, or null when it is not one.
export function typed(text) {
  const s = String(text ?? '').trim().replace(',', '.');
  return s !== '' && Number.isFinite(Number(s)) ? Number(s) : null;
}

// The distortion coefficients typed: [] for none, null when they are not 4 to 8 numbers.
export function typedDistortion(text) {
  const parts = String(text ?? '').split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) return [];
  const out = parts.map(Number);
  return out.length >= 4 && out.length <= 8 && out.every(Number.isFinite) ? out : null;
}

// The camera of a group by its `choice`: {id, camera} with `camera` null for one the map knows
// (api.md §3: it may be omitted), or {problem}, a key of the texts file's `write`. A new camera's
// id is made from its values, so the same values always have the same id and other values another:
// the console never redefines a camera (camera_conflict).
export function cameraOf(group, choice) {
  const { width, height } = group;
  if (choice.mode === 'known') return choice.known ? { id: choice.known, camera: null } : { problem: 'camera_none' };
  let camera;
  if (choice.mode === 'manual') {
    const [fx, fy, cx, cy] = ['fx', 'fy', 'cx', 'cy'].map((k) => typed(choice[k]));
    if (!(fx > 0) || !(fy > 0) || cx === null || cy === null) return { problem: 'camera_numbers' };
    const coefficients = typedDistortion(choice.distortion);
    if (coefficients === null) return { problem: 'camera_distortion' };
    camera = { fx, fy, cx, cy, width, height };
    if (coefficients.some((k) => k !== 0)) camera.distortion = { model: 'opencv', coefficients };
  } else {
    let f;
    if (choice.mode === 'exif') {
      f = focalFrom35(group.focal35, width, height);
    } else {
      const fov = typed(choice.fov);
      if (fov === null || fov < FOV_LIMITS[0] || fov > FOV_LIMITS[1]) return { problem: 'camera_fov' };
      f = focalFromFov(fov, width);
    }
    f = Math.round(f * 1000) / 1000;
    camera = { fx: f, fy: f, cx: width / 2, cy: height / 2, width, height };
  }
  return { id: `console-${width}x${height}-${hash(JSON.stringify(camera))}`, camera };
}

// FNV-1a, 32 bits, as 8 hexadecimal digits.
function hash(text) {
  let h = 0x811c9dc5;
  for (const c of new TextEncoder().encode(text)) h = Math.imul(h ^ c, 0x01000193) >>> 0;
  return h.toString(16).padStart(8, '0');
}
