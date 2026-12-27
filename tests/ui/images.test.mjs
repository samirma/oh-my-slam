// ui.md §12 "Images", "Orientation", "Cameras": what the update form reads from an image file's
// headers, the order of the names, and the cameras it proposes and sends.
import test from 'node:test';
import assert from 'node:assert/strict';
import { MapReads } from '../../src/oh_my_slam/service/ui/js/reads.mjs';
import { birdseyeImage, byFileName, cameraGroups, cameraOf, focalFrom35, focalFromFov, fovFromFocal, imageInfo, knownCameras, pngText, proposeCamera, sizeSent, typed,
  typedDistortion } from '../../src/oh_my_slam/service/ui/js/images.mjs';

const u16 = (n, le = false) => (le ? [n & 255, n >> 8] : [n >> 8, n & 255]);
const u32 = (n, le = false) => { const b = [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255]; return le ? b.reverse() : b; };
const text = (s) => [...s].map((c) => c.charCodeAt(0));

// an EXIF segment holding an orientation and a 35 mm focal length, in either byte order
function exif(orientation, f35, le) {
  const entry = (tag, type, value) => [...u16(tag, le), ...u16(type, le), ...u32(1, le), ...(type === 3 ? [...u16(value, le), 0, 0] : u32(value, le))];
  const tiff = [...text(le ? 'II' : 'MM'), ...u16(42, le), ...u32(8, le),
    ...u16(2, le), ...entry(0x0112, 3, orientation), ...entry(0x8769, 4, 38), ...u32(0, le),
    ...u16(1, le), ...entry(0xa405, 3, f35), ...u32(0, le)];
  const body = [...text('Exif\0\0'), ...tiff];
  return [0xff, 0xe1, ...u16(body.length + 2), ...body];
}
const frame = (w, h, { bits = 8, channels = 3, marker = 0xc0 } = {}) => [0xff, marker, ...u16(8 + 3 * channels), bits, ...u16(h), ...u16(w), channels, ...Array(3 * channels).fill(0)];
const jpeg = (...parts) => new Uint8Array([0xff, 0xd8, ...parts.flat()]);
const png = (w, h, depth = 8, colour = 2) => new Uint8Array([0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10, ...u32(13), ...text('IHDR'), ...u32(w), ...u32(h), depth, colour, 0, 0, 0]);

test('a JPEG gives its size, EXIF focal length and orientation, in either byte order', () => {
  for (const le of [true, false]) {
    assert.deepEqual(imageInfo(jpeg(exif(6, 26, le), frame(4000, 3000))), { kind: 'jpeg', width: 4000, height: 3000, focal35: 26, orientation: 6, problem: null });
  }
  const plain = imageInfo(jpeg([0xff, 0xe0, 0, 4, 1, 2], [0xff], frame(640, 480, { marker: 0xc2 }))); // a fill byte, progressive
  assert.deepEqual([plain.width, plain.height, plain.focal35, plain.orientation], [640, 480, null, 1]);
  const zero = imageInfo(jpeg(exif(9, 0, true), frame(8, 8))); // out of range, and "unknown" focal length
  assert.deepEqual([zero.focal35, zero.orientation], [null, 1]);
});

test('an image the service refuses, one cut before its size, and what is no image', () => {
  assert.equal(imageInfo(jpeg(frame(8, 8, { channels: 1 }))).problem, 'not_rgb');
  assert.equal(imageInfo(jpeg(frame(8, 8, { channels: 4 }))).problem, 'not_rgb');
  assert.equal(imageInfo(png(320, 240)).problem, null);
  assert.equal(imageInfo(png(320, 240, 8, 0)).problem, 'not_rgb');
  assert.equal(imageInfo(png(320, 240, 16, 2)).problem, 'not_rgb');
  assert.deepEqual([imageInfo(png(320, 240)).width, imageInfo(png(320, 240)).height], [320, 240]);
  const whole = jpeg(exif(1, 26, true), frame(640, 480));
  assert.equal(imageInfo(whole.subarray(0, 40)), null); // read more
  assert.equal(imageInfo(png(1, 1).subarray(0, 12)), null);
  assert.throws(() => imageInfo(new Uint8Array(text('....ftypheic'))), /not a JPEG or PNG/);
  assert.throws(() => imageInfo(new Uint8Array(0)));
  assert.throws(() => imageInfo(jpeg([1, 2, 3, 4, 5])), /malformed/);
  assert.throws(() => imageInfo(jpeg([0xff, 0xe0, 0, 0, 0, 0])), /malformed/);
});

test('file names sort as a person reads them, always the same way', () => {
  assert.deepEqual(['img10.jpg', 'img2.jpg', 'IMG1.jpg', 'img1.jpg'].sort(byFileName), ['IMG1.jpg', 'img1.jpg', 'img2.jpg', 'img10.jpg']);
});

test('an image turned upright swaps its sides at a quarter turn only', () => {
  const size = (orientation, upright) => sizeSent({ width: 4, height: 3, orientation }, upright);
  assert.deepEqual([size(6, true), size(8, true), size(3, true), size(1, true), size(6, false)], [[3, 4], [3, 4], [4, 3], [4, 3], [4, 3]]);
});

// a PNG of `chunks` [type, text], its checksums left at zero: they are not read
function pngOf(...chunks) {
  const bytes = [0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10];
  for (const [type, text] of chunks) {
    const n = text.length;
    bytes.push(n >>> 24, (n >>> 16) & 255, (n >>> 8) & 255, n & 255, ...Buffer.from(type + text, 'latin1'), 0, 0, 0, 0);
  }
  return new Uint8Array(bytes);
}

test("the bird's-eye image's place and instant are those of its own text metadata", async () => {
  const at = '2026-12-27T10:00:02.000Z';
  const place = [[0.02, 0, -3], [0, -0.02, 4], [0, 0, 1]];
  const chunks = [['IHDR', 'x'.repeat(13)], ['tEXt', `updated_at\0${at}`], ['tEXt', `pixel_to_map\0${JSON.stringify(place)}`], ['IDAT', 'tEXt'], ['IEND', '']];
  assert.deepEqual(pngText(pngOf(...chunks)), { updated_at: at, pixel_to_map: JSON.stringify(place) });
  const png = new Blob([pngOf(...chunks)], { type: 'image/png' });
  assert.deepEqual(await birdseyeImage(png), { png, updated_at: at, pixel_to_map: place });
  // a commit between the two reads: the metadata read is of the later state, the image keeps its own
  const loader = { heavy: async (path, { as }) => (as === 'blob' ? png : { updated_at: '2026-12-27T10:00:03.000Z', pixel_to_map: [[0.02, 0, -9], [0, -0.02, 9], [0, 0, 1]] }), drop() {}, queued: () => false };
  const reads = new MapReads(loader);
  reads.reset('m');
  reads.saw('m', at);
  reads.want('birdseye', '/meta');
  reads.want('birdseyePng', '/png', { as: 'blob', decode: birdseyeImage });
  await new Promise((r) => { setTimeout(r, 20); });
  const image = reads.held('birdseyePng');
  assert.deepEqual([image.body.pixel_to_map, image.at, image.stale, reads.held('birdseye').stale], [place, at, true, false]);
  // cut short, or without the texts: what is there; what is no PNG is an error
  assert.deepEqual(pngText(pngOf(...chunks).subarray(0, 60)), {});
  assert.equal((await birdseyeImage(new Blob([pngOf(['IEND', ''])]))).pixel_to_map, null);
  assert.throws(() => pngText(new Uint8Array(20)), /not a PNG/);
});

test('one camera per image size and lens', () => {
  const g = cameraGroups([{ width: 4, height: 3, focal35: 26 }, { width: 3, height: 4, focal35: 26 }, { width: 4, height: 3, focal35: 26 }, { width: 4, height: 3, focal35: 13 }, { width: 4, height: 3, focal35: null }]);
  assert.deepEqual(g.map((x) => x.members), [[0, 2], [1], [3], [4]]);
});

test('focal lengths: 35 mm on the long side, a field of view and back', () => {
  assert.equal(focalFrom35(36, 4000, 3000), 4000);
  assert.equal(focalFrom35(36, 3000, 4000), 4000);
  assert.ok(Math.abs(focalFromFov(90, 640) - 320) < 1e-9);
  assert.ok(Math.abs(fovFromFocal(focalFromFov(63, 640), 640) - 63) < 1e-9);
});

const cams = { phone: { fx: 2889, fy: 2889, cx: 2000, cy: 1500, width: 4000, height: 3000 }, robot: { fx: 500, fy: 500, cx: 320, cy: 240, width: 640, height: 480 } };

test('the camera proposed: the map\'s own, then EXIF, then a guess', () => {
  const group = (width, height, focal35) => ({ key: 'k', width, height, focal35, members: [0] });
  assert.deepEqual(knownCameras(group(640, 480, null), cams), ['robot']);
  assert.deepEqual([proposeCamera(group(640, 480, null), cams)].map((c) => [c.mode, c.known]), [['known', 'robot']]);
  assert.deepEqual([proposeCamera(group(4000, 3000, 26), cams)].map((c) => [c.mode, c.known]), [['known', 'phone']]);
  assert.equal(proposeCamera(group(4000, 3000, 13), cams).mode, 'exif'); // the same size, another lens
  assert.equal(proposeCamera(group(4000, 3000, 26), {}).mode, 'exif');
  const guess = proposeCamera(group(100, 50, null), cams);
  assert.deepEqual([guess.mode, guess.fov, guess.cx, guess.cy], ['fov', '60', '50', '25']);
});

test('the camera sent: known by its id alone, a new one under an id of its own values', () => {
  const g = { width: 640, height: 480, focal35: 26 };
  const base = { mode: 'fov', fov: '60', known: null, fx: '500', fy: '501', cx: '320', cy: '240', distortion: '' };
  assert.deepEqual(cameraOf(g, { ...base, mode: 'known', known: 'robot' }), { id: 'robot', camera: null });
  const a = cameraOf(g, base), b = cameraOf(g, { ...base, fov: '61' });
  assert.match(a.id, /^console-640x480-[0-9a-f]{8}$/);
  assert.notEqual(a.id, b.id);
  assert.equal(cameraOf(g, base).id, a.id);
  assert.equal(cameraOf(g, { ...base, mode: 'exif' }).camera.fx, 462.222);
  const m = cameraOf(g, { ...base, mode: 'manual', distortion: '0.1, -0.2 0 0' }).camera;
  assert.deepEqual(m, { fx: 500, fy: 501, cx: 320, cy: 240, width: 640, height: 480, distortion: { model: 'opencv', coefficients: [0.1, -0.2, 0, 0] } });
  assert.ok(!('distortion' in cameraOf(g, { ...base, mode: 'manual', distortion: '0 0 0 0' }).camera));
  assert.equal(cameraOf(g, { ...base, mode: 'known' }).problem, 'camera_none');
  assert.equal(cameraOf(g, { ...base, mode: 'manual', fx: '0' }).problem, 'camera_numbers');
  assert.equal(cameraOf(g, { ...base, mode: 'manual', cx: '' }).problem, 'camera_numbers');
  assert.equal(cameraOf(g, { ...base, mode: 'manual', distortion: '1 2' }).problem, 'camera_distortion');
  for (const fov of ['', '5', '171', 'x']) assert.equal(cameraOf(g, { ...base, fov }).problem, 'camera_fov');
});

test('numbers as typed', () => {
  assert.deepEqual(['1.5', ' 1,5 ', '', 'x', null].map(typed), [1.5, 1.5, null, null, null]);
  assert.deepEqual(['', '1 2 3', '1 2 3 4', '1 2 3 x'].map(typedDistortion), [[], null, [1, 2, 3, 4], null]);
});
