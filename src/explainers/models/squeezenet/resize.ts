/**
 * torchvision prepares a photo for this model with Pillow: the shorter side becomes 256 with a smooth "bilinear" filter, then
 * the middle 224 by 224 is cut out. This does the same sums, with the same rounding, so only reading the file can differ.
 */
export const SHORT = 256;
export const SIDE = 224;

/** For each new pixel: where its window starts, how long it is, and the weight of each old pixel in it. */
function windows(from: number, to: number) {
  const scale = from / to;
  const reach = Math.max(1, scale);
  const size = Math.ceil(reach) * 2 + 1;
  const start = new Int32Array(to);
  const count = new Int32Array(to);
  const share = new Int32Array(to * size);
  for (let i = 0; i < to; i++) {
    const mid = (i + 0.5) * scale;
    const lo = Math.max(0, Math.trunc(mid - reach + 0.5));
    const n = Math.min(from, Math.trunc(mid + reach + 0.5)) - lo;
    const w = Array.from({ length: n }, (_, k) => Math.max(0, 1 - Math.abs((k + lo - mid + 0.5) / reach)));
    const sum = w.reduce((t, v) => t + v, 0);
    // Pillow works in whole numbers with 22 bits after the point.
    w.forEach((v, k) => (share[i * size + k] = Math.trunc((v / sum) * 4194304 + 0.5)));
    start[i] = lo;
    count[i] = n;
  }
  return { size, start, count, share };
}
const HALF = 2097152;
/** Python's round(): a half goes to the even number. */
const evenRound = (v: number) => (v % 1 === 0.5 ? 2 * Math.round(v / 2) : Math.round(v));

/** `rgba` as a canvas gives it. Returns 224 × 224 × 3 bytes. */
export function prepare(rgba: Uint8ClampedArray | Uint8Array, width: number, height: number): Uint8Array {
  const wide = width > height;
  const w = wide ? Math.trunc((SHORT * width) / height) : SHORT;
  const h = wide ? SHORT : Math.trunc((SHORT * height) / width);
  const left = evenRound((w - SIDE) / 2);
  const top = evenRound((h - SIDE) / 2);
  const across = windows(width, w);
  const down = windows(height, h);
  // Sideways first, then downwards, and only the rows and columns that end up in the picture.
  const firstRow = down.start[top];
  const lastRow = down.start[top + SIDE - 1] + down.count[top + SIDE - 1];
  const half = new Uint8Array((lastRow - firstRow) * SIDE * 3);
  for (let y = firstRow; y < lastRow; y++)
    for (let x = 0; x < SIDE; x++) {
      const i = x + left;
      const at = (y * width + across.start[i]) * 4;
      for (let c = 0; c < 3; c++) {
        let s = HALF;
        for (let k = 0; k < across.count[i]; k++) s += rgba[at + k * 4 + c] * across.share[i * across.size + k];
        half[((y - firstRow) * SIDE + x) * 3 + c] = Math.min(255, Math.floor(s / 4194304));
      }
    }
  const out = new Uint8Array(SIDE * SIDE * 3);
  for (let y = 0; y < SIDE; y++) {
    const i = y + top;
    const from = (down.start[i] - firstRow) * SIDE * 3;
    for (let x = 0; x < SIDE * 3; x++) {
      let s = HALF;
      for (let k = 0; k < down.count[i]; k++) s += half[from + k * SIDE * 3 + x] * down.share[i * down.size + k];
      out[y * SIDE * 3 + x] = Math.min(255, Math.floor(s / 4194304));
    }
  }
  return out;
}
