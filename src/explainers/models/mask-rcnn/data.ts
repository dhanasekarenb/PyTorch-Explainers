import { sigmoid } from '../../engine/math.ts';
import type { Pack } from '../../engine/pack.ts';
import type { Box } from '../faster-rcnn/boxes.ts';
import type { Dets } from '../faster-rcnn/data.ts';

export interface ModelMeta {
  photos: Array<{ id: string; credit: string; size: [number, number] }>;
  skipped: Array<{ id: string; best: [string, number] | null }>;
  names: string[];
  back: number[][];
  pyramid: number[];
  head: number[][];
  up: number[];
  /** Rows and columns of the 28 × 28 mask whose whole sum was saved. */
  cells: number[];
  compare: Array<{ name: string; params: number; ops: number; box_map: number; mask_map?: number }>;
}
export interface PhotoMeta {
  size: [number, number];
  resized: [number, number];
  padded: [number, number];
  real: Array<[number, number, number]>;
  labels: number[];
  from: number[];
  /** The pyramid level the mask crop was taken from, from 0. */
  level: number[];
  /** For so many of the objects the whole mask head was saved. */
  detail: number;
  classes: number[][];
  without: Dets[];
  perLevel: number[];
}
export const N = 28;

/** Which pyramid level a box is cut from: large boxes from small maps. Levels count from 1 here; the paper calls the first one 2. */
export function levelFor(box: Box) {
  const side = Math.sqrt((box[2] - box[0]) * (box[3] - box[1]));
  const exact = 3 + Math.log2(side / 224);
  return { side, exact, level: Math.min(4, Math.max(1, Math.floor(exact + 1e-6))) };
}

/** torchvision's way back into the photo: a border of one empty cell, the box grown to match, whole pixels. */
export function pasteFrame(box: Box) {
  const k = (N + 2) / N;
  const [cx, cy] = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
  const [hw, hh] = [((box[2] - box[0]) / 2) * k, ((box[3] - box[1]) / 2) * k];
  const [x1, y1, x2, y2] = [cx - hw, cy - hh, cx + hw, cy + hh].map(Math.trunc);
  return { x: x1, y: y1, w: Math.max(1, x2 - x1 + 1), h: Math.max(1, y2 - y1 + 1) };
}
/** Where one pixel of the enlarged mask reads: a place between two cells, and the share of the second one. */
export function reads(i: number, n: number) {
  const at = Math.min(N + 1, Math.max(0, ((i + 0.5) * (N + 2)) / n - 0.5));
  const low = Math.floor(at);
  return { at, low, high: Math.min(N + 1, low + 1), t: at - low };
}
const padded = (mask: ArrayLike<number>, r: number, c: number) => (r < 1 || c < 1 || r > N || c > N ? 0 : mask[(r - 1) * N + c - 1]);
/** One pixel of the photo: the four mask cells around it and their mix. Row and column count the empty border as 0 and 29. */
export function pixel(mask: ArrayLike<number>, frame: ReturnType<typeof pasteFrame>, x: number, y: number) {
  const [a, b] = [reads(y - frame.y, frame.h), reads(x - frame.x, frame.w)];
  const four = [
    { row: a.low, col: b.low, share: (1 - a.t) * (1 - b.t) },
    { row: a.low, col: b.high, share: (1 - a.t) * b.t },
    { row: a.high, col: b.low, share: a.t * (1 - b.t) },
    { row: a.high, col: b.high, share: a.t * b.t },
  ].map((q) => ({ ...q, value: padded(mask, q.row, q.col) }));
  return { four, value: four.reduce((t, q) => t + q.value * q.share, 0) };
}
/** The mask at the size of its box. `value` holds the part that lies inside the photo. */
export function paste(mask: ArrayLike<number>, box: Box, [H, W]: readonly number[]) {
  const frame = pasteFrame(box);
  const [x0, y0] = [Math.max(0, frame.x), Math.max(0, frame.y)];
  const [x1, y1] = [Math.min(W, frame.x + frame.w), Math.min(H, frame.y + frame.h)];
  const [w, h] = [Math.max(0, x1 - x0), Math.max(0, y1 - y0)];
  const value = new Float32Array(w * h);
  const cols = Array.from({ length: w }, (_, i) => reads(x0 + i - frame.x, frame.w));
  for (let j = 0; j < h; j++) {
    const r = reads(y0 + j - frame.y, frame.h);
    for (let i = 0; i < w; i++) {
      const c = cols[i];
      const top = padded(mask, r.low, c.low) * (1 - c.t) + padded(mask, r.low, c.high) * c.t;
      const bottom = padded(mask, r.high, c.low) * (1 - c.t) + padded(mask, r.high, c.high) * c.t;
      value[j * w + i] = top * (1 - r.t) + bottom * r.t;
    }
  }
  return { frame, x: x0, y: y0, w, h, value };
}
export type Pasted = ReturnType<typeof paste>;

export interface Thing {
  index: number;
  label: number;
  score: number;
  /** In the photo, and in the size the model reads. */
  box: Box;
  inner: Box;
  logits: Float32Array;
  mask: Float32Array;
  level: number;
  proposal: { box: Box; score: number; level: number; row: number; col: number; anchor: Box };
}
export function buildThings(photo: Pack<PhotoMeta>): Thing[] {
  const { labels, from, level } = photo.meta;
  const [boxes, inner, scores, masks, props] = ['boxes', 'resizedBoxes', 'scores', 'masks', 'proposals'].map((n) => photo.get(n).data);
  const four = (a: Float32Array, i: number, w = 4, o = 0) => Array.from(a.subarray(i * w + o, i * w + o + 4)) as Box;
  return labels.map((label, i) => {
    const logits = masks.subarray(i * N * N, (i + 1) * N * N);
    const p = from[i] * 13;
    return {
      index: i,
      label,
      score: scores[i],
      box: four(boxes, i),
      inner: four(inner, i),
      logits,
      mask: logits.map(sigmoid),
      level: level[i] + 1,
      proposal: { box: four(props, from[i], 13), score: props[p + 4], level: props[p + 5], row: props[p + 6], col: props[p + 7], anchor: four(props, from[i], 13, 9) },
    };
  });
}
/** One object's maps in one layer of the mask head. */
export function headMaps(photo: Pack<unknown>, name: string, object: number) {
  const a = photo.get(name);
  const [, n, rows, cols] = a.shape;
  const one = rows * cols;
  return { rows, cols, maps: Array.from({ length: n }, (_, r) => a.data.subarray((object * n + r) * one, (object * n + r + 1) * one)) };
}
export function part(a: { data: Float32Array; shape: number[] }, ...at: number[]) {
  let size = a.data.length;
  let from = 0;
  at.forEach((k, i) => {
    size /= a.shape[i];
    from += k * size;
  });
  return a.data.subarray(from, from + size);
}
