import type { Pack } from '../../engine/pack.ts';
import type { Box } from '../faster-rcnn/boxes.ts';

export interface ModelMeta {
  photos: Array<{ id: string; credit: string; size: [number, number] }>;
  skipped: Array<{ id: string; best: number | null }>;
  joints: string[];
  back: number[][];
  pyramid: number[];
  head: number[][];
  compare: Array<{ name: string; params: number; ops: number; box_map: number; mask_map?: number; kp_map?: number }>;
}
/** The network run again with a grey square over one joint. */
export interface Covered {
  square: Box;
  /** The score of the same person, or null when nobody was found there. */
  score: number | null;
  points: Array<[number, number, number]> | null;
}
export interface PhotoMeta {
  size: [number, number];
  resized: [number, number];
  padded: [number, number];
  real: Array<[number, number, number]>;
  from: number[];
  level: number[];
  /** For so many of the people the whole keypoint head was saved. */
  detail: number;
  /** Per person and joint: row and column of the hottest small cell, and the first row and column it reads. */
  cells: Array<[number, number, number, number]>;
  covered: Covered[];
  perLevel: number[];
}
export const JOINTS = 17;
export const LOW = 28;
export const HEAT = 56;

/** Which joints are joined by a line. The network does not know these lines, they are only for drawing. */
export const BONES: Array<[number, number]> = [
  [0, 1], [0, 2], [1, 3], [2, 4], [5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
];

/** Twice the size: every new cell mixes four old ones, the nearest with 9/16, then 3/16, 3/16 and 1/16. */
export function readsTwice(i: number) {
  const near = i >> 1;
  const next = Math.min(LOW - 1, Math.max(0, near + (i % 2 ? 1 : -1)));
  return { near, next };
}
export function twiceCell(low: ArrayLike<number>, row: number, col: number) {
  const [r, c] = [readsTwice(row), readsTwice(col)];
  const four = [
    { row: r.near, col: c.near, share: 9 / 16 },
    { row: r.near, col: c.next, share: 3 / 16 },
    { row: r.next, col: c.near, share: 3 / 16 },
    { row: r.next, col: c.next, share: 1 / 16 },
  ].map((q) => ({ ...q, value: low[q.row * LOW + q.col] }));
  return { four, value: four.reduce((t, q) => t + q.value * q.share, 0) };
}
export function twice(low: ArrayLike<number>) {
  const out = new Float32Array(HEAT * HEAT);
  for (let r = 0; r < HEAT; r++) for (let c = 0; c < HEAT; c++) out[r * HEAT + c] = twiceCell(low, r, c).value;
  return out;
}

/** Bicubic reading as PyTorch does it: four cells per direction, with these shares. */
const A = -0.75;
const near = (t: number) => ((A + 2) * t - (A + 3)) * t * t + 1;
const far = (t: number) => ((A * t - 5 * A) * t + 8 * A) * t - 4 * A;
function cubic(n: number) {
  return Array.from({ length: n }, (_, i) => {
    const at = ((i + 0.5) * HEAT) / n - 0.5;
    const base = Math.floor(at);
    const t = at - base;
    return { cells: [-1, 0, 1, 2].map((k) => Math.min(HEAT - 1, Math.max(0, base + k))), shares: [far(t + 1), near(t), near(1 - t), far(2 - t)] };
  });
}
/** A heatmap stretched to the size of its box in the resized photo, one value per pixel. */
export function stretch(heat: ArrayLike<number>, box: Box) {
  const [bw, bh] = [Math.max(1, box[2] - box[0]), Math.max(1, box[3] - box[1])];
  const [w, h] = [Math.ceil(bw), Math.ceil(bh)];
  const [xs, ys] = [cubic(w), cubic(h)];
  const wide = new Float64Array(HEAT * w);
  for (let r = 0; r < HEAT; r++) for (let i = 0; i < w; i++) wide[r * w + i] = xs[i].cells.reduce((t, c, k) => t + heat[r * HEAT + c] * xs[i].shares[k], 0);
  const data = new Float32Array(w * h);
  for (let j = 0; j < h; j++) {
    const { cells: c, shares: s } = ys[j];
    for (let i = 0; i < w; i++) data[j * w + i] = wide[c[0] * w + i] * s[0] + wide[c[1] * w + i] * s[1] + wide[c[2] * w + i] * s[2] + wide[c[3] * w + i] * s[3];
  }
  return { data, w, h, bw, bh };
}
export function hottest(data: ArrayLike<number>) {
  let best = 0;
  for (let i = 1; i < data.length; i++) if (data[i] > data[best]) best = i;
  return best;
}
/** The peak of a stretched heatmap, and where that is in the resized photo. */
export function place(s: ReturnType<typeof stretch>, box: Box) {
  const k = hottest(s.data);
  const [col, row] = [k % s.w, Math.floor(k / s.w)];
  return { col, row, x: ((col + 0.5) * s.bw) / s.w + box[0], y: ((row + 0.5) * s.bh) / s.h + box[1], score: s.data[k] };
}

export interface Joint {
  x: number;
  y: number;
  /** The height of the peak. Not a share: it can be below 0 or far above 1. */
  score: number;
}
export interface Person {
  index: number;
  /** Always 1: the only name this network knows is "person". */
  label: number;
  score: number;
  /** In the photo, and in the size the model reads. */
  box: Box;
  inner: Box;
  joints: Joint[];
  level: number;
  proposal: { box: Box; score: number; level: number; row: number; col: number; anchor: Box };
}
export function buildPeople(photo: Pack<PhotoMeta>): Person[] {
  const { from, level } = photo.meta;
  const [boxes, inner, scores, points, props] = ['boxes', 'resizedBoxes', 'scores', 'points', 'proposals'].map((n) => photo.get(n).data);
  const four = (a: Float32Array, i: number, w = 4, o = 0) => Array.from(a.subarray(i * w + o, i * w + o + 4)) as Box;
  return from.map((f, i) => ({
    index: i,
    label: 1,
    score: scores[i],
    box: four(boxes, i),
    inner: four(inner, i),
    joints: Array.from({ length: JOINTS }, (_, j) => {
      const o = (i * JOINTS + j) * 3;
      return { x: points[o], y: points[o + 1], score: points[o + 2] };
    }),
    level: level[i] + 1,
    proposal: { box: four(props, f, 13), score: props[f * 13 + 4], level: props[f * 13 + 5], row: props[f * 13 + 6], col: props[f * 13 + 7], anchor: four(props, f, 13, 9) },
  }));
}
