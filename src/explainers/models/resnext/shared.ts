/** Maths and data types that ResNeXt, Wide ResNet and RegNet share. No React here: check.mjs runs this file in Node. */
import { normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export interface PhotoInfo {
  id: string;
  best: number;
  credit: string;
}
export interface BaseModel {
  photos: PhotoInfo[];
  names: Record<string, string>;
  mean: number[];
  std: number[];
}
export interface Why {
  channels: number[];
  average: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export interface BasePhoto {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
}
/** Weights and multiplications of the three layers in the middle path of a block. */
export interface Cost {
  weights: [number, number, number];
  ops: [number, number, number];
}
/** One real run of PyTorch: shares of the listed classes, and the best answer of all 1,000. */
export interface Run {
  probs: ArrayLike<number>;
  best: [index: number, share: number];
}

export const add = (a: ArrayLike<number>) => {
  let t = 0;
  for (let i = 0; i < a.length; i++) t += a[i];
  return t;
};
export const mean = (a: ArrayLike<number>) => add(a) / a.length;
export const relu = (map: Float32Array) => map.map((v) => (v > 0 ? v : 0));

type Source = { get: Pack<unknown>['get'] };
export const rowsOf = (pack: Source, name: string) => {
  const a = pack.get(name);
  const k = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
};
/** Maps that were saved one by one, as `name0`, `name1`, and so on. */
export const mapsOf = (pack: Source, name: string, n: number) => Array.from({ length: n }, (_, r) => pack.get(`${name}${r}`).data);

/** A layer's weights for its drawn channels, and batch norm as a line: slope × sum + shift. */
export interface Line {
  weight: (r: number) => Float32Array;
  slope: Float32Array;
  shift: Float32Array;
}
export const readLine = (pack: Source, name: string): Line => {
  const rows = rowsOf(pack, name);
  return { weight: (r) => rows[r], slope: pack.get(`${name}.slope`).data, shift: pack.get(`${name}.shift`).data };
};
export const norm = (map: Float32Array, l: Line, r: number) => map.map((v) => v * l.slope[r] + l.shift[r]);

/** The cells under a k × k filter at one stop. Outside the map counts as 0. */
export function patch(map: Float32Array, side: number, k: number, stride: number, row: number, col: number): number[] {
  const p = (k - 1) / 2;
  return Array.from({ length: k * k }, (_, i) => {
    const r = row * stride - p + Math.floor(i / k);
    const c = col * stride - p + (i % k);
    return r < 0 || c < 0 || r >= side || c >= side ? 0 : map[r * side + c];
  });
}
/** Adds one map times one k × k filter into `out`, as nn.Conv2d does for one pair of channels. */
export function slide(out: Float32Array, map: Float32Array, side: number, w: ArrayLike<number>, k: number, stride: number) {
  const n = Math.ceil(side / stride);
  const p = (k - 1) / 2;
  const wide = side + 2 * p;
  const padded = new Float32Array(wide * wide);
  for (let r = 0; r < side; r++) padded.set(map.subarray(r * side, r * side + side), (r + p) * wide + p);
  for (let i = 0; i < k * k; i++) {
    const v = w[i];
    const from = Math.floor(i / k) * wide + (i % k);
    for (let r = 0; r < n; r++) for (let c = 0, at = from + r * stride * wide, to = r * n; c < n; c++, at += stride, to++) out[to] += v * padded[at];
  }
}
/** 1×1 convolution for one output channel: every input map times its weight, added up. */
export function mix(maps: Float32Array[], w: ArrayLike<number>) {
  const out = new Float32Array(maps[0].length);
  maps.forEach((m, j) => {
    const v = w[j];
    for (let i = 0; i < out.length; i++) out[i] += m[i] * v;
  });
  return out;
}
/** 3 × 3 max pooling, 2 cells at a time, as nn.MaxPool2d(3, 2, padding=1) does. */
export function maxPool(map: Float32Array, side: number) {
  const n = side / 2;
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let best = -Infinity;
      for (let y = Math.max(0, r * 2 - 1); y <= Math.min(side - 1, r * 2 + 1); y++) for (let x = Math.max(0, c * 2 - 1); x <= Math.min(side - 1, c * 2 + 1); x++) best = Math.max(best, map[y * side + x]);
      out[r * n + c] = best;
    }
  return out;
}
/** Skip layers of the first block read every second cell when they make maps smaller. */
export const everySecond = (map: Float32Array, side: number, stride: number) => {
  if (stride === 1) return map;
  const n = side / stride;
  return Float32Array.from({ length: n * n }, (_, i) => map[Math.floor(i / n) * stride * side + (i % n) * stride]);
};

export interface Stem {
  /** Red, green and blue as the network gets them. */
  planes: Float32Array[];
  line: Line;
  /** Side of the filters. */
  k: number;
  /** Every map of the first layer, after batch norm and ReLU. */
  maps: Float32Array[];
}
/** The first layer, calculated from the photo: a convolution that moves 2 pixels at a time, batch norm and ReLU. */
export function runStem(model: Pack<BaseModel>, photo: Source, k: number): Stem {
  const { mean: m, std } = model.meta;
  const input = normalise(photo.get('pixels').data, m, std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * 224 * 224, (c + 1) * 224 * 224));
  const line = readLine(model, 'conv1');
  const maps = Array.from(line.slope, (_, f) => {
    const out = new Float32Array(112 * 112);
    planes.forEach((p, c) => slide(out, p, 224, line.weight(f).subarray(c * k * k, (c + 1) * k * k), k, 2));
    return relu(norm(out, line, f));
  });
  return { planes, line, k, maps };
}

/** One value of a 1×1 convolution, taken apart: what each drawn map adds, and what all other maps add together. `after` is the
 *  value after batch norm, so the full sum is found by going back along its line. */
export function takeApart(sources: Float32Array[], l: Line, r: number, after: number, k: number) {
  const w = l.weight(r);
  const parts = sources.map((s, j) => ({ value: s[k], weight: w[j], adds: s[k] * w[j] }));
  const sum = (after - l.shift[r]) / l.slope[r];
  return { parts, sum, others: sum - parts.reduce((t, p) => t + p.adds, 0) };
}
/** The same for a filter that looks at a window: what each drawn map adds, and the rest of the sum. */
export function takeWindow(sources: Float32Array[], side: number, stride: number, l: Line, r: number, after: number, row: number, col: number) {
  const w = l.weight(r);
  const parts = sources.map((s, j) => {
    const cells = patch(s, side, 3, stride, row, col);
    const weights = w.subarray(j * 9, j * 9 + 9);
    return { cells, weights, adds: cells.reduce((t, v, i) => t + v * weights[i], 0) };
  });
  const sum = (after - l.shift[r]) / l.slope[r];
  return { parts, sum, others: sum - parts.reduce((t, p) => t + p.adds, 0) };
}

/** Reads one saved run. `at` counts runs from the first. */
export function readRun(photo: Source, key: string, at: number): Run {
  const probs = photo.get(key).data;
  const n = probs.length / photo.get(`${key}.best`).data.length;
  return { probs: probs.subarray(at * n, at * n + n), best: [photo.get(`${key}.best`).data[at], photo.get(`${key}.share`).data[at]] };
}

/** The value nearly all others stay under, so a few strong cells do not turn the rest pale. */
export function strong(maps: Float32Array[]) {
  const some: number[] = [];
  const step = Math.max(1, Math.floor(maps.reduce((t, m) => t + m.length, 0) / 12000));
  for (const m of maps) for (let i = 0; i < m.length; i += step) if (m[i]) some.push(Math.abs(m[i]));
  return some.sort((a, b) => a - b)[Math.floor(some.length * 0.975)] || 1;
}
/** A large map drawn very small: neighbouring cells are averaged, because skipping cells would look like noise. */
export function shrink(map: Float32Array, side: number, to: number) {
  const k = side / to;
  if (k <= 1) return map;
  const out = new Float32Array(to * to);
  for (let i = 0; i < map.length; i++) out[Math.floor(Math.floor(i / side) / k) * to + Math.floor((i % side) / k)] += map[i] / (k * k);
  return out;
}
export const count = (v: number) => v.toLocaleString('en');
