import type { Pack } from '../../../engine/pack.ts';
import { sigmoid } from '../../../engine/math.ts';
import { normalise } from '../../../engine/conv.ts';

/** The sums behind the phone networks (MobileNet V3, MNASNet, EfficientNetV2): widen, filter each map alone, dials, narrow. */

export type CurveName = 'relu' | 'hardswish' | 'silu' | 'hardsigmoid' | 'sigmoid';
export const CURVES: Record<CurveName, (x: number) => number> = {
  relu: (x) => Math.max(0, x),
  hardsigmoid: (x) => Math.min(6, Math.max(0, x + 3)) / 6,
  hardswish: (x) => (x * Math.min(6, Math.max(0, x + 3))) / 6,
  sigmoid,
  silu: (x) => x * sigmoid(x),
};
export const CURVE_NAMES: Record<CurveName, string> = { relu: 'ReLU', hardswish: 'Hardswish', silu: 'SiLU', hardsigmoid: 'hard sigmoid', sigmoid: 'sigmoid' };

export interface Count {
  weights: number;
  mults: number;
}
export interface BlockMeta {
  group: number;
  in: number;
  wide: number;
  out: number;
  kernel: number;
  stride: number;
  /** Side of the maps that come in, and of the maps after the filter. */
  from: number;
  side: number;
  shortcut: boolean;
  widen: boolean;
  /** Numbers in the small middle layer behind the dials. 0 means no dials. */
  squeeze: number;
  curve: CurveName;
  cost: Record<'widen' | 'depth' | 'dials' | 'narrow', Count>;
}
export interface Why {
  channels: number[];
  average: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export interface Run {
  probs: number[];
  best: [index: number, probability: number];
}
export interface PhotoInfo {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
}
export interface ModelInfo {
  photos: Array<{ id: string; best: number; credit: string }>;
  names: Record<string, string>;
  mean: number[];
  std: number[];
}

export const add = (a: ArrayLike<number>) => {
  let t = 0;
  for (let i = 0; i < a.length; i++) t += a[i];
  return t;
};
export const mean = (a: ArrayLike<number>) => add(a) / a.length;
export const total = (b: BlockMeta, what: keyof Count) => Object.values(b.cost).reduce((t, c) => t + c[what], 0);

/** The cells under a k × k filter at one stop, padded with 0 so that the filter fits at the edge. */
export function patch(map: ArrayLike<number>, side: number, k: number, stride: number, row: number, col: number): number[] {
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
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let s = 0;
      for (let y = 0; y < k; y++) {
        const iy = r * stride - p + y;
        if (iy < 0 || iy >= side) continue;
        for (let x = 0; x < k; x++) {
          const ix = c * stride - p + x;
          if (ix >= 0 && ix < side) s += map[iy * side + ix] * w[y * k + x];
        }
      }
      out[r * n + c] += s;
    }
}

/** A layer's weights for the drawn channels, and batch norm as a line: slope × sum + shift. */
export interface Line {
  weight: (r: number) => Float32Array;
  slope: Float32Array;
  shift: Float32Array;
}
export const rowsOf = (pack: Pack<unknown>, name: string) => {
  const a = pack.get(name);
  const k = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
};
export const lineOf = (pack: Pack<unknown>, name: string): Line => {
  const rows = rowsOf(pack, name);
  return { weight: (r) => rows[r], slope: pack.get(`${name}.slope`).data, shift: pack.get(`${name}.shift`).data };
};
export const norm = (map: Float32Array, l: Line, r: number) => map.map((v) => v * l.slope[r] + l.shift[r]);

/** The first layer, calculated from the photo: a 3 × 3 filter over three colours, 2 pixels at a time. */
export function firstLayer(model: Pack<ModelInfo>, photo: Pack<unknown>, side: number, curve: CurveName) {
  const input = normalise(photo.get('pixels').data, model.meta.mean, model.meta.std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * side * side, (c + 1) * side * side));
  const line = lineOf(model, 'conv1');
  const maps = Array.from(line.slope, (_, f) => {
    const out = new Float32Array((side / 2) ** 2);
    planes.forEach((p, c) => slide(out, p, side, line.weight(f).subarray(c * 9, c * 9 + 9), 3, 2));
    return norm(out, line, f).map(CURVES[curve]);
  });
  return { planes, line, maps, curve };
}

/** One block for one photo. The filters, the dials of the drawn channels, the turned maps and the shortcut sums are calculated
 *  here. The results of the 1×1 layers were saved from PyTorch, because they need all channels. */
export function buildSplit(model: Pack<unknown>, photo: Pack<unknown>, i: number, b: BlockMeta, before: Float32Array[], small: CurveName, gate: CurveName) {
  const f = CURVES[b.curve];
  const widen = b.widen ? lineOf(model, `b${i}.widen`) : null;
  const depth = lineOf(model, `b${i}.depth`);
  const raw = widen && Array.from(widen.slope, (_, r) => photo.get(`b${i}.wide${r}`).data);
  const read = raw ? raw.map((w) => w.map(f)) : before;
  const dw = read.map((map, r) => {
    const out = new Float32Array(b.side * b.side);
    slide(out, map, b.from, depth.weight(r), b.kernel, b.stride);
    return norm(out, depth, r).map(f);
  });
  const dials = b.squeeze ? buildDials(model, photo, i, dw, small, gate) : null;
  const turned = dials ? dw.map((map, r) => map.map((v) => v * dials.each[r].dial)) : dw;
  const narrow = lineOf(model, `b${i}.narrow`);
  const change = Array.from(narrow.slope, (_, r) => photo.get(`b${i}.change${r}`).data);
  const result: Float32Array[] = b.shortcut ? change.map((c, r) => c.map((v, k) => v + before[r][k])) : change;
  return { ...b, index: i, input: before, widenLine: widen, raw, read, depth, dw, dials, turned, narrow, change, result };
}
export type Split = ReturnType<typeof buildSplit>;

/** The two small layers behind the dials. */
function buildDials(model: Pack<unknown>, photo: Pack<unknown>, i: number, dw: Float32Array[], small: CurveName, gate: CurveName) {
  const fc1 = rowsOf(model, `b${i}.fc1`);
  const fc2 = rowsOf(model, `b${i}.fc2`);
  const [bias1, bias2] = [model.get(`b${i}.fc1.bias`).data, model.get(`b${i}.fc2.bias`).data];
  const others = photo.get(`b${i}.others`).data;
  const means = dw.map(mean);
  const hidden = fc1.map((w, j) => {
    const drawn = means.reduce((t, v, r) => t + v * w[r], 0);
    const sum = drawn + others[j] + bias1[j];
    return { drawn, others: others[j], bias: bias1[j], sum, value: CURVES[small](sum) };
  });
  const each = fc2.map((w, r) => {
    const terms = hidden.map((h, j) => h.value * w[j]);
    const sum = add(terms) + bias2[r];
    return { average: means[r], terms, bias: bias2[r], sum, dial: CURVES[gate](sum) };
  });
  return { hidden, each, all: photo.get(`b${i}.dials`).data, small, gate };
}
export type Dials = NonNullable<Split['dials']>;

/** The largest error of a map stored with 16 bits: half a step. */
const steps = new WeakMap<Float32Array, number>();
function halfStep(map: Float32Array) {
  let s = steps.get(map);
  if (s === undefined) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of map) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    steps.set(map, (s = (hi - lo) / 65535 / 2));
  }
  return s;
}

/** One value of a 1×1 layer, taken apart: what each drawn map adds, what all other maps add together, and the line after it. */
export function takeApart(sources: Float32Array[], l: Line, r: number, after: Float32Array, k: number) {
  const w = l.weight(r);
  const parts = sources.map((s, j) => ({ value: s[k], weight: w[j], adds: s[k] * w[j] }));
  const sum = (after[k] - l.shift[r]) / l.slope[r];
  const others = sum - parts.reduce((t, p) => t + p.adds, 0);
  // The maps are stored with 16 bits, and a small slope makes that error larger. Show only the digits that are right.
  const error = halfStep(after) / Math.abs(l.slope[r]) + sources.reduce((t, s, j) => t + halfStep(s) * Math.abs(w[j]), 0);
  return { parts, sum, others, digits: Math.max(0, Math.min(3, Math.floor(-Math.log10(error * 1.5)))) };
}
