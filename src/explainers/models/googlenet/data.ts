import { CONV1, conv1Map, normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export const ROWS = 10;
/** The four branches, in the order they are joined. The third is called 5×5 in the paper, but this model has 3×3 filters there. */
export const BRANCHES = ['1×1', '3×3', '“5×5”', 'Pool'];
/** Which branch each of the ten drawn maps belongs to. */
export const LANE = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3];
export const lanes = (j: number) => LANE.flatMap((l, r) => (l === j ? [r] : []));

export interface Module {
  name: string;
  in: number;
  side: number;
  /** Maps per branch. */
  out: number[];
  /** Maps after the 1×1 of the second and third branch. */
  mid: [number, number];
  /** Multiplications of its six convolutions, from the real weights: 1×1 | 1×1, 3×3 | 1×1, 3×3 | 1×1. */
  ops: number[];
}
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string }>;
  compare: Array<{ name: string; year: number; params: number; full: number; ops: number; top1: number; top5: number }>;
  modules: Module[];
  eps: number;
  names: Record<string, string>;
  /** Which maps are drawn: first filters, second and third layer, and per module and branch. */
  filters: number[];
  second: number[];
  third: number[];
  channels: number[][][];
  /** On how many of the five photos the answer stays the same without a branch. */
  stay: number[][];
}
export interface Why {
  channels: number[];
  average: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  /** Per module and branch: the real answer with the maps of that branch set to 0. */
  off: Array<Array<{ probs: number[]; best: [index: number, probability: number] }>>;
}
export type Cut = { module: number; branch: number } | null;

/** One explained cell: the sum, batch norm as slope × sum + shift, and the value after ReLU. */
interface Cell {
  row: number;
  col: number;
  z: number;
  slope: number;
  shift: number;
  value: number;
  /** What all inputs that are not listed added. */
  rest: number;
}
/** A 1×1 sum with its five biggest inputs. */
export interface One extends Cell {
  maps: number[];
  values: number[];
  weights: number[];
}
/** A 3×3 sum with the nine products of one strong input map. */
export interface Three extends Cell {
  map: number;
  place: number;
  window: number[];
  weight: number[];
}
// The order of the numbers is set by `one` and `three` in tools/explainers/googlenet.py.
const cell = (a: Float32Array): Cell => ({ row: a[0], col: a[1], z: a[2], slope: a[3], shift: a[4], value: a[5], rest: a[6] });
const readOne = (a: Float32Array): One => ({ ...cell(a), maps: [...a.subarray(7, 12)], values: [...a.subarray(12, 17)], weights: [...a.subarray(17, 22)] });
const readThree = (a: Float32Array): Three => ({ ...cell(a), map: a[7], place: a[8], window: [...a.subarray(9, 18)], weight: [...a.subarray(18, 27)] });

export interface Pooling {
  size: number;
  stride: number;
  pad: number;
}
export const POOL: Pooling = { size: 3, stride: 2, pad: 0 };
export const POOL_LAST: Pooling = { size: 2, stride: 2, pad: 0 };
export const POOL_BRANCH: Pooling = { size: 3, stride: 1, pad: 1 };
/** Pooling after a module, by its index. */
export const AFTER: Record<number, Pooling> = { 1: POOL, 6: POOL_LAST };

export const poolSide = (side: number, p: Pooling) => Math.ceil((side + 2 * p.pad - p.size) / p.stride) + 1;
/** The cells one window covers; null outside the map. */
export function windowOf(map: Float32Array, side: number, p: Pooling, row: number, col: number): Array<number | null> {
  return Array.from({ length: p.size * p.size }, (_, i) => {
    const y = row * p.stride - p.pad + Math.floor(i / p.size);
    const x = col * p.stride - p.pad + (i % p.size);
    return y < 0 || x < 0 || y >= side || x >= side ? null : map[y * side + x];
  });
}
/** Max pooling as nn.MaxPool2d(ceil_mode=True) does it. All maps here are after ReLU, so nothing is below 0. */
export function maxPool(map: Float32Array, side: number, p: Pooling): Float32Array {
  const n = poolSide(side, p);
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let best = 0;
      for (let y = Math.max(0, r * p.stride - p.pad); y < Math.min(side, r * p.stride - p.pad + p.size); y++)
        for (let x = Math.max(0, c * p.stride - p.pad); x < Math.min(side, c * p.stride - p.pad + p.size); x++) best = Math.max(best, map[y * side + x]);
      out[r * n + c] = best;
    }
  return out;
}

/** What the first layer really gets: the model rescales its input, so a pixel of 0 to 255 becomes −1 to 1. */
export const modelInput = (pixels: Float32Array) => normalise(pixels, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
/** Batch norm of one first-layer map, as a line. */
export function firstLine(model: Pack<ModelMeta>, filter: number) {
  const [w, b, mean, vari] = ['weight', 'bias', 'mean', 'var'].map((k) => model.get(`bn1.${k}`).data[filter]);
  return { slope: w / Math.sqrt(vari + model.meta.eps), mean, shift: b };
}

/** Everything the picture draws for one photo. The browser calculates the first layer and all poolings; the rest is saved from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const rows = (name: string) => {
    const a = photo.get(name);
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const input = modelInput(photo.get('pixels').data);
  const weight = model.get('conv1.weight').data;
  const conv1 = m.filters.map((f) => conv1Map(input, 224, weight, f));
  const relu1 = conv1.map((map, r) => {
    const { slope, mean, shift } = firstLine(model, m.filters[r]);
    return map.map((v) => Math.max(0, (v - mean) * slope + shift));
  });
  const pool1 = relu1.map((a) => maxPool(a, CONV1.out, POOL));
  const conv3 = rows('conv3');
  const modules = m.modules.map((b, i) => {
    const one = rows(`one${i}`).map(readOne);
    const three = rows(`three${i}`).map(readThree);
    const src = rows(`src${i}`);
    return {
      ...b,
      total: b.out.reduce((t, v) => t + v, 0),
      out: b.out,
      maps: rows(`out${i}`),
      /** The middle column by row: nothing for the first branch, 1×1 results, then pooled inputs. */
      middle: [null, null, null, ...rows(`mid${i}`), ...src.map((s) => maxPool(s, b.side, POOL_BRANCH))] as Array<Float32Array | null>,
      src: [...Array<null>(8).fill(null), ...src] as Array<Float32Array | null>,
      one,
      three: [null, null, null, ...three, null, null] as Array<Three | null>,
    };
  });
  const after = Object.fromEntries(Object.entries(AFTER).map(([i, p]) => [i, modules[+i].maps.map((a) => maxPool(a, modules[+i].side, p))]));
  return {
    input,
    weight,
    conv1,
    relu1,
    pool1,
    conv2: rows('conv2'),
    conv2One: rows('conv2.one').map(readOne),
    conv3,
    conv3Three: rows('conv3.three').map(readThree),
    pool2: conv3.map((a) => maxPool(a, 56, POOL)),
    modules,
    after,
    average: modules[8].maps.map((a) => a.reduce((t, v) => t + v, 0) / a.length),
  };
}
export type Net = ReturnType<typeof buildNet>;

/** Which branch of a module made a joined map. */
export function branchOf(out: number[], map: number): number {
  let end = 0;
  return out.findIndex((n) => map < (end += n));
}
/** Multiplications of the second or third branch, with the 1×1 first and without it. */
export function saving(b: Module, branch: 1 | 2) {
  const cells = b.side * b.side;
  const [mid, out] = [b.mid[branch - 1], b.out[branch]];
  return { reduce: b.in * mid * cells, filter: mid * out * 9 * cells, straight: b.in * out * 9 * cells };
}
