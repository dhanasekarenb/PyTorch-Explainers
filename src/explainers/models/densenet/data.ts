import type { Pack } from '../../engine/pack.ts';
import { buildNet as buildFirst, type ModelMeta as FirstMeta, type PhotoMeta as FirstPhoto, type Why } from '../resnet/data.ts';

export const ROWS = 10;
export type Mode = 'one' | 'rest';
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string }>;
  sizes: Array<{ depth: number; blocks: number[]; growth: number; params: number; top1: number }>;
  compare: Array<{ name: string; params: number; top1: number; kept: number }>;
  /** The four dense blocks: layers, maps that come in, side of a map, and maps after the transition. */
  dense: Array<{ layers: number; in: number; side: number; end: number }>;
  growth: number;
  mid: number;
  names: Record<string, string>;
  /** Which maps are drawn: first filters, per block and layer, and after each transition. */
  filters: number[];
  channels: number[][][];
  ends: number[][];
  mean: number[];
  std: number[];
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  off: Record<Mode, Array<Array<{ probs: number[]; best: [index: number, probability: number] }>>>;
}
/** These new maps are 0 for everything after them: one layer, or that layer and the rest of its block. */
export type Cut = { block: number; layer: number; mode: Mode } | null;

/** Where the strongest cell of one drawn map came from. Its order is set by `how` in tools/explainers/densenet.py. */
export interface How {
  row: number;
  col: number;
  value: number;
  /** What the other middle maps added. */
  rest: number;
  /** The strongest middle map: its nine cells and their weights. */
  window: Float32Array;
  weight: Float32Array;
  /** The strongest of those nine cells, and the sum that made it: one part per earlier source. */
  place: number;
  z: number;
  slope: number;
  shift: number;
  sources: Float32Array;
}
function readHow(a: Float32Array): How {
  return { row: a[0], col: a[1], value: a[2], rest: a[3], window: a.subarray(4, 13), weight: a.subarray(13, 22), place: a[22], z: a[23], slope: a[24], shift: a[25], sources: a.subarray(26) };
}

/** Everything the picture draws for one photo. The first three layers are calculated here, as on the ResNet page, which starts
 *  with the same three layers. The rest was saved from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const start = { ...model, meta: { ...model.meta, blocks: [] } } as unknown as Pack<FirstMeta>;
  const first = buildFirst(start, photo as unknown as Pack<FirstPhoto>);
  const rows = (name: string) => {
    const a = photo.get(name);
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const blocks = model.meta.dense.map((b, k) => ({
    ...b,
    news: Array.from({ length: b.layers }, (_, i) => rows(`new${k}.${i}`)),
    how: Array.from({ length: b.layers }, (_, i) => rows(`how${k}.${i}`).map(readHow)),
  }));
  const ends = model.meta.dense.map((_, k) => {
    const a = photo.get(`end${k}`);
    return { side: a.shape[1], maps: rows(`end${k}`), wide: photo.has(`wide${k}`) ? rows(`wide${k}`) : null };
  });
  return { first, blocks, ends };
}
export type Net = ReturnType<typeof buildNet>;

/** How many maps are joined once `layers` layers of a block have run. */
export const joined = (m: ModelMeta, block: number, layers: number) => m.dense[block].in + m.growth * layers;
/** Which part made a map of the last block's pile. */
export const madeBy = (m: ModelMeta, map: number) => (map < m.dense[3].in ? 'transition 3' : `layer ${Math.floor((map - m.dense[3].in) / m.growth) + 1}`);
/** Average of a 2 by 2 window, as nn.AvgPool2d(2, 2) does. */
export const average4 = (map: Float32Array, side: number, row: number, col: number) => {
  const k = row * 2 * side + col * 2;
  return (map[k] + map[k + 1] + map[k + side] + map[k + side + 1]) / 4;
};
