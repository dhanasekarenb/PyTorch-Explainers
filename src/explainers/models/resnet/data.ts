import { CONV1, conv1Map, normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export const ROWS = 10;
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string }>;
  sizes: Array<{ depth: number; blocks: number[]; kind: string; params: number; top1: number }>;
  blocks: Array<{ name: string; in: number; mid: number; out: number; stride: number; projection: boolean }>;
  names: Record<string, string>;
  /** The ten first-layer filters and, per stage, the ten channels drawn as rows. */
  filters: number[];
  channels: number[][];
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
interface OffRun {
  probs: number[];
  best: [index: number, probability: number];
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  off: Record<'shortcut' | 'change', OffRun[]>;
}
export type Cut = { block: number; path: 'shortcut' | 'change' } | null;

/** Everything the picture draws for one photo. The first three layers are calculated here; the blocks were saved from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const input = normalise(photo.get('pixels').data, m.mean, m.std);
  const weight = model.get('conv1.weight').data;
  const bn = ['weight', 'bias', 'mean', 'var'].map((k) => model.get(`bn1.${k}`).data);
  const n = CONV1.out;
  const conv = m.filters.map((f) => conv1Map(input, 224, weight, f));
  const relu = conv.map((map, r) => {
    const f = m.filters[r];
    const s = bn[0][f] / Math.sqrt(bn[3][f] + 1e-5);
    return map.map((v) => Math.max(0, (v - bn[2][f]) * s + bn[1][f]));
  });
  const pool = relu.map((map) => {
    const out = new Float32Array(56 * 56);
    for (let r = 0; r < 56; r++)
      for (let c = 0; c < 56; c++) {
        let best = 0;
        for (let y = r * 2 - 1; y <= r * 2 + 1; y++) for (let x = c * 2 - 1; x <= c * 2 + 1; x++) if (y >= 0 && x >= 0 && y < n && x < n) best = Math.max(best, map[y * n + x]);
        out[r * 56 + c] = best;
      }
    return out;
  });
  const rows = (name: string) => {
    const a = photo.get(name);
    const k = a.shape[1] * a.shape[2];
    return Array.from({ length: ROWS }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const blocks = m.blocks.map((b, i) => ({ ...b, width: b.out, side: photo.get(`b${i}.out`).shape[1], change: rows(`b${i}.change`), out: rows(`b${i}.out`), skip: b.projection ? rows(`b${i}.skip`) : rows(`b${i - 1}.out`) }));
  return { input, weight, conv, relu, pool, blocks };
}
export type Net = ReturnType<typeof buildNet>;

export const STAGES = [
  [0, 1, 2],
  [3, 4, 5, 6],
  [7, 8, 9, 10, 11, 12],
  [13, 14, 15],
];
export const stageOf = (block: number) => STAGES.findIndex((s) => s.includes(block));
