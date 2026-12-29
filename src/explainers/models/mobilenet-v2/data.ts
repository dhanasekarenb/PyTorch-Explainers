import { normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export const WIDE = 10;
export const THIN = 5;
export interface Count {
  weights: number;
  mults: number;
}
export interface Block {
  in: number;
  wide: number;
  out: number;
  stride: number;
  sideIn: number;
  side: number;
  /** The first block does not widen. */
  widens: boolean;
  shortcut: boolean;
  /** Counted while PyTorch ran them. `normal` is a normal 3×3 in place of the depthwise one, `plain` one normal 3×3 for the whole block. */
  cost: { block: Count; steps: [Count | null, Count, Count]; normal: Count; plain: Count };
}
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string }>;
  groups: number[][];
  blocks: Block[];
  whole: { real: Count; normal: Count };
  compare: Array<{ name: string; params: number; ops: number; top1: number; first: number }>;
  names: Record<string, string>;
  /** Which maps are drawn: per block for the wide layers, per group for the thin ones, and of the last layer. */
  wide: number[][];
  thin: number[][];
  last: number[];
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
export type Mode = 'shortcut' | 'change' | 'relu';
export interface Run {
  probs: number[];
  best: [index: number, probability: number];
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  /** Null where a block has no shortcut to take out. */
  off: Record<Mode, Array<Run | null>>;
}
/** One block runs without its shortcut, without its change, or with a ReLU6 added after its narrow layer. */
export type Cut = { block: number; mode: Mode } | null;

/** Batch norm in use is a line per map. */
export type Line = [slope: number, shift: number];
export const relu6 = (v: number) => Math.min(6, Math.max(0, v));

/** One 1×1 sum: every map of the layer before at one spot, times its weight. */
export interface Mix {
  row: number;
  col: number;
  inputs: Float32Array;
  weights: Float32Array;
  line: Line;
  /** The sum as PyTorch gave it. */
  saved: number;
}
export const mixSum = (m: Mix) => m.inputs.reduce((t, v, i) => t + v * m.weights[i], 0);

export const CONV = { stride: 2, pad: 1, out: 112 } as const;
/** The 9 values under a 3×3 window. Outside the map counts as 0. */
export function under(map: Float32Array, side: number, stride: number, row: number, col: number): number[] {
  return Array.from({ length: 9 }, (_, i) => {
    const r = row * stride - 1 + Math.floor(i / 3);
    const c = col * stride - 1 + (i % 3);
    return r < 0 || c < 0 || r >= side || c >= side ? 0 : map[r * side + c];
  });
}
/** One map through one 3×3 filter: what a depthwise convolution does with each map. */
export function filterMap(map: Float32Array, side: number, stride: number, w: Float32Array): Float32Array {
  const n = Math.ceil(side / stride);
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let s = 0;
      for (let y = 0; y < 3; y++) {
        const iy = r * stride - 1 + y;
        if (iy < 0 || iy >= side) continue;
        for (let x = 0; x < 3; x++) {
          const ix = c * stride - 1 + x;
          if (ix >= 0 && ix < side) s += map[iy * side + ix] * w[y * 3 + x];
        }
      }
      out[r * n + c] = s;
    }
  return out;
}

/** Everything the picture draws for one photo. The first layer, every depthwise filter and every shortcut sum are calculated
 *  here. The 1×1 layers read all maps, so their results were saved from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const rows = (p: Pack<unknown>, name: string) => {
    const a = p.get(name);
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const lines = (name: string) => rows(model, name).map((l) => [l[0], l[1]] as Line);
  const mixes = (name: string, weights: string, line: string, side: number): Mix[] => {
    const at = photo.get(`${name}.at`).data;
    const saved = photo.get(`${name}.sum`).data;
    const w = rows(model, weights);
    const l = lines(line);
    return rows(photo, `${name}.in`).map((inputs, r) => ({ row: Math.floor(at[r] / side), col: at[r] % side, inputs, weights: w[r], line: l[r], saved: saved[r] }));
  };

  const input = normalise(photo.get('pixels').data, m.mean, m.std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * 224 * 224, (c + 1) * 224 * 224));
  const convWeight = rows(model, 'conv1.weight');
  const convLine = lines('conv1.line');
  const conv = convWeight.map((w) => {
    const parts = planes.map((p, c) => filterMap(p, 224, CONV.stride, w.subarray(c * 9, c * 9 + 9)));
    return parts[0].map((v, i) => v + parts[1][i] + parts[2][i]);
  });
  const relu = conv.map((map, r) => map.map((v) => relu6(v * convLine[r][0] + convLine[r][1])));

  let before: Float32Array[] = [];
  const blocks = m.blocks.map((b, i) => {
    const wide = b.widens ? rows(photo, `wide${i}`) : relu;
    const weight = rows(model, `depth${i}.weight`);
    const line = lines(`depth${i}.line`);
    const raw = wide.map((map, r) => filterMap(map, b.sideIn, b.stride, weight[r]));
    const filtered = raw.map((map, r) => map.map((v) => relu6(v * line[r][0] + line[r][1])));
    const change = rows(photo, `change${i}`);
    const input = before;
    const out = b.shortcut ? change.map((map, r) => map.map((v, k) => v + input[r][k])) : change;
    before = out;
    return {
      ...b,
      input,
      wideMaps: wide,
      widen: b.widens ? mixes(`widen${i}`, `widen${i}.weight`, `widen${i}.line`, b.sideIn) : null,
      depth: { weight, line, raw },
      filtered,
      narrow: mixes(`narrow${i}`, `narrow${i}.weight`, `narrow${i}.line`, b.side),
      change,
      outMaps: out,
    };
  });
  const last = rows(photo, 'last');
  return {
    planes,
    convWeight,
    convLine,
    conv,
    relu,
    blocks,
    last: { maps: last, mix: mixes('last', 'last.weight', 'last.line', 7), average: last.map((map) => map.reduce((a, v) => a + v, 0) / map.length) },
  };
}
export type Net = ReturnType<typeof buildNet>;

export const groupOf = (m: ModelMeta, block: number) => m.groups.findIndex((g) => g.includes(block));
/** The same block with a normal filter in the middle: widen + normal 3×3 + narrow. */
export const withNormal = (b: Block, what: keyof Count) => (b.cost.steps[0]?.[what] ?? 0) + b.cost.normal[what] + b.cost.steps[2][what];
