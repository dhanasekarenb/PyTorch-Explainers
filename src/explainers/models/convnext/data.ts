import { normalise } from '../../engine/conv.ts';
import { gelu } from '../../engine/math.ts';
import type { Pack } from '../../engine/pack.ts';

export const ROWS = 10;
export interface Block {
  maps: number;
  wide: number;
  side: number;
  stage: number;
  /** All weights of the block, and of its parts: filter, layer norm, widen, narrow, scale. */
  weights: number;
  steps: [number, number, number, number, number];
  /** Smallest and largest learned scale over all maps. */
  scale: [number, number];
  /** Share of the 7×7 filters' weight (absolute values) that sits in their middle 3×3. */
  middle: number;
}
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string }>;
  blocks: Block[];
  /** Weights of one block of each network, counted from torchvision's models. */
  compare: { resnet: number; convnext: number; vit: number };
  sizes: Array<{ name: string; params: number; ops: number; file: number; top1: number }>;
  names: Record<string, string>;
  /** Which maps are drawn: per stage, and per block for the widened layer. */
  thin: number[][];
  wide: number[][];
  mean: number[];
  std: number[];
}
export interface Why {
  channels: number[];
  average: number[];
  normed: number[];
  slope: number[];
  shift: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export interface Run {
  probs: number[];
  best: [index: number, probability: number];
}
/** What is changed in one block: k3 keeps only the middle 3×3 of its 7×7 filters. */
export type Mode = 'k3' | 'change' | 'shortcut';
/** One changed block, or all 18 with smaller filters. */
export type Cut = { block: number; mode: Mode } | { block: 'all'; mode: 'k3' | 'k5' } | null;
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  /** Mean and spread of the 768 averages, for the last layer norm. */
  end: [mean: number, sd: number];
  off: Record<Mode, Run[]>;
  all: Record<'k3' | 'k5', Run>;
  /** The place [row, column] in every block, and in every shrinking layer, where all maps were saved. */
  spots: Array<[number, number]>;
  shrinkSpots: Array<[number, number]>;
}
export const runOf = (photo: PhotoMeta, cut: Cut): Run | null => (!cut ? null : cut.block === 'all' ? photo.all[cut.mode as 'k3' | 'k5'] : photo.off[cut.mode as Mode][cut.block]);

/** Stages and their first blocks. A shrinking layer stands before the first block of stages 2, 3 and 4. */
export const FIRST = [0, 3, 6, 15];
export const EPS = 1e-6;

/** One sum over many inputs at one place. */
export interface Mix {
  row: number;
  col: number;
  inputs: Float32Array;
  weights: Float32Array;
  bias: number;
}
export const mixSum = (m: Mix) => m.inputs.reduce((t, v, i) => t + v * m.weights[i], 0) + m.bias;

/** The 49 values under a 7×7 window. Outside the map counts as 0. */
export function under(map: Float32Array, side: number, row: number, col: number): number[] {
  return Array.from({ length: 49 }, (_, i) => {
    const r = row - 3 + Math.floor(i / 7);
    const c = col - 3 + (i % 7);
    return r < 0 || c < 0 || r >= side || c >= side ? 0 : map[r * side + c];
  });
}
/** One map through one 7×7 filter. */
export function filterMap(map: Float32Array, side: number, w: Float32Array, bias: number): Float32Array {
  const out = new Float32Array(side * side);
  for (let r = 0; r < side; r++)
    for (let c = 0; c < side; c++) {
      let s = bias;
      for (let y = Math.max(0, 3 - r); y < Math.min(7, side + 3 - r); y++)
        for (let x = Math.max(0, 3 - c); x < Math.min(7, side + 3 - c); x++) s += map[(r - 3 + y) * side + c - 3 + x] * w[y * 7 + x];
      out[r * side + c] = s;
    }
  return out;
}
/** The 16 values of one 4×4 patch of one colour. */
export const patchOf = (plane: Float32Array, row: number, col: number) => Array.from({ length: 16 }, (_, i) => plane[(row * 4 + (i >> 2)) * 224 + col * 4 + (i & 3)]);

/** What layer norm takes away and divides by: mean and spread of a list of values. */
export function spread(v: ArrayLike<number>): [mean: number, sd: number] {
  let mean = 0;
  for (let i = 0; i < v.length; i++) mean += v[i];
  mean /= v.length;
  let s = 0;
  for (let i = 0; i < v.length; i++) s += (v[i] - mean) ** 2;
  return [mean, Math.sqrt(s / v.length + EPS)];
}

const memo = <T>(make: () => T) => {
  let v: T | undefined;
  return () => (v ??= make());
};

/** Everything the picture draws for one photo. Filters, layer norms, GELU, scales and shortcut sums are calculated here.
 *  The layers that read all maps were saved from PyTorch, and can be redone in full at one place per block. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const rows = (p: Pack<unknown>, name: string) => {
    const a = p.get(name);
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const normed = (maps: Float32Array[], mean: Float32Array, sd: Float32Array, line: (r: number) => [number, number]) =>
    maps.map((map, r) => {
      const [slope, shift] = line(r);
      return map.map((v, i) => ((v - mean[i]) / sd[i]) * slope + shift);
    });

  const input = normalise(photo.get('pixels').data, m.mean, m.std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * 224 * 224, (c + 1) * 224 * 224));
  const patchWeight = rows(model, 'patch.weight');
  const patchBias = model.get('patch.bias').data;
  const patchLine = rows(model, 'patch.line');
  const patchRaw = patchWeight.map((w, r) =>
    Float32Array.from({ length: 56 * 56 }, (_, i) => planes.reduce((t, p, c) => t + patchOf(p, Math.floor(i / 56), i % 56).reduce((a, v, k) => a + v * w[c * 16 + k], 0), patchBias[r])),
  );
  const patchMean = photo.get('patch.mean').data;
  const patchSd = photo.get('patch.sd').data;
  const patch = normed(patchRaw, patchMean, patchSd, (r) => [patchLine[r][0], patchLine[r][1]]);

  let before: Float32Array[] = patch;
  const shrinks: Array<{ maps: Float32Array[]; side: number; from: number; to: number; row: number; col: number; mix: (r: number) => Mix }> = [];
  const blocks = m.blocks.map((b, i) => {
    if (b.stage > 0 && FIRST[b.stage] === i) {
      const s = b.stage - 1;
      const [row, col] = photo.meta.shrinkSpots[s];
      const inputs = photo.get(`shrink${s}.in`).data;
      const w = rows(model, `shrink${s}.weight`);
      const bias = model.get(`shrink${s}.bias`).data;
      before = rows(photo, `shrink${s}`);
      shrinks.push({ maps: before, side: b.side, from: b.maps / 2, to: b.maps, row, col, mix: (r) => ({ row, col, inputs, weights: w[r], bias: bias[r] }) });
    }
    const channels = m.thin[b.stage];
    const weight = rows(model, `filter${i}.weight`);
    const bias = model.get(`filter${i}.bias`).data;
    const mean = photo.get(`mean${i}`).data;
    const sd = photo.get(`sd${i}`).data;
    const lines = model.get(`norm${i}`).data;
    const input = before;
    const filtered = input.map((map, r) => filterMap(map, b.side, weight[r], bias[r]));
    const norm = normed(filtered, mean, sd, (r) => [lines[channels[r] * 2], lines[channels[r] * 2 + 1]]);
    const wide = rows(photo, `wide${i}`);
    const active = wide.map((map) => map.map(gelu));
    const narrow = rows(photo, `narrow${i}`);
    const scale = model.get(`scale${i}`).data;
    const change = narrow.map((map, r) => map.map((v) => v * scale[r]));
    const out = change.map((map, r) => map.map((v, k) => v + input[r][k]));
    before = out;

    /** All maps at one place: after the filter, after layer norm, and after GELU. */
    const [row, col] = photo.meta.spots[i];
    const spot = memo(() => {
      const f = photo.get(`spot${i}.filter`).data;
      const [mu, s] = spread(f);
      return { row, col, filtered: f, mean: mu, sd: s, lines, norm: f.map((v, k) => ((v - mu) / s) * lines[k * 2] + lines[k * 2 + 1]), active: photo.get(`spot${i}.gelu`).data };
    });
    const widenW = memo(() => rows(model, `widen${i}.weight`));
    const narrowW = memo(() => rows(model, `narrow${i}.weight`));
    return {
      ...b,
      channels,
      wides: m.wide[i],
      input,
      filter: { weight, bias },
      filtered,
      norm,
      wideMaps: wide,
      active,
      narrow,
      scales: scale,
      change,
      out,
      spot,
      widenMix: (r: number): Mix => ({ row, col, inputs: spot().norm, weights: widenW()[r], bias: model.get(`widen${i}.bias`).data[r] }),
      narrowMix: (r: number): Mix => ({ row, col, inputs: spot().active, weights: narrowW()[r], bias: model.get(`narrow${i}.bias`).data[r] }),
    };
  });
  return {
    planes,
    patch: { weight: patchWeight, bias: patchBias, line: patchLine, raw: patchRaw, mean: patchMean, sd: patchSd, maps: patch },
    shrinks,
    blocks,
    average: before.map((map) => map.reduce((a, v) => a + v, 0) / map.length),
  };
}
export type Net = ReturnType<typeof buildNet>;
export type NetBlock = Net['blocks'][number];
