import { CONV1, FIRES, relu, type Half, type Run, type Weights } from './engine.ts';

export const ROWS = 10;
export const THIN = 4;
export interface LayerSize {
  name: string;
  weights: number;
  /** For a fire module: its three parts, and a plain 3×3 layer with the same maps in and out. */
  squeeze?: number;
  one?: number;
  three?: number;
  plain?: number;
}
export interface ModelMeta {
  photos: Array<{ id: string; credit: string }>;
  names: string[];
  /** The channels drawn as rows. */
  channels: { conv1: number[]; fires: Array<{ squeeze: number[]; expand: number[] }> };
  mean: number[];
  std: number[];
  layers: LayerSize[];
  total: number;
  sizes: Array<{ name: string; year: number; params: number; ops: number; top1: number; top5: number }>;
  /** On how many of the five photos the first answer stayed the same with one half of a module off, per module. */
  stay: Record<Half, number[]>;
  stride: number;
}

/** One map out of a layer's stack. */
export const mapOf = (stack: Float32Array, side: number, i: number) => stack.subarray(i * side * side, (i + 1) * side * side);

/** The values under a 3×3 filter at one stop. Outside the map counts as 0. */
export function windowOf(map: Float32Array, side: number, stride: number, pad: number, row: number, col: number): number[] {
  return Array.from({ length: 9 }, (_, i) => {
    const y = row * stride - pad + Math.floor(i / 3);
    const x = col * stride - pad + (i % 3);
    return y < 0 || x < 0 || y >= side || x >= side ? 0 : map[y * side + x];
  });
}
/** One map times one 3×3 kernel, at every stop. */
export function slide(map: Float32Array, side: number, kernel: Float32Array, stride: number, pad: number): Float32Array {
  const n = Math.floor((side + 2 * pad - 3) / stride) + 1;
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let s = 0;
      for (let i = 0; i < 3; i++)
        for (let j = 0; j < 3; j++) {
          const y = r * stride - pad + i;
          const x = c * stride - pad + j;
          if (y >= 0 && x >= 0 && y < side && x < side) s += map[y * side + x] * kernel[i * 3 + j];
        }
      out[r * n + c] = s;
    }
  return out;
}

/** What a fire module reads. */
export const intoFire = (run: Run, i: number) => (i === 0 ? run.pool1 : (run.fires[i - 1].pool ?? run.fires[i - 1].out));

export interface Pick {
  kind: 'squeeze' | 'expand' | 'conv10';
  fire: number;
  channel: number;
}
/** One filter with everything it reads and makes. */
export interface Source {
  input: Float32Array;
  side: number;
  maps: number;
  size: 1 | 3;
  /** The filter: `size` × `size` weights for each input map. */
  w: Float32Array;
  bias: number;
  out: Float32Array;
}
export function sourceOf(run: Run, weights: Weights, { kind, fire, channel }: Pick): Source {
  const l = FIRES[fire];
  const three = kind === 'expand' && channel >= l.half;
  const layer = kind === 'conv10' ? 'conv10' : kind === 'squeeze' ? `squeeze${fire}` : `${three ? 'three' : 'one'}${fire}`;
  const side = kind === 'conv10' ? 13 : l.side;
  const input = kind === 'conv10' ? run.fires[7].out : kind === 'squeeze' ? intoFire(run, fire) : relu(run.fires[fire].squeeze);
  const maps = input.length / side ** 2;
  const size = three ? 3 : 1;
  const own = three ? channel - l.half : channel;
  const n = maps * size * size;
  const { w, b } = weights[layer];
  const result = kind === 'conv10' ? run.conv10 : run.fires[fire][kind];
  return { input, side, maps, size, w: w.subarray(own * n, (own + 1) * n), bias: b[own], out: mapOf(result, side, channel) };
}

const FIVE = 5;
/** What the five strongest input maps add to a filter's result, and what all the others add together. */
export function mixOf({ input, side, maps, size, w }: Source) {
  const cells = side * side;
  const parts: Float32Array[] = [];
  for (let m = 0; m < maps; m++) {
    const map = mapOf(input, side, m);
    parts.push(size === 3 ? slide(map, side, w.subarray(m * 9, m * 9 + 9), 1, 1) : map.map((v) => v * w[m]));
  }
  const strength = parts.map((p) => p.reduce((t, v) => t + Math.abs(v), 0));
  const from = strength
    .map((_, i) => i)
    .sort((a, b) => strength[b] - strength[a])
    .slice(0, FIVE);
  const rest = new Float32Array(cells);
  parts.forEach((p, m) => {
    if (!from.includes(m)) for (let i = 0; i < cells; i++) rest[i] += p[i];
  });
  return { from, maps: from.map((m) => mapOf(input, side, m)), kernels: from.map((m) => w.subarray(m * size * size, (m + 1) * size * size)), parts: from.map((m) => parts[m]), rest };
}

/** The drawn part of a run, map by map. */
export function buildNet(meta: ModelMeta, weights: Weights, run: Run) {
  const rows = meta.channels.conv1;
  const input = [0, 1, 2].map((c) => mapOf(run.input, 224, c));
  const conv1 = rows.map((ch) => mapOf(run.conv1, CONV1.side, ch));
  return {
    input,
    kernels: rows.map((ch) => [0, 1, 2].map((c) => weights.conv1.w.subarray((ch * 3 + c) * 9, (ch * 3 + c + 1) * 9))),
    bias: rows.map((ch) => weights.conv1.b[ch]),
    conv1,
    relu1: conv1.map(relu),
    pool1: rows.map((ch) => mapOf(run.pool1, CONV1.pooled, ch)),
    fires: FIRES.map((l, i) => {
      const { squeeze, expand } = meta.channels.fires[i];
      const r = run.fires[i];
      return {
        squeeze: squeeze.map((ch) => relu(mapOf(r.squeeze, l.side, ch))),
        expand: expand.map((ch) => mapOf(r.expand, l.side, ch)),
        out: expand.map((ch) => mapOf(r.out, l.side, ch)),
        pool: l.pooled && r.pool ? expand.map((ch) => mapOf(r.pool!, l.pooled!, ch)) : null,
      };
    }),
  };
}
export type Net = ReturnType<typeof buildNet>;
