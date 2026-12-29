import { normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export const ROWS = 10;
export type Group = 'full' | 'conv';
/** Keep only the largest weights in one group of layers. `level` is a place in `keep`; level 0 is the whole network. */
export interface Cut {
  group: Group;
  level: number;
}
interface Run {
  probs: number[];
  best: [index: number, probability: number];
}
export interface ModelMeta {
  photos: Array<{ id: string; credit: string }>;
  names: Record<string, string>;
  /** Per convolution, the ten channels drawn as rows. */
  channels: number[][];
  mean: number[];
  std: number[];
  /** The eight layers with weights, first to last. */
  layers: Array<{ weights: number; bias: number; shape: number[] }>;
  total: number;
  keep: number[];
  kept: Record<Group, number[]>;
  /** On how many of the photos the first answer stays the same, per level. */
  stay: Record<Group, number[]>;
  sizes: Array<{ name: string; year: number; params: number; full: number; top1: number }>;
  top1: number;
  top5: number;
}
/** One fully connected neuron: its strongest inputs, and everything else as one number. */
export interface Unit {
  index: number;
  from: number[];
  value: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  /** Per later convolution and drawn channel, the five input maps that add most. */
  inputs: number[][][];
  neurons: Unit[][];
  cuts: Record<Group, Run[]>;
  /** Share of neurons at 0 after ReLU, in fc6 and fc7. */
  zeros: number[];
}

export interface ConvInfo {
  name: string;
  size: number;
  stride: number;
  pad: number;
  from: number;
  out: number;
  side: number;
  /** Side of the map after pooling, when a pooling layer follows. */
  pooled?: number;
}
export const CONVS: ConvInfo[] = [
  { name: 'conv1', size: 11, stride: 4, pad: 2, from: 3, out: 64, side: 55, pooled: 27 },
  { name: 'conv2', size: 5, stride: 1, pad: 2, from: 64, out: 192, side: 27, pooled: 13 },
  { name: 'conv3', size: 3, stride: 1, pad: 1, from: 192, out: 384, side: 13 },
  { name: 'conv4', size: 3, stride: 1, pad: 1, from: 384, out: 256, side: 13 },
  { name: 'conv5', size: 3, stride: 1, pad: 1, from: 256, out: 256, side: 13, pooled: 6 },
];
export const FULLS = [
  { name: 'fc6', from: 9216, out: 4096 },
  { name: 'fc7', from: 4096, out: 4096 },
  { name: 'fc8', from: 4096, out: 1000 },
];

type Shape = Pick<ConvInfo, 'size' | 'stride' | 'pad'>;
/** The values under the filter at one stop. Outside the map counts as 0. */
export function windowOf(map: Float32Array, side: number, { size, stride, pad }: Shape, row: number, col: number): number[] {
  return Array.from({ length: size * size }, (_, i) => {
    const y = row * stride - pad + Math.floor(i / size);
    const x = col * stride - pad + (i % size);
    return y < 0 || x < 0 || y >= side || x >= side ? 0 : map[y * side + x];
  });
}
/** One input map times one kernel, at every stop. */
export function slide(map: Float32Array, side: number, kernel: Float32Array, shape: Shape): Float32Array {
  const { size, stride, pad } = shape;
  const n = Math.floor((side + 2 * pad - size) / stride) + 1;
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let s = 0;
      for (let i = 0; i < size; i++) {
        const y = r * stride - pad + i;
        if (y < 0 || y >= side) continue;
        for (let j = 0; j < size; j++) {
          const x = c * stride - pad + j;
          if (x >= 0 && x < side) s += map[y * side + x] * kernel[i * size + j];
        }
      }
      out[r * n + c] = s;
    }
  return out;
}
export const relu = (map: Float32Array) => map.map((v) => Math.max(0, v));
/** The largest value of every 3 by 3 window, moving 2 cells at a time (nn.MaxPool2d(3, stride=2)). */
export function pool(map: Float32Array, side: number): Float32Array {
  const n = Math.floor((side - 3) / 2) + 1;
  return Float32Array.from({ length: n * n }, (_, i) => Math.max(...windowOf(map, side, { size: 3, stride: 2, pad: 0 }, Math.floor(i / n), i % n)));
}

const split = (data: Float32Array, size: number) => Array.from({ length: data.length / size }, (_, i) => data.subarray(i * size, i * size + size));

/** Everything the picture draws for one photo. conv1, every ReLU and every pooling are calculated here; the rest is from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const input = split(normalise(photo.get('pixels').data, m.mean, m.std), 224 * 224);
  const kernels = split(model.get('conv0.weight').data, 121);
  const bias = CONVS.map((_, i) => model.get(`conv${i}.bias`).data);
  /** conv1 per filter and colour, before the three are added. */
  const parts = m.channels[0].map((_, r) => input.map((plane, c) => slide(plane, 224, kernels[r * 3 + c], CONVS[0])));
  const conv = CONVS.map((l, i) => (i === 0 ? parts.map((p, r) => p[0].map((v, k) => v + p[1][k] + p[2][k] + bias[0][r])) : split(photo.get(`conv${i}`).data, l.side ** 2)));
  const relus = conv.map((maps) => maps.map(relu));
  const pools = relus.map((maps, i) => (CONVS[i].pooled ? maps.map((v) => pool(v, CONVS[i].side)) : null));
  return { input, kernels, bias, parts, conv, relu: relus, pool: pools, full: FULLS.map((_, i) => photo.get(`fc${i}`).data) };
}
export type Net = ReturnType<typeof buildNet>;

/** How one filter of a later layer makes its map: the five strongest input maps, all others together, and the bias. */
export function mixOf(photo: Pack<PhotoMeta>, layer: number, row: number) {
  const l = CONVS[layer];
  const before = CONVS[layer - 1];
  const side = before.pooled ?? before.side;
  const from = photo.meta.inputs[layer - 1][row];
  const at = row * from.length;
  const maps = split(photo.get(`conv${layer}.maps`).data, side * side).slice(at, at + from.length);
  const kernels = split(photo.get(`conv${layer}.kernels`).data, l.size ** 2).slice(at, at + from.length);
  return { from, side, maps, kernels, parts: maps.map((v, i) => slide(v, side, kernels[i], l)), rest: split(photo.get(`conv${layer}.rest`).data, side * side)[row] };
}
/** The running total of one neuron: after each listed input, after all others, and after the bias. */
export function totals(u: Unit): number[] {
  let t = 0;
  return [...u.value.map((v, i) => v * u.weight[i]), u.rest, u.bias].map((v) => (t += v));
}
