import { normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export const ROWS = 10;
export const SIDE = 224;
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
  /** The eleven layers with weights, first to last. */
  layers: Array<{ weights: number; bias: number; shape: number[] }>;
  total: number;
  /** The experiment: which share of one layer's maps is removed. The first is 0. */
  remove: number[];
  /** Per convolution and share: on how many photos the first answer stays the same. */
  stay: number[][];
  family: Array<{ name: string; year: number; convs: number[]; params: number; full: number; ops: number; top1: number; top5: number }>;
  /** Per convolution, measured in PyTorch: a middle cell, and the first and last pixel that reach it. */
  fields: Array<[cell: number, first: number, last: number]>;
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
  /** Per later convolution: the input maps that add most to each drawn channel, and which input maps are stored. */
  inputs: Array<{ sets: number[][]; stored: number[] }>;
  neurons: Unit[][];
  /** Per convolution: the real answers with its strongest maps removed, and how strong each drawn map is (0 is the strongest). */
  off: Array<{ runs: Run[]; rank: number[] }>;
  zeros: number[];
}

export interface ConvInfo {
  name: string;
  from: number;
  out: number;
  side: number;
  /** Side of the map after pooling, when a pooling layer follows. */
  pooled?: number;
}
export const CONVS: ConvInfo[] = [
  { name: 'conv1', from: 3, out: 64, side: 224, pooled: 112 },
  { name: 'conv2', from: 64, out: 128, side: 112, pooled: 56 },
  { name: 'conv3', from: 128, out: 256, side: 56 },
  { name: 'conv4', from: 256, out: 256, side: 56, pooled: 28 },
  { name: 'conv5', from: 256, out: 512, side: 28 },
  { name: 'conv6', from: 512, out: 512, side: 28, pooled: 14 },
  { name: 'conv7', from: 512, out: 512, side: 14 },
  { name: 'conv8', from: 512, out: 512, side: 14, pooled: 7 },
];
export const FULLS = [
  { name: 'fc1', from: 25088, out: 4096 },
  { name: 'fc2', from: 4096, out: 4096 },
  { name: 'fc3', from: 4096, out: 1000 },
];
/** Multiplications per photo: a convolution uses its weights at every place, a fully connected layer uses them once. */
export const opsOf = (layer: number, weights: number) => weights * (CONVS[layer]?.side ?? 1) ** 2;

export interface Field {
  row: number;
  col: number;
  /** Side in pixels. The patch may reach past the edge of the photo, where there is only 0. */
  size: number;
}
/** The patch of the photo that can reach one cell, worked out backwards from the settings of the layers. */
export function fieldOf(layer: number, pooled: boolean, row: number, col: number): Field {
  let size = 1;
  const back = (kernel: number, stride: number, pad: number) => {
    row = row * stride - pad;
    col = col * stride - pad;
    size = (size - 1) * stride + kernel;
  };
  if (pooled) back(2, 2, 0);
  for (let i = layer; i >= 0; i--) {
    back(3, 1, 1);
    if (i && CONVS[i - 1].pooled) back(2, 2, 0);
  }
  return { row, col, size };
}

/** The nine values under a 3 by 3 filter whose middle is on this cell. Outside the map counts as 0. */
export function windowOf(map: Float32Array, side: number, row: number, col: number): number[] {
  return Array.from({ length: 9 }, (_, i) => {
    const y = row - 1 + Math.floor(i / 3);
    const x = col - 1 + (i % 3);
    return y < 0 || x < 0 || y >= side || x >= side ? 0 : map[y * side + x];
  });
}
/** One input map times one 3 by 3 kernel at every place, with a border of 0 (nn.Conv2d(..., 3, padding=1)). Adds onto `out`. */
export function slide(map: Float32Array, side: number, kernel: Float32Array, out = new Float32Array(side * side)): Float32Array {
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) {
      const w = kernel[i * 3 + j];
      const [dy, dx] = [i - 1, j - 1];
      for (let r = Math.max(0, -dy); r < Math.min(side, side - dy); r++) {
        const from = (r + dy) * side + dx;
        const to = r * side;
        for (let c = Math.max(0, -dx); c < Math.min(side, side - dx); c++) out[to + c] += map[from + c] * w;
      }
    }
  return out;
}
export const relu = (map: Float32Array) => map.map((v) => Math.max(0, v));
/** The largest value of every 2 by 2 square (nn.MaxPool2d(2, stride=2)). */
export function pool(map: Float32Array, side: number): Float32Array {
  const n = side / 2;
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      const a = 2 * r * side + 2 * c;
      out[r * n + c] = Math.max(map[a], map[a + 1], map[a + side], map[a + side + 1]);
    }
  return out;
}
const split = (data: Float32Array, size: number) => Array.from({ length: data.length / size }, (_, i) => data.subarray(i * size, i * size + size));

/** Everything the picture draws for one photo. conv1, every ReLU and every pooling are calculated here; the rest is from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const input = split(normalise(photo.get('pixels').data, m.mean, m.std), SIDE * SIDE);
  const filters = split(model.get('conv0.weight').data, 9);
  const firstBias = model.get('conv0.bias').data;
  /** Any of the 64 maps of the first convolution. */
  const first = (f: number) => {
    const out = new Float32Array(SIDE * SIDE).fill(firstBias[f]);
    input.forEach((plane, c) => slide(plane, SIDE, filters[f * 3 + c], out));
    return out;
  };
  const conv = CONVS.map((l, i) => (i ? split(photo.get(`conv${i}`).data, l.side ** 2) : m.channels[0].map(first)));
  const relus = conv.map((maps) => maps.map(relu));
  return {
    input,
    first,
    kernels: m.channels[0].map((f) => filters.slice(f * 3, f * 3 + 3)),
    bias: CONVS.map((_, i) => (i ? model.get(`conv${i}.bias`).data : Float32Array.from(m.channels[0], (f) => firstBias[f]))),
    conv,
    relu: relus,
    pool: relus.map((maps, i) => (CONVS[i].pooled ? maps.map((v) => pool(v, CONVS[i].side)) : null)),
    full: FULLS.map((_, i) => photo.get(`fc${i}`).data),
  };
}
export type Net = ReturnType<typeof buildNet>;

/** How one filter of a later layer makes its map: the four strongest input maps, all others together, and the bias. */
export function mixOf(net: Net, photo: Pack<PhotoMeta>, layer: number, row: number) {
  const { side } = CONVS[layer];
  const { sets, stored } = photo.meta.inputs[layer - 1];
  const from = sets[row];
  const all = layer > 1 ? split(photo.get(`conv${layer}.maps`).data, side * side) : [];
  const maps = from.map((f) => (layer > 1 ? all[stored.indexOf(f)] : pool(relu(net.first(f)), SIDE)));
  const kernels = split(photo.get(`conv${layer}.kernels`).data, 9).slice(row * from.length, (row + 1) * from.length);
  const parts = maps.map((v, i) => slide(v, side, kernels[i]));
  const bias = net.bias[layer][row];
  return { from, maps, kernels, parts, rest: net.conv[layer][row].map((v, k) => v - bias - parts.reduce((t, p) => t + p[k], 0)) };
}
/** The running total of one neuron: after each listed input, after all others, and after the bias. */
export function totals(u: Unit): number[] {
  let t = 0;
  return [...u.value.map((v, i) => v * u.weight[i]), u.rest, u.bias].map((v) => (t += v));
}
/** Weights of a stack of 3 by 3 layers and of the one filter that sees as far, with the same number of maps in and out. */
export const stackOf = (layers: number, maps: number) => {
  const reach = 2 * layers + 1;
  return { reach, small: layers * 9 * maps * maps, big: reach * reach * maps * maps };
};
