import type { Pack } from '../../engine/pack.ts';
import { conv, grow, maps, relu, rescale, type Maps } from '../unet/nn.ts';

/** A small network as a list of layers, so that VAE and GAN share the running and the cards. */
export type Bend = 'relu' | 'leaky' | 'sigmoid' | 'none';
export interface Layer {
  /** PyTorch's name, and the name on the board. */
  id: string;
  name: string;
  /** dense: every number reads every number. conv: a sliding filter. grow: nn.ConvTranspose2d. */
  kind: 'dense' | 'conv' | 'grow';
  /** Shape of the result: maps, rows, cols. */
  out: [number, number, number];
  k: number;
  stride: number;
  pad: number;
  bend: Bend;
  norm?: boolean;
}
export const dense = (id: string, name: string, out: Layer['out'], bend: Bend, norm = false): Layer => ({ id, name, kind: 'dense', out, k: 1, stride: 1, pad: 0, bend, norm });
export const slide = (kind: 'conv' | 'grow', id: string, name: string, out: Layer['out'], bend: Bend, norm = false): Layer => ({ id, name, kind, out, k: 4, stride: 2, pad: 1, bend, norm });

export const BEND: Record<Bend, (v: number) => number> = { relu, leaky: (v) => (v > 0 ? v : 0.2 * v), sigmoid: (v) => 1 / (1 + Math.exp(-v)), none: (v) => v };
export interface Done {
  layer: Layer;
  from: Maps;
  /** Before and after rescaling and bending. */
  sum: Maps;
  out: Maps;
  /** Where its weights are in the pack. */
  key: string;
}
export function runLayer(p: Pack<unknown>, prefix: string, layer: Layer, x: Maps): Done {
  const key = `${prefix}${layer.id}`;
  const w = p.get(`${key}.weight`).data;
  const b = p.has(`${key}.bias`) ? p.get(`${key}.bias`).data : undefined;
  const [c, h, wide] = layer.out;
  let sum: Maps;
  if (layer.kind === 'conv') sum = conv(x, w, c, layer.k, layer.stride, layer.pad, b);
  else if (layer.kind === 'grow') sum = grow(x, w, c, layer.k, layer.stride, layer.pad, b);
  else {
    sum = maps(c, h, wide);
    const n = x.d.length;
    for (let o = 0; o < sum.d.length; o++) {
      let s = b ? b[o] : 0;
      for (let i = 0; i < n; i++) s += x.d[i] * w[o * n + i];
      sum.d[o] = s;
    }
  }
  const bend = BEND[layer.bend];
  // After a dense layer PyTorch may rescale each number (BatchNorm1d) or, once it is folded into maps, each map (BatchNorm2d).
  const out = layer.norm ? rescale(sum, p.get(`${key}.slope`).data, p.get(`${key}.shift`).data, bend) : { ...sum, d: sum.d.map(bend) };
  return { layer, from: x, sum, out, key };
}
export function runAll(p: Pack<unknown>, prefix: string, layers: Layer[], x: Maps): Done[] {
  const all: Done[] = [];
  for (const l of layers) {
    all.push(runLayer(p, prefix, l, x));
    x = all[all.length - 1].out;
  }
  return all;
}

export interface Product {
  value: number;
  weight: number;
}
/** Every product of one number of a dense layer. */
export const readDense = (d: Done, weight: Float32Array, o: number): Product[] => Array.from(d.from.d, (value, i) => ({ value, weight: weight[o * d.from.d.length + i] }));
