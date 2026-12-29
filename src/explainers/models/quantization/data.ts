import { normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export const WIDE = 10;
export const THIN = 5;
/** Where the 256 whole numbers of a layer sit: one step is `scale`, and `zero` is the whole number that means 0. */
export interface Steps {
  scale: number;
  zero: number;
}
export interface LayerWeights {
  scale: number;
  /** Largest whole number among the weights, without its sign. */
  top: number;
  count: number;
  filters: number;
}
export type Part = 'widen' | 'filter' | 'narrow';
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
  grids: Record<'in' | 'wide' | 'filtered' | 'change' | 'out', Steps>;
  weights: { widen: LayerWeights | null; filter: LayerWeights; narrow: LayerWeights };
}
export interface Offer {
  name: string;
  size: number;
  from: number;
  top1: number;
  fromTop1: number;
}
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string }>;
  groups: number[][];
  blocks: Block[];
  first: LayerWeights;
  last: LayerWeights;
  head: { scale: number };
  grids: Record<'input' | 'first' | 'last' | 'average' | 'score', Steps>;
  counts: { weights: number; biases: number; layers: number };
  /** Bytes, measured on disk: the 8-bit file, the decimal file, and the decimal file after we rounded it. */
  files: { eight: number; decimal: number; ours: number };
  offers: Offer[];
  names: Record<string, string>;
  /** Which maps are drawn: per block for the wide layers, per group for the thin ones, and of the last layer. */
  wide: number[][];
  thin: number[][];
  lastMaps: number[];
  mean: number[];
  std: number[];
}
export interface Run {
  probs: number[];
  best: [index: number, probability: number];
}
/** All whole numbers: the average of a map as stored, its weight, the rest of the sum, the bias and the stored score. */
export interface Why {
  channels: number[];
  average: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export type Bits = 8 | 6 | 4 | 3 | 2;
/** One scale for a whole layer, or one for each of its filters. */
export type Per = 'layer' | 'filter';
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  bits: Record<string, Record<Per, Run>>;
  /** The same weights with decimal sums and no rounding of the maps. */
  twin: Run;
  /** torchvision's decimal file, and the same file rounded to 8 bits by us. */
  fair: { classes: number[]; before: Run; after: Run };
}
export const runOf = (p: PhotoMeta, bits: Bits, per: Per): Run | null => (bits === 8 ? null : p.bits[bits][per]);

/** Rounds to the nearest whole number, and halves to the even one, as PyTorch does. */
export function nearest(v: number): number {
  const f = Math.floor(v);
  const d = v - f;
  return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 === 0 ? f : f + 1;
}
export const clampByte = (v: number) => Math.min(255, Math.max(0, v));
/** A decimal becomes one of the 256 whole numbers. */
export const toWhole = (v: number, s: Steps) => clampByte(nearest(v / s.scale) + s.zero);
/** The decimal a whole number stands for. */
export const toDecimal = (q: number, s: Steps) => (q - s.zero) * s.scale;

/** Everything needed to finish a whole-number sum: from 32 bits back to 8. */
export interface Finish {
  factor: number;
  zero: number;
}
export const finish = (total: number, f: Finish) => clampByte(nearest(total * f.factor) + f.zero);

/** Fewer bits: the steps on each side of 0. */
export const reach = (bits: Bits) => (bits === 8 ? 127 : 2 ** (bits - 1) - 1);
/** An 8-bit weight in fewer bits, where `top` is the largest weight that shares its scale. */
export const coarse = (w: number, bits: Bits, top: number) => (bits === 8 ? w : nearest((w * reach(bits)) / top) + 0);
/** The scale that goes with it. */
export const coarseScale = (scale: number, bits: Bits, top: number) => (bits === 8 ? scale : (top * scale) / reach(bits));
/** Bytes of all weights with `bits` bits each, and the biases with 32. */
export const sizeOf = (c: ModelMeta['counts'], bits: number) => (c.weights * bits) / 8 + c.biases * 4;

/** The 9 stored numbers under a 3×3 window. Outside the map counts as 0, which is stored as the zero point. */
export function under(map: Float32Array, side: number, stride: number, row: number, col: number, zero: number): number[] {
  return Array.from({ length: 9 }, (_, i) => {
    const r = row * stride - 1 + Math.floor(i / 3);
    const c = col * stride - 1 + (i % 3);
    return r < 0 || c < 0 || r >= side || c >= side ? zero : map[r * side + c];
  });
}
/** The exact 32-bit sums of a 3×3 filter over one map. */
export function filterMap(map: Float32Array, side: number, stride: number, w: Float32Array, zero: number): Float64Array {
  const n = Math.ceil(side / stride);
  const out = new Float64Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let s = 0;
      for (let y = 0; y < 3; y++) {
        const iy = r * stride - 1 + y;
        if (iy < 0 || iy >= side) continue;
        for (let x = 0; x < 3; x++) {
          const ix = c * stride - 1 + x;
          if (ix >= 0 && ix < side) s += (map[iy * side + ix] - zero) * w[y * 3 + x];
        }
      }
      out[r * n + c] = s;
    }
  return out;
}
/** The shortcut sum. Both sides have their own scale, so both are first brought to the scale of the result. */
export const addWhole = (a: number, sa: Steps, b: number, sb: Steps, out: Steps) => clampByte(nearest(((a - sa.zero) * sa.scale + (b - sb.zero) * sb.scale) / out.scale) + out.zero);

/** One 1×1 sum: every map of the layer before at one spot, times its weight, all in whole numbers. */
export interface Mix {
  row: number;
  col: number;
  inputs: Float32Array;
  weights: Float32Array;
  zeroIn: number;
  bias: number;
  end: Finish;
}
export const mixSum = (m: Mix) => m.inputs.reduce((t, v, i) => t + (v - m.zeroIn) * m.weights[i], 0) + m.bias;

/** Everything the picture draws for one photo, as the stored whole numbers. The rounding of the photo, the first layer, the
 *  depthwise filters and the shortcut sums are calculated here. The 1×1 layers read all maps, so their results were saved. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const rows = (p: Pack<unknown>, name: string) => {
    const a = p.get(name);
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const layer = (name: string, w: LayerWeights, from: Steps, to: Steps) => ({
    ...w,
    weight: rows(model, `${name}.weight`),
    bias: model.get(`${name}.bias`).data,
    hist: model.get(`${name}.hist`).data,
    histOf: (bits: Bits) => model.get(`${name}.hist${bits}`).data,
    /** The largest weight of each drawn filter, for a scale of its own. */
    tops: model.get(`${name}.top`).data,
    from,
    to,
    end: { factor: (from.scale * w.scale) / to.scale, zero: to.zero },
  });
  type Layer = ReturnType<typeof layer>;
  const mixes = (name: string, l: Layer, side: number): Mix[] => {
    const at = photo.get(`${name}.at`).data;
    return rows(photo, `${name}.in`).map((inputs, r) => ({ row: Math.floor(at[r] / side), col: at[r] % side, inputs, weights: l.weight[r], zeroIn: l.from.zero, bias: l.bias[r], end: l.end }));
  };

  const real = normalise(photo.get('pixels').data, m.mean, m.std);
  const planes = [0, 1, 2].map((c) => real.subarray(c * 224 * 224, (c + 1) * 224 * 224));
  const input = planes.map((p) => p.map((v) => toWhole(v, m.grids.input)));
  const first = layer('first', m.first, m.grids.input, m.grids.first);
  const sums = first.weight.map((w, r) => {
    const parts = input.map((p, c) => filterMap(p, 224, 2, w.subarray(c * 9, c * 9 + 9), m.grids.input.zero));
    return parts[0].map((v, i) => v + parts[1][i] + parts[2][i] + first.bias[r]);
  });
  const conv = sums.map((s) => Float32Array.from(s, (v) => finish(v, first.end)));

  let before: Float32Array[] = [];
  const blocks = m.blocks.map((b, i) => {
    const g = b.grids;
    const wide = b.widens ? rows(photo, `wide${i}`) : conv;
    const layers = {
      widen: b.weights.widen && layer(`widen${i}`, b.weights.widen, g.in, g.wide),
      filter: layer(`filter${i}`, b.weights.filter, g.wide, g.filtered),
      narrow: layer(`narrow${i}`, b.weights.narrow, g.filtered, g.change),
    };
    const f = layers.filter;
    const sums = wide.map((map, r) => filterMap(map, b.sideIn, b.stride, f.weight[r], g.wide.zero).map((v) => v + f.bias[r]));
    const filtered = sums.map((s) => Float32Array.from(s, (v) => finish(v, f.end)));
    const change = rows(photo, `change${i}`);
    const input = before;
    const out = b.shortcut ? change.map((map, r) => map.map((v, k) => addWhole(input[r][k], g.in, v, g.change, g.out))) : change;
    before = out;
    return { ...b, layers, input, wideMaps: wide, sums, filtered, change, outMaps: out, widenMix: layers.widen && mixes(`widen${i}`, layers.widen, b.sideIn), narrowMix: mixes(`narrow${i}`, layers.narrow, b.side) };
  });
  const last = layer('last', m.last, m.blocks[16].grids.out, m.grids.last);
  return { real: planes, input, first, sums, conv, blocks, last: { layer: last, maps: rows(photo, 'last'), mix: mixes('last', last, 7), average: photo.get('average').data } };
}
export type Net = ReturnType<typeof buildNet>;
export type NetBlock = Net['blocks'][number];
export type Layer = Net['first'];
export const groupOf = (m: ModelMeta, block: number) => m.groups.findIndex((g) => g.includes(block));
