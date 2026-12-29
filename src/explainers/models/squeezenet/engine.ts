import type { Pack } from '../../engine/pack.ts';

/** SqueezeNet 1.1 as torchvision builds it. The paper counts conv1 as the first layer, so the modules are 2 to 9. */
export interface FireInfo {
  name: string;
  /** Maps coming in, maps after the squeeze, and maps made by each of the two expand halves. */
  from: number;
  squeeze: number;
  half: number;
  side: number;
  /** Side of the maps after pooling, when a pooling layer follows. */
  pooled?: number;
}
const f = (n: number, from: number, squeeze: number, half: number, side: number, pooled?: number): FireInfo => ({ name: `fire ${n}`, from, squeeze, half, side, pooled });
export const FIRES: FireInfo[] = [
  f(2, 64, 16, 64, 55),
  f(3, 128, 16, 64, 55, 27),
  f(4, 128, 32, 128, 27),
  f(5, 256, 32, 128, 27, 13),
  f(6, 256, 48, 192, 13),
  f(7, 384, 48, 192, 13),
  f(8, 384, 64, 256, 13),
  f(9, 512, 64, 256, 13),
];
export const CONV1 = { out: 64, size: 3, stride: 2, side: 111, pooled: 55 };
export const CLASSES = 1000;

/** One half of one fire module switched off. */
export type Half = 'one' | 'three';
export interface Cut {
  fire: number;
  half: Half;
}
/** Every layer's result for one picture. "Raw" results are from before ReLU. Maps lie one after another. */
export interface Run {
  input: Float32Array;
  conv1: Float32Array;
  pool1: Float32Array;
  fires: Array<{ squeeze: Float32Array; expand: Float32Array; out: Float32Array; pool?: Float32Array }>;
  conv10: Float32Array;
  scores: Float32Array;
}
export interface Weights {
  [layer: string]: { w: Float32Array; b: Float32Array };
}
export const LAYERS = ['conv1', ...FIRES.flatMap((_, i) => [`squeeze${i}`, `one${i}`, `three${i}`]), 'conv10'];
export const readWeights = (pack: Pack<unknown>): Weights => Object.fromEntries(LAYERS.map((k) => [k, { w: pack.get(`${k}.weight`).data, b: pack.get(`${k}.bias`).data }]));

export const relu = (x: Float32Array): Float32Array => {
  const y = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] > 0 ? x[i] : 0;
  return y;
};

/** 1×1 convolution: every place on its own, a weighted sum through the stack of maps. */
export function conv1x1(x: Float32Array, cells: number, { w, b }: Weights[string]): Float32Array {
  const outs = b.length;
  const ins = x.length / cells;
  const y = new Float32Array(outs * cells);
  for (let o = 0; o < outs; o++) {
    const at = o * cells;
    y.fill(b[o], at, at + cells);
    // Eight maps at a time, for speed. The order of adding changes only the last digits.
    let i = 0;
    for (; i + 8 <= ins; i += 8) {
      const a = i * cells;
      const k = o * ins + i;
      const w0 = w[k];
      const w1 = w[k + 1];
      const w2 = w[k + 2];
      const w3 = w[k + 3];
      const w4 = w[k + 4];
      const w5 = w[k + 5];
      const w6 = w[k + 6];
      const w7 = w[k + 7];
      for (let p = 0; p < cells; p++) {
        const q = a + p;
        y[at + p] +=
          w0 * x[q] + w1 * x[q + cells] + w2 * x[q + 2 * cells] + w3 * x[q + 3 * cells] + w4 * x[q + 4 * cells] + w5 * x[q + 5 * cells] + w6 * x[q + 6 * cells] + w7 * x[q + 7 * cells];
      }
    }
    for (; i < ins; i++) for (let p = 0; p < cells; p++) y[at + p] += w[o * ins + i] * x[i * cells + p];
  }
  return y;
}

/** 3×3 convolution. `pad` puts a border of zeros around every map. */
export function conv3x3(x: Float32Array, side: number, { w, b }: Weights[string], stride: number, pad: number): Float32Array {
  const outs = b.length;
  const ins = x.length / (side * side);
  const s = side + 2 * pad;
  let src = x;
  if (pad) {
    src = new Float32Array(ins * s * s);
    for (let i = 0; i < ins; i++) for (let r = 0; r < side; r++) src.set(x.subarray((i * side + r) * side, (i * side + r + 1) * side), (i * s + r + pad) * s + pad);
  }
  const n = Math.floor((s - 3) / stride) + 1;
  const y = new Float32Array(outs * n * n);
  for (let o = 0; o < outs; o++) {
    const at = o * n * n;
    y.fill(b[o], at, at + n * n);
    for (let i = 0; i < ins; i++) {
      const k = (o * ins + i) * 9;
      const [w0, w1, w2, w3, w4, w5, w6, w7, w8] = [w[k], w[k + 1], w[k + 2], w[k + 3], w[k + 4], w[k + 5], w[k + 6], w[k + 7], w[k + 8]];
      for (let r = 0; r < n; r++) {
        let a = (i * s + r * stride) * s;
        let c1 = a + s;
        let c2 = c1 + s;
        const row = at + r * n;
        for (let c = 0; c < n; c++, a += stride, c1 += stride, c2 += stride)
          y[row + c] += w0 * src[a] + w1 * src[a + 1] + w2 * src[a + 2] + w3 * src[c1] + w4 * src[c1 + 1] + w5 * src[c1 + 2] + w6 * src[c2] + w7 * src[c2 + 1] + w8 * src[c2 + 2];
      }
    }
  }
  return y;
}

/** The largest value of every 3 by 3 window, moving 2 cells at a time. */
export function pool(x: Float32Array, side: number): Float32Array {
  const maps = x.length / (side * side);
  const n = Math.floor((side - 3) / 2) + 1;
  const y = new Float32Array(maps * n * n);
  for (let m = 0; m < maps; m++)
    for (let r = 0; r < n; r++)
      for (let c = 0; c < n; c++) {
        let best = -Infinity;
        for (let i = 0; i < 3; i++) {
          const a = (m * side + r * 2 + i) * side + c * 2;
          best = Math.max(best, x[a], x[a + 1], x[a + 2]);
        }
        y[(m * n + r) * n + c] = best;
      }
  return y;
}

/** Multiply-adds per step, to show honest progress. */
export const WORK = [
  CONV1.out * 3 * 9 * CONV1.side ** 2,
  ...FIRES.map((l) => (l.from * l.squeeze + l.squeeze * l.half * 10) * l.side ** 2),
  512 * CLASSES * 169,
];
export const TOTAL_WORK = WORK.reduce((t, v) => t + v, 0);

/** The whole network, one layer after the other. With a `cut`, `whole` is the full run of the same picture: everything before the
 *  switched-off half is the same, so it is taken from there. */
export function runSqueezeNet(weights: Weights, input: Float32Array, cut: Cut | null = null, whole: Run | null = null, onStep?: (done: number, layer: string) => void): Run {
  let done = 0;
  const step = (i: number, layer: string) => onStep?.((done += WORK[i]) / TOTAL_WORK, layer);
  const old = cut && whole;
  const conv1 = old ? old.conv1 : conv3x3(input, 224, weights.conv1, CONV1.stride, 0);
  const pool1 = old ? old.pool1 : pool(relu(conv1), CONV1.side);
  step(0, 'conv1');
  let x = pool1;
  const fires = FIRES.map((l, i) => {
    const kept = old && cut && i <= cut.fire ? old.fires[i] : null;
    if (kept && cut && i < cut.fire) {
      x = kept.pool ?? kept.out;
      step(i + 1, l.name);
      return kept;
    }
    const squeeze = kept ? kept.squeeze : conv1x1(x, l.side ** 2, weights[`squeeze${i}`]);
    const expand = kept ? kept.expand : new Float32Array(2 * l.half * l.side ** 2);
    if (!kept) {
      const thin = relu(squeeze);
      expand.set(conv1x1(thin, l.side ** 2, weights[`one${i}`]));
      expand.set(conv3x3(thin, l.side, weights[`three${i}`], 1, 1), expand.length / 2);
    }
    const out = relu(expand);
    if (cut?.fire === i) out.fill(0, cut.half === 'one' ? 0 : out.length / 2, cut.half === 'one' ? out.length / 2 : out.length);
    x = out;
    const pooled = l.pooled ? (x = pool(out, l.side)) : undefined;
    step(i + 1, l.name);
    return { squeeze, expand, out, pool: pooled };
  });
  const conv10 = conv1x1(x, 169, weights.conv10);
  const scores = Float32Array.from({ length: CLASSES }, (_, c) => {
    let s = 0;
    for (let i = 0; i < 169; i++) s += Math.max(0, conv10[c * 169 + i]);
    return s / 169;
  });
  step(9, 'conv10');
  return { input, conv1, pool1, fires, conv10, scores };
}
