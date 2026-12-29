import type { Pack } from '../../engine/pack.ts';
import type { DigitClip, Report } from '../wav2letter/data.ts';

export interface Meta {
  rate: number;
  hop: number;
  chars: string[];
  mels: number;
  hidden: number;
  heads: number;
  ffn: number;
  layers: number;
  kernel: number;
  /** The ten numbers drawn everywhere, and the ten channels drawn in the convolution of each block. */
  dims: number[];
  chans: number[][];
  clips: Array<DigitClip & { steps: number; ways: Record<string, string> }>;
  parts: Record<'start' | 'ff' | 'att' | 'conv' | 'norm' | 'end', number>;
  params: number;
  /** Share of wrong words with a part switched off: known voices, new voice. */
  tests: Record<string, [number, number]>;
  tested: number;
  report: Report;
  torch: string;
}
export const ROWS = 10;
export const keySize = (m: Meta) => m.hidden / m.heads;

/** One of ten rows of a saved [block, row, step] array. */
export const row = (clip: Pack<unknown>, name: string, block: number, r: number) => {
  const a = clip.get(name);
  const T = a.shape[2];
  return a.data.subarray((block * a.shape[1] + r) * T, (block * a.shape[1] + r + 1) * T);
};
const vector = (m: Meta, clip: Pack<unknown>, name: 'q' | 'k', block: number, head: number, t: number) => {
  const a = clip.get(name);
  const d = keySize(m);
  const from = (block * a.shape[1] + t) * a.shape[2] + head * d;
  return a.data.subarray(from, from + d);
};
/** Attention of one head: every step against every step. */
export function attention(m: Meta, clip: Pack<unknown>, block: number, head: number) {
  const T = clip.get('q').shape[1];
  const d = keySize(m);
  const scores = new Float32Array(T * T);
  const shares = new Float32Array(T * T);
  const keys = Array.from({ length: T }, (_, t) => vector(m, clip, 'k', block, head, t));
  for (let t = 0; t < T; t++) {
    const q = vector(m, clip, 'q', block, head, t);
    let top = -Infinity;
    for (let j = 0; j < T; j++) {
      let s = 0;
      for (let i = 0; i < d; i++) s += q[i] * keys[j][i];
      scores[t * T + j] = s / Math.sqrt(d);
      top = Math.max(top, scores[t * T + j]);
    }
    let total = 0;
    for (let j = 0; j < T; j++) total += shares[t * T + j] = Math.exp(scores[t * T + j] - top);
    for (let j = 0; j < T; j++) shares[t * T + j] /= total;
  }
  return { scores, shares, query: (t: number) => vector(m, clip, 'q', block, head, t), key: (t: number) => keys[t] };
}
/** Everything one block adds to one number. */
export function blockSum(model: Pack<Meta>, clip: Pack<unknown>, block: number, r: number, t: number) {
  const before = block ? row(clip, 'out', block - 1, r)[t] : clip.get('start').data[r * clip.get('start').shape[1] + t];
  const [ff1, att, conv, ff2] = ['ff1', 'att', 'conv', 'ff2'].map((n) => row(clip, n, block, r)[t]);
  const sum = before + ff1 + att + conv + ff2;
  const s = clip.get('stats');
  const T = s.shape[2];
  const out = ((sum - s.data[block * 2 * T + t]) / s.data[(block * 2 + 1) * T + t]) * model.get('g').data[block * ROWS + r] + model.get('b').data[block * ROWS + r];
  return { before, ff1, att, conv, ff2, sum, out, real: row(clip, 'out', block, r)[t] };
}
const gated = (v: number, g: number) => v / (1 + Math.exp(-g));
/** The convolution of one block for one channel: a gate, a window over 15 steps, evening out, and SiLU. */
export function windowSum(m: Meta, model: Pack<Meta>, clip: Pack<unknown>, block: number, r: number, t: number) {
  const value = row(clip, 'value', block, r);
  const gate = row(clip, 'gate', block, r);
  const half = (m.kernel - 1) / 2;
  const inputs = Float32Array.from({ length: m.kernel }, (_, i) => (value[t - half + i] === undefined ? 0 : gated(value[t - half + i], gate[t - half + i])));
  const w = model.get('deep.w').data.subarray((block * ROWS + r) * m.kernel, (block * ROWS + r + 1) * m.kernel);
  const one = (n: string) => model.get(n).data[block * ROWS + r];
  const products = inputs.map((v, i) => v * w[i]);
  const bias = one('deep.b');
  const deep = products.reduce((a, v) => a + v, 0) + bias;
  const even = ((deep - one('bn.mean')) / one('bn.std')) * one('bn.g') + one('bn.b');
  return { half, value: value[t], gate: 1 / (1 + Math.exp(-gate[t])), inputs, weights: w, products, bias, deep, even, out: even / (1 + Math.exp(-even)), real: { deep: row(clip, 'deep', block, r)[t], even: row(clip, 'even', block, r)[t] } };
}
export const silu = (v: number) => v / (1 + Math.exp(-v));
