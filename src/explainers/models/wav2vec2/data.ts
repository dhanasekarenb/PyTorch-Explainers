import { gelu } from '../../engine/math.ts';
import type { Pack } from '../../engine/pack.ts';

/** What the Wav2Vec2 and HuBERT exporters share: the seven convolutions and the twelve blocks. */
export interface FrontMeta {
  /** The ten channels drawn, per convolution. */
  channels: number[][];
  kernels: number[];
  strides: number[];
  lengths: number[];
  width: number;
  /** The ten of the 768 numbers drawn in every block. */
  dims: number[];
  clips: Array<{ id: string; words: string }>;
  seconds: number;
  rate: number;
  hop: number;
  params: number;
  frontParams: number;
}
export interface Meta extends FrontMeta {
  labels: string[];
  /** The block whose heads can be opened. */
  open: number;
  torch: string;
  hide: { width: number; every: number; runs: Record<string, number[][]> };
}
export const ROWS = 10;
export const WIDE = 768;
export const HEADS = 12;
export const KEY = 64;

const rowsOf = (a: { data: Float32Array; shape: number[] }) => Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * a.shape[1], (r + 1) * a.shape[1]));

export interface Block {
  before: Float32Array[];
  att: Float32Array[];
  ff: Float32Array[];
  out: Float32Array[];
  /** Mean and spread for both layer norms, per moment: mean 1, spread 1, mean 2, spread 2. */
  stats: Float32Array[];
}
export interface Front {
  steps: number;
  /** Straight after the convolution, and after GELU. */
  raw: Float32Array[][];
  conv: Float32Array[][];
  p: Float32Array[];
  pos: Float32Array[];
  start: Float32Array[];
  startStats: Float32Array[];
  blocks: Block[];
}
/** The first layer is evened out over the whole recording (group norm). Later ones are not. */
export function afterNorm(model: Pack<unknown>, clip: Pack<unknown>, row: number, v: number): number {
  return ((v - clip.get('gn.mean').data[row]) / clip.get('gn.std').data[row]) * model.get('gn.w').data[row] + model.get('gn.b').data[row];
}
export function buildFront(model: Pack<unknown>, clip: Pack<unknown>): Front {
  const raw = Array.from({ length: 7 }, (_, i) => rowsOf(clip.get(`conv${i}`)));
  const conv = raw.map((layer, i) => layer.map((row, r) => row.map((v) => gelu(i ? v : afterNorm(model, clip, r, v)))));
  const start = rowsOf(clip.get('in'));
  const blocks: Block[] = [];
  for (let i = 0; i < 12; i++)
    blocks.push({
      before: i ? blocks[i - 1].out : start,
      att: rowsOf(clip.get(`b${i}.att`)),
      ff: rowsOf(clip.get(`b${i}.ff`)),
      out: rowsOf(clip.get(`b${i}.out`)),
      stats: rowsOf(clip.get(`b${i}.stats`)),
    });
  return { steps: start[0].length, raw, conv, p: rowsOf(clip.get('p')), pos: rowsOf(clip.get('pos')), start, startStats: rowsOf(clip.get('in.stats')), blocks };
}

/** One value of a convolution: what the ten drawn inputs give, each on its own, and everything else together. */
export function convSum(model: Pack<FrontMeta>, sound: ArrayLike<number>, f: Front, layer: number, row: number, t: number) {
  const { kernels, strides } = model.meta;
  const k = kernels[layer];
  const from = t * strides[layer];
  const w = model.get(`conv${layer}.w`).data;
  const inputs = layer ? ROWS : 1;
  const parts = Array.from({ length: inputs }, (_, c) => {
    const src = layer ? f.conv[layer - 1][c] : sound;
    const values = Array.from({ length: k }, (_, i) => src[from + i]);
    const weights = Array.from(w.subarray((row * inputs + c) * k, (row * inputs + c + 1) * k));
    return { values, weights, sum: values.reduce((s, v, i) => s + v * weights[i], 0) };
  });
  const drawn = parts.reduce((s, p) => s + p.sum, 0);
  const raw = f.raw[layer][row][t];
  return { from, k, parts, drawn, rest: raw - drawn, raw, out: f.conv[layer][row][t] };
}

/** The first and last sound sample that one step of a layer can see. */
export function reach(meta: FrontMeta, layer: number, t: number): [number, number] {
  let a = t;
  let b = t;
  for (let i = layer; i >= 0; i--) {
    a *= meta.strides[i];
    b = b * meta.strides[i] + meta.kernels[i] - 1;
  }
  return [a, b + 1];
}

/** Both sums of a block for one number at one moment. */
export function blockSum(model: Pack<unknown>, f: Front, block: number, row: number, t: number) {
  const b = f.blocks[block];
  const g = (n: string) => model.get(`b${block}.${n}`).data[row];
  const y = b.before[row][t] + b.att[row][t];
  const mid = ((y - b.stats[0][t]) / b.stats[1][t]) * g('g1') + g('b1');
  const z = mid + b.ff[row][t];
  const out = ((z - b.stats[2][t]) / b.stats[3][t]) * g('g2') + g('b2');
  return { y, mid, z, out };
}
export function startSum(model: Pack<unknown>, f: Front, row: number, t: number) {
  const sum = f.p[row][t] + f.pos[row][t];
  return { sum, out: ((sum - f.startStats[0][t]) / f.startStats[1][t]) * model.get('in.g').data[row] + model.get('in.b').data[row] };
}

/** Scores and shares of one head: every moment (row) looks at every moment (column). */
export function headShares(clip: Pack<unknown>, head: number, T: number): { scores: Float32Array; shares: Float32Array } {
  const q = clip.get('q').data.subarray(head * T * KEY, (head + 1) * T * KEY);
  const k = clip.get('k').data.subarray(head * T * KEY, (head + 1) * T * KEY);
  const scores = new Float32Array(T * T);
  const shares = new Float32Array(T * T);
  for (let i = 0; i < T; i++) {
    let top = -Infinity;
    for (let j = 0; j < T; j++) {
      let s = 0;
      for (let d = 0; d < KEY; d++) s += q[i * KEY + d] * k[j * KEY + d];
      scores[i * T + j] = s / 8;
      top = Math.max(top, s / 8);
    }
    let total = 0;
    for (let j = 0; j < T; j++) total += shares[i * T + j] = Math.exp(scores[i * T + j] - top);
    for (let j = 0; j < T; j++) shares[i * T + j] /= total;
  }
  return { scores, shares };
}

/** The recording with a stretch of silence, as PyTorch heard it in the experiment. */
export function silenced(x: Float32Array, from: number, seconds: number, rate: number): Float32Array {
  const y = x.slice();
  y.fill(0, Math.round(from * rate), Math.round(from * rate) + Math.round(seconds * rate));
  return y;
}
