import type { Pack } from '../../engine/pack.ts';

/** What the training of a digit model reported. Shared with DeepSpeech and Conformer. */
export interface Report {
  steps: number;
  batch: number;
  seconds: number;
  curve: Array<[number, number]>;
  train: number;
  takes: Score;
  speaker: Score;
  held: { speaker: string; takes: number; speakerTakes: number };
  gpu: string;
}
export interface Score {
  wer: number;
  strings: number;
  count: number;
  length: number;
}
/** One string of digits that the pages play. */
export interface DigitClip {
  id: string;
  speaker: string;
  takes: string[];
  said: string;
  text: string;
  tries: number;
  spans: Array<[number, number]>;
  seconds: number;
  mean: number;
  std: number;
}
export interface Meta {
  rate: number;
  chars: string[];
  keep: number[][];
  clips: Array<DigitClip & { lengths: number[]; near: string[] }>;
  radii: number[];
  kernels: number[];
  strides: number[];
  pads: number[];
  widths: number[];
  bias0: number[];
  layerParams: number[];
  params: number;
  report: Report;
  torch: string;
}
export const ROWS = 10;
export const LAST = 11;

export const letterName = (c: string, blank = 'blank') => (c === '-' ? blank : c === ' ' ? 'space' : c);
export const letterSign = (c: string) => (c === '-' ? '·' : c === ' ' ? '␣' : c);
/** The samples as the model gets them: average 0, spread 1. */
export const level = (x: Float32Array, c: DigitClip) => x.map((v) => (v - c.mean) / c.std);

/** How the view grows: kernel and stride of every layer, how far one stop jumps, and how much sound one value has heard. */
export function views(m: Pick<Meta, 'kernels' | 'strides'>) {
  let jump = 1;
  let sees = 1;
  return m.kernels.map((k, i) => {
    const adds = (k - 1) * jump;
    const before = jump;
    sees += adds;
    jump *= m.strides[i];
    return { kernel: k, stride: m.strides[i], before, adds, sees, jump };
  });
}
/** Which values of layer `layer` (-1 is the sound) reach step `t` of the last layer: [first, one after the last), before cutting at the ends. */
export function reach(m: Pick<Meta, 'kernels' | 'strides' | 'pads'>, layer: number, t: number, top = LAST): [number, number] {
  let a = t;
  let b = t + 1;
  for (let l = top; l > layer; l--) {
    a = a * m.strides[l] - m.pads[l];
    b = (b - 1) * m.strides[l] - m.pads[l] + m.kernels[l];
  }
  return [a, b];
}
export const cut = ([a, b]: [number, number], n: number): [number, number] => [Math.max(0, a), Math.min(n, b)];

export const raw = (clip: Pack<unknown>, layer: number, row: number) => {
  const a = clip.get(`raw${layer}`);
  return a.data.subarray(row * a.shape[1], (row + 1) * a.shape[1]);
};
/** One value of one channel: the window times the weights. */
export function convSum(m: Meta, model: Pack<Meta>, clip: Pack<unknown>, sound: Float32Array, layer: number, row: number, i: number) {
  const k = m.kernels[layer];
  const from = i * m.strides[layer] - m.pads[layer];
  const w = model.get(`w${layer}`).data;
  const real = raw(clip, layer, row)[i];
  const inputs = layer ? Array.from({ length: ROWS }, (_, r) => raw(clip, layer - 1, r)) : [sound];
  const parts = inputs.map((x, r) => {
    const weights = layer ? w.subarray((row * ROWS + r) * k, (row * ROWS + r + 1) * k) : w.subarray(row * k, (row + 1) * k);
    const values = Float32Array.from({ length: k }, (_, j) => {
      const v = x[from + j] ?? 0;
      return layer ? Math.max(0, v) : v;
    });
    return { values, weights, sum: values.reduce((a, v, j) => a + v * weights[j], 0) };
  });
  const drawn = parts.reduce((a, p) => a + p.sum, 0);
  const total = layer ? real : drawn + m.bias0[row];
  return { from, k, parts, drawn, rest: total - drawn, raw: total, out: Math.max(0, total), real };
}
