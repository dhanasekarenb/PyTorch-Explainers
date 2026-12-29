import type { Pack } from '../../engine/pack.ts';
import { attend, rowsOf, type Head, type Scores } from '../gpt2/text.ts';

export interface Meta {
  runs: Array<{ key: string; text: string }>;
  /** What is written for sounds without speech. */
  quiet: Record<'silence' | 'hiss', string>;
  bias: number;
  /** The filter of the first convolution that is shown, counted from 1. */
  unit: number;
  layers: number;
  heads: number;
  width: number;
  headSize: number;
  wide: number;
  vocab: number;
  /** [block, head] pairs whose looks tell when a word was said. */
  marks: Array<[number, number]>;
  /** Encoder steps in one square of its attention pictures. */
  group: number;
  bands: number;
  params: number;
  encParams: number;
  decParams: number;
  convParams: number;
  tableParams: number;
  torch: string;
}
export interface Run {
  key: string;
  file: string;
  /** What was really said. */
  truth: string;
  text: string;
  /** The four start signs, the words, the end sign. */
  names: string[];
  start: number;
  steps: Array<{ names: string[]; lo: number; hi: number; soft: number[]; took: number }>;
  /** Encoder steps that hold sound, 0.02 s each. The other 1500 are the silence behind it. */
  frames: number;
  seconds: number;
  groups: number;
  /** The loudest value of the spectrogram. */
  top: number;
  /** For every written piece, the step where it begins. */
  first: number[];
  /** Mean chance of the right piece with everything on. */
  base: number;
  /** The text with one cross-attention head off, block by block. */
  texts: string[];
  noise: Array<{ db: number; file: string; text: string }>;
}
export const STEP = 0.02;

/** Cross-attention of one head: rows are written pieces, columns are the steps with sound. `late` is the share of the silence behind them. */
export interface Look extends Head {
  late: Float32Array;
  /** For each row, what all e-powers add up to, counted from the row's best score. */
  total: Float32Array;
}
export function looks(p: Pack<Run>, m: Meta): Look[][] {
  const [T, N, D] = [p.meta.names.length - 1, p.meta.frames, m.headSize];
  const [Q, K, lates] = [p.get('cq').data, p.get('ck').data, p.get('late').data];
  return Array.from({ length: m.layers }, (_, b) =>
    Array.from({ length: m.heads }, (_, h) => {
      const at = (b * m.heads + h) * D;
      const q = Q.subarray(at * T, (at + D) * T);
      const k = K.subarray(at * N, (at + D) * N);
      const H = attend(q, k, D, false);
      const late = new Float32Array(T);
      const total = new Float32Array(T);
      for (let t = 0; t < T; t++) {
        const row = H.scores.subarray(t * N, (t + 1) * N);
        const best = row.reduce((a, v) => Math.max(a, v), -Infinity);
        const behind = Math.exp(lates[(b * m.heads + h) * T + t] - best);
        const inside = row.reduce((a, v) => a + Math.exp(v - best), 0);
        total[t] = inside + behind;
        late[t] = behind / total[t];
        for (let i = 0; i < N; i++) H.share[t * N + i] *= inside / total[t];
      }
      return { ...H, late, total };
    }),
  );
}
export function backs(p: Pack<Run>, m: Meta): Head[][] {
  const T = p.meta.names.length - 1;
  const rows = Array.from({ length: T }, (_, i) => i);
  const block = (name: string, b: number) => p.get(name).data.subarray(b * m.heads * T * m.headSize, (b + 1) * m.heads * T * m.headSize);
  return Array.from({ length: m.layers }, (_, b) => Array.from({ length: m.heads }, (_, h) => attend(rowsOf(block('sq', b), T, m.headSize, h, rows), rowsOf(block('sk', b), T, m.headSize, h, rows), m.headSize, true)));
}
export function scoresAt(p: Pack<Run>, step: number): Scores {
  const s = p.meta.steps[step];
  const n = p.get('scores').shape[1];
  const w = p.get('bins').shape[1];
  return { names: s.names, top: p.get('scores').data.slice(step * n, step * n + n), bins: p.get('bins').data.slice(step * w, step * w + w), lo: s.lo, hi: s.hi };
}

/** One filter of the first convolution at one frame: three frames × 80 bands, multiplied and added. */
export function filterAt(p: Pack<Run>, model: Pack<Meta>, frame: number) {
  const mel = p.get('mel');
  const w = model.get('w').data;
  const cols = mel.shape[1];
  const B = mel.shape[0];
  const see = new Float32Array(3 * B);
  const weights = new Float32Array(3 * B);
  for (let i = 0; i < 3; i++)
    for (let b = 0; b < B; b++) {
      const c = frame + i - 1;
      see[i * B + b] = c < 0 ? 0 : mel.data[b * cols + c];
      weights[i * B + b] = w[b * 3 + i];
    }
  const by = see.map((v, i) => v * weights[i]);
  const sum = by.reduce((a, v) => a + v, 0);
  return { see, weights, by, sum, out: sum + model.meta.bias };
}
/** x × the share of a normal distribution below x. */
export function gelu(x: number): number {
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const erf = 1 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z);
  return x * 0.5 * (1 + (x < 0 ? -erf : erf));
}
