import type { Pack } from '../../engine/pack.ts';
import type { DigitClip, Report } from '../wav2letter/data.ts';

export type Way = 'forward' | 'backward' | 'none';
export type Dense = 'fc1' | 'fc2' | 'fc3' | 'fc4';
export type Direction = 'forward' | 'backward';
export interface Meta {
  rate: number;
  hop: number;
  chars: string[];
  side: number;
  mels: number;
  hidden: number;
  keep: Record<Dense | 'rnn', number[]>;
  clips: Array<DigitClip & { steps: number; ways: Record<Way, string> }>;
  silence: number;
  parts: Record<string, number>;
  params: number;
  report: Report;
  torch: string;
}
export const TOP_VALUE = 20;
export const squash = (v: number) => Math.min(TOP_VALUE, Math.max(0, v));

/** Row `t` of a saved [steps, numbers] array. */
export const at = (clip: Pack<unknown>, name: string, t: number) => {
  const a = clip.get(name);
  return a.data.subarray(t * a.shape[1], (t + 1) * a.shape[1]);
};
/** One number over time. */
export const track = (clip: Pack<unknown>, name: string, unit: number) => {
  const a = clip.get(name);
  return Float32Array.from({ length: a.shape[0] }, (_, t) => a.data[t * a.shape[1] + unit]);
};
/** Nine frames of sound: this one, four before, four after. Outside the recording it is silent. */
export function around(m: Meta, clip: Pack<unknown>, t: number): Float32Array {
  const T = clip.get('mel').shape[0];
  const out = new Float32Array((2 * m.side + 1) * m.mels).fill(m.silence);
  for (let i = -m.side; i <= m.side; i++) if (t + i >= 0 && t + i < T) out.set(at(clip, 'mel', t + i), (i + m.side) * m.mels);
  return out;
}
export const both = (clip: Pack<unknown>, t: number) => at(clip, 'forward', t).map((v, i) => v + at(clip, 'backward', t)[i]);
export const inputOf = (m: Meta, clip: Pack<unknown>, name: Dense, t: number) => (name === 'fc1' ? around(m, clip, t) : name === 'fc4' ? both(clip, t) : at(clip, name === 'fc2' ? 'fc1' : 'fc2', t));
const line = (a: { data: Float32Array; shape: number[] }, r: number) => a.data.subarray(r * a.shape[1], (r + 1) * a.shape[1]);
export const products = (w: Float32Array, x: ArrayLike<number>) => w.map((v, i) => v * x[i]);
const total = (a: Float32Array) => a.reduce((s, v) => s + v, 0);

/** A plain layer: every input times its weight, plus the bias, cut to 0 to 20. */
export function denseSum(m: Meta, model: Pack<Meta>, clip: Pack<unknown>, name: Dense, unit: number, t: number) {
  const x = inputOf(m, clip, name, t);
  const weights = line(model.get(`${name}.w`), unit);
  const parts = products(weights, x);
  const bias = model.get(`${name}.b`).data[unit];
  const sum = total(parts) + bias;
  return { x, weights, parts, bias, sum, out: squash(sum) };
}
/** One step of reading: the new sound, plus what this direction remembers. */
export function rnnSum(model: Pack<Meta>, clip: Pack<unknown>, way: Direction, unit: number, t: number) {
  const T = clip.get(way).shape[0];
  const from = way === 'forward' ? t - 1 : t + 1;
  const memory = from < 0 || from >= T ? new Float32Array(clip.get(way).shape[1]) : at(clip, way, from);
  const heard = total(products(line(model.get(`${way}.w`), unit), at(clip, 'fc3', t)));
  const kept = total(products(line(model.get(`${way}.u`), unit), memory));
  const bias = model.get(`${way}.b`).data[unit];
  const sum = heard + kept + bias;
  return { from, memory, heard, kept, bias, sum, out: Math.max(0, sum) };
}
export function letterSum(model: Pack<unknown>, clip: Pack<unknown>, letter: number, t: number) {
  const x = at(clip, 'fc4', t);
  const parts = products(line(model.get('out.w'), letter), x);
  const bias = model.get('out.b').data[letter];
  return { x, weights: line(model.get('out.w'), letter), parts, bias, sum: total(parts) + bias };
}
