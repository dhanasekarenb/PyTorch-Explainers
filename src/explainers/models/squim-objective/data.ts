import type { Pack } from '../../engine/pack.ts';

export type Noise = 'hiss' | 'rumble' | 'voice';
export interface RunInfo {
  id: string;
  noise: Noise | null;
  /** Voice over noise in decibels. Null: nothing added. */
  level: number | null;
  /** How loud the voice and the noise are in the mix. */
  gains: [number, number];
  /** STOI, PESQ, SI-SDR, as the model guesses them. */
  scores: [number, number, number];
  /** The real SI-SDR, from the clean recording. Null when nothing was added. */
  true: number | null;
}
export interface ModelMeta {
  rate: number;
  samples: number;
  noises: Noise[];
  levels: Array<number | null>;
  runs: RunInfo[];
  /** The same test with another recording. */
  other: Array<Omit<RunInfo, 'gains'>>;
  pick: Record<string, number[]>;
  mainEnc: number;
  mainStep: number;
  frames: number;
  pieces: number;
  piece: number;
  rms: number;
  alpha: number[];
  bias: number[];
  ranges: Array<[number, number] | null>;
  params: Record<'enc' | 'dprnn' | 'branch', number>;
}
export const DRAWN = 10;
export const IN_BRANCH = 4;
export const TAPS = 64;
export const STRIDE = 32;
export const STEPS = 4;
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export function buildRun(model: Pack<ModelMeta>, pack: Pack<unknown>, info: RunInfo, sound: ArrayLike<number>) {
  const m = model.meta;
  const T = m.frames;
  const P = m.pieces;
  const get = (n: string) => pack.get(n).data;
  const filters = model.get('filters').data;
  let energy = 0;
  for (let i = 0; i < sound.length; i++) energy += sound[i] ** 2;
  /** The model first brings every sound to the same loudness. */
  const loud = m.rms / Math.sqrt(energy / sound.length);

  /** One learned filter over 64 samples. Below zero is cut to zero. */
  const filter = (d: number, t: number) => {
    const samples = Array.from({ length: TAPS }, (_, k) => sound[t * STRIDE + k] * loud);
    const weights = Array.from(filters.subarray(d * TAPS, d * TAPS + TAPS));
    const raw = samples.reduce((s, v, k) => s + v * weights[k], 0);
    return { samples, weights, raw, value: Math.max(0, raw) };
  };
  /** Pieces overlap by half, so every moment is in two of them. This is the later one. */
  const home = (t: number) => ({ piece: 2 * Math.floor(t / m.piece) + 1, place: t % m.piece });
  /** What one step adds to one value. Steps 0 and 2 look along a piece, 1 and 3 across pieces. */
  const step = (k: number, place: number, piece: number) => {
    const size = m.piece * P;
    const at = place * P + piece;
    let before = get('piece')[at];
    for (let i = 0; i < k; i++) before += get('adds')[i * size + at];
    const add = get('adds')[k * size + at];
    return { before, add, value: before + add };
  };
  /** One value for the whole sound: strong moments count for more. */
  const pool = (b: number, c: number) => {
    const x = get(`b${b}`).subarray(c * T, c * T + T);
    const a = m.alpha[b];
    let top = -Infinity;
    for (const v of x) top = Math.max(top, v * a);
    const shares = Float32Array.from(x, (v) => Math.exp(v * a - top));
    const all = shares.reduce((s, v) => s + v, 0);
    let value = 0;
    let mean = 0;
    for (let t = 0; t < T; t++) {
      shares[t] /= all;
      value += shares[t] * x[t];
      mean += x[t] / T;
    }
    return { x, shares, value, mean, want: get('pool')[b * 256 + m.pick[`b${b}`][c]] };
  };
  /** The last layer: 256 numbers become one, and a curve keeps it in the range of the score. */
  const score = (b: number) => {
    const h = get('hid').subarray(b * 256, b * 256 + 256);
    const w = model.get('weights').data.subarray(b * 256, b * 256 + 256);
    const parts = Array.from(h, (v, k) => v * w[k]);
    const raw = parts.reduce((s, v) => s + v, m.bias[b]);
    const r = m.ranges[b];
    return { parts, bias: m.bias[b], raw, share: sigmoid(raw), value: r ? r[0] + (r[1] - r[0]) * sigmoid(raw) : raw };
  };
  return { info, T, P, get, filter, home, step, pool, score, map: (n: string) => pack.get(n) };
}
export type Run = ReturnType<typeof buildRun>;
export const runId = (noise: Noise, level: number | null) => (level === null ? 'clean' : `${noise}${level}`);
