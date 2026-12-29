import type { Pack } from '../../engine/pack.ts';

export type TestId = 'clean' | 'hiss' | 'loud' | 'phone' | 'muffled' | 'echo' | 'coarse' | 'noise';
export type RefId = 'other' | 'clean' | 'noisy';
export interface ModelMeta {
  rate: number;
  samples: number;
  frames: number;
  tests: TestId[];
  refs: RefId[];
  /** Scores from PyTorch: for every test, one per reference. */
  table: Record<TestId, number[]>;
  /** The second voice, damaged in the same ways and compared with the first voice. */
  swapped: Record<TestId, number>;
  pick: Record<string, number[]>;
  filter: number;
  out: number;
  outBias: number;
  normScale: number;
  normShift: number;
  look: number[];
  heads: number;
  convs: Array<[number, number]>;
  sizes: Array<[number, number]>;
  params: Record<'conv' | 'transformer' | 'last', number>;
}
export const DRAWN = 8;
export const PROJ = 32;
export const FIVE = 5;
export const LAYERS = [...Array.from({ length: 7 }, (_, i) => `c${i}`), ...Array.from({ length: 12 }, (_, i) => `t${i}`)];

/** The error function, by its series and its continued fraction. PyTorch's GELU needs it. */
function erf(x: number): number {
  const a = Math.abs(x);
  if (a > 6) return Math.sign(x);
  let sum = a;
  let term = a;
  for (let n = 1; n < 200 && Math.abs(term) > 1e-17 * Math.abs(sum); n++) {
    term *= (-a * a) / n;
    sum += term / (2 * n + 1);
  }
  return Math.sign(x) * Math.min(1, (2 / Math.sqrt(Math.PI)) * sum);
}
export const gelu = (x: number) => (Math.abs(x) > 5 ? Math.max(0, x) : 0.5 * x * (1 + erf(x / Math.SQRT2)));
const softmax = (a: ArrayLike<number>) => {
  const top = Math.max(...Array.from(a));
  const e = Array.from(a, (v) => Math.exp(v - top));
  const all = e.reduce((s, v) => s + v, 0);
  return e.map((v) => v / all);
};

/** What the network makes of one sound. It does the same for the test and the reference. */
export function buildSide(model: Pack<ModelMeta>, pack: Pack<unknown>, sound: Float32Array) {
  const m = model.meta;
  const get = (n: string) => pack.get(n).data;
  /** Moment t of the 169 stands for this sample. */
  const sample = (t: number) => (t * 64 + 40) * 5;
  const first = (t: number) => {
    const w = Array.from(model.get('filter').data);
    const samples = w.map((_, k) => sound[sample(t) + k]);
    const raw = samples.reduce((s, v, k) => s + v * w[k], 0);
    const [mean, spread] = get('norm');
    const even = ((raw - mean) / spread) * m.normScale + m.normShift;
    return { w, samples, raw, mean, spread, even, value: gelu(even) };
  };
  /** One of the 32 numbers: its two largest parts, the rest and the bias. */
  const project = (t: number) => {
    const p = get('parts').subarray(t * 5, t * 5 + 5);
    return { parts: [{ from: p[0], v: p[1] }, { from: p[2], v: p[3] }], rest: p[4], bias: m.outBias, value: p[1] + p[3] + p[4] + m.outBias };
  };
  const listen = (layer: number, t: number) => get(`s${layer}`).subarray(t * m.frames, (t + 1) * m.frames);
  return { sound, first, project, listen, get, map: (n: string) => pack.get(n), proj: get('proj') };
}
export type Side = ReturnType<typeof buildSide>;

/** The last part: 32 + 32 numbers per moment become one score. */
export function compare(model: Pack<ModelMeta>, test: Side, ref: Side) {
  const T = model.meta.frames;
  const D = 2 * PROJ;
  const att = model.get('att').data;
  const five = model.get('five').data;
  // The reference comes first.
  const at = (t: number, k: number) => (k < PROJ ? ref.proj[t * PROJ + k] : test.proj[t * PROJ + k - PROJ]);
  const weigh = Float64Array.from({ length: T }, (_, t) => {
    let s = att[D];
    for (let k = 0; k < D; k++) s += at(t, k) * att[k];
    return s;
  });
  const shares = softmax(weigh);
  const mean = Float64Array.from({ length: D }, (_, k) => shares.reduce((s, v, t) => s + v * at(t, k), 0));
  const raw = Array.from({ length: FIVE }, (_, i) => {
    let s = five[i * (D + 1) + D];
    for (let k = 0; k < D; k++) s += mean[k] * five[i * (D + 1) + k];
    return s;
  });
  const steps = softmax(raw);
  const gap = steps.reduce((s, v, i) => s + v * i, 0);
  /** How much each side adds to the weight of a moment. */
  const why = (t: number) => {
    let [a, b] = [0, 0];
    for (let k = 0; k < PROJ; k++) {
      a += at(t, k) * att[k];
      b += at(t, k + PROJ) * att[k + PROJ];
    }
    return { ref: a, test: b, bias: att[D], value: weigh[t] };
  };
  return { weigh, shares, mean, raw, steps, gap, score: 5 - gap, why };
}
export type Compared = ReturnType<typeof compare>;
