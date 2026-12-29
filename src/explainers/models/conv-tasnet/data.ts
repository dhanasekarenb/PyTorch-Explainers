import type { Pack } from '../../engine/pack.ts';

export type MixId = 'two' | 'quiet' | 'same';
export interface MixInfo {
  id: MixId;
  /** SI-SDR in decibels, for each voice. */
  before: number[];
  after: number[];
  /** Which output of the model belongs to which voice. */
  order: number[];
  gain: number[];
  /** A high mask value, used to draw the masks. */
  top: number[];
}
export interface ModelMeta {
  mixes: MixInfo[];
  rate: number;
  stride: number;
  length: number;
  frames: number;
  pool: number;
  hz: number[];
  /** The place of each drawn filter among all 512, from low to high pitch. */
  place: number[];
  low: number;
  /** Filters whose mask was 0 all the time, in all three mixes. */
  never: number;
  rows: number[];
  one: number;
  gaps: number[];
  bend: number;
  shut: number[];
  params: Record<'encoder' | 'first' | 'blocks' | 'last' | 'decoder', number>;
}
export const DRAWN = 10;
export const BLOCKS = 24;
export const TAPS = 16;

/** One mix with all its values. `mix` is the sound that the page plays. */
export function buildMix(model: Pack<ModelMeta>, pack: Pack<unknown>, info: MixInfo, mix: ArrayLike<number>, outs: ArrayLike<number>[]) {
  const m = model.meta;
  const T = m.frames;
  const get = (n: string) => pack.get(n).data;
  const w = (n: string) => model.get(n).data;
  const f = get('f');
  const taps = get('taps');
  const skip = get('skip');
  const sum = get('sum');
  const at = (a: ArrayLike<number>, i: number) => (i >= 0 && i < a.length ? a[i] : 0);

  /** One learned filter over 16 samples. Frame t starts 8 samples before sample 8t. */
  const filter = (d: number, t: number) => {
    const from = t * m.stride - m.stride;
    const samples = Array.from({ length: TAPS }, (_, k) => at(mix, from + k));
    const weights = Array.from(w('enc').subarray(d * TAPS, d * TAPS + TAPS));
    return { from, samples, weights, value: samples.reduce((s, v, k) => s + v * weights[k], 0) };
  };
  /** Three values with a gap between them. Outside the sound there are zeros. */
  const gap = (b: number, t: number) => {
    const g = m.gaps[b];
    const parts = [-1, 0, 1].map((k) => {
      const i = t + k * g;
      const x = i >= 0 && i < T ? taps[b * T + i] : 0;
      const weight = w('tap.w')[b * 3 + k + 1];
      return { frame: i, x, weight, part: x * weight };
    });
    const bias = w('tap.b')[b];
    return { g, parts, bias, value: parts.reduce((s, p) => s + p.part, bias) };
  };
  /** What each of the 24 blocks adds to one of the 128 rows. */
  const adds = (t: number) => Array.from({ length: BLOCKS }, (_, b) => skip[b * T + t]);
  const bent = (row: number, t: number) => {
    const v = sum[row * T + t];
    return v >= 0 ? v : v * m.bend;
  };
  /** How far one filter is opened for one voice. */
  const mask = (voice: number, d: number, t: number) => {
    const side = info.order[voice];
    const parts = Array.from({ length: DRAWN }, (_, r) => w('out.w')[(side * DRAWN + d) * DRAWN + r] * bent(r, t));
    const bias = w('out.b')[side * DRAWN + d];
    const score = get('logit')[(voice * DRAWN + d) * T + t];
    const value = Math.max(0, score);
    const feature = f[d * T + t];
    return { parts, bias, score, rest: score - bias - parts.reduce((s, v) => s + v, 0), value, feature, masked: value * feature };
  };
  /** Every sample is covered by two frames. */
  const join = (voice: number, i: number) => {
    const late = get('late')[voice * m.length + i];
    const all = outs[voice][i];
    return { late, early: all - late, all };
  };
  return { T, info, f, sum, filter, gap, adds, bent, mask, join, tapped: get('tapped'), state: get('state'), feats: get('feats'), masks: [get('mask1'), get('mask2')] };
}
export type Mix = ReturnType<typeof buildMix>;

/** How much of a guess is the true voice, and how much is anything else. Energies are sums of squares. */
export function split(guess: ArrayLike<number>, truth: ArrayLike<number>) {
  const n = truth.length;
  let mg = 0;
  let mt = 0;
  for (let i = 0; i < n; i++) {
    mg += guess[i] / n;
    mt += truth[i] / n;
  }
  let gt = 0;
  let tt = 0;
  let gg = 0;
  for (let i = 0; i < n; i++) {
    const g = guess[i] - mg;
    const t = truth[i] - mt;
    gt += g * t;
    tt += t * t;
    gg += g * g;
  }
  const voice = (gt * gt) / tt;
  const wrong = gg - voice;
  return { voice, wrong, times: voice / wrong, db: 10 * Math.log10(voice / wrong) };
}
