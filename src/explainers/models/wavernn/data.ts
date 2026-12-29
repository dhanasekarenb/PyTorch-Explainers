import type { Pack } from '../../engine/pack.ts';

export type RunId = 'dice' | 'sure';
export interface RunInfo {
  id: string;
  run: RunId;
  loud: number;
  /** The average chance of the level that was picked. */
  chance: number;
  used: number;
  still: number;
  /** The most steps in a row on one level. */
  longest: number;
}
export interface ModelMeta {
  sentences: Array<{ id: string; text: string; frames: number; moments: number[] }>;
  runs: RunInfo[];
  rows: number[];
  units: Record<'fc' | 'h1' | 'h2' | 'f1' | 'f2', number[]>;
  rate: number;
  hop: number;
  steps: number;
  timing: { seconds: number; samples: number };
  params: Record<'helpers' | 'stretch' | 'input' | 'grus' | 'output', number>;
}

export const LEVELS = 256;
export const BANDS = 80;
export const UNITS = 10;
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** The level that is really heard. torchaudio cuts the fraction off after 32-bit sums, so some levels land one lower. */
export function heard(level: number) {
  const f = Math.fround;
  const x = f(f(f(2 * level) / 255) - 1);
  return Math.max(0, Math.min(255, Math.trunc(f(f(f(x + 1) * 255) / 2))));
}
/** A level from 0 to 255 becomes a loudness from -1 to 1. Levels are close together near silence and far apart when loud. */
export function loudnessOf(level: number) {
  const x = (2 * level) / 255 - 1;
  return (Math.sign(x) * (256 ** Math.abs(x) - 1)) / 255;
}

/** One moment of one run: every value of `steps` samples in a row. */
export function buildMoment(model: Pack<ModelMeta>, pack: Pack<unknown>, q: number) {
  const S = model.meta.steps;
  const get = (n: string) => pack.get(`${q}.${n}`).data;
  const w = (n: string) => model.get(n).data;
  const levels = get('levels');
  const logits = get('logits');
  const before = get('before');
  const a = get('a');
  const chances = new Float32Array(S * LEVELS);
  for (let t = 0; t < S; t++) {
    const row = logits.subarray(t * LEVELS, t * LEVELS + LEVELS);
    let top = -Infinity;
    for (const v of row) top = Math.max(top, v);
    let all = 0;
    for (const v of row) all += Math.exp(v - top);
    for (let l = 0; l < LEVELS; l++) chances[t * LEVELS + l] = Math.exp(row[l] - top) / all;
  }

  const fcParts = get('fc');
  /** The first layer: last sample, picture and helpers, each with its weights. */
  const input = (t: number, u: number) => {
    const o = (t * UNITS + u) * 2;
    const parts = [w('fc.w')[u] * before[t], fcParts[o], fcParts[o + 1], w('fc.b')[u]];
    return { parts, weight: w('fc.w')[u], value: parts.reduce((s, v) => s + v, 0) };
  };

  /** One memory unit of a GRU. Gates come in PyTorch's order: reset, update, new idea. */
  const gru = (k: 1 | 2, t: number, u: number) => {
    const g = get(`g${k}`);
    const b = w(`g${k}.b`);
    const idea = w(`g${k}.idea`);
    const part = (i: number) => {
      const o = ((t * 3 + i) * UNITS + u) * 2;
      return [g[o], g[o + 1]];
    };
    const [reset, keep] = [0, 1].map((i) => {
      const [x, h] = part(i);
      const bias = b[i * UNITS + u];
      return { parts: [x, h, bias], value: sigmoid(x + h + bias) };
    });
    const [x, h] = part(2);
    const fresh = x + idea[u];
    const old = h + idea[UNITS + u];
    const value = Math.tanh(fresh + reset.value * old);
    const last = get(`b${k}`)[t * UNITS + u];
    const after = (1 - keep.value) * value + keep.value * last;
    const shortcut = get(`x${k}`)[t * UNITS + u];
    return { reset, keep, idea: { fresh, old, value }, before: last, after, shortcut, sum: shortcut + after };
  };

  /** The two last layers before the scores, both with ReLU. */
  const dense = (k: 1 | 2, t: number, u: number) => {
    const o = (t * UNITS + u) * 2;
    const p = get(`f${k}`);
    const parts = [p[o], p[o + 1], w(`f${k}.b`)[u]];
    const sum = parts[0] + parts[1] + parts[2];
    return { parts, sum, value: Math.max(0, sum) };
  };

  const fill = (f: (t: number, u: number) => number) => Float32Array.from({ length: S * UNITS }, (_, i) => f(Math.floor(i / UNITS), i % UNITS));
  const shown = {
    fc: fill((t, u) => input(t, u).value),
    h1: fill((t, u) => gru(1, t, u).after),
    r1: fill((t, u) => gru(1, t, u).sum),
    h2: fill((t, u) => gru(2, t, u).after),
    r2: fill((t, u) => gru(2, t, u).sum),
    f1: fill((t, u) => dense(1, t, u).value),
    f2: fill((t, u) => dense(2, t, u).value),
  };

  /** The score of one level: ten drawn units, all the others together, and the bias. */
  const score = (t: number, level: number) => {
    const parts = Array.from({ length: UNITS }, (_, u) => w('fc3.w')[level * UNITS + u] * shown.f2[t * UNITS + u]);
    const bias = w('fc3.b')[level];
    const value = logits[t * LEVELS + level];
    return { parts, bias, value, rest: value - bias - parts.reduce((s, v) => s + v, 0) };
  };

  /** The last stretch: each value is copied 11 times, then 23 neighbours are averaged. At most three values take part. */
  const stretched = (t: number, band: number) => {
    const coarse = pack.get(`${q}.coarse`);
    const cols = coarse.shape[1];
    const smooth = w('smooth');
    const parts: Array<{ col: number; value: number; weight: number }> = [];
    for (let j = 0; j < 23; j++) {
      const col = Math.floor((t + j - 11) / 11) + 1;
      const last = parts.at(-1);
      if (last?.col === col) last.weight += smooth[j];
      else parts.push({ col, value: coarse.data[band * cols + col], weight: smooth[j] });
    }
    return { parts, value: parts.reduce((s, p) => s + p.value * p.weight, 0) };
  };

  /** How unsure the choice is, in bits: 0 is certain, 8 is any level alike. */
  const bits = (t: number) => {
    let s = 0;
    for (let l = 0; l < LEVELS; l++) {
      const p = chances[t * LEVELS + l];
      if (p > 1e-20) s -= p * Math.log2(p);
    }
    return s;
  };
  return { S, levels, logits, before, a, up: get('up'), chances, input, gru, dense, shown, score, stretched, bits, ref: get('ref') };
}
export type Moment = ReturnType<typeof buildMoment>;
