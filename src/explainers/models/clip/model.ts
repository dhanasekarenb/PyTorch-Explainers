import { softmax } from '../../engine/math.ts';
import type { Pack } from '../../engine/pack.ts';

export interface Meta {
  photos: string[];
  credits: Record<string, string>;
  sentences: string[];
  tokens: string[][];
  ids: number[][];
  mean: number[];
  std: number[];
  /** Which of the 768 patch filters are drawn. */
  drawn: number[];
  /** What similarities are multiplied by before softmax. Learned. */
  scale: number;
  mixed: string[][];
  shuffle: Array<{ kept: number; mean: number; low: number; high: number; normal: number; other: number }>;
  tries: number;
  swaps: Array<{ photo: string; a: string; b: string; simA: number; simB: number }>;
  vocab: number;
  counts: Record<'all' | 'patches' | 'photoRest' | 'photoProject' | 'words' | 'textRest' | 'textProject', number>;
  loss: [number, number];
  torch: string;
}
export type Tower = 'photo' | 'text';
export const LAYERS = 12;
export const HEADS: Record<Tower, number> = { photo: 12, text: 8 };
export const STATE: Record<Tower, number> = { photo: 768, text: 512 };
export const SIZE = 512;
export const PLACES = 50;

/** One row of an array: everything after the first `at.length` indices. */
export function part(p: Pack<unknown>, name: string, ...at: number[]): Float32Array {
  const { data, shape } = p.get(name);
  const n = shape.slice(at.length).reduce((a, b) => a * b, 1);
  let i = 0;
  at.forEach((v, k) => (i = i * shape[k] + v));
  return data.slice(i * n, (i + 1) * n) as Float32Array;
}

export interface Arrow {
  state: Float32Array;
  /** After the last weights, before its length is set to 1. */
  raw: Float32Array;
  length: number;
  arrow: Float32Array;
}
/** The end of both towers: 512 weighted sums, then divided by the length, so that only the direction counts. */
export function toArrow(p: Pack<Meta>, tower: Tower, state: Float32Array): Arrow {
  const w = p.get(`${tower}.project`).data;
  const n = STATE[tower];
  const raw = new Float32Array(SIZE);
  for (let o = 0; o < SIZE; o++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += state[i] * w[o * n + i];
    raw[o] = s;
  }
  const length = Math.sqrt(raw.reduce((t, v) => t + v * v, 0));
  return { state, raw, length, arrow: raw.map((v) => v / length) };
}
export const dot = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
export const degrees = (cos: number) => (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;

/** Scores of one head and its shares. A place in a sentence sees only itself and what came before; the end mark sees all. */
export function look(p: Pack<Meta>, tower: Tower, which: number, layer: number, head: number) {
  const n = tower === 'photo' ? PLACES : p.meta.tokens[which].length;
  const scores = part(p, tower === 'photo' ? 'looks' : 'reads', which, layer, head).slice(0, n);
  return { scores, shares: softmax(scores) };
}
/** The shares of a layer, averaged over its heads. */
export function lookAll(p: Pack<Meta>, tower: Tower, which: number, layer: number) {
  const heads = HEADS[tower];
  let sum: Float32Array | null = null;
  for (let h = 0; h < heads; h++) {
    const { shares } = look(p, tower, which, layer, h);
    sum = sum ? sum.map((v, i) => v + shares[i]) : shares;
  }
  return sum!.map((v) => v / heads);
}

/** One 32×32 patch times one filter, for each colour. */
export function readPatch(p: Pack<Meta>, photo: number, k: number, row: number, col: number) {
  const { mean, std } = p.meta;
  const px = p.get('pixels').data;
  const w = part(p, 'filters', k);
  return [0, 1, 2].map((c) => {
    const values = new Float32Array(1024);
    for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) values[y * 32 + x] = (px[((photo * 224 + row * 32 + y) * 224 + col * 32 + x) * 3 + c] / 255 - mean[c]) / std[c];
    const weights = w.slice(c * 1024, (c + 1) * 1024);
    return { values, weights, adds: dot(values, weights) };
  });
}

/** Cross-entropy of a small batch of pairs: the right partner of row i is column i. */
export function pairLoss(sim: number[][], scale: number) {
  const n = sim.length;
  const one = (m: number[][]) => m.reduce((t, r, i) => t - Math.log(softmax(r.map((v) => v * scale))[i]), 0) / n;
  const turned = sim.map((_, i) => sim.map((r) => r[i]));
  return { photos: one(sim), texts: one(turned) };
}
export const clean = (t: string) => (t === '<|startoftext|>' ? 'start' : t === '<|endoftext|>' ? 'end' : t.replace('</w>', ''));
