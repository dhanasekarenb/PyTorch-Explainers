import type { Pack } from '../../engine/pack.ts';

export interface ClipMeta {
  id: string;
  words: string;
  steps: number;
  seconds: number;
  text: string;
  /** Text for every way of hearing: "live", a number of past steps, "late" (nothing ahead), "all" (everything at once). */
  ways: Record<string, string>;
  /** Largest difference between hearing piece by piece and the run with the mask. */
  off: number;
  /** Every written piece with its step. */
  said: Array<[number, string]>;
}
export interface Meta {
  rate: number;
  hop: number;
  segment: number;
  ahead: number;
  left: number;
  heads: number;
  layers: number;
  /** The layer whose queries and keys are saved, counted from 0. */
  open: number;
  back: number[];
  dims: number[];
  outs: number[];
  clips: ClipMeta[];
  params: { all: number; encoder: number };
  torch: string;
}
export const KEY = 64;
export const ROWS = 10;

/** The steps that step `t` may look at: the stored past, its own piece, and one step ahead. */
export function view(m: Meta, t: number) {
  const s = Math.floor(t / m.segment);
  return { s, first: Math.max(0, s * m.segment - m.left), own: s * m.segment, ahead: (s + 1) * m.segment };
}
export const windowSize = (m: Meta) => m.left + m.segment + m.ahead;
/** Shares of one head of one layer for step `t`, as a window: past, own piece, ahead. */
export function windowShares(m: Meta, clip: Pack<unknown>, layer: number, head: number, t: number): Float32Array {
  const n = windowSize(m);
  const T = clip.get('share').shape[2];
  // The layer that can be opened is saved more exactly.
  const at = (((layer === m.open ? 0 : layer * m.heads) + head) * T + t) * n;
  return clip.get(layer === m.open ? 'near' : 'share').data.slice(at, at + n);
}
/** The window put back into a square of all steps. */
export function square(m: Meta, clip: Pack<unknown>, layer: number, head: number, upTo: number): Float32Array {
  const T = clip.get('share').shape[2];
  const out = new Float32Array(T * T);
  for (let t = 0; t < upTo; t++) {
    const w = windowShares(m, clip, layer, head, t);
    const from = view(m, t).own - m.left;
    for (let i = 0; i < w.length; i++) if (from + i >= 0 && from + i < T) out[t * T + from + i] = w[i];
  }
  return out;
}
/** Scores and shares worked out again from query and key. Places before the start are -Infinity. */
export function windowSum(m: Meta, clip: Pack<unknown>, head: number, t: number) {
  const D = m.heads * KEY;
  const q = clip.get('q').data.subarray(t * D + head * KEY, t * D + (head + 1) * KEY);
  const S = clip.get('q').shape[0] / m.segment;
  const { s, own } = view(m, t);
  const n = windowSize(m);
  // Keys: first one look-ahead copy per piece, then the steps.
  const key = (i: number) => {
    const row = i === n - 1 ? s : S + own - m.left + i;
    return clip.get('k').data.subarray(row * D + head * KEY, row * D + (head + 1) * KEY);
  };
  const scores = Array.from({ length: n }, (_, i) => {
    if (i < n - 1 && own - m.left + i < 0) return -Infinity;
    const k = key(i);
    let a = 0;
    for (let d = 0; d < KEY; d++) a += q[d] * k[d];
    return a / 8;
  });
  const top = Math.max(...scores);
  const total = scores.reduce((a, v) => a + Math.exp(v - top), 0);
  return { q, key, scores, shares: scores.map((v) => Math.exp(v - top) / total) };
}
const cell = (a: { data: Float32Array; shape: number[] }, l: number, r: number, t: number) => a.data[(l * a.shape[1] + r) * a.shape[2] + t];
/** One number through one layer: add attention, add the MLP, even out. */
export function layerSum(model: Pack<Meta>, clip: Pack<unknown>, l: number, r: number, t: number) {
  const before = l ? cell(clip.get('out'), l - 1, r, t) : clip.get('first').data[r * clip.get('first').shape[1] + t];
  const att = cell(clip.get('att'), l, r, t);
  const ff = cell(clip.get('ff'), l, r, t);
  const y = before + att;
  const z = y + ff;
  const out = ((z - cell(clip.get('stats'), l, 0, t)) / cell(clip.get('stats'), l, 1, t)) * model.get('g').data[l * ROWS + r] + model.get('b').data[l * ROWS + r];
  return { before, att, y, ff, z, out, real: cell(clip.get('out'), l, r, t) };
}
/** Words of `text` that also stand in `normal`, in the same order. */
export function sameWords(text: string, normal: string): number {
  const a = text.split(' ').filter(Boolean);
  const b = normal.split(' ').filter(Boolean);
  const best = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) best[i][j] = a[i - 1] === b[j - 1] ? best[i - 1][j - 1] + 1 : Math.max(best[i - 1][j], best[i][j - 1]);
  return best[a.length][b.length];
}
