import type { Pack } from '../../engine/pack.ts';
import { attend, rowsOf, type Head, type Scores } from '../gpt2/text.ts';

export interface Meta {
  sentences: Array<{ text: string; words: string[] }>;
  layers: number;
  heads: number;
  width: number;
  headSize: number;
  wide: number;
  vocab: number;
  context: number;
  params: number;
  layerParams: number;
  tableParams: number;
  torch: string;
}
export type Guess = [name: string, p: number];
export interface Side {
  /** Chance and rank of the word that was hidden. */
  real: number;
  rank: number;
  guesses: Guess[];
}
export interface Run {
  text: string;
  word: string;
  /** The hidden place. */
  at: number;
  names: string[];
  ids: number[];
  real: number;
  sides: Record<'both' | 'left' | 'right', Side>;
  gpt: { left: string; guesses: Guess[] };
  top: string[];
  lo: number;
  hi: number;
  soft: number[];
}
export const runName = (s: number, w: number) => `bert/s${s}w${w}`;

export function headsOf(p: Pack<Run>, m: Pick<Meta, 'layers' | 'heads' | 'headSize'>): Head[][] {
  const n = p.meta.names.length;
  const rows = Array.from({ length: n }, (_, i) => i);
  return Array.from({ length: m.layers }, (_, b) =>
    Array.from({ length: m.heads }, (_, h) => attend(rowsOf(p.get(`q${b}`).data, n, m.headSize, h, rows), rowsOf(p.get(`k${b}`).data, n, m.headSize, h, rows), m.headSize, false)),
  );
}
export const scoresOf = (p: Pack<Run>): Scores => ({ names: p.meta.top, top: p.get('scores').data, bins: p.get('bins').data, lo: p.meta.lo, hi: p.meta.hi });

/** Layer norm of one number: the mean and spread are those of the token's whole list of 768. */
export const rescale = (v: number, mean: number, spread: number, w: number, b: number) => ((v - mean) / spread) * w + b;

/** One token on its way through one block, for the numbers that were saved. */
export function passage(p: Pack<Run>, model: Pack<Meta>, block: number, token: number) {
  const n = p.meta.names.length;
  const D = p.get('piece').shape[1];
  const cut = (name: string) => p.get(name).data.slice((block * n + token) * D, (block * n + token + 1) * D);
  const stat = (name: string) => p.get(name).data.slice((block * n + token) * 2, (block * n + token) * 2 + 2);
  const learned = (name: string) => model.get(name).data.slice(block * D, block * D + D);
  const [pre, att, mlp] = [cut('pre'), cut('att'), cut('mlp')];
  const [s1, s2] = [stat('stat1'), stat('stat2')];
  const [w1, b1, w2, b2] = [learned('w1'), learned('b1'), learned('w2'), learned('b2')];
  const mid = pre.map((v, i) => rescale(v + att[i], s1[0], s1[1], w1[i], b1[i]));
  const out = mid.map((v, i) => rescale(v + mlp[i], s2[0], s2[1], w2[i], b2[i]));
  return { pre, att, mid, mlp, out, s1, s2, w1, b1, w2, b2, savedMid: cut('mid'), savedOut: cut('out') };
}
