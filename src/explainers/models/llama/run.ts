import type { Pack } from '../../engine/pack.ts';
import { attend, type Head, type Scores } from '../gpt2/text.ts';

export interface Meta {
  sentences: Array<{ text: string }>;
  layers: number;
  heads: number;
  /** Sets of keys and values. Heads in one group share one set. */
  groups: number;
  width: number;
  headSize: number;
  wide: number;
  vocab: number;
  context: number;
  theta: number;
  params: number;
  tableParams: number;
  layerParams: number;
  qParams: number;
  kParams: number;
  vParams: number;
  oParams: number;
  mlpParams: number;
  torch: string;
}
export type Turn = Record<'as_is' | 'later' | 'none', { out: string; best: Array<[string, number]> }>;
export interface Run {
  text: string;
  prompt: number;
  new: number;
  ids: number[];
  names: string[];
  steps: Array<{ len: number; names: string[]; lo: number; hi: number; soft: number[]; lens: Array<[string, number, number]> }>;
  turn: Turn;
}

/** How far pair `i` turns for each place, in radians. */
export const speed = (i: number, dim: number, theta: number) => theta ** ((-2 * i) / dim);
/** RoPE: number i and number i + dim/2 make an arrow, and the arrow is turned by its place × its speed. */
export function turned(row: Float32Array, place: number, theta: number): Float32Array {
  const half = row.length / 2;
  const out = new Float32Array(row.length);
  for (let i = 0; i < half; i++) {
    const angle = place * speed(i, row.length, theta);
    const [c, s, a, b] = [Math.cos(angle), Math.sin(angle), row[i], row[i + half]];
    out[i] = a * c - b * s;
    out[i + half] = b * c + a * s;
  }
  return out;
}
export const dot = (a: Float32Array, b: Float32Array) => a.reduce((s, v, i) => s + v * b[i], 0);
/** The query or key of one piece, before it is turned. */
export function raw(p: Pack<Run>, m: Pick<Meta, 'headSize' | 'heads' | 'groups'>, what: 'q' | 'k', block: number, head: number, place: number): Float32Array {
  const N = p.meta.names.length;
  const h = what === 'q' ? head : Math.floor((head * m.groups) / m.heads);
  const o = (h * N + place) * m.headSize;
  return p.get(`${what}${block}`).data.slice(o, o + m.headSize);
}
export function headsOf(p: Pack<Run>, m: Meta): Head[][] {
  const N = p.meta.names.length;
  const d = m.headSize;
  const whole = (what: 'q' | 'k', b: number, h: number) => {
    const out = new Float32Array(N * d);
    for (let t = 0; t < N; t++) out.set(turned(raw(p, m, what, b, h, t), t, m.theta), t * d);
    return out;
  };
  return Array.from({ length: m.layers }, (_, b) => {
    const keys = Array.from({ length: m.groups }, (_, g) => whole('k', b, (g * m.heads) / m.groups));
    return Array.from({ length: m.heads }, (_, h) => attend(whole('q', b, h), keys[Math.floor((h * m.groups) / m.heads)], d, true));
  });
}
export function scoresAt(p: Pack<Run>, step: number): Scores {
  const s = p.meta.steps[step];
  const n = p.get('scores').shape[1];
  const w = p.get('bins').shape[1];
  return { names: s.names, top: p.get('scores').data.slice(step * n, step * n + n), bins: p.get('bins').data.slice(step * w, step * w + w), lo: s.lo, hi: s.hi };
}
export const silu = (x: number) => x / (1 + Math.exp(-x));
