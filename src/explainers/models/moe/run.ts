import type { Pack } from '../../engine/pack.ts';
import { attend, type Head, type Scores } from '../gpt2/text.ts';

export interface Result {
  loss: number;
  seconds: number;
  params: number;
  /** Loss on held-out text while it learned: [step, loss]. */
  curve: Array<[number, number]>;
  /** blocks × experts: share of all places. */
  load?: number[][];
  chance?: number[][];
  balance?: number[];
}
export interface Meta {
  chars: string[];
  texts: string[];
  layers: number;
  heads: number;
  width: number;
  headSize: number;
  experts: number;
  top: number;
  wide: number;
  context: number;
  slots: number;
  balance: number;
  steps: number;
  batch: number;
  trainLetters: number;
  heldLetters: number;
  result: Record<'balanced' | 'free' | 'plain', Result>;
  sample: string;
  expertParams: number;
  routerParams: number;
  blockParams: number;
  torch: string;
  card: string;
}
export interface Run {
  text: string;
  /** One more than is shown: the last guess has a right answer too. */
  letters: string[];
}

export function headsOf(p: Pack<Run>, m: Pick<Meta, 'layers' | 'heads' | 'slots' | 'headSize'>): Head[][] {
  const size = m.slots * m.headSize;
  const cut = (n: string, b: number, h: number) => p.get(n).data.slice((b * m.heads + h) * size, (b * m.heads + h + 1) * size);
  return Array.from({ length: m.layers }, (_, b) => Array.from({ length: m.heads }, (_, h) => attend(cut('q', b, h), cut('k', b, h), m.headSize, true)));
}
export interface Route {
  /** One score for each expert. */
  score: Float32Array;
  /** The chosen experts, best first. */
  who: number[];
  /** Their weights. They add up to 1. */
  weight: number[];
}
/** The router: a row × one learned list per expert, the best two, softmax over those two. */
export function route(p: Pack<Run>, model: Pack<Meta>, block: number, place: number): Route {
  const { width: D, experts: E, slots, top } = model.meta;
  const x = p.get('x').data.subarray((block * slots + place) * D, (block * slots + place + 1) * D);
  const w = model.get('router').data;
  const score = Float32Array.from({ length: E }, (_, e) => x.reduce((s, v, i) => s + v * w[(block * E + e) * D + i], 0));
  const who = Array.from(score.keys())
    .sort((a, b) => score[b] - score[a])
    .slice(0, top);
  const e = who.map((i) => Math.exp(score[i] - score[who[0]]));
  const sum = e.reduce((a, b) => a + b, 0);
  return { score, who, weight: e.map((v) => v / sum) };
}
/** Scores of all letters after one place, best first. `order` names them. */
export function scoresAt(p: Pack<Run>, model: Pack<Meta>, place: number): Scores & { order: number[] } {
  const { width: D, chars } = model.meta;
  const row = p.get('final').data.subarray(place * D, (place + 1) * D);
  const w = model.get('head').data;
  const all = chars.map((_, c) => row.reduce((s, v, i) => s + v * w[c * D + i], 0));
  const order = all.map((_, i) => i).sort((a, b) => all[b] - all[a]);
  return { order, names: order.map((i) => chars[i]), top: Float32Array.from(order, (i) => all[i]), bins: new Float32Array(0), lo: 0, hi: 0 };
}
/** How a letter is written on the page. */
export const letter = (c: string) => (c === ' ' ? '␣' : c === '\n' ? '↵' : c);
