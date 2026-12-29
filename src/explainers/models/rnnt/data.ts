import type { Pack } from '../../engine/pack.ts';

export interface ClipMeta {
  id: string;
  words: string;
  seconds: number;
  steps: number;
  /** Written pieces, and every decision on the way: moment, pieces written before it, answer. */
  tokens: number[];
  path: Array<[number, number, number]>;
  text: string;
  /** What the model writes when the predictor is never told what was written. */
  deaf: number[];
  /** Best sentences of a search that keeps ten at once; score is a logarithm. */
  beam: Array<{ text: string; score: number }>;
}
export interface Meta {
  rate: number;
  /** Samples per moment. */
  hop: number;
  blank: number;
  clips: ClipMeta[];
  dims: { enc: number[]; target: number[]; layers: number[]; embed: number[]; step: number[]; lstm: number[][] };
  /** The answers whose weights are saved, and how they are spelled. */
  used: number[];
  pieces: string[];
  params: { all: number; encoder: number; predictor: number; joiner: number };
  torch: string;
}
export const WIDE = 1024;
export const ROWS = 10;

/** ▁ marks the start of a word. */
export const spell = (m: Meta, tokens: number[]) =>
  tokens
    .map((t) => m.pieces[m.used.indexOf(t)])
    .join('')
    .replaceAll('▁', ' ')
    .trim();
export const pieceName = (m: Meta, t: number) => (t === m.blank ? 'listen on' : m.pieces[m.used.indexOf(t)].replace('▁', ''));

export function rowsOf(a: { data: Float32Array; shape: number[] }, block = 0): Float32Array[] {
  const [r, c] = a.shape.slice(-2);
  return Array.from({ length: r }, (_, i) => a.data.subarray((block * r + i) * c, (block * r + i + 1) * c));
}

/** The joiner: add both lists, drop what is below zero, multiply by the weights of one answer. */
export function joinSum(model: Pack<Meta>, clip: Pack<unknown>, t: number, u: number, answer: number) {
  const row = model.meta.used.indexOf(answer);
  const s = clip.get('enc').data.subarray(t * WIDE, (t + 1) * WIDE);
  const p = clip.get('target').data.subarray(u * WIDE, (u + 1) * WIDE);
  const w = model.get('join.w').data.subarray(row * WIDE, (row + 1) * WIDE);
  const parts = Array.from({ length: WIDE }, (_, i) => {
    const sum = Math.max(0, s[i] + p[i]);
    return { i, source: s[i], target: p[i], sum, weight: w[i], value: sum * w[i] };
  });
  const bias = model.get('join.b').data[row];
  const score = parts.reduce((a, x) => a + x.value, bias);
  const U = clip.get('target').shape[0];
  const lse = clip.get('lse').data[t * U + u];
  return { parts, bias, score, total: Math.exp(lse), share: Math.exp(score - lse) };
}
/** The five best answers at one place of the grid. */
export function best(clip: Pack<unknown>, t: number, u: number) {
  const U = clip.get('target').shape[0];
  const at = (t * U + u) * 5;
  return Array.from({ length: 5 }, (_, i) => ({ id: clip.get('top').data[at + i], share: clip.get('topShare').data[at + i] }));
}
/** One of the 512 numbers of a moment: 80 pitch bands of one of its four frames, times weights. */
export function stepSum(model: Pack<Meta>, clip: Pack<unknown>, row: number, t: number) {
  const d = model.meta.dims.step[row];
  const frame = t * 4 + Math.floor(d / 128);
  const mel = clip.get('mel');
  const values = Array.from({ length: 80 }, (_, i) => (frame < mel.shape[0] ? mel.data[frame * 80 + i] : 0));
  const weights = Array.from(model.get('in.w').data.subarray(row * 80, (row + 1) * 80));
  return { d, frame, values, weights, sum: values.reduce((s, v, i) => s + v * weights[i], 0) };
}
/** One memory cell of the predictor, for one written piece. */
export function cell(clip: Pack<unknown>, layer: number, row: number, u: number) {
  const g = (n: string) => {
    const a = clip.get(`lstm.${n}`);
    return a.data[(layer * a.shape[1] + row) * a.shape[2] + u];
  };
  const v = { keep: g('forget'), before: g('before'), let: g('in'), fresh: g('new'), raw: g('raw'), cell: g('cell'), show: g('out'), h: g('h') };
  return { ...v, sum: v.keep * v.before + v.let * v.fresh, out: v.show * Math.tanh(v.cell) };
}
