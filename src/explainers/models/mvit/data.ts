import type { Pack } from '../../engine/pack';
import type { ClipInfo } from '../video-resnet/video';
import type { Why } from '../video-resnet/parts';

/** 16 frames become 8 steps in time. Shares are drawn on 7 × 7 places in each step. */
export const FRAMES = 16;
export const STEPS = 8;
export const SIDE = 96;
export const ROWS = 8;
export const KEY = 7;
/** Queries can be chosen on a grid of five by five places. */
export const PLACES = 5;
export const NUMBERS = 96;

export interface Block {
  /** Places along one side after and before the block. */
  side: number;
  from: number;
  keySide: number;
  dim: number;
  inDim: number;
  heads: number;
  stage: number;
  strideQ: number;
  strideK: number;
}
export interface ModelMeta {
  clips: ClipInfo[];
  names: Record<string, string>;
  patch: number[];
  stage: number[][];
  head: number[][][];
  blocks: Block[];
  compare: Array<{ name: string; params: number; ops: number; top1: number; top5: number; frames: number; page: string }>;
  cover: number[];
  rate: number;
}
export interface Example {
  head: number;
  key: number;
  keySide: number;
  side: number;
  from: number;
  stride: number;
  pool: { chan: number; sum: number; slope: number; shift: number; value: number };
  match: { chans: number[]; q: number[]; k: number[]; rest: number; sum: number; pos: number[]; score: number; expSum: number; share: number };
  mix: { chan: number; keys: number[]; shares: number[]; values: number[]; rest: number; sum: number; own: number; value: number };
  mlp: { chan: number; hidden: number[]; values: number[]; weights: number[]; rest: number; bias: number; sum: number; before: number; value: number };
}
export interface Run {
  probs: number[];
  best: Array<[number, number]>;
}
export interface ClipMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  place: [number, number, number];
  patch: { map: number; row: number; col: number; frame: number; part: number; color: number; bias: number; value: number };
  examples: Example[];
  most: Run[];
  least: Run[];
  covered: number[];
}
/** The class token, or one of 25 places. */
export type Who = 'class' | number;

const cut = (a: { data: Float32Array; shape: number[] }) => {
  const n = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, i) => a.data.subarray(i * n, i * n + n) as Float32Array);
};
export const slice = (map: Float32Array, side: number, t: number) => map.subarray(t * side * side, (t + 1) * side * side) as Float32Array;
export const drawnSide = (side: number) => Math.min(28, side);
/** Row or column of a token under the i-th of the five places. */
export const place = (i: number, side: number) => Math.floor(((i + 0.5) / PLACES) * side);

export interface BlockData {
  out: Float32Array[];
  q: Float32Array[];
  k: Float32Array[];
  v: Float32Array[];
}
export interface Net {
  patch: Float32Array[];
  blocks: BlockData[];
  /** Shares over 8 × 7 × 7 places. The class token can be read head by head, a place is the mean of all heads. */
  look: (block: number, who: Who, step: number, head?: number | null) => Float32Array;
  /** Places of the clip, from most to least looked at by the class token in the last block. */
  order: Float32Array;
}
export function buildNet(model: Pack<ModelMeta>, clip: Pack<ClipMeta>): Net {
  const all = STEPS * KEY * KEY;
  return {
    patch: cut(clip.get('patch.map')),
    blocks: model.meta.blocks.map((_, i) => ({ out: cut(clip.get(`b${i}.out`)), q: cut(clip.get(`b${i}.q`)), k: cut(clip.get(`b${i}.k`)), v: cut(clip.get(`b${i}.v`)) })),
    order: clip.get('order').data,
    look: (block, who, step, head = null) => {
      if (who !== 'class') {
        const at = step * PLACES * PLACES + who;
        const peak = clip.get(`b${block}.peak`).data[at];
        return clip.get(`b${block}.look`).data.subarray(at * all, (at + 1) * all).map((v) => (v / 255) * peak);
      }
      const heads = cut(clip.get(`b${block}.class`));
      return head === null ? heads[0].map((_, i) => heads.reduce((s, h) => s + h[i], 0) / heads.length) : heads[head];
    },
  };
}

/** Tokens in and comparisons per head, with pooling and without. The class token counts too. */
export function cost(b: Block) {
  const tokens = (side: number) => STEPS * side * side + 1;
  const [before, queries, keys] = [tokens(b.from), tokens(b.side), tokens(b.keySide)];
  return { before, queries, keys, pooled: queries * keys, full: before * before };
}
export type Cover = 'none' | 'most' | 'least';
export function runOf(clip: ClipMeta, cover: Cover, amount: number): Run {
  return cover === 'none' ? { probs: clip.probs, best: clip.classes.slice(0, 5).map((c, i) => [c, clip.probs[i]]) } : clip[cover][amount];
}
/** The covered places of a run. */
export function covered(order: Float32Array, cover: Cover, count: number): Set<number> {
  return new Set(cover === 'none' ? [] : cover === 'most' ? order.slice(0, count) : order.slice(-count));
}
