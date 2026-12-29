import type { Pack } from '../../engine/pack';
import type { ClipInfo } from '../video-resnet/video';
import type { Why } from '../video-resnet/parts';

/** 32 frames become 16 steps in time. A window holds 8 steps of 7 × 7 places. */
export const FRAMES = 32;
export const STEPS = 16;
export const SIDE = 80;
export const ROWS = 8;
export const WIN = [8, 7, 7] as const;
export const SEATS = 8 * 7 * 7;
export const SHIFT = [4, 3, 3] as const;
export const NUMBERS = 32;
/** The marked token can stand on a grid of three by three places. */
export const PLACES = 3;
/** The step of the token in the sums. */
export const STEP = 8;
export const FIRST = 56;

export type Mode = 'on' | 'space' | 'time' | 'none';
export interface Block {
  side: number;
  dim: number;
  heads: number;
  stage: number;
  /** Steps and places the windows move in this block. */
  shift: number[];
}
export interface ModelMeta {
  clips: ClipInfo[];
  names: Record<string, string>;
  patch: number[];
  stage: number[][];
  blocks: Block[];
  compare: Array<{ name: string; params: number; ops: number; top1: number; top5: number; frames: number; page: string }>;
  rate: number;
}
type At = [number, number, number];
export interface Example {
  head: number;
  key: At;
  match: { chans: number[]; q: number[]; k: number[]; rest: number; sum: number; pos: number; score: number; expSum: number; share: number };
  mix: { chan: number; keys: At[]; shares: number[]; values: number[]; rest: number; value: number };
  mlp: { chan: number; hidden: number[]; values: number[]; weights: number[]; rest: number; bias: number; sum: number; before: number; value: number };
}
export interface Merged {
  chan: number;
  sums: number[];
  nums: number[];
  values: number[];
  weights: number[];
  value: number;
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
  patch: { map: number; color: number; part: number; bias: number; sum: number; slope: number; shift: number; value: number };
  examples: Example[];
  merged: Merged[];
  runs: Record<Mode, Run>;
}

const cut = (a: { data: Float32Array; shape: number[] }) => {
  const n = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, i) => a.data.subarray(i * n, i * n + n) as Float32Array);
};
export const slice = (map: Float32Array, side: number, t: number) => map.subarray(t * side * side, (t + 1) * side * side) as Float32Array;
export const drawnSide = (side: number) => Math.min(28, side);
/** Row or column of a token under the i-th of the three places. */
export const place = (i: number, side: number) => Math.floor(((i + 0.5) / PLACES) * side);
/** The marked token in a layer with `side` places: step, row, column. */
export const token = (who: number, step: number, side: number): At => [step, place(Math.floor(who / PLACES), side), place(who % PLACES, side)];

/** How far the windows of a block move when some shifts are switched off. */
export const shiftOf = (b: Block, mode: Mode): number[] => [mode === 'time' || mode === 'none' ? 0 : b.shift[0], ...b.shift.slice(1).map((s) => (mode === 'space' || mode === 'none' ? 0 : s))];
/** First position of the window that holds position p. Windows at the edge start before 0 or end after the last place. */
export const start = (p: number, axis: number, shift: number) => Math.floor((p - shift + WIN[axis]) / WIN[axis]) * WIN[axis] - WIN[axis] + shift;
export const windowOf = (at: At, shift: number[]): At => at.map((p, i) => start(p, i, shift[i])) as At;
/** Where the windows are cut along one axis. */
export const cuts = (size: number, axis: number, shift: number) => Array.from({ length: size - 1 }, (_, i) => i + 1).filter((p) => start(p, axis, shift) === p);

/** The tokens that one token can have changed, after each block: 1 or 0 for 16 × side × side places. */
export function reach(blocks: Block[], who: number, step: number, mode: Mode): Float32Array[] {
  let side = FIRST;
  let now = new Float32Array(STEPS * side * side);
  const [t0, y0, x0] = token(who, step, side);
  now[(t0 * side + y0) * side + x0] = 1;
  return blocks.map((b) => {
    if (b.side !== side) {
      const half = new Float32Array(STEPS * b.side * b.side);
      now.forEach((v, i) => {
        if (v) half[(Math.floor(i / (side * side)) * b.side + (Math.floor((i % (side * side)) / side) >> 1)) * b.side + ((i % side) >> 1)] = 1;
      });
      now = half;
      side = b.side;
    }
    const shift = shiftOf(b, mode);
    const key = (i: number) => windowOf([Math.floor(i / (side * side)), Math.floor((i % (side * side)) / side), i % side], shift).join();
    const hit = new Set<string>();
    now.forEach((v, i) => {
      if (v) hit.add(key(i));
    });
    now = now.map((_, i) => Number(hit.has(key(i))));
    return now;
  });
}
export const shareOf = (map: Float32Array) => map.reduce((s, v) => s + v, 0) / map.length;

export interface Net {
  patch: Float32Array[];
  out: Float32Array[][];
  /** Shares of one place over the 8 × 7 × 7 seats of its window, mean of all heads. */
  look: (block: number, who: number, step: number) => Float32Array;
}
export function buildNet(model: Pack<ModelMeta>, clip: Pack<ClipMeta>): Net {
  return {
    patch: cut(clip.get('patch.map')),
    out: model.meta.blocks.map((_, i) => cut(clip.get(`b${i}.out`))),
    look: (block, who, step) => {
      const at = step * PLACES * PLACES + who;
      const peak = clip.get(`b${block}.peak`).data[at];
      return clip.get(`b${block}.look`).data.subarray(at * SEATS, (at + 1) * SEATS).map((v) => (v / 255) * peak);
    },
  };
}
