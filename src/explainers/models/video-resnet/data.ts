import type { Pack } from '../../engine/pack';
import type { ClipInfo } from './video';

export const FRAMES = 16;
export const SIDE = 112;
export const HALF = 56;
export const ROWS = 8;
/** Stem: 45 maps that look at space, then 64 that look at time. */
export const SPACE = 45;
export const TIME = 64;

export interface Block {
  name: string;
  stage: number;
  steps: number;
  side: number;
  inSteps: number;
  inSide: number;
  in: number;
  mid: number;
  mid2: number;
  out: number;
  stride: number;
  split: number;
  projection: boolean;
}
export interface Run {
  probs: number[];
  best: Array<[number, number]>;
  order?: number[];
}
export interface ModelMeta {
  clips: ClipInfo[];
  names: Record<string, string>;
  stem: number[];
  stemMid: number[];
  stage: number[][];
  first: number[][];
  blocks: Block[];
  compare: Array<{ name: string; params: number; ops: number; top1: number; top5: number }>;
  mean: number[];
  std: number[];
  rate: number;
  frames: number;
}
export interface ClipMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Array<{ channels: number[]; average: number[]; weight: number[]; rest: number; bias: number; score: number }>;
  freeze: Run[];
  reverse: Run;
  shuffle: Run[];
}

/** The strongest cell of a map: where it is, the raw sum, batch norm as a line, and the value after it. */
interface Sum {
  t: number;
  row: number;
  col: number;
  z: number;
  slope: number;
  shift: number;
  value: number;
  rest: number;
}
const sum = (a: Float32Array): Sum => ({ t: a[0], row: a[1], col: a[2], z: a[3], slope: a[4], shift: a[5], value: a[6], rest: a[7] });
/** Three steps in time of a few input maps. */
export interface TimeSum extends Sum {
  parts: Array<{ map: number; values: number[]; weights: number[] }>;
}
/** Nine cells of one input map. */
export interface SpaceSum extends Sum {
  map: number;
  values: number[];
  weights: number[];
}
export interface HalfStep {
  space: Float32Array[];
  time: Float32Array[];
  spaceSum: SpaceSum[];
  timeSum: TimeSum[];
}
export interface BlockData {
  /** Width of the drawn maps: at most 28. */
  drawn: number;
  halves: [HalfStep, HalfStep];
  out: Float32Array[];
  add: Array<{ skip: number; change: number; out: number }>;
}
export interface Net {
  /** Three colour planes of one frame, as the model gets them. */
  input: (t: number) => Float32Array;
  /** All 45 space maps of a frame, after norm and ReLU. */
  space: (t: number) => Float32Array;
  /** One of the 64 time maps. */
  time: (map: number, t: number) => Float32Array;
  /** The sum behind one cell of a time map. */
  timeAt: (map: number, t: number, row: number, col: number) => TimeSum;
  blocks: BlockData[];
}

const rowsOf = (a: { data: Float32Array; shape: number[] }) => {
  const n = a.shape[1];
  return Array.from({ length: a.shape[0] }, (_, i) => a.data.subarray(i * n, i * n + n) as Float32Array);
};
const cut = (a: { data: Float32Array; shape: number[] }) => {
  const n = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, i) => a.data.subarray(i * n, i * n + n) as Float32Array);
};
/** One step in time of a drawn map. */
export const slice = (map: Float32Array, side: number, t: number) => map.subarray(t * side * side, (t + 1) * side * side) as Float32Array;
/** The step in time a layer shows for a frame. */
export const stepOf = (frame: number, steps: number) => Math.floor((frame * steps) / FRAMES);

/** 49 pixels of one colour under the 7×7 kernel. */
export function under(plane: Float32Array, row: number, col: number): number[] {
  return Array.from({ length: 49 }, (_, i) => {
    const y = row * 2 - 3 + Math.floor(i / 7);
    const x = col * 2 - 3 + (i % 7);
    return y < 0 || x < 0 || y >= SIDE || x >= SIDE ? 0 : plane[y * SIDE + x];
  });
}

export function buildNet(model: Pack<ModelMeta>, clip: Pack<ClipMeta>): Net {
  const m = model.meta;
  const pixels = clip.get('pixels').data;
  const n = SIDE * SIDE;
  const cells = HALF * HALF;
  const once = <T,>(make: (t: number) => T) => {
    const kept = new Map<number, T>();
    return (t: number) => {
      if (!kept.has(t)) kept.set(t, make(t));
      return kept.get(t)!;
    };
  };
  const input = once((t) => {
    const out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (pixels[(t * n + i) * 3 + c] / 255 - m.mean[c]) / m.std[c];
    return out;
  });
  const w = model.get('stem.space').data;
  const line0 = model.get('stem.line0').data;
  const space = once((t) => {
    const x = input(t);
    const out = new Float32Array(SPACE * cells);
    for (let f = 0; f < SPACE; f++)
      for (let r = 0; r < HALF; r++)
        for (let c = 0; c < HALF; c++) {
          let z = 0;
          for (let k = 0; k < 3; k++)
            for (let i = 0; i < 7; i++) {
              const y = r * 2 - 3 + i;
              if (y < 0 || y >= SIDE) continue;
              const from = (k * SIDE + y) * SIDE;
              const kernel = (f * 3 + k) * 49 + i * 7;
              for (let j = 0; j < 7; j++) {
                const q = c * 2 - 3 + j;
                if (q >= 0 && q < SIDE) z += x[from + q] * w[kernel + j];
              }
            }
          out[f * cells + r * HALF + c] = Math.max(0, z * line0[f * 2] + line0[f * 2 + 1]);
        }
    return out;
  });
  const tw = model.get('stem.time').data;
  const line1 = model.get('stem.line1').data;
  const time = (map: number, t: number) => {
    const out = new Float32Array(cells);
    for (let j = 0; j < 3; j++) {
      const at = t - 1 + j;
      if (at < 0 || at >= FRAMES) continue;
      const maps = space(at);
      for (let i = 0; i < SPACE; i++) {
        const k = tw[(map * SPACE + i) * 3 + j];
        for (let p = 0; p < cells; p++) out[p] += k * maps[i * cells + p];
      }
    }
    return out.map((z) => Math.max(0, z * line1[map * 2] + line1[map * 2 + 1]));
  };
  const timeAt = (map: number, t: number, row: number, col: number): TimeSum => {
    const all = Array.from({ length: SPACE }, (_, i) => {
      const values = [t - 1, t, t + 1].map((at) => (at < 0 || at >= FRAMES ? 0 : space(at)[i * cells + row * HALF + col]));
      const weights = [0, 1, 2].map((j) => tw[(map * SPACE + i) * 3 + j]);
      return { map: i, values, weights, adds: values.reduce((s, v, j) => s + v * weights[j], 0) };
    });
    const z = all.reduce((s, p) => s + p.adds, 0);
    const parts = [...all].sort((a, b) => Math.abs(b.adds) - Math.abs(a.adds)).slice(0, 4);
    const [slope, shift] = [line1[map * 2], line1[map * 2 + 1]];
    return { t, row, col, z, slope, shift, value: Math.max(0, z * slope + shift), rest: z - parts.reduce((s, p) => s + p.adds, 0), parts };
  };
  const blocks = m.blocks.map((b, i): BlockData => {
    const half = (h: number): HalfStep => ({
      space: cut(clip.get(`b${i}.space${h}`)),
      time: cut(clip.get(`b${i}.time${h}`)),
      timeSum: rowsOf(clip.get(`b${i}.t${h}`)).map((a) => ({ ...sum(a), parts: [0, 1, 2, 3].map((k) => ({ map: a[8 + k * 7], values: [...a.subarray(9 + k * 7, 12 + k * 7)], weights: [...a.subarray(12 + k * 7, 15 + k * 7)] })) })),
      spaceSum: rowsOf(clip.get(`b${i}.s${h}`)).map((a) => ({ ...sum(a), map: a[8], values: [...a.subarray(9, 18)], weights: [...a.subarray(18, 27)] })),
    });
    return { drawn: Math.min(28, b.side), halves: [half(0), half(1)], out: cut(clip.get(`b${i}.out`)), add: rowsOf(clip.get(`b${i}.add`)).map(([skip, change, out]) => ({ skip, change, out })) };
  });
  return { input, space, time, timeAt, blocks };
}

/** Which frames one step of a layer has seen. `depth` counts time filters: 1 is the stem, then two for every block. */
export function framesSeen(blocks: Block[], depth: number, step: number): [number, number] {
  let reach = 1;
  let jump = 1;
  let left = depth - 1;
  for (const b of blocks) {
    if (left-- <= 0) break;
    reach += jump;
    jump *= b.stride;
    if (left-- <= 0) break;
    reach += jump;
  }
  return [Math.max(0, step * jump - reach), Math.min(FRAMES - 1, step * jump + reach)];
}
/** Weights of a block with whole 3×3×3 filters instead. */
export const whole = (b: Block) => (b.in * b.out + b.out * b.out) * 27;
/** Weights of the four small steps. */
export const pieces = (b: Block) => [b.in * b.mid * 9, b.mid * b.out * 3, b.out * b.mid2 * 9, b.mid2 * b.out * 3];

export type Mode = 'normal' | 'freeze' | 'reverse' | 'shuffle';
/** The real run for an order of frames. */
export function runOf(clip: ClipMeta, mode: Mode, frame: number, mix: number): Run {
  if (mode === 'freeze') return clip.freeze[frame];
  if (mode === 'reverse') return clip.reverse;
  if (mode === 'shuffle') return clip.shuffle[mix];
  return { probs: clip.probs, best: clip.classes.slice(0, 5).map((c, i) => [c, clip.probs[i]]) };
}
export function orderOf(clip: ClipMeta, mode: Mode, frame: number, mix: number): number[] {
  const all = Array.from({ length: FRAMES }, (_, i) => i);
  if (mode === 'freeze') return all.map(() => frame);
  if (mode === 'reverse') return all.reverse();
  return mode === 'shuffle' ? clip.shuffle[mix].order! : all;
}
