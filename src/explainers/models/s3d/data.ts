import type { Pack } from '../../engine/pack';
import type { ClipInfo } from '../video-resnet/video';

/** The network gets 64 frames. The board has 16 moments: frame 3, 7, 11 and so on. */
export const FRAMES = 64;
export const FILM = 16;
export const SIDE = 96;
export const ROWS = 10;
/** The path of each drawn row. */
export const LANE = [0, 0, 1, 1, 1, 1, 2, 2, 3, 3];
export const lanes = (j: number) => LANE.flatMap((l, r) => (l === j ? [r] : []));
export const frameOf = (film: number) => film * 4 + 2;
/** The step in time a layer with n steps shows for a moment, and a moment that shows a step. */
export const stepOf = (film: number, n: number) => (n > 8 ? Math.floor((frameOf(film) * n) / FRAMES) : film >> 1);
export const filmOf = (step: number, n: number) => (n > 8 ? Math.round(((step * FRAMES) / n - 2) / 4 + (n === 16 ? 0.5 : 0)) : step * 2);

export interface Module {
  name: string;
  in: number;
  steps: number;
  side: number;
  out: number;
  /** 1×1 filters in each path. */
  one: number[];
  /** Maps after space and after time, in the two long paths. */
  wide: number[];
  weights: number;
}
export interface ModelMeta {
  clips: ClipInfo[];
  names: Record<string, string>;
  modules: Module[];
  compare: Array<{ name: string; params: number; ops: number; top1: number; top5: number; frames: number; side: number; page: string }>;
  split: number;
  whole: number;
  params: number;
  runs: Record<string, number[]>;
  rate: number;
}
export interface ClipMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Array<{ channels: number[]; average: number[]; weight: number[]; rest: number; bias: number; score: number }>;
  runs: Array<{ id: string; probs: number[]; best: Array<[number, number]> }>;
  maps: Record<string, number[]>;
  last: number[];
}

/** The strongest cell of a map, and the sum behind it. */
export interface Sum {
  t: number;
  row: number;
  col: number;
  z: number;
  slope: number;
  shift: number;
  value: number;
  rest: number;
  parts: Array<{ map: number; values: number[]; weights: number[] }>;
}
export interface Peak {
  t: number;
  row: number;
  col: number;
  value: number;
  values: number[];
}
export interface Column {
  /** Channel of each row. */
  maps: number[];
  /** (moments, side, side) of each row. */
  data: Float32Array[];
  drawn: number;
  sums: Sum[];
}
const cut = (a: { data: Float32Array; shape: number[] }) => {
  const n = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, i) => a.data.subarray(i * n, i * n + n) as Float32Array);
};
export function column(clip: Pack<ClipMeta>, key: string, cells: number): Column {
  const a = clip.get(`${key}.map`);
  const parts = (r: Float32Array) => Array.from({ length: (r.length - 8) / (1 + 2 * cells) }, (_, i) => 8 + i * (1 + 2 * cells)).map((p) => ({ map: r[p], values: [...r.subarray(p + 1, p + 1 + cells)], weights: [...r.subarray(p + 1 + cells, p + 1 + 2 * cells)] }));
  return {
    maps: clip.meta.maps[key],
    data: cut(a),
    drawn: a.shape[2],
    sums: cells ? cut(clip.get(`${key}.sum`)).map((r) => ({ t: r[0], row: r[1], col: r[2], z: r[3], slope: r[4], shift: r[5], value: r[6], rest: r[7], parts: parts(r) })) : [],
  };
}
export type StemKey = 'space1' | 'time1' | 'one' | 'space2' | 'time2';
export type Step = 'one' | 'space' | 'time' | 'pool';
/** What a layer looks at: how many numbers of one map a filter covers. */
export const CELLS: Record<StemKey, number> = { space1: 49, time1: 7, one: 1, space2: 9, time2: 3 };
export interface Net {
  stem: Record<StemKey, Column>;
  /** For each module and row: the drawn steps of its path. */
  modules: Array<Array<Partial<Record<Step, { map: number; data: Float32Array; sum?: Sum; peak?: Peak }>>>>;
  pools: Array<Peak & { map: number }>;
}
/** The steps of each path, in order. The last one is what the path gives. */
export const PATHS: Step[][] = [['one'], ['one', 'space', 'time'], ['one', 'space', 'time'], ['pool', 'one']];
export function buildNet(model: Pack<ModelMeta>, clip: Pack<ClipMeta>): Net {
  const stem = Object.fromEntries((Object.keys(CELLS) as StemKey[]).map((k) => [k, column(clip, `stem.${k}`, CELLS[k])])) as Net['stem'];
  const modules = model.meta.modules.map((m) =>
    LANE.map((lane, r) => {
      const i = r - lanes(lane)[0];
      return Object.fromEntries(
        PATHS[lane].map((step) => {
          const c = column(clip, `${m.name}.${step}${step === 'pool' ? '' : lane}`, { one: 1, space: 9, time: 3, pool: 0 }[step]);
          const p = step === 'pool' ? cut(clip.get(`${m.name}.pool.sum`))[i] : null;
          return [step, { map: c.maps[i], data: c.data[i], sum: c.sums[i], peak: p ? { t: p[0], row: p[1], col: p[2], value: p[3], values: [...p.subarray(4)] } : undefined }];
        }),
      );
    }),
  );
  const pools = [0, 1, 2, 3].map((j) => {
    const p = clip.get(`pool${j}`).data;
    return { map: p[0], t: p[1], row: p[2], col: p[3], value: p[4], values: [...p.subarray(5)] };
  });
  return { stem, modules, pools };
}
export const slice = (map: Float32Array, side: number, t: number) => map.subarray(t * side * side, (t + 1) * side * side) as Float32Array;
/** Drawn step of a map for a moment: 16 of them, or 8 at the end. */
export const at = (map: Float32Array, side: number, film: number) => slice(map, side, map.length / (side * side) === 8 ? film >> 1 : film);

/** The time side of the network: width and stride of everything that spans several steps. `upto` counts them. */
export const TIMES: Array<[width: number, stride: number, pad: number]> = [[7, 2, 3], [3, 1, 1], [3, 1, 1], [3, 1, 1], [3, 2, 1], ...Array.from({ length: 5 }, (): [number, number, number] => [3, 1, 1]), [2, 2, 0], [3, 1, 1], [3, 1, 1]];
export const MODULE_DEPTH = [3, 4, 6, 7, 8, 9, 10, 12, 13];
/** First and last frame a step has seen. */
export function framesSeen(upto: number, step: number): [number, number] {
  let [a, b] = [step, step];
  for (const [w, s, p] of TIMES.slice(0, upto).reverse()) [a, b] = [a * s - p, b * s - p + w - 1];
  return [Math.max(0, a), Math.min(FRAMES - 1, b)];
}

/** Weights of the four paths, split and with whole 3×3×3 filters. */
export function weigh(m: Module) {
  const path = (one: number, wide?: number) => ({ split: m.in * one + (wide ? one * wide * 9 + wide * wide * 3 : 0), whole: m.in * one + (wide ? one * wide * 27 : 0), out: wide ?? one });
  return [path(m.one[0]), path(m.one[1], m.wide[0]), path(m.one[2], m.wide[1]), path(m.one[3])];
}
export const RUNS: Array<{ id: string; label: string; text: string }> = [
  { id: 'all', label: '64 frames', text: 'all 64 frames' },
  { id: 'mid32', label: 'Middle 32', text: 'the 32 frames in the middle' },
  { id: 'mid16', label: 'Middle 16', text: 'the 16 frames in the middle' },
  { id: 'every2', label: 'Every 2nd', text: 'every second frame' },
  { id: 'every4', label: 'Every 4th', text: 'every fourth frame' },
];
