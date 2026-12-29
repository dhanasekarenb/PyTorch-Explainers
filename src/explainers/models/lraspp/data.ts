import type { Pack } from '../../engine/pack.ts';
import { finishMap, mapOf, place, scoresOf, type PhotoInfo, type Scores } from '../fcn/seg.ts';

/** What the experiment changes. */
export type Change = 'full' | 'noEarly' | 'dials1';
export const CHANGES: Change[] = ['full', 'noEarly', 'dials1'];
export interface Cost {
  name: string;
  id: string;
  body: string;
  params: number;
  mults: number;
  head: number;
  metrics: { miou: number; pixel_acc: number };
}
export interface ModelMeta {
  photos: PhotoInfo[];
  classes: string[];
  body: number[][];
  bodyMaps: number[];
  maps: number[];
  high: number[];
  low: number[];
  compare: Cost[];
}
export interface PhotoMeta {
  size: [number, number];
  /** Size of the last maps of the body (1/16) and of the early ones (1/8). */
  high: [number, number];
  low: [number, number];
  runs: Array<{ counts: number[]; same?: number }>;
  sizes: Array<[number, number]>;
}
export interface Column {
  maps: Float32Array[];
  rows: number;
  cols: number;
}
export interface Net {
  /** 1/2, 1/4, the early maps at 1/8, 1/16 and the last maps at 1/16. */
  body: Column[];
  low: Column;
  high: Column;
  z: Float32Array[];
  maps: Float32Array[];
  dialSums: Float32Array;
  /** All 128. */
  dials: Float32Array;
  average: Float32Array[];
  /** For each kind of run: the maps after the dials, 21 late maps at 1/16, 21 early maps at 1/8, and their sum. */
  runs: Record<Change, { dial: number[]; turned: Float32Array[]; late: Float32Array[]; lateUp: Float32Array[]; early: Float32Array[]; scores: Scores }>;
}
const split = (a: { data: Float32Array; shape: number[] }) => Array.from({ length: a.shape[0] }, (_, i) => mapOf(a, i));
const column = (a: { data: Float32Array; shape: number[] }): Column => ({ maps: split(a), rows: a.shape[1], cols: a.shape[2] });

/** One map enlarged with the bilinear rule. */
export function enlarge(map: Float32Array, rows: number, cols: number, h: number, w: number): Float32Array {
  const xs = Array.from({ length: w }, (_, c) => place(c, cols, w));
  const out = new Float32Array(h * w);
  for (let r = 0; r < h; r++) {
    const y = place(r, rows, h);
    for (let c = 0; c < w; c++) {
      const { a, b, t } = xs[c];
      out[r * w + c] = (1 - y.t) * ((1 - t) * map[y.a * cols + a] + t * map[y.a * cols + b]) + y.t * ((1 - t) * map[y.b * cols + a] + t * map[y.b * cols + b]);
    }
  }
  return out;
}
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>): Net {
  const m = model.meta;
  const [h, w] = photo.meta.size;
  const [rows, cols] = photo.meta.low;
  const [hr, hc] = photo.meta.high;
  const [low, high] = [column(photo.get('low')), column(photo.get('high'))];
  const line = model.get('map.line').data;
  const z = split(photo.get('z'));
  const maps = z.map((v, i) => finishMap(v, line.subarray(i * 2, i * 2 + 2)));
  const dials = photo.get('dials').data;
  const dial = m.maps.map((i) => dials[i]);
  const turned = maps.map((v, i) => v.map((x) => x * dial[i]));
  const up = (v: Float32Array) => enlarge(v, hr, hc, rows, cols);
  const late = split(photo.get('late'));
  const lateUp = late.map(up);
  const score = split(photo.get('score'));
  const early = score.map((s, k) => s.map((v, i) => v - lateUp[k][i]));
  const late1 = split(photo.get('late1'));
  const late1Up = late1.map(up);
  const joined = (a: Float32Array[], b: Float32Array[] | null): Scores => {
    const data = new Float32Array(a.length * rows * cols);
    a.forEach((v, k) => data.set(b ? v.map((x, i) => x + b[k][i]) : v, k * rows * cols));
    return { data, rows, cols, h, w };
  };
  return {
    body: [column(photo.get('body0')), column(photo.get('body1')), low, column(photo.get('body2')), high],
    low,
    high,
    z,
    maps,
    dialSums: photo.get('dialSums').data,
    dials,
    average: Array.from(photo.get('average').data, (v) => Float32Array.of(v)),
    runs: {
      full: { dial, turned, late, lateUp, early, scores: scoresOf(photo, 'score', h, w) },
      noEarly: { dial, turned, late, lateUp, early: early.map((e) => new Float32Array(e.length)), scores: joined(lateUp, null) },
      dials1: { dial: dial.map(() => 1), turned: maps, late: late1, lateUp: late1Up, early, scores: joined(late1Up, early) },
    },
  };
}
