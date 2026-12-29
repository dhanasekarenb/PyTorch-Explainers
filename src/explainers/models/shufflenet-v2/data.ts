import { normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

/** Channels drawn per column. They form a small shuffle of their own: each drawn row really leads to the next drawn row. */
export const ROWS = 8;
export const HALF = ROWS / 2;

export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string }>;
  sizes: Array<{ name: string; channels: number[]; last: number; params: number; top1: number; ops: number }>;
  stages: Array<{ units: number; in: number; channels: number; side: number; params: number[] }>;
  /** Per stage: the real places of the drawn rows, first in the joined order of unit 1, then after the shuffle of each unit. */
  places: number[][][];
  filters: number[];
  last: number[];
  names: Record<string, string>;
  mean: number[];
  std: number[];
}
export interface Why {
  channels: number[];
  average: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export interface Run {
  probs: number[];
  best: [index: number, probability: number];
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  off: { one: Run[][]; stage: Run[] };
}
/** The shuffle of one unit, or of every unit in a stage, is skipped. */
export type Cut = { stage: number; unit: number | 'all' } | null;

/* ---------------------------------------------------------------- the shuffle */

/** Where a joined place goes: torchvision's channel_shuffle with 2 groups. */
export const shuffled = (place: number, count: number) => (place < count / 2 ? 2 * place : 2 * (place - count / 2) + 1);
/** The same rule for the drawn rows, and the way back. */
export const rowAfter = (row: number) => shuffled(row, ROWS);
export const rowBefore = (row: number) => (row % 2 === 0 ? row / 2 : HALF + (row - 1) / 2);

export interface Path {
  /** The unit that made this channel. */
  born: number;
  /** Its row after each unit, from `born` on. The picture is the same in all of them. */
  rows: number[];
  /** The unit that reads it and mixes it into new channels, or null when it leaves the stage untouched. */
  read: number | null;
}
/** The life of one drawn channel: made by one unit, carried untouched by the next ones, then read. */
export function follow(units: number, unit: number, row: number): Path {
  while (unit > 0 && row % 2 === 0) {
    row /= 2;
    unit--;
  }
  const rows = [row];
  let u = unit;
  while (u + 1 < units && row < HALF) {
    row = rowAfter(row);
    rows.push(row);
    u++;
  }
  return { born: unit, rows, read: u + 1 < units ? u + 1 : null };
}

/** Which places hold information from one channel after each normal unit. Row 0 is the start: only the channel itself. */
export function reach(count: number, start: number, units: number, shuffle: boolean): Uint8Array[] {
  let now = new Uint8Array(count);
  now[start] = 1;
  const out = [now];
  for (let u = 0; u < units; u++) {
    const heard = now.subarray(count / 2).includes(1);
    const next = new Uint8Array(count);
    // The lower half passes. In the other half every new channel reads every old one.
    for (let p = 0; p < count; p++) next[shuffle ? shuffled(p, count) : p] = p < count / 2 ? now[p] : Number(heard);
    out.push((now = next));
  }
  return out;
}
export const total = (a: Uint8Array) => a.reduce((t, v) => t + v, 0);

/* ---------------------------------------------------------------- the sums */

/** A 1×1 convolution at one spot: a few largest terms, the rest in one number, then batch norm as a line. */
export interface Mix {
  z: number;
  slope: number;
  shift: number;
  rest: number;
  channels: number[];
  values: Float32Array;
  weights: Float32Array;
}
export interface How {
  row: number;
  col: number;
  value: number;
  /** The first 1×1. A first unit's other branch has none. */
  first: Mix | null;
  /** The 3×3 of the one channel that adds most to the last sum. */
  deep: { window: Float32Array; weights: Float32Array; z: number; slope: number; shift: number; at: number };
  last: Mix;
  before: Float32Array;
  after: Float32Array;
}
const K = 5;
export const readMix = (a: Float32Array, at: number): Mix => ({
  z: a[at],
  slope: a[at + 1],
  shift: a[at + 2],
  rest: a[at + 3],
  channels: Array.from(a.subarray(at + 4, at + 4 + K)),
  values: a.subarray(at + 4 + K, at + 4 + 2 * K),
  weights: a.subarray(at + 4 + 2 * K, at + 4 + 3 * K),
});
const DEEP = 3 + 4 + 3 * K;

export const relu = (s: { z: number; slope: number; shift: number }) => Math.max(0, s.z * s.slope + s.shift);

/** The first layer: 3×3 filters, step 2, padding 1. One map for one colour of the photo. */
export function conv3(plane: Float32Array, kernel: Float32Array): Float32Array {
  const out = new Float32Array(112 * 112);
  for (let r = 0; r < 112; r++)
    for (let c = 0; c < 112; c++) {
      let s = 0;
      for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++) s += cellAt(plane, 224, r * 2 - 1 + y, c * 2 - 1 + x) * kernel[y * 3 + x];
      out[r * 112 + c] = s;
    }
  return out;
}
export const cellAt = (map: Float32Array, side: number, row: number, col: number) => (row < 0 || col < 0 || row >= side || col >= side ? 0 : map[row * side + col]);

/** Everything the picture draws for one photo. The first two layers are calculated here. The units were saved from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const input = normalise(photo.get('pixels').data, m.mean, m.std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * 224 * 224, (c + 1) * 224 * 224));
  const weight = model.get('conv1.weight').data;
  const kernel = (filter: number, color: number) => weight.subarray((filter * 3 + color) * 9, (filter * 3 + color) * 9 + 9);
  const [gain, bias, mean, vari] = ['weight', 'bias', 'mean', 'var'].map((k) => model.get(`bn1.${k}`).data);
  const lines = m.filters.map((f) => {
    const slope = gain[f] / Math.sqrt(vari[f] + 1e-5);
    return { slope, shift: bias[f] - mean[f] * slope };
  });
  /** One map per colour, before they are added up. */
  const parts = m.filters.map((f) => planes.map((p, c) => conv3(p, kernel(f, c))));
  const conv = parts.map((p, r) => p[0].map((v, i) => Math.max(0, (v + p[1][i] + p[2][i]) * lines[r].slope + lines[r].shift)));
  const pool = conv.map((map) => {
    const out = new Float32Array(56 * 56);
    for (let r = 0; r < 56; r++)
      for (let c = 0; c < 56; c++) {
        let best = 0;
        for (let y = r * 2 - 1; y <= r * 2 + 1; y++) for (let x = c * 2 - 1; x <= c * 2 + 1; x++) best = Math.max(best, cellAt(map, 112, y, x));
        out[r * 56 + c] = best;
      }
    return out;
  });
  const rows = (name: string) => {
    const a = photo.get(name);
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const stages = m.stages.map((s, k) =>
    Array.from({ length: s.units }, (_, u) => ({
      out: rows(`out${k}.${u}`),
      /** By joined row: null for the rows that passed untouched. */
      how: Array.from({ length: ROWS }, (_, j): How | null => {
        if (!photo.has(`how${k}.${u}.${j}`)) return null;
        const a = photo.get(`how${k}.${u}.${j}`).data;
        const d = a.subarray(DEEP);
        return {
          row: a[0],
          col: a[1],
          value: a[2],
          last: readMix(a, 3),
          deep: { window: d.subarray(0, 9), weights: d.subarray(9, 18), z: d[18], slope: d[19], shift: d[20], at: d[21] },
          first: d.length > 22 ? readMix(d, 22) : null,
          before: photo.get(`mid${k}.${u}.${j}`).data,
          after: photo.get(`deep${k}.${u}.${j}`).data,
        };
      }),
    })),
  );
  const last = rows('last').map((map, r) => {
    const a = rows('lasthow')[r];
    return { map, row: a[0], col: a[1], value: a[2], mix: readMix(a, 3), mean: map.reduce((t, v) => t + v, 0) / 49 };
  });
  return { planes, kernel, lines, parts, conv, pool, stages, last };
}
export type Net = ReturnType<typeof buildNet>;
/** The largest cell of a map. */
export const top = (a: Float32Array) => a.reduce((t, v) => Math.max(t, v), 0);
