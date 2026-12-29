import type { Pack } from '../../engine/pack.ts';

export interface PhotoInfo {
  id: string;
  w: number;
  h: number;
  credit: string;
}
export interface Meta {
  photos: PhotoInfo[];
  filters: number[];
  maps: number[];
  /** Layers whose attention covers the whole picture; the others stay inside windows. */
  everywhere: number[];
  window: number;
  counts: { encoder: number; prompt: number; decoder: number; table: number };
  ms: { encoder: number; point: number; device: string };
  /** Over all photos: second points inside the first mask, how many SAM gave up, and how often it kept the first point. */
  totals: Totals;
  torch: string;
}
export interface Totals {
  asked: number;
  obeyed: number;
  keptFirst: number;
}
export interface Shot extends Totals {
  w: number;
  h: number;
  rows: number;
  cols: number;
  /** The point with everything written down. */
  first: number;
  points: Array<[number, number]>;
  mapRows: number;
  maskRows: number;
  place: [number, number];
}
export const NUMBERS = 256;

/** One row of an array: everything after the first `at.length` indices. */
export function part(p: Pack<unknown>, name: string, ...at: number[]): Float32Array {
  const { data, shape } = p.get(name);
  const n = shape.slice(at.length).reduce((a, b) => a * b, 1);
  let i = 0;
  at.forEach((v, k) => (i = i * shape[k] + v));
  return data.slice(i * n, (i + 1) * n) as Float32Array;
}

/** Mask number `n` as 0 and 1, `maskRows` × 256. First all points × 3, then one for every second point. */
export function maskAt(p: Pack<Shot>, n: number): Uint8Array {
  const at = p.get('at').data;
  const runs = p.get('runs').data;
  const out = new Uint8Array(p.meta.maskRows * 256);
  let on = 0;
  let i = 0;
  for (let k = at[n]; k < at[n + 1]; k++) {
    if (on) out.fill(1, i, i + runs[k]);
    i += runs[k];
    // A byte of 255 means that the same stretch goes on.
    if (runs[k] < 255) on = 1 - on;
  }
  return out;
}
export const pairAt = (p: Pack<Shot>, second: number) => maskAt(p, p.meta.points.length * 3 + second);
export const areaOf = (m: Uint8Array) => m.reduce((a, b) => a + b, 0) / m.length;
export const inside = (p: Pack<Shot>, m: Uint8Array, point: number) => m[Math.floor(p.meta.points[point][1] / 4) * 256 + Math.floor(p.meta.points[point][0] / 4)] === 1;
export const bestOf = (s: ArrayLike<number>) => (s[1] > s[0] ? (s[2] > s[1] ? 2 : 1) : s[2] > s[0] ? 2 : 0);

/** Number `i` of the 256 that stand for a point: a wave over the picture, plus a learned number for "this" or "not this". */
export function codeOf(p: Pack<Meta>, [x, y]: [number, number], i: number, label: 'yes' | 'no') {
  const t = p.get('table').data;
  const k = i % 128;
  // The library moves the point to the middle of its pixel and counts from −1 to 1.
  const [across, down] = [((x + 0.5) / 1024) * 2 - 1, ((y + 0.5) / 1024) * 2 - 1];
  const turn = 2 * Math.PI * (across * t[k] + down * t[128 + k]);
  const wave = i < 128 ? Math.sin(turn) : Math.cos(turn);
  const learned = p.get(label).data[i];
  return { across, down, a: t[k], b: t[128 + k], turn, wave, learned, value: wave + learned };
}
export const codeAll = (p: Pack<Meta>, at: [number, number], label: 'yes' | 'no') => Float32Array.from({ length: NUMBERS }, (_, i) => codeOf(p, at, i, label).value);

/** One pixel of a mask: 32 products. */
export function pixelOf(p: Pack<Shot>, point: number, mask: number, cell: number) {
  const { data: up, shape } = p.get('up');
  const n = shape[1] * shape[2];
  return Array.from(part(p, 'hyper', point, mask), (weight, i) => ({ weight, value: up[i * n + cell], adds: weight * up[i * n + cell] }));
}
