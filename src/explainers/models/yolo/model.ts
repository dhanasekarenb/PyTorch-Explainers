import type { Pack } from '../../engine/pack.ts';
import { clip, finish, sigmoid, type Box, type Candidate, type Limits } from '../ssd/boxes.ts';

export const STRIDES = [8, 16, 32];
export const GRIDS = [52, 26, 13];
const STARTS = [0, 2704, 3380];
export const PLACES = 3549;
export const SCALES = [100, 50, 25];
export type Layer = 'stem' | 'b1' | 'b2' | 'b3' | 'b4' | 'up3' | 'up2' | 'up1' | 'down2' | 'down3';

/** One cell of a drawn map: products, batch norm, SiLU. */
export interface CellSum {
  cell: [row: number, col: number];
  maps: number;
  /** 3×3 filter: one subtotal per place. */
  parts?: number[];
  /** 1×1 filter: the strongest maps, and all the others together. */
  top?: Array<[map: number, value: number, weight: number]>;
  rest?: number;
  line: [slope: number, shift: number];
  out: number;
}
export interface PhotoMeta {
  id: string;
  credit: string;
  w: number;
  h: number;
}
export interface Meta {
  photos: PhotoMeta[];
  names: string[];
  drawn: Record<Layer, number[]>;
  channels: Record<Layer, number>;
  /** The grids in use for each recorded run; `ref` and `found` follow this order. */
  subsets: number[][];
  /** Per photo and size, per subset: [class, grid] of every answer. */
  found: Record<string, Array<Array<[number, number]>>>;
  limits: Limits;
  size: number;
  torch: string;
  counts: { backbone: number; neck: number; head: number };
}
export interface Shot {
  /** Width and height of the photo inside the 416 × 416 frame. */
  used: [number, number];
  ratio: number;
  keep: number[];
  strong: number;
  sums: Record<Layer, CellSum[]>;
  /** Per subset: place, class, score, box in pixels of the frame. */
  ref: number[][][];
}
export const silu = (v: number) => v * sigmoid(v);
export function solve(s: CellSum) {
  const total = (s.parts ?? s.top!.map(([, v, w]) => v * w)).reduce((a, b) => a + b, 0) + (s.rest ?? 0);
  const normed = total * s.line[0] + s.line[1];
  return { total, normed, out: silu(normed) };
}

export const gridOf = (place: number) => (place < STARTS[1] ? 0 : place < STARTS[2] ? 1 : 2);
export function whereIs(place: number) {
  const grid = gridOf(place);
  const n = GRIDS[grid];
  const i = place - STARTS[grid];
  return { grid, row: Math.floor(i / n), col: i % n };
}
export const placeAt = (grid: number, row: number, col: number) => STARTS[grid] + row * GRIDS[grid] + col;

/** The four box numbers of a place become a box, in pixels of the 416 × 416 frame. There is no preset box. */
export function boxAt(p: Pack<Shot>, place: number) {
  const reg = p.get('reg').data;
  const [x, y, w, h] = [0, 1, 2, 3].map((k) => reg[place * 4 + k]);
  const { grid, row, col } = whereIs(place);
  const s = STRIDES[grid];
  const [cx, cy, bw, bh] = [(col + x) * s, (row + y) * s, Math.exp(w) * s, Math.exp(h) * s];
  return { x, y, w, h, s, row, col, cx, cy, bw, bh, box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] as Box };
}
export function scoreAt(p: Pack<Shot>, place: number) {
  const obj = p.get('obj').data[place];
  const cls = p.get('logit').data[place * 5];
  return { obj, cls, label: p.get('label').data[place * 5], something: sigmoid(obj), kind: sigmoid(cls), score: sigmoid(obj) * sigmoid(cls) };
}
/** For a whole grid: is something here, the best class, and both multiplied. */
export function gridMaps(p: Pack<Shot>, grid: number) {
  const n = GRIDS[grid] ** 2;
  const all = Array.from({ length: n }, (_, i) => scoreAt(p, STARTS[grid] + i));
  return [all.map((a) => a.something), all.map((a) => a.kind), all.map((a) => a.score)].map((a) => Float32Array.from(a));
}
/** Every place as a candidate with its best class, best first. Boxes stay in the frame's pixels. */
export function candidates(p: Pack<Shot>): Candidate[] {
  return Array.from({ length: PLACES }, (_, i) => ({ anchor: i, level: gridOf(i), ...scoreAt(p, i), box: boxAt(p, i).box }))
    .filter((c) => c.score > 0.01)
    .sort((a, b) => b.score - a.score);
}
export const answer = (all: Candidate[], on: boolean[], limits: Limits) => finish(all.filter((c) => on[c.level]), limits, { topk: Infinity, most: Infinity, by: 'class' });
/** From the frame back to the photo. */
export const toPhoto = (b: Box, ratio: number, w: number, h: number) => clip(b.map((v) => v / ratio) as Box, w, h);

/** Answers of the full network that no other grid gives when their own grid is off. */
export function lostWithout(m: Meta, key: string, grid: number) {
  const runs = m.found[key];
  const rest = runs[m.subsets.findIndex((s) => s.length === 2 && !s.includes(grid))];
  const own = runs[0].filter(([, g]) => g === grid);
  return { own: own.length, lost: own.filter(([label]) => !rest.some(([l]) => l === label)).length };
}
