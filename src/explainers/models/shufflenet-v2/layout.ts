import { ROWS, rowAfter } from './data';
import { curve } from '../../net';

/** Board geometry, in design pixels. One stage is wide and the others are thin; the total width never changes. */
export const W = 1600;
export const H = 752;
export const S = 42;
export const TOP = 100;
export const GAP = 65;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(ROWS - 1) + S;
export const INPUT_X = 24;
export const OUT_X = 1482;
export const LAST_X = 1380;
export const MEAN_X = 1440;
export const answerY = (j: number) => TOP + j * 50;
const END = 1346;

export interface Col {
  x: number;
  w: number;
}
export function layout(units: number[], open: number, making: boolean) {
  const conv = making ? 380 : 118;
  const pool = conv + 70;
  const from = pool + S;
  const thin = making ? 26 : 32;
  const others = units.reduce((a, b) => a + b, 0) - units[open];
  const wide = (END - from - others * thin) / units[open];
  let x = from;
  const stages = units.map((n, k) => {
    const pitch = k === open ? wide : thin;
    const w = k === open ? Math.min(S, wide * 0.42) : 14;
    return Array.from({ length: n }, (): Col => ({ x: (x += pitch) - w, w }));
  });
  const before = (k: number, u: number): Col => (u > 0 ? stages[k][u - 1] : k > 0 ? stages[k - 1].at(-1)! : { x: pool, w: S });
  return { conv, pool, stages, before };
}
export type Layout = ReturnType<typeof layout>;

/** The places inside the gap before a unit's column: the box where the work is done, and where both halves are joined. */
export function gap(from: Col, to: Col) {
  const a = from.x + from.w;
  const g = to.x - a;
  return { a, left: a + g * 0.14, right: a + g * 0.42, join: a + g * 0.5, b: to.x };
}
export type Gap = ReturnType<typeof gap>;
/** From the joined row over the crossing to the row in the new order. A skipped shuffle keeps the row. */
export const cross = (g: Gap, row: number, skip: boolean) => `${curve(g.join, midY(row), g.b, midY(skip ? row : rowAfter(row)))}`;
