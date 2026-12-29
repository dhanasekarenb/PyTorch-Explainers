import type { Step } from './model';

/** Board geometry, in design pixels: a U of map stacks, two across and four down. Maps are drawn smaller where they are smaller. */
export const W = 1600;
export const H = 776;
export const T = [40, 34, 28, 22];
const GAP = 3;
const TOP = [66, 292, 488, 654];
export const gridW = (k: number) => 2 * T[k] + GAP;
export const gridH = (k: number) => 4 * T[k] + 3 * GAP;
export const top = (k: number) => TOP[k];
export const bottom = (k: number) => TOP[k] + gridH(k);
export const mid = (k: number) => TOP[k] + gridH(k) / 2;
const DOWN = [146, 300, 450, 580];
const UP = [1060, 900, 716];
export const INPUT = { x: 14, y: 66, w: 110 };
export const OUT = { x: 1474, w: 112 };

/** Left edge of a stack. `copy` is the bridge's end: the same maps as the way down gave. */
export function gridX(s: Pick<Step, 'side' | 'level' | 'role'> | { side: 'up'; level: number; role: 'copy' }) {
  const g = gridW(s.level);
  if (s.side === 'down') return DOWN[s.level] + (s.role === 'two' ? g + 22 : 0);
  const at = { copy: 0, up: g + 10, one: 2 * g + 32, two: 3 * g + 54 }[s.role];
  return UP[s.level] + at;
}
export const tile = (k: number, i: number) => ({ x: (i % 2) * (T[k] + GAP), y: Math.floor(i / 2) * (T[k] + GAP) });
export const rowMid = (k: number, r: number) => TOP[k] + r * (T[k] + GAP) + T[k] / 2;
