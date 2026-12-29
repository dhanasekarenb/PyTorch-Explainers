import { LANE } from './data.ts';
/** Board geometry, in design pixels. One module is open wide and the others are thin; the total width never changes. */
export const W = 1600;
export const H = 846;
/** Side of a map in the open module, and in the first columns. */
export const S = 42;
export const S1 = 34;
export const TOP = 106;
export const rowY = (r: number) => TOP + r * 50 + LANE[r] * 34;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
/** The first columns have no branches, so their ten maps are spread evenly. */
export const evenMid = (r: number) => TOP + S / 2 + (r * (BOTTOM - TOP - S)) / 9;
export const evenY = (r: number) => evenMid(r) - S1 / 2;
export const CENTER = (TOP + BOTTOM) / 2;
export const INPUT_X = 18;
export const inputY = (c: number) => CENTER - 105 + c * 78;
export const AVG_X = 1434;
export const OUT_X = 1488;
export const POOL_W = 58;
const LAST = 1412;
const OPEN_W = 372;

export function layout(open: number, making: boolean) {
  const shift = making ? 224 : 0;
  const first = [88, 130, 172, 244, 316, 358].map((x) => x + shift);
  const from = first[5] + S1 + 24;
  const thin = (LAST - from - 2 * POOL_W - (making ? 0 : OPEN_W)) / (making ? 9 : 8);
  let x = from;
  const modules = Array.from({ length: 9 }, (_, i) => {
    const wide = !making && i === open;
    const w = wide ? OPEN_W : thin;
    const size = wide ? S : Math.min(32, thin - 30);
    const m = { wide, x0: x, x1: x + w, size, mid: x + 92, out: wide ? x + 230 : x + (w - size) / 2 };
    x += w + (i === 1 || i === 6 ? POOL_W : 0);
    return m;
  });
  return { first, from, modules };
}
export type Layout = ReturnType<typeof layout>;
