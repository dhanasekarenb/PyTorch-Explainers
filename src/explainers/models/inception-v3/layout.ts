import type { BuiltModule } from './data.ts';
/** Board geometry, in design pixels. One module is open wide and the others are thin; the total width never changes. */
export const W = 1600;
export const H = 806;
/** Side of a map in the open module, in the first layers, and in a thin module. */
export const S = 38;
export const S1 = 30;
export const THIN = 22;
export const TOP = 128;
export const BOTTOM = 688;
export const CENTER = (TOP + BOTTOM) / 2;
const PITCH = 44;
/** Rows stand in groups, one per branch. A module with fewer branches gets wider gaps, so all modules are equally tall. */
export function rowY(m: BuiltModule, r: number) {
  const gap = (BOTTOM - TOP - S - 9 * PITCH) / (m.branches.length - 1);
  return TOP + r * PITCH + gap * m.branches.findIndex((b) => b.role === m.rows[r].role);
}
export const midY = (m: BuiltModule, r: number) => rowY(m, r) + S / 2;
/** The first layers have no branches, so their ten maps are spread evenly. */
export const evenMid = (r: number) => TOP + S / 2 + (r * (BOTTOM - TOP - S)) / 9;
export const PHOTO_X = 14;
export const PHOTO_W = 84;
export const STEM_X = [124, 178, 232, 270, 324, 378, 416];
export const FROM = 472;
export const AVG_X = 1434;
export const OUT_X = 1488;
const LAST = 1412;
const OPEN_W = 440;
const FIRST = 66;
const thin = (LAST - FROM - OPEN_W) / 10;

export const layout = (open: number) =>
  Array.from({ length: 11 }, (_, i) => {
    const x0 = FROM + i * thin + (i > open ? OPEN_W - thin : 0);
    const wide = i === open;
    const w = wide ? OPEN_W : thin;
    return { wide, x0, x1: x0 + w, size: wide ? S : THIN, out: wide ? x0 + w - 60 - S : x0 + (thin - THIN) / 2 };
  });
export type Place = ReturnType<typeof layout>[number];
/** Left edge of the maps after one step of a branch, in the open module. The last step always stands in the last column. */
export const stepX = (g: Place, step: number, steps: number) => (steps === 1 ? g.out : g.x0 + FIRST + (step * (g.out - g.x0 - FIRST)) / (steps - 1));
