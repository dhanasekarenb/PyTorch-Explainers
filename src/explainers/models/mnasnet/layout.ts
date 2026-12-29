import type { BlockMeta } from '../mobilenet-v3/shared/maths';

/** Board geometry, in design pixels. One block is wide and shows its inside, the others are thin; the total width never changes. */
export const W = 1600;
export const H = 752;
export const S = 36;
export const TOP = 166;
const GAP = 43;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
export const INPUT_X = 24;
export const CONV_X = 124;
export const LAST_X = 1356;
export const AVG_X = 1424;
export const CELL = 22;
export const OUT_X = 1480;
/** A thin block: one filter at its true number of cells, so 5×5 looks larger than 3×3, then a map. */
export const THIN = { cell: 3.6, filter: 18, map: 23, w: 43, pitch: 46 };
const GROUP_GAP = 13;
const FROM = CONV_X + S + 14;
const TO = LAST_X - 14;
/** The seven recipes along the top. */
export const RECIPE = { y: 4, w: 216, h: 80, x: (g: number) => 24 + g * 223 };
/** The two rows of bars under the blocks. */
export const BARS = { counts: 664, times: 709, h: 24 };

export type Part = 'widen' | 'filter' | 'depth' | 'change' | 'out';
export interface Place {
  x: number;
  w: number;
  /** Where its result is drawn, for the lines that start there. */
  outX: number;
  outW: number;
  parts: Partial<Record<Part, number>> | null;
}
export function layout(blocks: BlockMeta[], open: number): Place[] {
  const groups = blocks.at(-1)!.group;
  const room = TO - FROM - groups * GROUP_GAP - (blocks.length - 1) * THIN.pitch;
  let x = FROM;
  return blocks.map((b, i) => {
    if (i > 0 && blocks[i - 1].group !== b.group) x += GROUP_GAP;
    if (i !== open) {
      const place = { x, w: THIN.w, outX: x + THIN.filter + 2, outW: THIN.map, parts: null };
      x += THIN.pitch;
      return place;
    }
    const names: Part[] = [...(b.widen ? (['widen'] as const) : []), 'filter', 'depth', ...(b.shortcut ? (['change'] as const) : []), 'out'];
    const gap = Math.min(56, (room - 24) / names.length - S);
    const lead = (room - names.length * (S + gap) + gap) / 2;
    const parts = Object.fromEntries(names.map((n, j) => [n, x + lead + j * (S + gap)])) as Place['parts'];
    const place = { x, w: room - 6, outX: parts!.out!, outW: S, parts };
    x += room;
    return place;
  });
}
