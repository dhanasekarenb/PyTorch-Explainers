import type { Block } from './data';

/** Board geometry, in design pixels. One block is wide and shows its inside, the others are thin; the total width never changes. */
export const W = 1600;
export const H = 752;
export const S = 38;
export const TOP = 164;
const GAP = 45;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(7) + S;
export const INPUT_X = 24;
export const CONV_X = 124;
export const LAST_X = 1350;
export const AVG_X = 1422;
export const CELL = 22;
export const OUT_X = 1480;
/** A thin block: a bar for a dial in the split ones, then the map. */
export const THIN = { bar: 3, map: 14, w: 18, pitch: 18 };
const GROUP_GAP = 11;
const FROM = CONV_X + S + 16;
const TO = LAST_X - 16;
/** The banners of the two kinds, and the sizes of the groups under them. */
export const KIND = { y: 6, h: 44 };
export const SIZE_Y = 58;
/** Rows of bars under the blocks. */
export const BARS = { y: [596, 648, 700], h: 34 };

export type Part = 'wide' | 'depth' | 'dial' | 'turned' | 'change' | 'out';
export interface Place {
  x: number;
  w: number;
  /** Where its result is drawn, for the lines that start there. */
  outX: number;
  outW: number;
  parts: Partial<Record<Part, number>> | null;
}
export function layout(blocks: Block[], open: number): Place[] {
  const groups = blocks.at(-1)!.group;
  const room = TO - FROM - groups * GROUP_GAP - (blocks.length - 1) * THIN.pitch;
  let x = FROM;
  return blocks.map((b, i) => {
    if (i > 0 && blocks[i - 1].group !== b.group) x += GROUP_GAP;
    if (i !== open) {
      const place = { x, w: THIN.w, outX: x + THIN.bar + 1, outW: THIN.map, parts: null };
      x += THIN.pitch;
      return place;
    }
    const names: Part[] = b.fused ? [...(b.widen ? (['wide'] as const) : []), ...(b.shortcut ? (['change'] as const) : []), 'out'] : ['wide', 'depth', 'dial', 'turned', ...(b.shortcut ? (['change'] as const) : []), 'out'];
    const gap = Math.min(74, (room - 22) / names.length - S);
    const lead = (room - names.length * (S + gap) + gap) / 2;
    const parts = Object.fromEntries(names.map((n, j) => [n, x + lead + j * (S + gap)])) as Place['parts'];
    const place = { x, w: room, outX: parts!.out!, outW: S, parts };
    x += room;
    return place;
  });
}
