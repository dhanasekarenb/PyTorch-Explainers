import type { BlockMeta } from './shared/maths';

/** Board geometry, in design pixels. One block is wide and shows its inside, the others are thin; the total width never changes. */
export const W = 1600;
export const H = 752;
export const S = 38;
export const TOP = 106;
const GAP = 47;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
export const INPUT_X = 24;
export const CONV_X = 126;
export const OUT_X = 1480;
/** The two columns of single numbers: 576 averages, then 1,024 numbers. */
export const TAIL_X = 1424;
export const AVG_X = 1366;
export const CELL = 22;
export const LAST_X = 1300;
/** A thin block: a bar for a dial, where there is one, then the map. */
export const THIN = { bar: 6, map: 32, w: 40, pitch: 48 };
const GROUP_GAP = 16;
const FROM = CONV_X + S + 14;
const TO = LAST_X - 16;
/** The table under the blocks. */
export const TABLE = { y: 636, row: 27 };

export type Part = 'widen' | 'depth' | 'dial' | 'turned' | 'change' | 'out';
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
      const place = { x, w: THIN.w, outX: x + THIN.bar + 2, outW: THIN.map, parts: null };
      x += THIN.pitch;
      return place;
    }
    const names: Part[] = [...(b.widen ? (['widen'] as const) : []), 'depth', ...(b.squeeze ? (['dial', 'turned'] as const) : []), ...(b.shortcut ? (['change'] as const) : []), 'out'];
    // Few parts stand closer together, in the middle of the room.
    const gap = Math.min(64, room / names.length - S);
    const lead = (room - names.length * (S + gap) + gap) / 2;
    const parts = Object.fromEntries(names.map((n, j) => [n, x + lead + j * (S + gap)])) as Place['parts'];
    const place = { x, w: room - 10, outX: parts!.out!, outW: S, parts };
    x += room;
    return place;
  });
}
