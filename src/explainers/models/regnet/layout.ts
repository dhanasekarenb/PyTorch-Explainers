/** Board geometry, in design pixels. One block is wide and shows its inside, the others are thin; the total width never changes. */
import type { BlockMeta } from './data';

export const W = 1600;
export const H = 766;
export const S = 36;
export const TOP = 114;
/** Two rows make a lane: one group. A gap keeps lanes apart. */
export const rowY = (r: number) => TOP + r * 40 + Math.floor(r / 2) * 18;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
export const outY = (j: number) => TOP + (j * (BOTTOM - TOP - 30)) / 9;
export const INPUT_X = 24;
export const CONV_X = 122;
export const OUT_X = 1478;
export const AVG = { x: OUT_X - 62, w: 26 };
export const THIN = 30;
export const DIAL = 28;
const PITCH = 38;
const STAGE_GAP = 20;
const FROM = CONV_X + S + 20;
const TO = AVG.x - 22;

export interface Place {
  x: number;
  w: number;
  outX: number;
  outW: number;
}
export type Parts = Record<'a' | 'b' | 'dial' | 'turned' | 'change' | 'out', number>;
export function layout(blocks: BlockMeta[], open: number): { places: Place[]; parts: Parts } {
  const room = TO - FROM - 3 * STAGE_GAP - 15 * PITCH;
  let x = FROM;
  let parts = {} as Parts;
  const places = blocks.map((b, i) => {
    if (i > 0 && blocks[i - 1].stage !== b.stage) x += STAGE_GAP;
    const at = x;
    if (i !== open) {
      x += PITCH;
      return { x: at, w: THIN, outX: at, outW: THIN };
    }
    x += room;
    parts = { a: at + 72, b: at + 176, dial: at + 239, turned: at + 294, change: at + 412, out: at + room - S - 20 };
    return { x: at, w: room, outX: parts.out, outW: S };
  });
  return { places, parts };
}
