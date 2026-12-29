/** Board geometry, in design pixels. One block is wide and shows its lanes, the others are thin; the total width never changes. */
import type { BlockMeta } from './data';

export const W = 1600;
export const H = 752;
export const S = 46;
export const TOP = 114;
/** Two rows make a lane: one group. A gap keeps lanes apart. */
export const rowY = (r: number) => TOP + r * 53 + Math.floor(r / 2) * 18;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(7) + S;
/** Ten answers beside eight rows. */
export const outY = (j: number) => TOP + (j * (BOTTOM - TOP - 30)) / 9;
export const INPUT_X = 24;
export const CONV_X = 118;
export const POOL_X = 188;
export const OUT_X = 1478;
export const AVG = { x: OUT_X - 62, w: 26 };
export const THIN = 30;
const PITCH = 38;
const STAGE_GAP = 20;
const FROM = POOL_X + S + 20;
const TO = AVG.x - 22;

export interface Place {
  x: number;
  w: number;
  /** Where its result is drawn, for the lines that start there. */
  outX: number;
  outW: number;
}
export type Parts = Record<'a' | 'b' | 'change' | 'out', number>;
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
    const gap = (room - 4 * S - 18) / 4;
    const p = (j: number) => at + gap * 0.95 + j * (S + gap);
    // The lanes get the most room: their short lines are the idea of this network.
    parts = { a: p(0) - 8, b: p(1) + 12, change: p(2) + 8, out: p(3) + 2 };
    return { x: at, w: room, outX: parts.out, outW: S };
  });
  return { places, parts };
}
