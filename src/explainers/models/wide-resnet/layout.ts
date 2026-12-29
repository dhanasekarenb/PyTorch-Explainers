/** Board geometry, in design pixels. One block is wide and shows its inside, the others are thin; the total width never changes. */
import type { BlockMeta } from './data';

export const W = 1600;
export const H = 760;
export const S = 35;
export const PITCH_Y = 39;
export const TOP = 112;
export const rowY = (r: number) => TOP + r * PITCH_Y;
/** The six middle rows sit in the centre, at the same distance as the outer ones: half the maps take half the height. */
export const innerY = (r: number) => rowY(r + 3);
export const BOTTOM = rowY(11) + S;
export const CENTRE = (TOP + BOTTOM) / 2;
export const outY = (j: number) => TOP + (j * (BOTTOM - TOP - 30)) / 9;
export const INPUT_X = 24;
export const CONV_X = 120;
export const POOL_X = 184;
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
    parts = { a: at + 112, b: at + 238, change: at + 390, out: at + room - S - 22 };
    return { x: at, w: room, outX: parts.out, outW: S };
  });
  return { places, parts };
}
