/** Board geometry, in design pixels. The open block is wide and shows one window at work, the others are thin. */
import type { BlockMeta } from './data';

export const W = 1600;
export const H = 752;
export const S = 38;
export const TOP = 106;
export const GAP = 47;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
export const PHOTO = { x: 16, w: 92, y: 290 };
export const EMBED_X = 134;
export const OUT_X = 1478;
export const AVG = { x: OUT_X - 62, w: 26 };
export const THIN = { map: 28, pitch: 36 };
const MERGE_GAP = 40;
const FROM = EMBED_X + S + 12;
const TO = AVG.x - 16;
export const PANEL = { w: 540, h: 562, y: 66 };

export interface Place {
  x: number;
  w: number;
  /** Where its result is drawn. */
  outX: number;
  outW: number;
  panel: number;
  mlp: number;
}
export function layout(blocks: BlockMeta[], open: number): { places: Place[]; merges: number[] } {
  const room = TO - FROM - 3 * MERGE_GAP - (blocks.length - 1) * THIN.pitch;
  let x = FROM;
  const merges: number[] = [];
  const places = blocks.map((b, i) => {
    if (i > 0 && blocks[i - 1].stage !== b.stage) {
      merges.push(x - 4);
      x += MERGE_GAP;
    }
    const w = i === open ? room : THIN.pitch;
    const place = i === open ? { x, w, outX: x + room - S - 10, outW: S, panel: x + 12, mlp: x + 12 + PANEL.w + 14 } : { x, w: THIN.map, outX: x, outW: THIN.map, panel: x, mlp: x };
    x += w;
    return place;
  });
  return { places, merges };
}
