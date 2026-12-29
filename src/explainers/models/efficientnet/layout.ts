/** Board geometry, in design pixels. One block is wide and shows its inside, the others are thin; the total width never changes. */
import type { BlockMeta } from './data';

export const W = 1600;
export const H = 752;
export const S = 38;
export const TOP = 106;
export const GAP = 47;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
export const INPUT_X = 24;
export const CONV_X = 124;
export const OUT_X = 1478;
export const AVG = { x: OUT_X - 62, w: 26 };
export const LAST_X = AVG.x - 58;
/** A thin block: a bar per dial, then the map. */
export const THIN = { bar: 6, map: 28, pitch: 41, get w() { return this.bar + 2 + this.map; } };
const STAGE_GAP = 22;
const FROM = CONV_X + S + 10;
const TO = LAST_X - 14;

export type Part = 'widen' | 'depth' | 'dial' | 'turned' | 'change' | 'out';
export interface Place {
  x: number;
  w: number;
  /** Where its result is drawn, for the lines that start there. */
  outX: number;
  outW: number;
  parts: Partial<Record<Part, number>> | null;
  gap: number;
}
export function layout(blocks: BlockMeta[], open: number): Place[] {
  const room = TO - FROM - 6 * STAGE_GAP - (blocks.length - 1) * THIN.pitch;
  let x = FROM;
  return blocks.map((b, i) => {
    if (i > 0 && blocks[i - 1].stage !== b.stage) x += STAGE_GAP;
    if (i !== open) {
      const place = { x, w: THIN.w, outX: x + THIN.bar + 2, outW: THIN.map, parts: null, gap: 0 };
      x += THIN.pitch;
      return place;
    }
    const names: Part[] = [...(b.widen ? (['widen'] as const) : []), 'depth', 'dial', 'turned', ...(b.shortcut ? (['change'] as const) : []), 'out'];
    const gap = room / names.length - S;
    const parts = Object.fromEntries(names.map((n, j) => [n, x + gap * 0.9 + j * (S + gap)])) as Place['parts'];
    const place = { x, w: room, outX: parts!.out!, outW: S, parts, gap };
    x += room;
    return place;
  });
}
