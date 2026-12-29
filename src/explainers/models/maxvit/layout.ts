/** Board geometry, in design pixels. The open block shows its three looks side by side, the other blocks are thin columns. */
import type { LayerMeta } from './data';

export const W = 1600;
export const H = 752;
export const S = 38;
export const TOP = 106;
export const GAP = 47;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
export const PHOTO = { x: 16, w: 92, y: 290 };
export const STEM_X = 134;
export const OUT_X = 1478;
export const AVG = { x: OUT_X - 62, w: 26 };
export const THIN = { map: 28, pitch: 36 };
export const PANEL = { w: 212, h: 562, y: 72, pic: 196 };
const STAGE_GAP = 14;
const FROM = STEM_X + S + 14;
const TO = AVG.x - 14;

export interface Spot {
  x: number;
  w: number;
  /** Where its result is drawn. */
  outX: number;
  outW: number;
}
export function layout(layers: LayerMeta[], open: number) {
  const room = TO - FROM - 3 * STAGE_GAP - (layers.length - 1) * THIN.pitch;
  let x = FROM;
  const places: Spot[] = layers.map((l, i) => {
    if (i > 0 && layers[i - 1].stage !== l.stage) x += STAGE_GAP;
    const place = i === open ? { x, w: room, outX: x + room - S - 10, outW: S } : { x, w: THIN.map, outX: x, outW: THIN.map };
    x += i === open ? room : THIN.pitch;
    return place;
  });
  const here = places[open];
  // Panel, maps, panel, maps, panel, result: six equal gaps.
  const gap = (room - 3 * PANEL.w - 2 * THIN.map - S - 10) / 6;
  const pitch = PANEL.w + THIN.map + 2 * gap;
  const panels = [0, 1, 2].map((i) => here.x + gap + i * pitch);
  return { places, panels, middle: [0, 1].map((i) => panels[i] + PANEL.w + gap) };
}
