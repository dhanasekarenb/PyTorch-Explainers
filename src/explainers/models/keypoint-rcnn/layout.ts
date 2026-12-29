/** Board geometry in design pixels. The keypoint head and its 17 heatmaps are open wide; everything before is thin. */
export const W = 1600;
export const H = 760;
export const TOP = 112;
export const S = 36;
/** Ten maps per head layer, and 17 heatmaps, over the same height. */
export const PITCH = 58;
export const HOT = { size: 31, pitch: 34 };
export const BOTTOM = TOP + 16 * HOT.pitch + HOT.size;
export const MID = (TOP + BOTTOM) / 2;
export const PHOTO = { x: 16, w: 124 };
export const BACK = { x: 164, w: 27, pitch: 35 };
export const PYR = { x: 318, cell: 0.32 };
export const BOXES = { x: 446, w: 158 };
/** The crop and the eight filter layers. */
export const headX = (i: number) => 646 + i * 47;
export const LOWX = 1078;
export const HEATX = 1134;
export const NAME = { x: 1171, w: 100 };
export const FINAL = { x: 1290, w: 294 };
export const CARD = 580;
export const rowY = (r: number) => TOP + r * PITCH;
export const hotY = (j: number) => TOP + j * HOT.pitch;
export const COLORS = ['#ff3ea5', '#17becf', '#8be04e', '#ffe119', '#ff7f0e', '#4f7cff'];
