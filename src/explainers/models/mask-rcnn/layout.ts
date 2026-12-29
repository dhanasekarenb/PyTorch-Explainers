/** Board geometry in design pixels. The mask head is open wide; everything before it is thin, as Faster R-CNN explains it. */
export const W = 1600;
export const H = 752;
export const TOP = 112;
export const PITCH = 52;
export const S = 40;
export const BOTTOM = TOP + 9 * PITCH + S;
export const MID = (TOP + BOTTOM) / 2;
export const PHOTO = { x: 16, w: 150 };
export const BACK = { x: 194, w: 30, pitch: 35 };
export const PYR = { x: 356, cell: 0.36 };
export const BOXES = { x: 494, w: 178 };
/** The crop, four filter layers, the doubling layer, and the masks per class. */
export const HEAD = [718, 778, 838, 898, 958, 1022];
export const CLASS = { x: 1092, name: 92 };
export const FINAL = { x: 1258, w: 326 };
export const CARD = 580;
export const rowY = (r: number) => TOP + r * PITCH;
export const rowMid = (r: number) => rowY(r) + S / 2;
export const COLORS = ['#ff3ea5', '#17becf', '#8be04e', '#ffe119', '#ff7f0e', '#4f7cff', '#00c49a', '#f7b6d2'];
