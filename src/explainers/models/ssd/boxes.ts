/** Boxes, overlap and removing doubles, by torchvision's rules. All four one-look detectors use this file. */
export type Box = [x1: number, y1: number, x2: number, y2: number];
export interface Level {
  rows: number;
  cols: number;
  channels: number;
  /** Number of the first preset box of this map, and how many each cell has. */
  start: number;
  per: number;
}
export interface Limits {
  score: number;
  iou: number;
}
/** How many candidates go on: the best `topk` of each class (SSD) or of each map (RetinaNet, FCOS), then the best `most` in the end. */
export interface Rule {
  topk: number;
  most: number;
  by: 'class' | 'level';
}
/** One box with one class. A place can be a candidate for several classes. */
export interface Candidate {
  /** Number of the preset box or place. */
  anchor: number;
  level: number;
  label: number;
  score: number;
  /** In pixels of the photo. */
  box: Box;
}
export interface Judged extends Candidate {
  /** The better box of the same class that made this one a double. */
  by?: Candidate;
  overlap?: number;
}

export const levelOf = (levels: Level[], anchor: number) => {
  let k = levels.length - 1;
  while (levels[k].start > anchor) k--;
  return k;
};
/** Where a preset box stands: map, row, column and its number in the cell. */
export function place(levels: Level[], anchor: number) {
  const level = levelOf(levels, anchor);
  const l = levels[level];
  const cell = Math.floor((anchor - l.start) / l.per);
  return { level, row: Math.floor(cell / l.cols), col: cell % l.cols, slot: (anchor - l.start) % l.per };
}
export const anchorAt = (l: Level, row: number, col: number, slot = 0) => l.start + (row * l.cols + col) * l.per + slot;

/** torchvision never lets e^x see more than this. */
export const EXP_LIMIT = Math.log(1000 / 16);
/** Moves and stretches a preset box. `coder` are torchvision's four divisors. */
export function decode(preset: Box, move: ArrayLike<number>, coder: number[]) {
  const w = preset[2] - preset[0];
  const h = preset[3] - preset[1];
  const [dx, dy] = [move[0] / coder[0], move[1] / coder[1]];
  const [dw, dh] = [Math.min(EXP_LIMIT, move[2] / coder[2]), Math.min(EXP_LIMIT, move[3] / coder[3])];
  const cx = preset[0] + w / 2 + dx * w;
  const cy = preset[1] + h / 2 + dy * h;
  const [nw, nh] = [Math.exp(dw) * w, Math.exp(dh) * h];
  return { w, h, dx, dy, dw, dh, cx, cy, nw, nh, box: [cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2] as Box };
}
export const clip = (b: Box, w: number, h: number): Box => [Math.min(w, Math.max(0, b[0])), Math.min(h, Math.max(0, b[1])), Math.min(w, Math.max(0, b[2])), Math.min(h, Math.max(0, b[3]))];
export const scaled = (b: Box, sx: number, sy: number): Box => [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy];

export const area = (b: Box) => (b[2] - b[0]) * (b[3] - b[1]);
/** Overlap: the shared area divided by the area both cover together. */
export function overlap(a: Box, b: Box) {
  const shared = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const together = area(a) + area(b) - shared;
  return { shared, together, iou: together > 0 ? shared / together : 0 };
}

/** Everything after the network: score limit, the best `topk`, doubles out class by class, the best `most`. `all` is best first. */
export function finish(all: Candidate[], limits: Limits, rule: Rule) {
  const seen = new Map<number, number>();
  const strong = all.filter((c) => {
    if (c.score <= limits.score) return false;
    const key = rule.by === 'class' ? c.label : c.level;
    const n = seen.get(key) ?? 0;
    seen.set(key, n + 1);
    return n < rule.topk;
  });
  const kept: Candidate[] = [];
  const doubles: Judged[] = [];
  const perClass = new Map<number, Candidate[]>();
  for (const c of strong) {
    const rivals = perClass.get(c.label) ?? [];
    perClass.set(c.label, rivals);
    const by = rivals.find((k) => overlap(k.box, c.box).iou > limits.iou);
    if (by) doubles.push({ ...c, by, overlap: overlap(by.box, c.box).iou });
    else {
      rivals.push(c);
      kept.push(c);
    }
  }
  return { strong, kept: kept.slice(0, rule.most), doubles };
}
export type Finished = ReturnType<typeof finish>;

export const softmax = (logits: ArrayLike<number>) => {
  const top = Math.max(...Array.from(logits));
  const e = Array.from(logits, (v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
};
export const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));
