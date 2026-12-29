/** The box rules of torchvision's two-stage detectors. Shared by Faster, Mask and Keypoint R-CNN. */
export type Box = [x1: number, y1: number, x2: number, y2: number];

const MOST = Math.log(1000 / 16);
/** Four numbers move and stretch a box. `weights` divide them first: 1 for proposals, 10, 10, 5, 5 for the final box. */
export function decodeSteps(from: Box, d: ArrayLike<number>, weights: readonly number[] = [1, 1, 1, 1]) {
  const [w, h] = [from[2] - from[0], from[3] - from[1]];
  const [cx, cy] = [from[0] + w / 2, from[1] + h / 2];
  const [dx, dy, dw, dh] = [d[0] / weights[0], d[1] / weights[1], Math.min(d[2] / weights[2], MOST), Math.min(d[3] / weights[3], MOST)];
  const [ncx, ncy, nw, nh] = [cx + dx * w, cy + dy * h, w * Math.exp(dw), h * Math.exp(dh)];
  return { w, h, cx, cy, dx, dy, dw, dh, ncx, ncy, nw, nh, box: [ncx - nw / 2, ncy - nh / 2, ncx + nw / 2, ncy + nh / 2] as Box };
}
export const clip = (b: Box, [h, w]: readonly number[]): Box => [Math.min(Math.max(b[0], 0), w), Math.min(Math.max(b[1], 0), h), Math.min(Math.max(b[2], 0), w), Math.min(Math.max(b[3], 0), h)];
export const area = (b: Box) => (b[2] - b[0]) * (b[3] - b[1]);
export const scaleBox = (b: Box, sx: number, sy: number): Box => [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy];

export function overlap(a: Box, b: Box) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const shared = w * h;
  const both = area(a) + area(b) - shared;
  return { shared, both, iou: both > 0 ? shared / both : 0 };
}

export interface Judged {
  /** Position in the list that was given. */
  index: number;
  /** The stronger box that removed this one, or null when it stays. */
  by: number | null;
  iou: number;
}
/** Removing doubles: the best box stays, and everything of its group that overlaps it by more than `limit` goes. Then the next best. */
export function removeDoubles(boxes: Box[], scores: ArrayLike<number>, groups: ArrayLike<number>, limit: number): { kept: number[]; judged: Judged[] } {
  const order = boxes.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || a - b);
  const kept: number[] = [];
  const judged: Judged[] = [];
  for (const i of order) {
    let hit: Judged = { index: i, by: null, iou: 0 };
    for (const k of kept) {
      if (groups[k] !== groups[i]) continue;
      const { iou } = overlap(boxes[k], boxes[i]);
      if (iou > limit) {
        hit = { index: i, by: k, iou };
        break;
      }
      hit.iou = Math.max(hit.iou, iou);
    }
    if (hit.by === null) kept.push(i);
    judged.push(hit);
  }
  return { kept, judged };
}

/** One bilinear sample: the four cells around a point, each with its share. Outside the map counts as 0, as in torchvision. */
export function around(y: number, x: number, rows: number, cols: number) {
  if (y < -1 || y > rows || x < -1 || x > cols) return [];
  const one = (v: number, n: number) => {
    const c = Math.max(0, v);
    const low = Math.floor(c);
    return low >= n - 1 ? { low: n - 1, high: n - 1, t: 0 } : { low, high: low + 1, t: c - low };
  };
  const [a, b] = [one(y, rows), one(x, cols)];
  return [
    { row: a.low, col: b.low, share: (1 - a.t) * (1 - b.t) },
    { row: a.low, col: b.high, share: (1 - a.t) * b.t },
    { row: a.high, col: b.low, share: a.t * (1 - b.t) },
    { row: a.high, col: b.high, share: a.t * b.t },
  ];
}
/** The 2 × 2 points inside one cell of the crop, in cells of the pyramid level. A region is read as at least one cell wide and high,
 *  as in torchvision. */
export function points(box: Box, scale: number, n: number, row: number, col: number) {
  const [ch, cw] = [Math.max(1, (box[3] - box[1]) * scale) / n, Math.max(1, (box[2] - box[0]) * scale) / n];
  return [0, 1].flatMap((i) => [0, 1].map((j) => ({ y: box[1] * scale + (row + (i + 0.5) / 2) * ch, x: box[0] * scale + (col + (j + 0.5) / 2) * cw })));
}
/** RoIAlign: any region becomes n × n numbers. Each is the average of four samples. */
export function roiAlign(map: ArrayLike<number>, rows: number, cols: number, box: Box, scale: number, n = 7): Float32Array {
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let s = 0;
      for (const p of points(box, scale, n, r, c)) for (const q of around(p.y, p.x, rows, cols)) s += map[q.row * cols + q.col] * q.share;
      out[r * n + c] = s / 4;
    }
  return out;
}

export interface Candidate {
  proposal: number;
  label: number;
  score: number;
  /** In the photo as the model sees it. */
  box: Box;
}
/** What torchvision does after the heads: drop weak classes, then remove doubles class by class, then keep at most 100. */
export function finish(all: Candidate[], score: number, limit: number) {
  const strong = all.filter((c) => c.score > score && c.box[2] - c.box[0] >= 0.01 && c.box[3] - c.box[1] >= 0.01);
  const { kept, judged } = removeDoubles(strong.map((c) => c.box), strong.map((c) => c.score), strong.map((c) => c.label), limit);
  return { strong, judged, final: kept.slice(0, 100).map((i) => strong[i]) };
}
