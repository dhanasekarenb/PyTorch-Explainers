import { sigmoid, softmax } from '../../engine/math.ts';
import type { Pack } from '../../engine/pack.ts';
import { clip, decodeSteps, removeDoubles, scaleBox, type Box, type Candidate, type Judged } from './boxes.ts';

export interface Dets {
  boxes: Box[];
  labels: number[];
  scores: number[];
}
export interface ModelMeta {
  photos: Array<{ id: string; credit: string; size: [number, number] }>;
  /** Photos in which the model finds nothing it is sure of. */
  skipped: Array<{ id: string; best: [string, number] | null }>;
  names: string[];
  back: number[][];
  pyramid: number[];
  stages: number[];
  anchorSizes: number[];
  anchorShapes: number[];
  baseAnchors: Box[];
  rpn: { before: number; after: number; overlap: number; score: number };
  compare: Array<{ name: string; params: number; ops: number; box_map: number }>;
}
export interface PhotoMeta {
  /** Height and width: of the photo, as the model sees it, and with the empty border. */
  size: [number, number];
  resized: [number, number];
  padded: [number, number];
  real: Array<[number, number, number]>;
  before: number;
  limits: Array<Dets & { score: number; overlap: number }>;
  fewer: Array<Dets & { proposals: number }>;
}
export const FINAL_WEIGHTS = [10, 10, 5, 5] as const;
export const PER_PLACE = 15;

/** The proposal number `index` and the anchor it came from. */
export interface Proposal {
  index: number;
  level: number;
  row: number;
  col: number;
  /** Which of the 15 anchors at this place. */
  shape: number;
  anchor: Box;
  logit: number;
  score: number;
  move: number[];
  /** Before it is cut at the edge of the photo. */
  wide: Box;
  box: Box;
}

export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const p = photo.meta;
  const levels = [0, 1, 2].map((i) => {
    const [, rows, cols] = photo.get(`level${i}`).shape;
    const stride = [Math.floor(p.padded[0] / rows), Math.floor(p.padded[1] / cols)];
    const logits = photo.get(`logits${i}`).data;
    const deltas = photo.get(`deltas${i}`).data;
    const cells = rows * cols;
    const anchor = (row: number, col: number, shape: number): Box => {
      const b = m.baseAnchors[shape];
      return [b[0] + col * stride[1], b[1] + row * stride[0], b[2] + col * stride[1], b[3] + row * stride[0]];
    };
    const at = (row: number, col: number, shape: number): Proposal => {
      const k = row * cols + col;
      const logit = logits[shape * cells + k];
      const move = [0, 1, 2, 3].map((d) => deltas[(shape * 4 + d) * cells + k]);
      const from = anchor(row, col, shape);
      const wide = decodeSteps(from, move).box;
      return { index: -1, level: i, row, col, shape, anchor: from, logit, score: sigmoid(logit), move, wide, box: clip(wide, p.resized) };
    };
    const hidden = photo.get(`hidden${i}`).data;
    return {
      rows,
      cols,
      stride,
      maps: m.pyramid.map((_, r) => photo.get(`level${i}`).data.subarray(r * cells, (r + 1) * cells)),
      /** One map of objectness per anchor shape, as shares. */
      scores: Array.from({ length: PER_PLACE }, (_, a) => logits.slice(a * cells, (a + 1) * cells).map(sigmoid)),
      logits,
      at,
      /** The 256 numbers of the region network at one place. */
      hidden: (row: number, col: number) => Float32Array.from({ length: 256 }, (_, c) => hidden[c * cells + row * cols + col]),
    };
  });

  // The region proposals: the best 150 of each level, weak ones out, doubles out within each level, at most 150 in all.
  const pool = levels.flatMap((l) => {
    const order = Array.from(l.logits.keys()).sort((a, b) => l.logits[b] - l.logits[a]);
    const cells = l.rows * l.cols;
    return order.slice(0, m.rpn.before).map((k) => l.at(Math.floor((k % cells) / l.cols), k % l.cols, Math.floor(k / cells)));
  });
  const before = pool.filter((a) => a.score >= m.rpn.score && a.box[2] - a.box[0] >= 1e-3 && a.box[3] - a.box[1] >= 1e-3);
  const trace: Judged[] = [];
  const { kept, judged } = removeDoubles(before.map((a) => a.box), before.map((a) => a.score), before.map((a) => a.level), m.rpn.overlap);
  trace.push(...judged);
  const proposals = kept.slice(0, m.rpn.after).map((k, index) => ({ ...before[k], index }));

  // The second stage: a share per class, and for each class its own four numbers.
  const n = photo.get('cls').shape[0];
  const cls = photo.get('cls').data;
  const reg = photo.get('reg').data;
  const shares = Array.from({ length: n }, (_, i) => softmax(cls.subarray(i * 91, (i + 1) * 91)));
  const finalMove = (i: number, label: number) => reg.subarray((i * 91 + label) * 4, (i * 91 + label) * 4 + 4);
  const finalBox = (i: number, label: number) => decodeSteps(proposals[i].box, finalMove(i, label), FINAL_WEIGHTS);
  const candidates: Candidate[] = [];
  shares.forEach((s, proposal) => {
    for (let label = 1; label < 91; label++) if (s[label] > 0.05) candidates.push({ proposal, label, score: s[label], box: clip(finalBox(proposal, label).box, p.resized) });
  });
  const [sy, sx] = [p.size[0] / p.resized[0], p.size[1] / p.resized[1]];
  const fc7 = photo.get('fc7').data;
  return {
    levels,
    before,
    trace,
    proposals,
    cls: (i: number) => cls.subarray(i * 91, (i + 1) * 91),
    shares,
    finalMove,
    finalBox,
    candidates,
    features: (i: number) => fc7.subarray(i * 1024, (i + 1) * 1024),
    /** From the size the model sees to the photo's own size. */
    toPhoto: (b: Box) => scaleBox(b, sx, sy),
    /** Every crop is taken from the first level: both large levels have the same size, and torchvision picks by size. */
    cropScale: 2 ** Math.round(Math.log2(levels[0].rows / p.padded[0])),
  };
}
export type Net = ReturnType<typeof buildNet>;
