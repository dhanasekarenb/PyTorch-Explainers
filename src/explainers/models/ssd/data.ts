import type { Pack } from '../../engine/pack.ts';
import { anchorAt, clip, decode, levelOf, scaled, type Box, type Candidate, type Level } from './boxes.ts';
import type { Sum } from './sums.ts';

export interface PresetLevel extends Level {
  /** Width and height of each preset box as a share of the picture, and how many cells fit across it. */
  wh: Array<[number, number]>;
  cells: number;
}
export interface Published {
  params: number;
  ops: number;
  map: number;
}
export interface Cost {
  weights: number;
  mults: number;
}
export interface SsdMeta {
  photos: Array<{ id: string; credit: string; w: number; h: number; net: [number, number] }>;
  names: string[];
  levels: PresetLevel[];
  columns: Array<{ name: string; channels: number; drawn: number[]; side: number }>;
  used: number[][];
  coder: number[];
  limits: { score: number; iou: number; topk: number; most: number };
  settings: Array<[number, number]>;
  scales: number[];
  ratios: number[][];
  published: Published;
  cost: { backbone: Cost; head: Cost };
}
export interface SsdPhoto {
  sums: { cols: Sum[][]; used: Sum[][] };
  pairs: number;
}

/** SSD's preset box number `anchor`, in pixels of the picture the network sees. */
export function presetBox(levels: PresetLevel[], size: number, anchor: number): Box {
  const l = levels[levelOf(levels, anchor)];
  const cell = Math.floor((anchor - l.start) / l.per);
  const [w, h] = l.wh[(anchor - l.start) % l.per];
  const cx = ((cell % l.cols) + 0.5) / l.cells;
  const cy = (Math.floor(cell / l.cols) + 0.5) / l.cells;
  return [(cx - w / 2) * size, (cy - h / 2) * size, (cx + w / 2) * size, (cy + h / 2) * size];
}

/** The recorded (box, class) pairs of one run, best first, as boxes on the photo. */
export function readRun(pack: Pack<unknown>, name: string, levels: Level[], net: [number, number], photo: { w: number; h: number }, boxOf: (anchor: number, move: Float32Array) => Box, moves?: Float32Array): Candidate[] {
  const anchors = pack.get(`${name}.anchor`).data;
  const own = moves ? null : pack.get(`${name}.delta`).data;
  const at = pack.get(`${name}.at`).data;
  const label = pack.get(`${name}.label`).data;
  const score = pack.get(`${name}.score`).data;
  const [h, w] = net;
  const boxes = Array.from(anchors, (a, i) => scaled(clip(boxOf(a, own ? own.subarray(i * 4, i * 4 + 4) : moves!.subarray(a * 4, a * 4 + 4)), w, h), photo.w / w, photo.h / h));
  return Array.from(at, (b, i) => ({ anchor: anchors[b], level: levelOf(levels, anchors[b]), label: label[i], score: score[i], box: boxes[b] })).sort((a, b) => b.score - a.score || a.anchor - b.anchor);
}

/** For drawing: the best object score of each cell of a map, and the four moves of that cell's best box. */
export function cellMaps(levels: Level[], best: ArrayLike<number>, moves: Float32Array) {
  return levels.map((l) => {
    const n = l.rows * l.cols;
    const score = new Float32Array(n);
    const winner = new Uint32Array(n);
    const move = [0, 1, 2, 3].map(() => new Float32Array(n));
    for (let c = 0; c < n; c++) {
      let top = anchorAt(l, 0, c);
      for (let s = 1; s < l.per; s++) if (best[anchorAt(l, 0, c, s)] > best[top]) top = anchorAt(l, 0, c, s);
      score[c] = best[top];
      winner[c] = top;
      for (let i = 0; i < 4; i++) move[i][c] = moves[top * 4 + i];
    }
    return { score, winner, move };
  });
}

/** Everything the board draws for one photo. */
export function buildSsd(model: Pack<Pick<SsdMeta, 'photos' | 'levels' | 'coder'>>, photo: Pack<unknown>, id: string) {
  const m = model.meta;
  const info = m.photos.find((p) => p.id === id)!;
  const size = info.net[0];
  const moves = photo.get('delta').data;
  const boxOf = (a: number, move: ArrayLike<number>) => decode(presetBox(m.levels, size, a), move, m.coder).box;
  const all = readRun(photo, 'run', m.levels, info.net, info, boxOf, moves);
  const best = photo.get('best.score').data;
  return { info, all, moves, boxOf, best, bestLabel: photo.get('best.label').data, cells: cellMaps(m.levels, best, moves), preset: (a: number) => presetBox(m.levels, size, a) };
}
export type Ssd = ReturnType<typeof buildSsd>;
