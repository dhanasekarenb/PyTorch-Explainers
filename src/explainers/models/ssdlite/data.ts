import type { Pack } from '../../engine/pack.ts';
import { filterMap, relu6 } from '../mobilenet-v2/data.ts';
import { anchorAt, type Candidate } from '../ssd/boxes.ts';
import { buildSsd, readRun, type Cost, type Published, type SsdMeta } from '../ssd/data.ts';
import type { Sum } from '../ssd/sums.ts';

export interface HeadCost {
  lite: Cost;
  depth: Cost;
  point: Cost;
  /** The same map with one normal 3×3 filter layer in place of the two steps. */
  normal: Cost;
  /** SSD's filters on its own map of the same number. */
  ssd: Cost;
  out: [number, number];
  ssdMap: [channels: number, rows: number, cols: number];
  ssdOut: [number, number];
}
type Whole = Record<'backbone' | 'head', Cost>;
export interface LiteMeta extends Omit<SsdMeta, 'cost' | 'published' | 'limits' | 'scales' | 'ratios'> {
  limits: { score: number; own: number; iou: number; topk: number; most: number };
  cost: { heads: HeadCost[]; whole: { lite: Whole; ssd: Whole } };
  published: { lite: Published; ssd: Published };
}
/** One class score as the two steps make it: a filter over one map, then a weighted sum over all maps. */
export interface Two {
  top: Array<[map: number, value: number, weight: number]>;
  rest: number;
  bias: number;
  maps: number;
  /** The depthwise filter of the first map in `top`: nine values, nine weights, batch norm. */
  values: number[];
  weights: number[];
  line: [number, number];
}
export interface LitePhoto {
  sums: { cols: Sum[][]; used: Sum[][] };
  pairs: number;
  two: Two[];
}
const rows = (p: Pack<unknown>, name: string) => {
  const a = p.get(name);
  const k = a.data.length / a.shape[0];
  return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
};

export function buildLite(model: Pack<LiteMeta>, photo: Pack<LitePhoto>, id: string) {
  const m = model.meta;
  const s = buildSsd(model, photo, id);
  const maps = m.levels.map((_, k) => rows(photo, `map${k}`));
  const depth = m.levels.map((_, k) => ({ weights: rows(model, `depth${k}`), lines: rows(model, `line${k}`) }));
  // The first step, calculated here: each drawn map through its own filter, batch norm and ReLU6.
  const raw = maps.map((four, k) => four.map((map, r) => filterMap(map, m.levels[k].rows, 1, depth[k].weights[r])));
  const filtered = raw.map((four, k) => four.map((map, r) => map.map((v) => relu6(v * depth[k].lines[r][0] + depth[k].lines[r][1]))));
  const alone = readRun(photo, 'alone', m.levels, s.info.net, s.info, s.boxOf);
  // Of the run without neighbours only boxes above the limit were saved, so weaker cells stay at 0.
  const own = photo.get('alone.delta').data;
  const at = new Map(Array.from(photo.get('alone.anchor').data, (a, i) => [a, own.subarray(i * 4, i * 4 + 4)]));
  const aloneCells = m.levels.map((l) => {
    const n = l.rows * l.cols;
    return { score: new Float32Array(n), winner: Uint32Array.from({ length: n }, (_, c) => anchorAt(l, 0, c)), move: [0, 1, 2, 3].map(() => new Float32Array(n)) };
  });
  for (const c of [...alone].reverse()) {
    const l = m.levels[c.level];
    const cell = Math.floor((c.anchor - l.start) / l.per);
    const t = aloneCells[c.level];
    t.score[cell] = c.score;
    t.winner[cell] = c.anchor;
    at.get(c.anchor)!.forEach((v, i) => (t.move[i][cell] = v));
  }
  return { ...s, maps, depth, raw, filtered, alone, aloneCells, aloneMove: (c: Candidate | { anchor: number }) => at.get(c.anchor) };
}
export type Lite = ReturnType<typeof buildLite>;
export const twoSum = (t: Two) => t.top.reduce((a, [, v, w]) => a + v * w, 0) + t.rest + t.bias;
export const depthSum = (t: Two) => t.values.reduce((a, v, i) => a + v * t.weights[i], 0);

/** A map after a step 1 filter that keeps only its middle weight. */
export function middleOnly(s: Lite, level: number, row: number) {
  const [slope, shift] = s.depth[level].lines[row];
  const w = s.depth[level].weights[row][4];
  return s.maps[level][row].map((v) => relu6(v * w * slope + shift));
}
