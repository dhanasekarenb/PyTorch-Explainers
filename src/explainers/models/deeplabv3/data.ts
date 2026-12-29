import type { Pack } from '../../engine/pack.ts';
import { finishMap, mapOf, scoresOf, type PhotoInfo, type Scores } from '../fcn/seg.ts';

export const ROWS = 10;
export const BRANCHES = ['1×1', 'step 12', 'step 24', 'step 36', 'average'] as const;
/** Two rows of the board belong to each branch. */
export const laneOf = (row: number) => row >> 1;
/** null is the full model. */
export type Cut = number | null;
export interface ModelMeta {
  photos: PhotoInfo[];
  classes: string[];
  body: number[][];
  bodyMaps: number[];
  deep: number[];
  branch: number[][];
  /** For the three branches with gaps: which drawn input map each of the two drawn outputs shows. */
  gapPair: number[][];
  gaps: number[];
  project: number[];
  last: number[];
  pair: number[];
  width: number;
  allParams: number;
  metrics: { miou: number; pixel_acc: number };
  cost: { params: number; mults: number };
  headParams: number;
  branchParams: number[];
}
export interface PhotoMeta {
  size: [number, number];
  map: [number, number];
  runs: Array<{ counts: number[]; same?: number }>;
  sizes: Array<[number, number]>;
}
export interface Column {
  maps: Float32Array[];
  rows: number;
  cols: number;
}
export interface Net {
  rows: number;
  cols: number;
  body: Column[];
  deep: Float32Array[];
  /** Ten maps, two for each branch: the sums and the finished values. */
  branchZ: Float32Array[];
  branch: Float32Array[];
  /** For each map of the 1×1 that joins the branches, what each branch adds at each cell. */
  parts: Float32Array[][];
  projectZ: Float32Array[];
  project: Float32Array[];
  lastZ: Float32Array[];
  last: Float32Array[];
  /** The full model, then without branch 0 to 4. */
  runs: Scores[];
}
const maps = (a: { data: Float32Array; shape: number[] }) => Array.from({ length: a.shape[0] }, (_, i) => mapOf(a, i));
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>): Net {
  const [rows, cols] = photo.meta.map;
  const n = rows * cols;
  const lined = (z: Float32Array[], name: string) => z.map((m, i) => finishMap(m, model.get(name).data.subarray(i * 2, i * 2 + 2)));
  // The average branch has one number per map, repeated at every cell.
  const branchZ = [0, 1, 2, 3].flatMap((j) => maps(photo.get(`branch${j}`))).concat(Array.from(photo.get('average.z').data, (v) => new Float32Array(n).fill(v)));
  const p = photo.get('parts').data;
  const parts = Array.from({ length: ROWS }, (_, i) => Array.from({ length: 5 }, (_, j) => p.subarray((i * 5 + j) * n, (i * 5 + j + 1) * n) as Float32Array));
  const projectZ = parts.map((five) => Float32Array.from({ length: n }, (_, k) => five.reduce((t, m) => t + m[k], 0)));
  const lastZ = maps(photo.get('z'));
  return {
    rows,
    cols,
    body: [0, 1, 2, 3].map((i) => {
      const a = photo.get(`body${i}`);
      return { maps: maps(a), rows: a.shape[1], cols: a.shape[2] };
    }),
    deep: maps(photo.get('deep')),
    branchZ,
    branch: lined(branchZ, 'branch.line'),
    parts,
    projectZ,
    project: lined(projectZ, 'project.line'),
    lastZ,
    last: lined(lastZ, 'head.line'),
    runs: ['score', 'off0', 'off1', 'off2', 'off3', 'off4'].map((name) => scoresOf(photo, name, ...photo.meta.size)),
  };
}
/** How many of its nine places a filter with this step finds inside the map, on average over all cells. */
export function placesInside(rows: number, cols: number, gap: number) {
  const along = (n: number) => 1 + (2 * Math.max(0, n - gap)) / n;
  return along(rows) * along(cols);
}
