import type { Pack } from '../../engine/pack.ts';
import { finishMap, mapOf, scoresOf, type PhotoInfo, type Scores } from './seg.ts';

export const ROWS = 10;
export const SIDES = [130, 260, 520, 780] as const;
export type Side = (typeof SIDES)[number];
export interface ModelMeta {
  photos: PhotoInfo[];
  classes: string[];
  first: number[];
  stage: number[][];
  head: number[];
  /** For each drawn head map, which of the drawn deep maps its card shows. */
  pair: number[];
  gap: Array<{ out: number; in: number; gap: number; maps: number; blocks: number }>;
  allParams: number;
  ops: number;
  metrics: { miou: number; pixel_acc: number };
  cost: { params: number; mults: number };
  headParams: number;
}
export interface PhotoMeta {
  size: [number, number];
  map: [number, number];
  runs: Array<{ side: Side; size: [number, number]; map: [number, number]; counts: number[] }>;
  /** Real sizes of the backbone's maps: first layer, pooling, four stages. */
  sizes: Array<[number, number]>;
}
export interface Column {
  maps: Float32Array[];
  /** Size of the drawn copy. */
  rows: number;
  cols: number;
}
export interface Net {
  /** First layer, pooling, stage 1 to 4. */
  columns: Column[];
  headZ: Float32Array[];
  head: Float32Array[];
  runs: Record<number, Scores>;
}
const column = (p: Pack<unknown>, name: string): Column => {
  const a = p.get(name);
  return { maps: Array.from({ length: a.shape[0] }, (_, i) => mapOf(a, i)), rows: a.shape[1], cols: a.shape[2] };
};
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>): Net {
  const headZ = column(photo, 'z').maps;
  return {
    columns: ['conv1', 'pool', 'stage0', 'stage1', 'stage2', 'deep'].map((n) => column(photo, n)),
    headZ,
    head: headZ.map((z, i) => finishMap(z, model.get('head.line').data.subarray(i * 2, i * 2 + 2))),
    // Every run is laid over the photo at the size the page shows it, but enlarged the way the model did it: from its own small map.
    runs: Object.fromEntries(photo.meta.runs.map((r) => [r.side, scoresOf(photo, r.side === 520 ? 'score' : `score${r.side}`, ...r.size)])),
  };
}
