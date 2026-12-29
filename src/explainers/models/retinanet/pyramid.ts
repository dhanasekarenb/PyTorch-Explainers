import type { Pack } from '../../engine/pack.ts';
import type { Level } from '../ssd/boxes.ts';
import type { Published } from '../ssd/data.ts';
import type { Sum } from '../ssd/sums.ts';

/** The ResNet and feature pyramid that RetinaNet and FCOS share. Recorded by tools/explainers/retinanet.py. */
export interface PyramidLevel extends Level {
  /** How far apart the cells are, in pixels of the picture the network sees. */
  stride: [down: number, across: number];
}
export interface PyramidModel {
  photos: Array<{ id: string; credit: string; w: number; h: number; net: [number, number]; pad: [number, number] }>;
  names: string[];
  columns: Array<{ name: string; channels: number; drawn: number[] }>;
  merged: number[];
  maps: number[];
  limits: { score: number; iou: number; topk: number; most: number };
  settings: Array<[number, number]>;
  published: Record<string, Published>;
}
export interface PyramidPhoto {
  sums: { cols: Sum[][]; lateral: Sum[][]; maps: Sum[][] };
  levels: PyramidLevel[];
  boxes: number;
}
export interface Grid {
  data: Float32Array;
  rows: number;
  cols: number;
}
export function gridsOf(a: { data: Float32Array; shape: number[] }): Grid[] {
  const [n, rows, cols] = a.shape;
  return Array.from({ length: n }, (_, i) => ({ data: a.data.subarray(i * rows * cols, (i + 1) * rows * cols), rows, cols }));
}
/** Makes a map as big as `to` by repeating cells. */
export function grown(g: Grid, to: Grid): Grid {
  const data = new Float32Array(to.data.length);
  for (let r = 0; r < to.rows; r++) {
    const from = Math.floor((r * g.rows) / to.rows) * g.cols;
    for (let c = 0; c < to.cols; c++) data[r * to.cols + c] = g.data[from + Math.floor((c * g.cols) / to.cols)];
  }
  return { ...to, data };
}
/** The way down: each size is its own stage plus the grown map from above. `above` is null at the top. */
export function mergeDown(side: Grid[][]) {
  const above: Array<Grid[] | null> = side.map(() => null);
  const merged = [...side];
  for (let k = side.length - 2; k >= 0; k--) {
    above[k] = merged[k + 1].map((g, i) => grown(g, side[k][i]));
    merged[k] = side[k].map((g, i) => ({ ...g, data: g.data.map((v, j) => v + above[k]![i].data[j]) }));
  }
  return { above, merged };
}
export function buildPyramid(model: Pack<PyramidModel>, photo: Pack<PyramidPhoto>, id: string) {
  const m = model.meta;
  const info = m.photos.find((p) => p.id === id)!;
  const { levels, sums } = photo.meta;
  const side = [0, 1, 2].map((k) => gridsOf(photo.get(`lateral${k}`)));
  const columns = m.columns.map((c, k) => {
    const g = gridsOf(photo.get(`col${k}`));
    const step = [2, 4][k];
    const full: [number, number] = step ? [info.pad[0] / step, info.pad[1] / step] : [levels[k - 2].rows, levels[k - 2].cols];
    return { name: c.name, size: k ? c.channels.toLocaleString('en') : `${c.channels} maps`, drawn: c.drawn, maps: g.map((x) => x.data), rows: g[0].rows, cols: g[0].cols, sums: sums.cols[k], full };
  });
  return { info, levels, columns, side, ...mergeDown(side), maps: levels.map((_, k) => gridsOf(photo.get(`map${k}`))) };
}
export type Pyramid = ReturnType<typeof buildPyramid>;
