import type { Pack } from '../../engine/pack.ts';
import { place, scaled, sigmoid, type Box } from '../ssd/boxes.ts';
import { readRun } from '../ssd/data.ts';
import { perLevel } from '../retinanet/data.ts';
import { buildPyramid, type PyramidModel, type PyramidPhoto } from '../retinanet/pyramid.ts';

export interface FcosMeta extends PyramidModel {
  /** What the four distances of each map size are multiplied by. */
  sizes: number[];
}
export interface FcosPhoto extends PyramidPhoto {
  pairs: { run: number; plain: number };
}
/** `plain` is the run in which the centre score has no say. */
export type Run = 'run' | 'plain';

/** torchvision's score: the root of class share times centre share. */
export const combine = (cls: number, centre: number) => Math.sqrt(cls * centre);
/** What the centre score should be in training, from the four distances of a place to the sides of its box. */
export const centreOf = ([l, t, r, b]: ArrayLike<number> & Iterable<number>) => Math.sqrt((Math.min(l, r) / Math.max(l, r)) * (Math.min(t, b) / Math.max(t, b)));

export function buildFcos(model: Pack<FcosMeta>, photo: Pack<FcosPhoto>, id: string) {
  const m = model.meta;
  const pyramid = buildPyramid(model, photo, id);
  const { info, levels } = pyramid;
  const raw = photo.get('distance').data;
  const bestLabel = photo.get('best.label').data;
  const cls = photo.get('best.logit').data.map(sigmoid);
  const centre = photo.get('centre').data.map(sigmoid);
  const n = cls.length;
  /** Where a place stands, in pixels of the picture the network sees. */
  const spot = (a: number): [x: number, y: number] => {
    const p = place(levels, a);
    return [p.col * levels[p.level].stride[1], p.row * levels[p.level].stride[0]];
  };
  const boxOf = (a: number, d: ArrayLike<number>): Box => {
    const [x, y] = spot(a);
    const size = m.sizes[place(levels, a).level];
    return [x - d[0] * size, y - d[1] * size, x + d[2] * size, y + d[3] * size];
  };
  const rawOf = (a: number) => Array.from(raw.subarray(a * 4, a * 4 + 4));
  const score = (a: number, run: Run) => combine(cls[a], run === 'plain' ? 1 : centre[a]);
  const all = (run: Run) => readRun(photo, run, levels, info.net, info, boxOf, raw);
  const [c, z] = [perLevel(levels, cls), perLevel(levels, centre)];
  const sides = [0, 1, 2, 3].map((i) => perLevel(levels, Float32Array.from({ length: n }, (_, a) => raw[a * 4 + i])));
  /** The place of one map size nearest to a point of the photo. */
  const nearest = (level: number, x: number, y: number) => {
    const l = levels[level];
    const at = (v: number, net: number, step: number, count: number) => Math.max(0, Math.min(count - 1, Math.floor((net - 1) / step), Math.round((v * net) / step)));
    return l.start + at(y / info.h, info.net[0], l.stride[0], l.rows) * l.cols + at(x / info.w, info.net[1], l.stride[1], l.cols);
  };
  const toPhoto = (b: Box) => scaled(b, info.w / info.net[1], info.h / info.net[0]);
  return { ...pyramid, bestLabel, cls, centre, spot, boxOf, rawOf, score, nearest, toPhoto, run: all('run'), plain: all('plain'), cells: levels.map((_, k) => ({ score: c[k], centre: z[k], move: sides.map((v) => v[k]) })) };
}
export type Fcos = ReturnType<typeof buildFcos>;
