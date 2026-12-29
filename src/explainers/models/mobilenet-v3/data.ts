import type { Pack } from '../../engine/pack.ts';
import { CURVES, buildSplit, firstLayer, lineOf, mean, type BlockMeta, type Count, type ModelInfo, type PhotoInfo, type Run, type Split, type Why } from './shared/maths.ts';

export const ROWS = 10;
export const BLOCKS = 11;
/** `swap.block` for the run that changes every part in the whole network at once. */
export const EVERY = 11;
/** smooth: SiLU and sigmoid in place of the hard versions. relu: ReLU in place of Hardswish. open: the dials taken away. */
export type Mode = 'smooth' | 'relu' | 'open';
export type Swap = { block: number; mode: Mode } | null;

export interface ModelMeta extends ModelInfo {
  blocks: BlockMeta[];
  /** Which channels are drawn: inside each block, after each group, in the last layer, and of the 1,024 numbers. */
  inner: number[][];
  outs: number[][];
  last: number[];
  tail: number[];
  whole: Count;
  /** The last 1×1 layer, the 1,024-wide layer, and the class layer. */
  tailCost: Count[];
  /** The 1,024-wide layer if it ran before the average. */
  early: Count;
  /** Over all photos: single runs with the same answer, number of single runs, runs of the whole network with the same answer. */
  kept: Record<Mode, [same: number, of: number, every: number]>;
  compare: Array<{ name: string; link: string | null; params: number; ops: number; top1: number }>;
}
export interface PhotoMeta extends PhotoInfo {
  /** How the drawn numbers of the 1,024 are made from the 576 averages. `score` is before the curve. */
  tail: Why[];
  /** One run for each block, then one for the whole network. Null where a block has no such part. */
  off: Record<Mode, Array<Run | null>>;
}

export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const first = firstLayer(model, photo, 224, 'hardswish');
  let before: Float32Array[] = first.maps;
  const blocks: Split[] = m.blocks.map((b, i) => {
    const s = buildSplit(model, photo, i, b, before, 'relu', 'hardsigmoid');
    before = s.result;
    return s;
  });
  const raw = m.last.map((_, r) => photo.get(`last${r}`).data);
  const maps = raw.map((l) => l.map(CURVES.hardswish));
  return { first, blocks, last: { line: lineOf(model, 'last'), raw, maps, averages: maps.map(mean) }, tail: photo.meta.tail.map((t) => CURVES.hardswish(t.score)) };
}
export type Net = ReturnType<typeof buildNet>;

/** How many numbers go through a curve in one block: the widened maps and the filtered ones. */
export const curved = (b: BlockMeta) => (b.widen ? b.wide * b.from ** 2 : 0) + b.wide * b.side ** 2;
