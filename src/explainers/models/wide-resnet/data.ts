import type { Pack } from '../../engine/pack.ts';
import { mapsOf, maxPool, mean, readLine, readRun, relu, runStem, type BaseModel, type BasePhoto, type Cost, type Run } from '../resnext/shared.ts';

/** Drawn maps outside and in the middle of a block. Both stand for real maps at one scale: 12 for 256 and 6 for 128 in stage 1. */
export const ROWS = 12;
export const MID = 6;
/** Stands for all 16 blocks at once. */
export const EVERY = 16;
/** The middle maps are removed in steps of one sixteenth. */
export const STEPS = 16;
export type Order = 'weak' | 'random';
export type Which = 'wide' | 'plain';
export interface Cut {
  block: number;
  order: Order;
  n: number;
}

export interface BlockMeta extends Cost {
  stage: number;
  in: number;
  mid: number;
  out: number;
  stride: number;
  from: number;
  side: number;
  projection: boolean;
  /** The same block of ResNet-50. */
  plain: Cost & { mid: number };
}
export interface ModelMeta extends BaseModel {
  sizes: Array<{ name: string; blocks: number[]; params: number; ops: number; top1: number; weights: string; middle: number }>;
  /** Networks of the paper, with their weights counted from its plan. */
  paper: Array<{ name: string; times: number; widths: number[]; blocks: number; params: number }>;
  blocks: BlockMeta[];
  filters: number[];
  outs: number[][];
  a: number[][];
  b: number[][];
  /** Per block and drawn middle map, the first step at which it is removed. */
  leaves: Record<Order, number[][]>;
  /** Per step, runs that keep the answer with all blocks cut: of 5 photos, and of 5 photos times 5 draws. */
  kept: Record<Which, Record<Order, number[]>>;
  /** The same with one block cut at a time, of 80. */
  single: Record<Which, number[]>;
  draws: number;
}
export interface PhotoMeta extends BasePhoto {
  /** What the full ResNet-50 says. */
  plain: { best: number; share: number };
}

/** Everything the picture draws for one photo. The browser calculates the first layer, the pooling and every shortcut sum. The
 *  other results were saved from PyTorch, because they need all channels. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const stem = runStem(model, photo, 7);
  // Only the drawn filters were saved, so a map's place in the list is its row.
  const pool = stem.maps.map((map) => maxPool(map, 112));
  let before: Float32Array[] = pool;
  const blocks = m.blocks.map((b, i) => {
    const [reduce, filter, widen] = ['a', 'b', 'c'].map((s) => readLine(model, `b${i}.${s}`));
    const rawA = mapsOf(photo, `b${i}.a`, MID);
    const rawB = mapsOf(photo, `b${i}.b`, MID);
    const change = mapsOf(photo, `b${i}.c`, ROWS);
    const input = before;
    const skip = b.projection ? mapsOf(photo, `b${i}.skip`, ROWS) : before;
    const result = change.map((c, r) => c.map((v, k) => Math.max(0, v + skip[r][k])));
    before = result;
    return { ...b, input, reduce, filter, widen, rawA, rawB, a: rawA.map(relu), b: rawB.map(relu), change, skip, result };
  });
  return { stem, first: stem.maps, pool, blocks, averages: blocks[15].result.map(mean) };
}
export type Net = ReturnType<typeof buildNet>;

/** One run with a share of the middle maps removed. Its shares are of the ten best answers, or of the best one for ResNet-50. */
export const readCut = (photo: Pack<PhotoMeta>, which: Which, c: Cut): Run => readRun(photo, `${which}.${c.order}`, c.block * STEPS + c.n);
export const runOf = (photo: Pack<PhotoMeta>, c: Cut | null): Run | null => (c && c.n ? readCut(photo, 'wide', c) : null);
/** Is this drawn middle map removed? */
export const isOff = (m: ModelMeta, c: Cut | null, block: number, row: number) => !!c && (c.block === block || c.block === EVERY) && c.n >= m.leaves[c.order][block][row];
export const sum = (a: number[]) => a.reduce((t, v) => t + v, 0);
