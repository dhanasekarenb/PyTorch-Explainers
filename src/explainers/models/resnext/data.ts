import type { Pack } from '../../engine/pack.ts';
import { everySecond, mapsOf, maxPool, mean, mix, norm, readLine, readRun, relu, rowsOf, runStem, slide, type BaseModel, type BasePhoto, type Cost, type Run } from './shared.ts';

export const ROWS = 8;
export const LANES = 4;
/** Drawn maps per group, and saved maps per group. */
export const EACH = 2;
export const MEMBERS = 4;
/** Stands for all 16 blocks at once. */
export const EVERY = 16;
export type Order = 'weak' | 'strong';
/** Which groups are off: one group of one block, or the first `n` in an order, in one block or in every block. */
export type Cut = { kind: 'one'; block: number; group: number } | { kind: 'many'; block: number; order: Order; n: number } | null;

export interface BlockMeta extends Cost {
  stage: number;
  in: number;
  mid: number;
  out: number;
  /** Maps per group. */
  each: number;
  stride: number;
  from: number;
  side: number;
  projection: boolean;
  /** The same block of ResNet-50. */
  plain: Cost & { mid: number };
}
export interface Lane {
  group: number;
  outs: number[];
  members: number[];
}
export interface ModelMeta extends BaseModel {
  sizes: Array<{ name: string; blocks: number[]; params: number; ops: number; top1: number; weights: string; groups: number; each: number }>;
  blocks: BlockMeta[];
  filters: number[];
  outs: number[][];
  lanes: Lane[][];
  groups: number;
  /** Per block, how many of the 160 runs with one group off keep the answer. */
  stay: number[];
}
export interface PhotoMeta extends BasePhoto {
  /** Up to how many groups off the answer never changes: per block, then for every block at once. */
  holds: Record<Order, number[]>;
}

/** Everything the picture draws for one photo. The browser calculates the first layer, the pooling, all of block 1, the grouped
 *  filters of stage 1 and every shortcut sum. The other results were saved from PyTorch, because they need all channels. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const stem = runStem(model, photo, 7);
  const pools = stem.maps.map((map) => maxPool(map, 112));
  let before: Float32Array[] = m.filters.map((f) => pools[f]);
  const blocks = m.blocks.map((b, i) => {
    const lanes = m.lanes[i];
    const [reduce, group, widen] = ['a', 'b', 'c'].map((s) => readLine(model, `b${i}.${s}`));
    let raw: Float32Array[];
    let change: Float32Array[];
    let skip = before;
    let grouped: Float32Array[] | null = null;
    if (i === 0) {
      const [a, g, c, s] = ['a', 'b', 'c', 'skip'].map((n) => readLine(model, `all.${n}`));
      const allRaw = Array.from(a.slope, (_, r) => norm(mix(pools, a.weight(r)), a, r));
      const read = allRaw.map(relu);
      const all = Array.from(g.slope, (_, r) => {
        const out = new Float32Array(b.side * b.side);
        const first = Math.floor(r / b.each) * b.each;
        for (let k = 0; k < b.each; k++) slide(out, read[first + k], b.from, g.weight(r).subarray(k * 9, k * 9 + 9), 3, b.stride);
        return norm(out, g, r);
      });
      raw = lanes.flatMap((l) => l.members.map((k) => allRaw[k]));
      grouped = lanes.flatMap((l) => l.outs.map((k) => all[k]));
      const on = all.map(relu);
      change = m.outs[0].map((_, r) => norm(mix(on, c.weight(r)), c, r));
      const small = pools.map((p) => everySecond(p, b.from, b.stride));
      skip = m.outs[0].map((_, r) => norm(mix(small, s.weight(r)), s, r));
    } else {
      raw = mapsOf(photo, `b${i}.a`, LANES * MEMBERS);
      change = mapsOf(photo, `b${i}.c`, ROWS);
      if (b.projection) skip = mapsOf(photo, `b${i}.skip`, ROWS);
    }
    const members = raw.map(relu);
    if (!grouped)
      grouped =
        b.each > MEMBERS
          ? mapsOf(photo, `b${i}.b`, ROWS)
          : Array.from({ length: ROWS }, (_, r): Float32Array => {
              const out = new Float32Array(b.side * b.side);
              for (let k = 0; k < MEMBERS; k++) slide(out, members[Math.floor(r / EACH) * MEMBERS + k], b.from, group.weight(r).subarray(k * 9, k * 9 + 9), 3, b.stride);
              return norm(out, group, r);
            });
    const input = before;
    const result = change.map((c, r) => c.map((v, k) => Math.max(0, v + skip[r][k])));
    before = result;
    return { ...b, lanes, input, reduce, group, widen, raw, members, rawGrouped: grouped, grouped: grouped.map(relu), change, skip, result };
  });
  return { stem, pool: m.filters.map((f) => pools[f]), first: m.filters.map((f) => stem.maps[f]), blocks, averages: blocks[15].result.map(mean) };
}
export type Net = ReturnType<typeof buildNet>;
export type Block = Net['blocks'][number];
/** Where a drawn row of the first column of a block sits in the list of saved maps. */
export const memberAt = (row: number) => Math.floor(row / EACH) * MEMBERS + (row % EACH);

/** Groups of a block in the order in which they are switched off. */
export function orderOf(photo: Pack<PhotoMeta>, block: number, order: Order): number[] {
  const o = Array.from(rowsOf(photo, 'order')[block]);
  return order === 'weak' ? o : o.reverse();
}
export function groupsOff(photo: Pack<PhotoMeta>, cut: Cut, block: number): number[] {
  if (!cut || (cut.block !== block && !(cut.kind === 'many' && cut.block === EVERY))) return [];
  return cut.kind === 'one' ? [cut.group] : orderOf(photo, block, cut.order).slice(0, cut.n);
}
export function runOf(photo: Pack<PhotoMeta>, cut: Cut): Run | null {
  if (!cut || (cut.kind === 'many' && !cut.n)) return null;
  return cut.kind === 'one' ? readRun(photo, 'one', cut.block * 32 + cut.group) : readRun(photo, `many.${cut.order}`, cut.block * 33 + cut.n);
}
