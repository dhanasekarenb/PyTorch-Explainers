import type { Pack } from '../../engine/pack.ts';
import { CURVES, buildSplit, firstLayer, lineOf, mean, norm, slide, type BlockMeta, type Count, type ModelInfo, type PhotoInfo, type Run, type Split } from '../mobilenet-v3/shared/maths.ts';

export const ROWS = 10;
export const BLOCKS = 17;
export const EVERY = 17;
/** ring: only the inner part of each filter is kept, 3×3 of a 5×5 and 1×1 of a 3×3. shortcut: the input is not added. */
export type Mode = 'ring' | 'shortcut';
export type Cut = { block: number; mode: Mode } | null;
export interface Timed extends Count {
  ms: number;
}
export interface ModelMeta extends ModelInfo {
  blocks: BlockMeta[];
  inner: number[][];
  outs: number[][];
  last: number[];
  whole: Count;
  /** First layer, last 1×1 layer, class layer. */
  ends: Count[];
  /** Milliseconds on one core of the computer that made the data: first layer, 17 blocks, last layer. */
  ms: number[];
  /** For blocks with 5×5 filters: that block, the same with 3×3, and two 3×3 blocks in a row. */
  reach: Array<[Timed, Timed, Timed] | null>;
  /** How much of each filter layer's weight, by size, lies in the outer ring. */
  ring: number[];
  /** Runs with the same answer, and all runs, over the five photos, by filter size. */
  kept: Record<Mode, { '3': [number, number]; '5': [number, number]; all: number }>;
  compare: Array<{ name: string; link: string | null; params: number; ops: number; top1: number }>;
}
export interface PhotoMeta extends PhotoInfo {
  off: Record<Mode, Array<Run | null>>;
}

/** The first block's result and the maps the second block widens, calculated from all their inputs, because they are too large to store. */
function largeMaps(model: Pack<ModelMeta>, planes: Float32Array[]) {
  const relu = CURVES.relu;
  const [first, filter, narrow, widen] = ['every.first', 'every.filter', 'every.narrow', 'b1.widen'].map((n) => lineOf(model, n));
  const filtered = Array.from(first.slope, (_, f) => {
    const a = new Float32Array(112 * 112);
    planes.forEach((p, c) => slide(a, p, 224, first.weight(f).subarray(c * 9, c * 9 + 9), 3, 2));
    const b = new Float32Array(112 * 112);
    slide(b, norm(a, first, f).map(relu), 112, filter.weight(f), 3, 1);
    return norm(b, filter, f).map(relu);
  });
  const mix = (maps: Float32Array[], w: Float32Array) => {
    const out = new Float32Array(maps[0].length);
    maps.forEach((m, j) => m.forEach((v, i) => (out[i] += v * w[j])));
    return out;
  };
  const change = Array.from(narrow.slope, (_, r) => norm(mix(filtered, narrow.weight(r)), narrow, r));
  const wide = Array.from(widen.slope, (_, r) => norm(mix(change, widen.weight(r)), widen, r));
  return new Map<string, Float32Array>([...change.map((m, r) => [`b0.change${r}`, m] as const), ...wide.map((m, r) => [`b1.wide${r}`, m] as const)]);
}

export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const first = firstLayer(model, photo, 224, 'relu');
  const large = largeMaps(model, first.planes);
  const both: Pack<PhotoMeta> = { ...photo, get: (n) => (large.has(n) ? { data: large.get(n)!, shape: [112, 112] } : photo.get(n)) };
  let before: Float32Array[] = first.maps;
  const blocks: Split[] = m.blocks.map((b, i) => {
    const s = buildSplit(model, both, i, b, before, 'relu', 'sigmoid');
    before = s.result;
    return s;
  });
  const raw = m.last.map((_, r) => photo.get(`last${r}`).data);
  const maps = raw.map((l) => l.map(CURVES.relu));
  return { first, blocks, last: { line: lineOf(model, 'last'), raw, maps, averages: maps.map(mean) } };
}
export type Net = ReturnType<typeof buildNet>;

/** One group of blocks: what the search settled on for it. */
export function recipes(m: ModelMeta) {
  return m.outs.map((_, g) => {
    const ks = m.blocks.flatMap((b, i) => (b.group === g ? [i] : []));
    const b = m.blocks[ks[0]];
    return { g, ks, kernel: b.kernel, widen: b.widen ? b.wide / b.in : 0, repeats: ks.length, out: b.out, side: b.side };
  });
}
