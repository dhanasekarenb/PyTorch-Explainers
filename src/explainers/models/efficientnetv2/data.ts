import type { Pack } from '../../engine/pack.ts';
import { CURVES, buildSplit, lineOf, mean, rowsOf, total, type BlockMeta, type Count, type ModelInfo, type PhotoInfo, type Run, type Split } from '../mobilenet-v3/shared/maths.ts';

export const ROWS = 8;
export const BLOCKS = 40;
/** The first 10 blocks are fused, the other 30 are split. */
export const FUSED = 10;
export const EVERY = 40;
/** The early maps are too large to store. They come as small pictures, with exact values at a grid of spots. */
export const SPOTS = 6;
export const SMALL = 32;
const CELLS = SPOTS * SPOTS;
/** skip: the block adds nothing. open: all dials of the block stand at 1. */
export type Mode = 'skip' | 'open';
export type Change = { block: number; mode: Mode } | null;
export type Kind = 'fused' | 'split';

export interface Block extends BlockMeta {
  fused: boolean;
  /** The same block built as the other kind, counted by PyTorch. */
  other: Count;
}
export interface ModelMeta extends ModelInfo {
  blocks: Block[];
  inner: number[][];
  outs: number[][];
  last: number[];
  whole: Count;
  /** First layer, last 1×1 layer, class layer. */
  ends: Count[];
  /** Milliseconds for one training step of each block, as [fused, split], on the graphics card named in `card`. */
  steps: Array<[number, number]>;
  card: string;
  /** Over all photos: single runs with the same answer, number of single runs, runs with every block changed that kept it. */
  kept: Record<Mode, [same: number, of: number, every: number]>;
  compare: Array<{ name: string; link: string | null; params: number; ops: number; top1: number; side: number }>;
}
export interface PhotoMeta extends PhotoInfo {
  off: Record<Mode, Array<Run | null>>;
}

const { silu } = CURVES;
/** spots × maps, turned into one small list for each map. */
const perMap = (d: Float32Array, n: number) => Array.from({ length: n }, (_, r) => Float32Array.from({ length: d.length / n }, (_, s) => d[s * n + r]));
const plus = (a: Float32Array, b: Float32Array) => a.map((v, i) => v + b[i]);

/** The first layer at the grid of spots: 27 pixels, 27 weights, batch norm and SiLU. */
function buildFirst(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const line = lineOf(model, 'conv1');
  const win = rowsOf(photo, 'first.win');
  const sums = Array.from({ length: ROWS }, (_, r) => Float32Array.from(win, (w) => w.reduce((t, v, i) => t + v * line.weight(r)[i], 0)));
  return { line, win, sums, values: sums.map((m, r) => m.map((s) => silu(s * line.slope[r] + line.shift[r]))), pics: rowsOf(photo, 'first.map') };
}

/** A fused block. The normal 3×3 reads every map: the drawn ones are added here, the others were added by PyTorch. */
function buildFused(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>, i: number, b: Block, before: Float32Array[]) {
  const line = lineOf(model, `b${i}.fused`);
  const win = photo.get(`b${i}.win`).data;
  const others = perMap(photo.get(`b${i}.others`).data, ROWS);
  const at = (s: number, j: number) => win.subarray((s * ROWS + j) * 9, (s * ROWS + j) * 9 + 9);
  /** What drawn map j adds to new map r at spot s. */
  const adds = (r: number, s: number, j: number) => at(s, j).reduce((t, v, q) => t + v * line.weight(r)[j * 9 + q], 0);
  const sums = Array.from({ length: ROWS }, (_, r) => others[r].map((o, s) => { let t = o; for (let j = 0; j < ROWS; j++) t += adds(r, s, j); return t; }));
  const made = sums.map((m, r) => m.map((v) => silu(v * line.slope[r] + line.shift[r])));
  const narrow = b.widen ? lineOf(model, `b${i}.narrow`) : null;
  const left = b.widen ? perMap(photo.get(`b${i}.left`).data, ROWS) : null;
  const change = narrow ? left!.map((o, r) => o.map((v, s) => made.reduce((t, w, j) => t + w[s] * narrow.weight(r)[j], v) * narrow.slope[r] + narrow.shift[r])) : made;
  // With a shortcut the filter moves one cell at a time, so the middle of its window is the value that is added.
  const came = b.shortcut ? Array.from({ length: ROWS }, (_, r) => Float32Array.from({ length: CELLS }, (_, s) => at(s, r)[4])) : null;
  const sent = came ? change.map((c, r) => plus(c, came[r])) : change;
  const changePics = rowsOf(photo, `b${i}.changemap`);
  const widePics = b.widen ? rowsOf(photo, `b${i}.widemap`) : changePics;
  return { ...b, fused: true as const, index: i, line, at, adds, others, sums, made, narrow, left, change, came, sent, inPics: before, widePics, changePics, pics: b.shortcut ? changePics.map((c, r) => plus(c, before[r])) : changePics };
}
export type FusedBlock = ReturnType<typeof buildFused>;
export type SplitBlock = Split & { fused: false; other: Count };

export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const first = buildFirst(model, photo);
  let before = first.pics;
  const fused = m.blocks.slice(0, FUSED).map((b, i) => {
    const f = buildFused(model, photo, i, b, before);
    before = f.pics;
    return f;
  });
  before = Array.from({ length: ROWS }, (_, r) => photo.get(`start${r}`).data);
  const split = m.blocks.slice(FUSED).map((b, i) => {
    const s = buildSplit(model, photo, i + FUSED, b, before, 'silu', 'sigmoid');
    before = s.result;
    return { ...s, fused: false as const, other: b.other };
  });
  const raw = m.last.map((_, r) => photo.get(`last${r}`).data);
  const maps = raw.map((l) => l.map(silu));
  return { first, fused, split, blocks: [...fused, ...split] as Array<FusedBlock | SplitBlock>, last: { line: lineOf(model, 'last'), raw, maps, averages: maps.map(mean) } };
}
export type Net = ReturnType<typeof buildNet>;
/** The maps that a block hands on, as they are drawn on the board, and their side there. */
export const resultOf = (b: FusedBlock | SplitBlock) => (b.fused ? { maps: b.pics, side: SMALL } : { maps: b.result, side: b.side });

export interface Step extends Count {
  name: string;
  note: string;
}
/** The steps of block b, built as either kind, with their weights and multiplications for one picture. */
export function stepsOf(b: Block, kind: Kind): Step[] {
  const step = (name: string, note: string, weights: number, cells: number): Step => ({ name, note, weights, mults: weights * cells });
  const [from, side] = [b.from ** 2, b.side ** 2];
  const narrow = step('Narrow, 1×1', `${b.wide} → ${b.out}`, b.wide * b.out, side);
  if (kind === 'fused') return [step(b.widen ? 'Widen and filter, 3×3' : 'Filter, 3×3', `${b.in} → ${b.wide}`, 9 * b.in * b.wide, side), ...(b.widen ? [narrow] : [])];
  return [...(b.widen ? [step('Widen, 1×1', `${b.in} → ${b.wide}`, b.in * b.wide, from)] : []), step('Filter, 3×3', 'each map alone', 9 * b.wide, side), step('Dials', `one for each of ${b.wide}`, 2 * b.wide * (b.in / 4), 1), narrow];
}
export const sumOf = (steps: Count[]): Count => ({ weights: steps.reduce((t, s) => t + s.weights, 0), mults: steps.reduce((t, s) => t + s.mults, 0) });
/** Counts of block b as either kind, from PyTorch. */
export const countOf = (b: Block, kind: Kind): Count => (b.fused === (kind === 'fused') ? { weights: total(b, 'weights'), mults: total(b, 'mults') } : b.other);

/** All 40 blocks together, as they are and with every block of one kind. */
export function wholes(m: ModelMeta) {
  const sum = (kind: (b: Block) => Kind) => {
    const c = sumOf(m.blocks.map((b) => countOf(b, kind(b))));
    return { ...c, ms: m.blocks.reduce((t, b, i) => t + m.steps[i][kind(b) === 'fused' ? 0 : 1], 0) };
  };
  return { mixed: sum((b) => (b.fused ? 'fused' : 'split')), fused: sum(() => 'fused'), split: sum(() => 'split') };
}
/** Blocks in a row with the same shape. */
export function runsOf(m: ModelMeta) {
  const key = (b: Block) => [b.in, b.out, b.from, b.side, b.wide].join();
  return m.blocks.reduce<Array<{ ks: number[]; fused: boolean }>>((list, b, i) => {
    if (i && key(m.blocks[i - 1]) === key(b)) list.at(-1)!.ks.push(i);
    else list.push({ ks: [i], fused: b.fused });
    return list;
  }, []);
}
