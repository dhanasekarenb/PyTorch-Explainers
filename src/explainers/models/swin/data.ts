import type { Pack } from '../../engine/pack.ts';
import { normalise } from '../../engine/conv.ts';
import { gelu } from '../../engine/math.ts';

export const ROWS = 10;
/** Patches along one side of a window. */
export const WIN = 7;
export const CELLS = WIN * WIN;
/** Numbers in one query or key, and how many numbers of a value were saved. */
export const DIM = 32;
export const VALUES = 8;
/** `off.*[12]`: the run where all blocks are changed. */
export const EVERY = 12;
export const MODES = ['shift', 'bias', 'both'] as const;
export type Mode = (typeof MODES)[number];
export type Changed = { mode: Mode; block: number } | null;

export interface BlockMeta {
  stage: number;
  /** Patches along one side of the map. */
  side: number;
  channels: number;
  wide: number;
  heads: number;
  /** The three heads that were saved: looks nearest, looks furthest, most uneven shares. */
  kept: number[];
  /** For each of them: average distance in patches, and average largest share. */
  facts: number[][];
  /** The shift that is really used, and the one the block was built with. */
  shift: number;
  built: number;
}
export interface Size {
  name: string;
  blocks: number[];
  channels: number[];
  heads: number[];
  window: number;
  picture: number;
  params: number;
  top1: number;
  ops: number;
}
type Best = [index: number, probability: number];
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string; off: Record<Mode, Best> }>;
  blocks: BlockMeta[];
  sizes: Size[];
  names: Record<string, string>;
  /** The ten drawn channels of each stage. */
  channels: number[][];
  kept: Record<Mode, [single: number, all: number]>;
  mean: number[];
  std: number[];
}
/** One spot per drawn channel, taken apart. */
export interface Spot {
  at: number;
  hidden: number[];
  pre: number[];
  weight: number[];
  rest: number;
  bias: number;
  sum: number;
  headsAt: number;
  each: number[];
  projBias: number;
  attn: number;
}
export interface Merge {
  at: number;
  from: number[];
  channel: number[];
  value: number[];
  weight: number[];
  rest: number;
  sum: number;
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  /** Per stage: the first of the 2 × 2 saved windows. */
  areas: Array<[row: number, col: number]>;
  spots: Spot[][];
  merges: Merge[][];
  why: Array<{ channels: number[]; average: number[]; weight: number[]; rest: number; bias: number; score: number }>;
  off: Record<Mode, Array<{ probs: number[]; best: Best }>>;
}

export const sum = (a: ArrayLike<number>) => {
  let t = 0;
  for (let i = 0; i < a.length; i++) t += a[i];
  return t;
};
export const mean = (a: ArrayLike<number>) => sum(a) / a.length;

/* ---------------------------------------------------------------- where windows are */

/** The window of a patch, and its place inside it. A shifted map is rolled first, so windows are counted after the roll. */
export function windowOf(side: number, shift: number, row: number, col: number) {
  const [r, c] = [(row - shift + side) % side, (col - shift + side) % side];
  return { row: Math.floor(r / WIN), col: Math.floor(c / WIN), cell: (r % WIN) * WIN + (c % WIN) };
}
/** The patch on the photo for a place in a window. */
export function patchOf(side: number, shift: number, win: { row: number; col: number }, cell: number) {
  return { row: (win.row * WIN + Math.floor(cell / WIN) + shift) % side, col: (win.col * WIN + (cell % WIN) + shift) % side };
}
/** The roll puts far parts of the photo into one window. Parts with the same number were neighbours before. */
export function pieceOf(side: number, shift: number, win: { row: number; col: number }, cell: number) {
  if (!shift) return 0;
  const f = (at: number) => (at >= side - WIN ? 1 : 0) + (at >= side - shift ? 1 : 0);
  return f(win.row * WIN + Math.floor(cell / WIN)) * 3 + f(win.col * WIN + (cell % WIN));
}
/** The learned number for the step from the looking patch q to the patch k. */
export const biasIndex = (q: number, k: number) => (Math.floor(q / WIN) - Math.floor(k / WIN) + 6) * 13 + ((q % WIN) - (k % WIN) + 6);

/** Which patches of the first map can have reached one place after `blocks` blocks. Only the windows decide, not the numbers.
 *  Returned on the 56 × 56 grid. */
export function reach(meta: BlockMeta[], blocks: number, at: { row: number; col: number }, shifts: boolean): Uint8Array {
  // Walk back from the last block: which patches does this set hear?
  let side = meta[blocks - 1].side;
  let set = new Uint8Array(side * side);
  set[Math.floor((at.row * side) / 56) * side + Math.floor((at.col * side) / 56)] = 1;
  for (let i = blocks - 1; i >= 0; i--) {
    if (meta[i].side !== side) {
      // Patch merging: each patch came from 2 × 2 smaller ones.
      const big = meta[i].side;
      const wide = new Uint8Array(big * big);
      for (let k = 0; k < wide.length; k++) wide[k] = set[(Math.floor(k / big) >> 1) * side + ((k % big) >> 1)];
      [side, set] = [big, wide];
    }
    const shift = shifts ? meta[i].shift : 0;
    const group = (k: number) => {
      const w = windowOf(side, shift, Math.floor(k / side), k % side);
      return (w.row * side + w.col) * 9 + pieceOf(side, shift, w, w.cell);
    };
    const heard = new Set<number>();
    set.forEach((v, k) => v && heard.add(group(k)));
    set = set.map((_, k) => (heard.has(group(k)) ? 1 : 0));
  }
  return set;
}

/* ---------------------------------------------------------------- numbers */

export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const rowsOf = (name: string) => {
    const [a, scale] = [photo.get(name), photo.get(`${name}.scale`).data];
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k).map((v) => v * scale[r]));
  };
  const input = normalise(photo.get('pixels').data, m.mean, m.std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * 224 * 224, (c + 1) * 224 * 224));

  // Patch embedding, calculated here: 48 pixels to 96 numbers, then layer norm over the 96.
  const w = model.get('embed').data;
  const [bias, slope, shift] = ['embed.bias', 'embed.norm', 'embed.norm.bias'].map((n) => model.get(n).data);
  const C = bias.length;
  const embed = { raw: new Float32Array(56 * 56 * C), mean: new Float32Array(56 * 56), sd: new Float32Array(56 * 56), w, bias, slope, shift };
  const maps = m.channels[0].map(() => new Float32Array(56 * 56));
  const px = new Float32Array(48);
  for (let k = 0; k < 56 * 56; k++) {
    const [r, c] = [Math.floor(k / 56) * 4, (k % 56) * 4];
    for (let i = 0; i < 48; i++) px[i] = planes[i >> 4][(r + ((i >> 2) & 3)) * 224 + c + (i & 3)];
    let [t, t2] = [0, 0];
    for (let o = 0; o < C; o++) {
      let s = bias[o];
      for (let i = 0; i < 48; i++) s += px[i] * w[o * 48 + i];
      embed.raw[k * C + o] = s;
      t += s;
      t2 += s * s;
    }
    embed.mean[k] = t / C;
    embed.sd[k] = Math.sqrt(t2 / C - (t / C) ** 2 + 1e-5);
    m.channels[0].forEach((o, j) => (maps[j][k] = ((embed.raw[k * C + o] - embed.mean[k]) / embed.sd[k]) * slope[o] + shift[o]));
  }

  const merged = [0, 1, 2].map((s) => rowsOf(`m${s}.out`));
  let before = maps;
  const blocks = m.blocks.map((b, i) => {
    if (i && m.blocks[i - 1].stage !== b.stage) before = merged[b.stage - 1];
    const out = rowsOf(`b${i}.out`);
    // In the two large stages the exact parts of the sum were saved for the recorded windows only.
    const big = b.side > 14;
    const attn = rowsOf(`b${i}.attn`);
    const mlp = rowsOf(`b${i}.mlp`);
    const from = big || photo.has(`b${i}.in`) ? rowsOf(`b${i}.in`) : before;
    const total = from.map((a, r) => a.map((v, k) => v + attn[r][k] + mlp[r][k]));
    const [r0, c0] = photo.meta.areas[b.stage];
    const n = Math.min(2, b.side / WIN);
    const block = {
      ...b,
      index: i,
      input: before,
      /** What is drawn on the board. */
      out,
      /** The shortcut sum: `side` patches from `row`, `col` on. */
      parts: { side: big ? 14 : b.side, row: big ? r0 * WIN + b.shift : 0, col: big ? c0 * WIN + b.shift : 0, from, attn, mlp, total },
      /** The saved windows, counted after the roll. */
      area: { row: r0, col: c0, n },
      spots: photo.meta.spots[i],
    };
    before = block.out;
    return block;
  });
  const last = rowsOf('last');
  const why = photo.meta.why.map((_, j) => rowsOf(`why${j}`));
  return { planes, embed: { ...embed, C }, maps, merged, blocks, last, why, averages: last.map(mean) };
}
export type Net = ReturnType<typeof buildNet>;
export type Block = Net['blocks'][number];

/** The looking patch: the nearest one that lies in a saved window. */
export function settle(b: Pick<Block, 'side' | 'shift' | 'area'>, at: { row: number; col: number }) {
  const { area, side, shift } = b;
  const want = { row: Math.min(side - 1, Math.floor((at.row * side) / 56)), col: Math.min(side - 1, Math.floor((at.col * side) / 56)) };
  const whole = area.n * WIN === side;
  const near = (v: number, first: number) => (whole ? v : Math.max(first * WIN + shift, Math.min((first + area.n) * WIN + shift - 1, v)));
  const row = near(want.row, area.row);
  const col = near(want.col, area.col);
  const win = windowOf(side, shift, row, col);
  return { row, col, win: { row: win.row, col: win.col }, cell: win.cell, saved: (win.row - area.row) * area.n + win.col - area.col, moved: row !== want.row || col !== want.col };
}
export type Place = ReturnType<typeof settle>;

/** One patch looks at its window, step by step, for one saved head. `w` counts the saved windows. */
export function look(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>, b: Pick<Block, 'side' | 'shift' | 'index'>, head: number, w: number, win: { row: number; col: number }, q: number) {
  const at = (w * 3 + head) * CELLS;
  const slice = (name: string, dim: number, cell: number) => photo.get(`b${b.index}.${name}`).data.subarray((at + cell) * dim, (at + cell + 1) * dim);
  const query = slice('q', DIM, q);
  const table = model.get(`b${b.index}.bias`).data.subarray(head * 169, head * 169 + 169);
  const mine = pieceOf(b.side, b.shift, win, q);
  const dot = new Float32Array(CELLS);
  const scaled = new Float32Array(CELLS);
  const bias = new Float32Array(CELLS);
  const mask = new Float32Array(CELLS);
  const score = new Float32Array(CELLS);
  for (let k = 0; k < CELLS; k++) {
    const key = slice('k', DIM, k);
    for (let d = 0; d < DIM; d++) dot[k] += query[d] * key[d];
    scaled[k] = dot[k] / Math.sqrt(DIM);
    bias[k] = table[biasIndex(q, k)];
    mask[k] = pieceOf(b.side, b.shift, win, k) === mine ? 0 : -100;
    score[k] = scaled[k] + bias[k] + mask[k];
  }
  const top = Math.max(...score);
  const e = score.map((s) => Math.exp(s - top));
  const total = sum(e);
  const share = e.map((v) => v / total);
  const out = Float32Array.from({ length: VALUES }, (_, d) => {
    let t = 0;
    for (let k = 0; k < CELLS; k++) t += share[k] * slice('v', VALUES, k)[d];
    return t;
  });
  return { query, table, dot, scaled, bias, mask, score, share, total: total * Math.exp(top), out, key: (k: number) => slice('k', DIM, k), value: (k: number) => slice('v', VALUES, k), masked: mask.some((v) => v !== 0) };
}
export type Look = ReturnType<typeof look>;

export const hiddenAfter = gelu;
/** Pairs of patches that are compared by one head in one block. */
export const pairs = (side: number) => ({ windows: side * side * CELLS, all: side ** 4 });
