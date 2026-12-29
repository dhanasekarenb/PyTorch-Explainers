import type { Pack } from '../../engine/pack.ts';
import { normalise } from '../../engine/conv.ts';
import { gelu, sigmoid } from '../../engine/math.ts';

export const ROWS = 10;
/** Patches along one side of a block, and of a grid. */
export const WIN = 7;
export const CELLS = WIN * WIN;
/** Numbers in one query or key, and how many numbers of a value were saved. */
export const DIM = 32;
export const VALUES = 8;
/** `off.*[11]`: the run where all blocks are changed. */
export const EVERY = 11;
export const MODES = ['block', 'grid', 'both'] as const;
export type Mode = (typeof MODES)[number];
export type Changed = { mode: Mode; block: number } | null;
/** The two attention steps: inside a 7 × 7 block of neighbours, or across a spaced 7 × 7 grid. */
export type Step = 'w' | 'g';

export interface LayerMeta {
  stage: number;
  /** Patches along one side of the map. */
  side: number;
  in: number;
  wide: number;
  out: number;
  squeeze: number;
  stride: number;
  heads: number;
  hidden: number;
  /** Per attention step the two saved heads: looks nearest, looks furthest, and their average distance in steps. */
  kept: Record<Step, number[]>;
  facts: Record<Step, number[]>;
}
type Best = [index: number, probability: number];
interface Other {
  name: string;
  params: number;
  top1: number;
  ops: number;
  picture: number;
}
export interface ModelMeta {
  photos: Array<{ id: string; best: number; credit: string; off: Record<Mode, Best>; dials: number[][] }>;
  layers: LayerMeta[];
  facts: { params: number; top1: number; ops: number; picture: number; blocks: number[]; channels: number[]; stem: number };
  others: Other[];
  names: Record<string, string>;
  /** The ten drawn channels of each stage, inside each convolution, and of the first filters. */
  channels: number[][];
  inner: number[][];
  first: number[];
  kept: Record<Mode, [single: number, all: number]>;
  mean: number[];
  std: number[];
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  /** Four places on the 56 × 56 map, one in each quarter, most detail first. */
  spots: Array<[row: number, col: number]>;
  why: Array<{ hidden: number[]; value: number[]; weight: number[]; rest: number; score: number }>;
  off: Record<Mode, Array<{ probs: number[]; best: Best }>>;
}
export interface At {
  row: number;
  col: number;
}

export const sum = (a: ArrayLike<number>) => {
  let t = 0;
  for (let i = 0; i < a.length; i++) t += a[i];
  return t;
};
export const mean = (a: ArrayLike<number>) => sum(a) / a.length;

/* ---------------------------------------------------------------- who hears whom */

/** The group of 49 patches a patch belongs to in one step, and its place in it. */
export function groupOf(step: Step, side: number, { row, col }: At) {
  const p = side / WIN;
  return step === 'w'
    ? { g: Math.floor(row / WIN) * p + Math.floor(col / WIN), cell: (row % WIN) * WIN + (col % WIN) }
    : { g: (row % p) * p + (col % p), cell: Math.floor(row / p) * WIN + Math.floor(col / p) };
}
/** The patch on the map for a place in a group. */
export function patchOf(step: Step, side: number, g: number, cell: number): At {
  const p = side / WIN;
  const [a, b, r, c] = [Math.floor(g / p), g % p, Math.floor(cell / WIN), cell % WIN];
  return step === 'w' ? { row: a * WIN + r, col: b * WIN + c } : { row: a + r * p, col: b + c * p };
}
/** The learned number for the step from the looking patch q to the patch k. */
export const biasIndex = (q: number, k: number) => (Math.floor(q / WIN) - Math.floor(k / WIN) + 6) * 13 + ((q % WIN) - (k % WIN) + 6);

/** The places of the map that goes into a block which can have reached one patch after the convolution (1), the block step (2) and the
 *  grid step (3). Only who hears whom decides, not the numbers. The channel dials, which read an average of everything, are left out. */
export function reach({ side, stride }: Pick<LayerMeta, 'side' | 'stride'>, at: At, steps: number) {
  let set = new Uint8Array(side * side);
  set[at.row * side + at.col] = 1;
  for (const step of (['g', 'w'] as const).slice(3 - steps)) {
    const heard = new Set<number>();
    set.forEach((v, k) => v && heard.add(groupOf(step, side, { row: Math.floor(k / side), col: k % side }).g));
    set = set.map((_, k) => (heard.has(groupOf(step, side, { row: Math.floor(k / side), col: k % side }).g) ? 1 : 0));
  }
  const n = side * stride;
  const wide = new Uint8Array(n * n);
  set.forEach((v, k) => {
    if (!v) return;
    const [r, c] = [Math.floor(k / side) * stride, (k % side) * stride];
    for (let y = Math.max(0, r - 1); y <= Math.min(n - 1, r + 1); y++) for (let x = Math.max(0, c - 1); x <= Math.min(n - 1, c + 1); x++) wide[y * n + x] = 1;
  });
  return { set: wide, side: n, part: sum(wide) / (n * n) };
}

/* ---------------------------------------------------------------- numbers */

export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>, id: string) {
  const m = model.meta;
  const rowsOf = (name: string) => {
    const [a, scale] = [photo.get(name), photo.get(`${name}.scale`).data];
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k).map((v) => v * scale[r]));
  };
  const table = (name: string) => {
    const { data, shape } = photo.get(name);
    return Array.from({ length: shape[0] }, (_, r) => Array.from(data.subarray(r * shape[1], (r + 1) * shape[1])));
  };
  const input = normalise(photo.get('pixels').data, m.mean, m.std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * 224 * 224, (c + 1) * 224 * 224));

  // The first filters, calculated here: 3 × 3 pixels, 2 apart, then the batch norm line and GELU.
  const w = model.get('first').data;
  const [slope, shift] = [model.get('first.slope').data, model.get('first.shift').data];
  const raw = m.first.map((_, j) => {
    const out = new Float32Array(112 * 112);
    for (let r = 0; r < 112; r++)
      for (let c = 0; c < 112; c++) {
        let t = 0;
        for (let k = 0; k < 27; k++) {
          const [y, x] = [r * 2 + (Math.floor(k / 3) % 3) - 1, c * 2 + (k % 3) - 1];
          if (y >= 0 && x >= 0 && y < 224 && x < 224) t += planes[Math.floor(k / 9)][y * 224 + x] * w[j * 27 + k];
        }
        out[r * 112 + c] = t;
      }
    return out;
  });
  const first = raw.map((a, j) => a.map((v) => gelu(v * slope[j] + shift[j])));
  const allDials = m.photos.find((p) => p.id === id)!.dials;

  const layers = m.layers.map((l, i) => {
    const whole = l.side <= 14;
    const [conv, mid, out, dw] = ['conv', 'mid', 'out', 'dw'].map((n) => rowsOf(`l${i}.${n}`));
    const parts = whole ? { w: { attn: rowsOf(`l${i}.w.attn`), mlp: rowsOf(`l${i}.w.mlp`) }, g: { attn: rowsOf(`l${i}.g.attn`), mlp: rowsOf(`l${i}.g.mlp`) } } : null;
    const here = photo.has(`l${i}.at`) ? photo.get(`l${i}.at`).data : null;
    const spots: At[] = photo.meta.spots.map(([r, c]) => ({ row: Math.floor((r * l.side) / 56), col: Math.floor((c * l.side) / 56) }));
    return {
      ...l,
      index: i,
      channels: l.out,
      mlpWide: l.hidden,
      whole,
      conv,
      mid,
      out,
      dw,
      spots,
      dials: allDials[i],
      average: photo.get(`l${i}.average`).data,
      squeezed: photo.get(`l${i}.squeezed`).data,
      /** One place per drawn inner channel where the 3 × 3 filter answers most. */
      filter: table(`l${i}.filter`).map(([at, value, slope, shift, ...r]) => ({ at, value, slope, shift, cells: r.slice(0, 9), weights: r.slice(9) })),
      /** One place per drawn channel where the convolution changes it most. */
      narrow: table(`l${i}.narrow`).map(([at, value, rest, bias, short, ...r]) => ({ at, value, rest, bias, short, channel: r.slice(0, 10), input: r.slice(10, 20), weight: r.slice(20) })),
      hidden: Object.fromEntries((['w', 'g'] as const).map((t) => [t, table(`l${i}.${t}.hidden`).map(([at, value, rest, bias, ...r]) => ({ at, value, rest, bias, hidden: r.slice(0, 10), pre: r.slice(10, 20), weight: r.slice(20) }))])) as Record<Step, Array<{ at: number; value: number; rest: number; bias: number; hidden: number[]; pre: number[]; weight: number[] }>>,
      /** The way of one channel through the block at one patch: after the convolution, + attention, + MLP, = middle, + attention, + MLP, = result. */
      way(row: number, at: At): number[] | null {
        const k = at.row * l.side + at.col;
        if (parts) return [conv[row][k], parts.w.attn[row][k], parts.w.mlp[row][k], mid[row][k], parts.g.attn[row][k], parts.g.mlp[row][k], out[row][k]];
        const s = spots.findIndex((p) => p.row === at.row && p.col === at.col);
        return s < 0 ? null : Array.from({ length: 7 }, (_, p) => here![(s * 7 + p) * ROWS + row]);
      },
    };
  });
  return { planes, raw, slope, shift, first, layers, averages: layers.at(-1)!.out.map(mean) };
}
export type Net = ReturnType<typeof buildNet>;
export type Layer = Net['layers'][number];

/** A dial, calculated from the short list: SiLU, weights, bias, sigmoid. */
export const silu = (v: number) => v * sigmoid(v);
export function dialOf(model: Pack<ModelMeta>, l: Pick<Layer, 'index' | 'squeeze' | 'squeezed'>, row: number) {
  const w = model.get(`l${l.index}.fc2`).data.subarray(row * l.squeeze, (row + 1) * l.squeeze);
  const bias = model.get(`l${l.index}.fc2.bias`).data[row];
  const adds = Array.from(l.squeezed, (v, i) => silu(v) * w[i]);
  const score = sum(adds) + bias;
  return { w, bias, adds, score, dial: sigmoid(score) };
}

/** The looking patch. In the two large stages four patches were saved, so the nearest of them looks. */
export function settle(l: Pick<Layer, 'side' | 'whole' | 'spots'>, at: At) {
  const f = (v: number) => Math.min(l.side - 1, Math.floor((v * l.side) / 56));
  const want = { row: f(at.row), col: f(at.col) };
  let spot = -1;
  if (!l.whole) {
    const far = l.spots.map((s) => (s.row - want.row) ** 2 + (s.col - want.col) ** 2);
    spot = far.indexOf(Math.min(...far));
  }
  const { row, col } = l.whole ? want : l.spots[spot];
  return { row, col, spot, w: groupOf('w', l.side, { row, col }), g: groupOf('g', l.side, { row, col }) };
}
export type Place = ReturnType<typeof settle>;

/** One patch looks at its 49, step by step, for one saved head. */
export function look(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>, l: Pick<Layer, 'index' | 'whole' | 'heads'>, step: Step, head: number, place: Place) {
  const name = `l${l.index}.${step}`;
  const { g, cell: q } = place[step];
  const at = ((l.whole ? g : place.spot) * 2 + head) * CELLS;
  const slice = (n: string, dim: number, i: number) => photo.get(`${name}.${n}`).data.subarray(i * dim, (i + 1) * dim);
  const query = slice('q', DIM, l.whole ? at + q : at / CELLS);
  const table = model.get(`${name}.bias`).data.subarray(head * 169, head * 169 + 169);
  /** MaxViT divides by the root of all numbers of a patch, not of one head. */
  const root = Math.sqrt(l.heads * DIM);
  const [dot, scaled, bias, score] = [0, 1, 2, 3].map(() => new Float32Array(CELLS));
  for (let k = 0; k < CELLS; k++) {
    const key = slice('k', DIM, at + k);
    for (let d = 0; d < DIM; d++) dot[k] += query[d] * key[d];
    scaled[k] = dot[k] / root;
    bias[k] = table[biasIndex(q, k)];
    score[k] = scaled[k] + bias[k];
  }
  const e = score.map((s) => Math.exp(s));
  const total = sum(e);
  const share = e.map((v) => v / total);
  const value = (k: number) => slice('v', VALUES, at + k);
  const out = Float32Array.from({ length: VALUES }, (_, d) => {
    let t = 0;
    for (let k = 0; k < CELLS; k++) t += share[k] * value(k)[d];
    return t;
  });
  return { step, g, q, query, table, root, dot, scaled, bias, score, total, share, out, value, key: (k: number) => slice('k', DIM, at + k) };
}
export type Look = ReturnType<typeof look>;
