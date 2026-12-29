import { normalise } from '../../engine/conv.ts';
import type { Pack } from '../../engine/pack.ts';

export const ROWS = 10;
export const PHOTO = 299;

/** One layer of a branch: a filter h cells high and w wide, or a pooling. */
export interface Step {
  h: number;
  w: number;
  stride: number;
  in: number;
  out: number;
  /** Side of the map it makes. */
  side: number;
  pool?: 'avg' | 'max';
}
/** What a branch is for. The same in every module, whatever its filters are: 0 plain 1×1, 1 few steps, 2 more steps, 3 pooling. */
export type Role = 0 | 1 | 2 | 3;
export const ROLES: Role[] = [0, 1, 2, 3];
export const ROLE_NAMES = ['1×1', 'Short', 'Long', 'Pool'];
export interface Branch {
  role: Role;
  /** Two layers in one place work side by side on the same input. */
  steps: Step[][];
  out: number;
}
export interface Module {
  name: string;
  kind: 'A' | 'B' | 'C' | 'D' | 'E';
  in: number;
  side: number;
  sideOut: number;
  branches: Branch[];
}
type StemKey = '1a' | '2a' | '2b' | '3b' | '4a';
interface Run {
  probs: number[];
  best: [index: number, probability: number];
}
export interface ModelMeta {
  photos: Array<{ id: string; credit: string }>;
  names: Record<string, string>;
  eps: number;
  /** Which maps of the first layers are drawn. */
  stem: Record<StemKey, number[]>;
  /** Per module, the ten drawn rows: role, which of two side-by-side layers, map within that layer. */
  drawn: Array<Array<[role: Role, variant: number, map: number]>>;
  modules: Module[];
  /** On how many photos the answer stays the same without a branch. */
  stay: Array<Array<number | null>>;
  compare: Array<{ name: string; photo: number; modules: number; convs: number; last: number; params: number; ops: number; top1: number; top5: number }>;
  /** Weights of the helper classifier, which only training uses. */
  helper: number;
}
export interface Why {
  channels: number[];
  average: number[];
  weight: number[];
  rest: number;
  bias: number;
  score: number;
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Why[];
  /** Per module and role: the real answer with the maps of that branch set to 0. */
  off: Array<Array<Run | null>>;
}
export type Cut = { module: number; role: Role } | null;

/** One explained cell: the sum, batch norm as slope × sum + shift, and the value after ReLU. */
interface Sum {
  row: number;
  col: number;
  z: number;
  slope: number;
  shift: number;
  value: number;
  /** What all inputs that are not listed added. */
  rest: number;
}
/** A 1×1 sum with its five biggest inputs. */
export interface One extends Sum {
  maps: number[];
  values: number[];
  weights: number[];
}
/** A sum over a window, with the products of one strong input map. */
export interface Wide extends Sum {
  map: number;
  place: number;
  window: number[];
  weight: Float32Array;
}
// The order of the numbers is set by `one` and `wide` in tools/explainers/inception_v3.py.
const ONE = 22;
const wideSize = (s: { h: number; w: number }) => 9 + 2 * s.h * s.w;
const sumOf = (a: Float32Array): Sum => ({ row: a[0], col: a[1], z: a[2], slope: a[3], shift: a[4], value: a[5], rest: a[6] });
const readOne = (a: Float32Array): One => ({ ...sumOf(a), maps: [...a.subarray(7, 12)], values: [...a.subarray(12, 17)], weights: [...a.subarray(17, 22)] });
const readWide = (a: Float32Array, n: number): Wide => ({ ...sumOf(a), map: a[7], place: a[8], window: [...a.subarray(9, 9 + n)], weight: a.subarray(9 + n, 9 + 2 * n) });

/** One drawn map on its way through a branch: the layer, what it made, and the sum behind the explained cell. */
export interface Link {
  step: Step;
  channel: number;
  data: Float32Array;
  one?: One;
  wide?: Wide;
  /** The map a pooling reads. */
  src?: Float32Array;
}
export interface Row {
  role: Role;
  variant: number;
  map: number;
  /** Its place in the joined pile. */
  pile: number;
  links: Link[];
}

/** 3×3 pooling: the largest value moving 2 cells, or the average moving 1 with a border of 0 that counts. */
export function pool(map: Float32Array, side: number, kind: 'avg' | 'max'): Float32Array {
  const n = kind === 'avg' ? side : (side - 1) / 2;
  const out = new Float32Array(n * n);
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      const cells = windowOf(map, side, kind, r, c);
      out[r * n + c] = kind === 'avg' ? cells.reduce((t, v) => t + v, 0) / 9 : Math.max(...cells);
    }
  return out;
}
/** The nine cells under a pooling window. Outside the map counts as 0. */
export function windowOf(map: Float32Array, side: number, kind: 'avg' | 'max', row: number, col: number): number[] {
  const [top, left] = kind === 'avg' ? [row - 1, col - 1] : [row * 2, col * 2];
  return Array.from({ length: 9 }, (_, i) => {
    const y = top + Math.floor(i / 3);
    const x = left + (i % 3);
    return y < 0 || x < 0 || y >= side || x >= side ? 0 : map[y * side + x];
  });
}
/** One input map times one 3×3 kernel without a border, added onto `out`. */
export function slide(map: Float32Array, side: number, kernel: Float32Array, stride: number, out: Float32Array) {
  const n = Math.floor((side - 3) / stride) + 1;
  for (let k = 0; k < 9; k++) {
    const w = kernel[k];
    const shift = Math.floor(k / 3) * side + (k % 3);
    for (let r = 0; r < n; r++) {
      const from = r * stride * side + shift;
      const to = r * n;
      for (let c = 0; c < n; c++) out[to + c] += map[from + c * stride] * w;
    }
  }
}
/** What the first layer really gets: the model rescales its input, so a pixel of 0 to 255 becomes −1 to 1. */
export const modelInput = (pixels: Float32Array) => normalise(pixels, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
/** Batch norm of one early map, as a line. */
export function lineOf(model: Pack<ModelMeta>, layer: '1a' | '2a', map: number) {
  const [w, b, mean, vari] = ['weight', 'bias', 'mean', 'var'].map((k) => model.get(`${layer}.${k}`).data[map]);
  const slope = w / Math.sqrt(vari + model.meta.eps);
  return { slope, shift: b - mean * slope };
}
const split = (data: Float32Array, size: number) => Array.from({ length: data.length / size }, (_, i) => data.subarray(i * size, i * size + size));

export type StemCol = StemKey | 'p1' | 'p2';
export interface StemLayer {
  col: StemCol;
  name: string;
  side: number;
  maps: number;
}
export const STEM: StemLayer[] = [
  { col: '1a', name: '3×3', side: 149, maps: 32 },
  { col: '2a', name: '3×3', side: 147, maps: 32 },
  { col: '2b', name: '3×3', side: 147, maps: 64 },
  { col: 'p1', name: 'pool', side: 73, maps: 64 },
  { col: '3b', name: '1×1', side: 73, maps: 80 },
  { col: '4a', name: '3×3', side: 71, maps: 192 },
  { col: 'p2', name: 'pool', side: 35, maps: 192 },
];

/** Everything the picture draws for one photo. The browser calculates the first two layers and all poolings; the rest is saved from PyTorch. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const input = split(modelInput(photo.get('pixels').data), PHOTO * PHOTO);
  const kernels = split(model.get('1a.kernels').data, 9);
  const finish = (sum: Float32Array, layer: '1a' | '2a', map: number) => {
    const { slope, shift } = lineOf(model, layer, map);
    return sum.map((v) => Math.max(0, v * slope + shift));
  };
  const raw = Array.from({ length: 32 }, (_, f) => {
    const out = new Float32Array(149 * 149);
    input.forEach((plane, c) => slide(plane, PHOTO, kernels[f * 3 + c], 2, out));
    return out;
  });
  const first = raw.map((z, f) => finish(z, '1a', f));
  const second = split(model.get('2a.kernels').data, 9);
  const l2a = m.stem['2a'].map((f, r) => {
    const out = new Float32Array(147 * 147);
    first.forEach((map, i) => slide(map, 149, second[r * 32 + i], 1, out));
    return finish(out, '2a', f);
  });
  const l2b = split(photo.get('2b').data, 147 * 147);
  const l4a = split(photo.get('4a').data, 71 * 71);
  const stem: Record<StemCol, Float32Array[]> = {
    '1a': m.stem['1a'].map((f) => first[f]),
    '2a': l2a,
    '2b': l2b,
    p1: l2b.map((a) => pool(a, 147, 'max')),
    '3b': split(photo.get('3b').data, 73 * 73),
    '4a': l4a,
    p2: l4a.map((a) => pool(a, 71, 'max')),
  };
  const nine = (k: StemKey) => split(photo.get(`${k}.sums`).data, 27).map((a) => readWide(a, 9));

  const modules = m.modules.map((info, i) => {
    const inner = split(photo.get(`in${i}`).data, info.side ** 2);
    const outer = split(photo.get(`out${i}`).data, info.sideOut ** 2);
    const sums = photo.get(`sums${i}`).data;
    let [a, b, s] = [0, 0, 0];
    const rows = m.drawn[i].map(([role, variant, map]): Row => {
      const at = info.branches.findIndex((x) => x.role === role);
      const { steps } = info.branches[at];
      const links = steps.map((layers, k): Link => {
        const last = k === steps.length - 1;
        const step = layers[last ? variant : 0];
        if (step.pool) {
          const src = inner[a++];
          return { step, channel: map, data: pool(src, info.side, step.pool), src };
        }
        const data = last ? outer[b++] : inner[a++];
        const size = step.h * step.w === 1 ? ONE : wideSize(step);
        const cells = sums.subarray(s, (s += size));
        return { step, channel: map, data, ...(size === ONE ? { one: readOne(cells) } : { wide: readWide(cells, step.h * step.w) }) };
      });
      // Every map before the last is the input that the next sum lists first.
      for (let k = links.length - 2; k >= 0; k--) links[k].channel = links[k + 1].wide?.map ?? links[k + 1].one!.maps[0];
      const before = info.branches.slice(0, at).reduce((t, x) => t + x.out, 0);
      return { role, variant, map, pile: before + (variant ? steps[steps.length - 1][0].out : 0) + map, links };
    });
    return { ...info, rows, total: info.branches.reduce((t, x) => t + x.out, 0) };
  });
  return {
    input,
    kernels: m.stem['1a'].map((f) => kernels.slice(f * 3, f * 3 + 3)),
    raw: m.stem['1a'].map((f) => raw[f]),
    stem,
    sums: { '2a': nine('2a'), '2b': nine('2b'), '4a': nine('4a'), '3b': split(photo.get('3b.sums').data, ONE).map(readOne) },
    modules,
    average: modules[10].rows.map((r) => r.links[r.links.length - 1].data.reduce((t, v) => t + v, 0) / 64),
  };
}
export type Net = ReturnType<typeof buildNet>;
export type BuiltModule = Net['modules'][number];

/** Which branch of a module made a joined map. */
export function roleOf(m: Module, map: number): Role {
  let end = 0;
  return m.branches.find((b) => map < (end += b.out))!.role;
}
export const weightsOf = (s: Step) => (s.pool ? 0 : s.h * s.w * s.in * s.out);
export const opsOf = (s: Step) => weightsOf(s) * s.side ** 2;
export const stepName = (s: Step) => (s.pool ? 'pool' : `${s.h}×${s.w}`);

/** The big filter that small ones in a branch stand in for. `at` is the place of the last small one in the branch. */
export interface Swap {
  at: number;
  small: Step[];
  big: Step;
  /** The small ones work next to each other, not one after the other. */
  aside: boolean;
}
export function swapOf(b: Branch): Swap | null {
  const last = b.steps.length - 1;
  if (last < 1) return null;
  if (b.steps[last].length === 2) {
    const small = b.steps[last];
    return { at: last, small, aside: true, big: { ...small[0], h: 3, w: 3, out: small[0].out + small[1].out } };
  }
  for (let k = last; k > 0; k--) {
    const [p, q] = [b.steps[k - 1][0], b.steps[k][0]];
    // Both must look around and keep the size of the map.
    if ([p, q].every((s) => !s.pool && s.h * s.w > 1 && s.stride === 1)) return { at: k, small: [p, q], aside: false, big: { ...q, h: p.h + q.h - 1, w: p.w + q.w - 1, in: p.in } };
  }
  return null;
}
/** Every such swap in a branch. A long one can hold two pairs. */
export function swapsOf(b: Branch): Swap[] {
  const last = swapOf(b);
  return last ? [...(last.aside ? [] : swapsOf({ ...b, steps: b.steps.slice(0, last.at - 1) })), last] : [];
}
/** The one big pattern two filters in a row make together, leaving out the batch norm and ReLU between them. */
export function together(a: ArrayLike<number>, p: Step, b: ArrayLike<number>, q: Step): Float32Array {
  const w = p.w + q.w - 1;
  const out = new Float32Array((p.h + q.h - 1) * w);
  for (let i = 0; i < p.h; i++)
    for (let j = 0; j < p.w; j++) for (let k = 0; k < q.h; k++) for (let l = 0; l < q.w; l++) out[(i + k) * w + j + l] += a[i * p.w + j] * b[k * q.w + l];
  return out;
}
/** How many cells of the module's input one cell depends on after step `k`. */
export function reach(links: Link[], k: number) {
  return links.slice(0, k + 1).reduce((t, { step }) => ({ h: t.h + step.h - 1, w: t.w + step.w - 1 }), { h: 1, w: 1 });
}
