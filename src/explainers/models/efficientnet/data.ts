import type { Pack } from '../../engine/pack.ts';
import { sigmoid } from '../../engine/math.ts';
import { normalise } from '../../engine/conv.ts';

export const ROWS = 10;
export const MODES = ['one', 'same', 'usual'] as const;
export type Mode = (typeof MODES)[number];
/** `held.block` for the run that holds all 16 blocks at once. */
export const EVERY = 16;
export type Held = { block: number; mode: Mode } | null;

export interface BlockMeta {
  stage: number;
  in: number;
  wide: number;
  out: number;
  squeeze: number;
  kernel: number;
  stride: number;
  /** Side of the maps that come in, and of the maps after the depthwise filter. */
  from: number;
  side: number;
  shortcut: boolean;
  widen: boolean;
}
export interface Size {
  name: string;
  width: number;
  depth: number;
  blocks: number[];
  channels: number[];
  first: number;
  last: number;
  layers: number;
  picture: number;
  params: number;
  top1: number;
  ops: number;
}
export interface ModelMeta {
  /** `dials`: per block, the dials of the ten drawn channels. */
  photos: Array<{ id: string; best: number; credit: string; dials: number[][] }>;
  sizes: Size[];
  blocks: BlockMeta[];
  names: Record<string, string>;
  /** Which channels are drawn: inside each block, after each stage, and in the last layer. */
  inner: number[][];
  outs: number[][];
  last: number[];
  /** How often a held run keeps the answer, over all photos: for single blocks, and with all 16 held at once. */
  kept: Record<Mode, [single: number, all: number]>;
  mean: number[];
  std: number[];
}
export interface PhotoMeta {
  classes: number[];
  probs: number[];
  expSum: number;
  why: Array<{ channels: number[]; average: number[]; weight: number[]; rest: number; bias: number; score: number }>;
  /** 16 runs with one block held, then one with all blocks held. */
  off: Record<Mode, Array<{ probs: number[]; best: [index: number, probability: number] }>>;
}

export const silu = (x: number) => x * sigmoid(x);
const add = (a: ArrayLike<number>) => {
  let t = 0;
  for (let i = 0; i < a.length; i++) t += a[i];
  return t;
};
export const mean = (a: ArrayLike<number>) => add(a) / a.length;

/** The cells under a k × k filter at one stop, padded with 0 so that the filter fits at the edge. */
export function patch(map: Float32Array, side: number, k: number, stride: number, row: number, col: number): number[] {
  const p = (k - 1) / 2;
  return Array.from({ length: k * k }, (_, i) => {
    const r = row * stride - p + Math.floor(i / k);
    const c = col * stride - p + (i % k);
    return r < 0 || c < 0 || r >= side || c >= side ? 0 : map[r * side + c];
  });
}
/** Adds one map times one k × k filter into `out`, as nn.Conv2d does for one pair of channels. */
function slide(out: Float32Array, map: Float32Array, side: number, w: ArrayLike<number>, k: number, stride: number) {
  const n = Math.ceil(side / stride);
  const p = (k - 1) / 2;
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      let s = 0;
      for (let y = 0; y < k; y++) {
        const iy = r * stride - p + y;
        if (iy < 0 || iy >= side) continue;
        for (let x = 0; x < k; x++) {
          const ix = c * stride - p + x;
          if (ix >= 0 && ix < side) s += map[iy * side + ix] * w[y * k + x];
        }
      }
      out[r * n + c] += s;
    }
}
/** 1×1 convolution for one output channel: every input map times its weight, added up. */
function mix(maps: Float32Array[], w: ArrayLike<number>) {
  const out = new Float32Array(maps[0].length);
  maps.forEach((m, j) => {
    for (let i = 0; i < out.length; i++) out[i] += m[i] * w[j];
  });
  return out;
}

/** A layer's weights for the drawn channels, and batch norm as a line: slope × sum + shift. */
export interface Line {
  weight: (r: number) => Float32Array;
  slope: Float32Array;
  shift: Float32Array;
}

/** Everything the picture draws for one photo. The browser calculates the first convolution, all of block 1, the widening of
 *  block 2, and in every block the depthwise filters, the dials of the drawn channels, the turned maps and the shortcut sums.
 *  The results of the other 1×1 convolutions were saved from PyTorch, because they need all channels. */
export function buildNet(model: Pack<ModelMeta>, photo: Pack<PhotoMeta>) {
  const m = model.meta;
  const rowsOf = (pack: { get: Pack<unknown>['get'] }, name: string) => {
    const a = pack.get(name);
    const k = a.data.length / a.shape[0];
    return Array.from({ length: a.shape[0] }, (_, r) => a.data.subarray(r * k, r * k + k));
  };
  const line = (name: string): Line => {
    const rows = rowsOf(model, name);
    return { weight: (r) => rows[r], slope: model.get(`${name}.slope`).data, shift: model.get(`${name}.shift`).data };
  };
  const norm = (map: Float32Array, l: { slope: Float32Array; shift: Float32Array }, r: number) => map.map((v) => v * l.slope[r] + l.shift[r]);

  const input = normalise(photo.get('pixels').data, m.mean, m.std);
  const planes = [0, 1, 2].map((c) => input.subarray(c * 224 * 224, (c + 1) * 224 * 224));
  const first = line('conv1');
  const firstMaps = Array.from({ length: 32 }, (_, f) => {
    const out = new Float32Array(112 * 112);
    planes.forEach((p, c) => slide(out, p, 224, first.weight(f).subarray(c * 9, c * 9 + 9), 3, 2));
    return norm(out, first, f).map(silu);
  });

  let everyOut: Float32Array[] = [];
  let before: Float32Array[] = m.inner[0].map((f) => firstMaps[f]);
  const blocks = m.blocks.map((b, i) => {
    const inner = m.inner[i];
    const widen = b.widen ? line(`b${i}.widen`) : null;
    const wide = !widen ? null : i === 1 ? rowsOf(model, 'b1.widen.all').map((w, r) => norm(mix(everyOut, w), widen, r)) : inner.map((_, r) => photo.get(`b${i}.wide${r}`).data);
    const read = wide ? wide.map((w) => w.map(silu)) : before;
    const dials = photo.get(`b${i}.dials`).data;

    const all = line(`b${i}.depth`);
    const at = (r: number) => (i === 0 ? inner[r] : r);
    const depth: Line = { weight: (r) => all.weight(at(r)), slope: inner.map((_, r) => all.slope[at(r)]) as unknown as Float32Array, shift: inner.map((_, r) => all.shift[at(r)]) as unknown as Float32Array };
    const filter = (map: Float32Array, k: number) => {
      const out = new Float32Array(b.side * b.side);
      slide(out, map, b.from, all.weight(k), b.kernel, b.stride);
      return norm(out, all, k).map(silu);
    };
    const dw = read.map((map, r) => filter(map, at(r)));

    // The two small layers behind a dial.
    const fc1 = rowsOf(model, `b${i}.fc1`);
    const fc2 = rowsOf(model, `b${i}.fc2`);
    const [bias1, bias2] = [model.get(`b${i}.fc1.bias`).data, model.get(`b${i}.fc2.bias`).data];
    const averages = photo.get(`b${i}.averages`).data;
    const others = photo.get(`b${i}.others`).data;
    const means = dw.map(mean);
    const hidden = Array.from({ length: b.squeeze }, (_, j) => {
      const drawn = means.map((v, r) => v * fc1[j][r]);
      const sum = add(drawn) + others[j] + bias1[j];
      return { drawn: add(drawn), others: others[j], bias: bias1[j], sum, value: silu(sum) };
    });
    const squeeze = inner.map((_, r) => {
      const terms = hidden.map((h, j) => h.value * fc2[r][j]);
      const sum = add(terms) + bias2[r];
      return { average: means[r], terms, bias: bias2[r], sum, dial: sigmoid(sum) };
    });
    const turned = dw.map((map, r) => map.map((v) => v * squeeze[r].dial));

    const narrow = line(`b${i}.narrow`);
    let change: Float32Array[];
    if (i === 0) {
      const every = firstMaps.map((map, f) => filter(map, f).map((v) => v * dials[f]));
      const bn = { slope: model.get('b0.narrow.all.slope').data, shift: model.get('b0.narrow.all.shift').data };
      everyOut = rowsOf(model, 'b0.narrow.all').map((w, o) => norm(mix(every, w), bn, o));
      change = m.outs[0].map((o) => everyOut[o]);
    } else change = rowsOf(photo, `b${i}.change`);
    const from = before;
    const out: Float32Array[] = b.shortcut ? change.map((c, r) => c.map((v, k) => v + from[r][k])) : change;
    before = out;
    return { ...b, input: from, widen, raw: wide, read, depth, dw, averages, hidden, squeeze, dials, turned, narrow, change, result: out };
  });

  const lastLine = line('last');
  const lastRaw = rowsOf(photo, 'last');
  const last = lastRaw.map((l) => l.map(silu));
  return { planes, first, conv: m.inner[0].map((f) => firstMaps[f]), blocks, last: { line: lastLine, raw: lastRaw, maps: last, averages: last.map(mean) } };
}
export type Net = ReturnType<typeof buildNet>;
export type Block = Net['blocks'][number];

/** One value of a 1×1 convolution, taken apart: what each drawn map adds, what all other maps add together, and the line after it. */
export function takeApart(sources: Float32Array[], l: Line, r: number, after: number, k: number) {
  const w = l.weight(r);
  const parts = sources.map((s, j) => ({ value: s[k], weight: w[j], adds: s[k] * w[j] }));
  const sum = (after - l.shift[r]) / l.slope[r];
  return { parts, sum, others: sum - parts.reduce((t, p) => t + p.adds, 0), after };
}
/** The dial a held run uses, for one channel of a block. */
export function heldDial(m: ModelMeta, b: Block, i: number, r: number, held: Held): number {
  if (!held || (held.block !== EVERY && held.block !== i)) return b.squeeze[r].dial;
  return held.mode === 'one' ? 1 : held.mode === 'same' ? mean(b.dials) : mean(m.photos.map((p) => p.dials[i][r]));
}
