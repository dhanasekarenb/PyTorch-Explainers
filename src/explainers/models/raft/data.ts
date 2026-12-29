import type { Pack } from '../../engine/pack';

export const FW = 288;
export const FH = 192;
/** The network works on places of 8 by 8 pixels. */
export const CELL = 8;
export const COLS = FW / CELL;
export const ROWS = FH / CELL;
export const PLACES = COLS * ROWS;
export const DEPTH = 128;
export const LEVELS = 4;
export const REACH = 3;
export const SIDE = 2 * REACH + 1;
export const MAPS = 4;

export interface ModelMeta {
  pairs: Array<{ id: string; credit: string }>;
  models: Array<{ name: string; params: number; ops: number; clean: number; final: number; kitti: number; features: number; memory: number; reach: number }>;
  parts: Record<'feature_encoder' | 'context_encoder' | 'update_block', number>;
  first: number[];
  stage: number[][];
  feature: number[];
  memory: number[];
  context: number[];
  eps: number;
  steps: number;
  usual: number;
  far: Record<string, Array<{ size: number; seen: number; errors: number[] }>>;
}
export interface PairMeta {
  /** After 0, 1, 2 … updates: average error of the pixels that stay visible, and of all pixels. */
  errors: Array<[number, number]>;
  start: [number, number];
  seen: number;
  motion: number[][];
  disc: [number, number, number] | null;
  inner: number[][] | null;
}
export interface Place {
  row: number;
  col: number;
}
export type Vec = [number, number];

/* ------------------------------------------------ the first layer */

export const FIRST = { size: 7, stride: 2, pad: 3, w: FW / 2, h: FH / 2 };
/** Pixels as the model gets them: -1 to 1, one plane per colour. */
export function modelInput(pixels: ArrayLike<number>): Float32Array {
  const n = FW * FH;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = pixels[i * 3 + c] / 127.5 - 1;
  return out;
}
/** One colour of the frame under one 7×7 kernel at one cell of the result. */
export function under(input: Float32Array, color: number, row: number, col: number): number[] {
  return Array.from({ length: 49 }, (_, i) => {
    const y = row * 2 - 3 + Math.floor(i / 7);
    const x = col * 2 - 3 + (i % 7);
    return y < 0 || x < 0 || y >= FH || x >= FW ? 0 : input[(color * FH + y) * FW + x];
  });
}
function convolve(input: Float32Array, weight: Float32Array, bias: number) {
  const out = new Float32Array(FIRST.w * FIRST.h);
  for (let r = 0; r < FIRST.h; r++)
    for (let c = 0; c < FIRST.w; c++) {
      let sum = bias;
      for (let k = 0; k < 3; k++)
        for (let i = 0; i < 7; i++) {
          const y = r * 2 - 3 + i;
          if (y < 0 || y >= FH) continue;
          const line = (k * FH + y) * FW;
          for (let j = 0; j < 7; j++) {
            const x = c * 2 - 3 + j;
            if (x >= 0 && x < FW) sum += input[line + x] * weight[k * 49 + i * 7 + j];
          }
        }
      out[r * FIRST.w + c] = sum;
    }
  return out;
}
/** Instance norm: every map of every frame is measured by its own mean and spread. */
export interface First {
  raw: Float32Array;
  mean: number;
  spread: number;
  out: Float32Array;
}
function firstMap(input: Float32Array, weight: Float32Array, bias: number, eps: number): First {
  const raw = convolve(input, weight, bias);
  let mean = 0;
  for (const v of raw) mean += v / raw.length;
  let vary = 0;
  for (const v of raw) vary += (v - mean) ** 2 / raw.length;
  const spread = Math.sqrt(vary + eps);
  return { raw, mean, spread, out: raw.map((v) => Math.max(0, (v - mean) / spread)) };
}

/* ------------------------------------------------ matching */

/** Average of every 2 by 2 cells; a last odd row or column is left out, as PyTorch does. */
export function halve(map: Float32Array, rows: number, cols: number): Float32Array {
  const h = rows >> 1;
  const w = cols >> 1;
  const out = new Float32Array(h * w);
  for (let r = 0; r < h; r++)
    for (let c = 0; c < w; c++) {
      const k = r * 2 * cols + c * 2;
      out[r * w + c] = (map[k] + map[k + 1] + map[k + cols] + map[k + cols + 1]) / 4;
    }
  return out;
}
export const levelSize = (level: number) => ({ rows: ROWS >> level, cols: COLS >> level });

/** A value between cells: the four around it, each with its share. Outside the map counts as 0. */
export function between(map: Float32Array, rows: number, cols: number, x: number, y: number) {
  const c = Math.floor(x);
  const r = Math.floor(y);
  const fx = x - c;
  const fy = y - r;
  const parts = [
    [r, c, (1 - fy) * (1 - fx)],
    [r, c + 1, (1 - fy) * fx],
    [r + 1, c, fy * (1 - fx)],
    [r + 1, c + 1, fy * fx],
  ].map(([row, col, share]) => {
    const inside = row >= 0 && col >= 0 && row < rows && col < cols;
    return { row, col, share, inside, value: inside ? map[row * cols + col] : 0 };
  });
  return { parts, value: parts.reduce((t, p) => t + p.share * p.value, 0) };
}

export interface Net {
  input: Float32Array[];
  /** [frame][map] */
  first: First[][];
  stages: Array<{ rows: number; cols: number; maps: Float32Array[][] }>;
  /** [frame][map]: the drawn maps of the last encoder layer. */
  features: Float32Array[][];
  /** The 128 numbers of one place in one frame. */
  describe: (frame: number, p: Place) => Float32Array;
  /** Scores of one place in frame 1 with every place in frame 2, at four sizes. */
  scores: (p: Place) => Float32Array[];
  /** Total motion guessed after `step` updates, in places of 8 pixels: all x, then all y. */
  guess: (step: number) => Float32Array;
  guessAt: (step: number, p: Place) => Vec;
  /** What one update added. */
  change: (step: number) => Float32Array;
  /** Gate, reset and new content of update `step` (from 1), and the memory after it (0 is the start). [map][place] */
  gate: (step: number) => Float32Array[];
  reset: (step: number) => Float32Array[];
  fresh: (step: number) => Float32Array[];
  memory: (step: number) => Float32Array[];
  /** What the context encoder says, before tanh (memory) and ReLU (context). */
  raw: { memory: Float32Array[]; context: Float32Array[] };
}

const cut = (a: Float32Array, n: number) => Array.from({ length: a.length / n }, (_, i) => a.subarray(i * n, i * n + n) as Float32Array);

export function buildNet(model: Pack<ModelMeta>, pair: Pack<PairMeta>): Net {
  const m = model.meta;
  const input = ['one', 'two'].map((f) => modelInput(pair.get(f).data));
  const weight = model.get('conv.weight').data;
  const bias = model.get('conv.bias').data;
  const first = input.map((x) => m.first.map((_, i) => firstMap(x, weight.subarray(i * 147, i * 147 + 147), bias[i], m.eps)));
  const stages = [0, 1, 2].map((s) => {
    const a = pair.get(`stage${s}`);
    const [, , rows, cols] = a.shape;
    const maps = cut(a.data, rows * cols);
    return { rows, cols, maps: [maps.slice(0, MAPS), maps.slice(MAPS)] };
  });
  const full = [pair.get('f1').data, pair.get('f2').data];
  const features = full.map((f) => m.feature.map((c) => f.subarray(c * PLACES, (c + 1) * PLACES) as Float32Array));
  const describe = (frame: number, p: Place) => Float32Array.from({ length: DEPTH }, (_, c) => full[frame][c * PLACES + p.row * COLS + p.col]);
  const scores = (p: Place) => {
    const a = describe(0, p);
    const map = new Float32Array(PLACES);
    for (let c = 0; c < DEPTH; c++) for (let i = 0; i < PLACES; i++) map[i] += a[c] * full[1][c * PLACES + i];
    const out: Float32Array[] = [map.map((v) => v / Math.sqrt(DEPTH))];
    for (let l = 1; l < LEVELS; l++) {
      const { rows, cols } = levelSize(l - 1);
      out.push(halve(out[l - 1], rows, cols));
    }
    return out;
  };
  const flows = [new Float32Array(2 * PLACES), ...cut(pair.get('flow').data, 2 * PLACES)];
  const guess = (step: number) => flows[step];
  const byStep = (name: string) => {
    const maps = cut(pair.get(name).data, PLACES);
    return (step: number) => maps.slice((step - 1) * MAPS, step * MAPS);
  };
  const [gate, reset, fresh] = ['z', 'r', 'q'].map(byStep);
  const raw = cut(pair.get('raw').data, PLACES);
  const memories: Float32Array[][] = [raw.slice(0, MAPS).map((a) => a.map(Math.tanh))];
  for (let s = 1; s <= m.usual; s++) {
    const [z, q] = [gate(s), fresh(s)];
    memories.push(memories[s - 1].map((h, i) => h.map((v, k) => (1 - z[i][k]) * v + z[i][k] * q[i][k])));
  }
  return {
    input,
    first,
    stages,
    features,
    describe,
    scores,
    guess,
    guessAt: (step, p) => [flows[step][p.row * COLS + p.col], flows[step][PLACES + p.row * COLS + p.col]],
    change: (step) => flows[step].map((v, i) => v - flows[step - 1][i]),
    gate,
    reset,
    fresh,
    memory: (step) => memories[step],
    raw: { memory: raw.slice(0, MAPS), context: raw.slice(MAPS) },
  };
}

/** Where one of the 49 looks of a level reads: the guess, made smaller, plus -3 … 3 cells. */
export const lookAt = (p: Place, guess: Vec, level: number, dx: number, dy: number): Vec => [(p.col + guess[0]) / 2 ** level + dx, (p.row + guess[1]) / 2 ** level + dy];
/** The 7 by 7 numbers read from one level, row by row. */
export function lookup(scores: Float32Array[], p: Place, guess: Vec, level: number): Float32Array {
  const { rows, cols } = levelSize(level);
  return Float32Array.from({ length: SIDE * SIDE }, (_, i) => {
    const [x, y] = lookAt(p, guess, level, (i % SIDE) - REACH, Math.floor(i / SIDE) - REACH);
    return between(scores[level], rows, cols, x, y).value;
  });
}

/* ------------------------------------------------ the result */

/** Motion of one pixel, from the four guesses around it. Eight times larger, since a place is 8 pixels wide. */
export function enlarge(flow: Float32Array, px: number, py: number) {
  const x = (px * (COLS - 1)) / (FW - 1);
  const y = (py * (ROWS - 1)) / (FH - 1);
  const u = between(flow.subarray(0, PLACES) as Float32Array, ROWS, COLS, x, y);
  const v = between(flow.subarray(PLACES) as Float32Array, ROWS, COLS, x, y);
  return { x, y, u, v, motion: [u.value * CELL, v.value * CELL] as Vec };
}
/** The true motion of a pixel: we moved it there ourselves. */
export function truth(pair: PairMeta, px: number, py: number): Vec {
  const d = pair.disc;
  const m = d && (px - d[0]) ** 2 + (py - d[1]) ** 2 <= d[2] ** 2 ? pair.inner! : pair.motion;
  return [m[0][0] * px + m[0][1] * py + m[0][2] - px, m[1][0] * px + m[1][1] * py + m[1][2] - py];
}
export const centre = (p: Place): Vec => [p.col * CELL + 3.5, p.row * CELL + 3.5];
export const length = ([x, y]: Vec) => Math.hypot(x, y);
export const apart = (a: Vec, b: Vec) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** The true motion at every place, in the same form as a guess. */
export function trueField(pair: PairMeta): Float32Array {
  const out = new Float32Array(2 * PLACES);
  for (let i = 0; i < PLACES; i++) {
    const [x, y] = truth(pair, ...centre({ row: Math.floor(i / COLS), col: i % COLS }));
    out[i] = x / CELL;
    out[PLACES + i] = y / CELL;
  }
  return out;
}
/** Distance between guess and truth at every place, in pixels. */
export function missed(guess: Float32Array, real: Float32Array): Float32Array {
  return Float32Array.from({ length: PLACES }, (_, i) => CELL * Math.hypot(guess[i] - real[i], guess[PLACES + i] - real[PLACES + i]));
}
export const longest = (field: Float32Array) => {
  let top = 0;
  const n = field.length / 2;
  for (let i = 0; i < n; i++) top = Math.max(top, Math.hypot(field[i], field[n + i]));
  return top || 1;
};
/** Direction as a colour, length as its strength. White is no motion. */
export function motionColor(x: number, y: number, top: number): [number, number, number] {
  const s = Math.min(1, Math.hypot(x, y) / top) * 0.92;
  const hue = ((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * 6;
  const f = (n: number) => {
    const k = (n + hue) % 6;
    return Math.round(255 * (1 - s * Math.max(0, Math.min(1, k, 4 - k))));
  };
  return [f(5), f(3), f(1)];
}
export const direction = ([x, y]: Vec) => {
  if (Math.hypot(x, y) < 0.5) return 'hardly moves';
  const names = ['right', 'down and right', 'down', 'down and left', 'left', 'up and left', 'up', 'up and right'];
  return names[(Math.round((Math.atan2(y, x) / Math.PI) * 4) + 8) % 8];
};
