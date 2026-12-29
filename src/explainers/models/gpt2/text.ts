import type { Pack } from '../../engine/pack.ts';

/** Shared by the text models: attention rebuilt from saved queries and keys, and chances from saved scores. */

export interface Head {
  rows: number;
  cols: number;
  /** Numbers in one query or key. */
  dim: number;
  q: Float32Array;
  k: Float32Array;
  /** rows × cols: dot product ÷ √dim, plus `bias` where a model adds one. Before the mask. */
  scores: Float32Array;
  /** rows × cols. Each row adds up to 1. */
  share: Float32Array;
  bias?: Float32Array;
  /** What the dot product is divided by. */
  root: number;
}

/** One head's attention. With `masked`, no row sees a later column. */
export function attend(q: Float32Array, k: Float32Array, dim: number, masked: boolean, bias?: Float32Array, root = Math.sqrt(dim)): Head {
  const rows = q.length / dim;
  const cols = k.length / dim;
  const scores = new Float32Array(rows * cols);
  const share = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const seen = masked ? r + 1 : cols;
    let top = -Infinity;
    for (let c = 0; c < cols; c++) {
      let s = 0;
      for (let i = 0; i < dim; i++) s += q[r * dim + i] * k[c * dim + i];
      s = s / root + (bias ? bias[r * cols + c] : 0);
      scores[r * cols + c] = s;
      if (c < seen) top = Math.max(top, s);
    }
    let sum = 0;
    for (let c = 0; c < seen; c++) sum += share[r * cols + c] = Math.exp(scores[r * cols + c] - top);
    for (let c = 0; c < seen; c++) share[r * cols + c] /= sum;
  }
  return { rows, cols, dim, q, k, scores, share, bias, root };
}

/** The first `rows` rows and `cols` columns of a matrix that is `stride` wide. */
export function crop(a: Float32Array, stride: number, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) out.set(a.subarray(r * stride, r * stride + cols), r * cols);
  return out;
}

/** Picks rows of a [heads, rows, dim] block for one head. */
export function rowsOf(a: Float32Array, total: number, dim: number, head: number, rows: number[]): Float32Array {
  const out = new Float32Array(rows.length * dim);
  rows.forEach((r, i) => out.set(a.subarray((head * total + r) * dim, (head * total + r + 1) * dim), i * dim));
  return out;
}

/** The scores of a whole vocabulary: the best pieces one by one, the rest counted in equal steps of score. */
export interface Scores {
  names: string[];
  top: Float32Array;
  bins: Float32Array;
  lo: number;
  hi: number;
}

/**
 * Softmax over the whole vocabulary at any temperature, or over the best `k` only. A counted piece is taken at the middle of its
 * step, which is a few hundredths of a point wide at most, so the chances stay equal to PyTorch's to the digits shown.
 */
export function chances(s: Scores, temperature: number, k = Infinity): { p: Float32Array; rest: number; total: number } {
  const best = s.top[0];
  const e = Float32Array.from(s.top, (v, i) => (i < k ? Math.exp((v - best) / temperature) : 0));
  let rest = 0;
  if (k > s.top.length) {
    const w = (s.hi - s.lo) / s.bins.length;
    for (let i = 0; i < s.bins.length; i++) rest += s.bins[i] * Math.exp((s.lo + (i + 0.5) * w - best) / temperature);
  }
  const total = e.reduce((a, b) => a + b, rest);
  return { p: e.map((v) => v / total), rest: rest / total, total };
}

/** How a piece is written on the page. The space in front of a word belongs to the piece, but is left out here. */
export const plain = (s: string) => (s.trim() === '' ? s.replace(/\n/g, '↵').replace(/ /g, '␣') || '∅' : s.trim());
/** Names for a list. Two pieces that differ only in their space show it. */
export const listed = (names: string[]) => names.map((n) => (names.filter((o) => plain(o) === plain(n)).length > 1 ? exact(n) : plain(n)));
/** The same with its space shown. */
export const exact = (s: string) => s.replace(/\n/g, '↵').replace(/ /g, '␣');
export const quote = (s: string) => `“${plain(s)}”`;

/* ------------------------------------------------------------ GPT-2 */

export interface Meta {
  sentences: Array<{ text: string }>;
  layers: number;
  heads: number;
  width: number;
  headSize: number;
  wide: number;
  vocab: number;
  context: number;
  params: number;
  layerParams: number;
  tableParams: number;
  posParams: number;
  torch: string;
}
export interface Step {
  /** Row of the token that is read. */
  row: number;
  path: number;
  len: number;
  /** The best pieces, best first. */
  names: string[];
  lo: number;
  hi: number;
  /** PyTorch's chances of the best three, by temperature. */
  soft: Record<string, number[]>;
  /** After each block: best guess, its chance, and the chance of the final winner. */
  lens: Array<[string, number, number]>;
}
export interface Sentence {
  text: string;
  prompt: number;
  new: number;
  paths: number;
  ids: number[];
  names: string[];
  steps: Step[];
  /** The best piece and its chance with one head off. */
  best: Array<[string, number]>;
}
/** The saved rows of one way to go on: the prompt, then that path's own pieces. */
export const pathRows = (m: Sentence, path: number) => Array.from({ length: m.prompt + m.new }, (_, t) => (t < m.prompt ? t : m.prompt + path * m.new + t - m.prompt));
/** The step that chose piece `len`. The first one is the same for every path. */
export const stepAt = (m: Sentence, path: number, len: number) => m.steps.findIndex((s) => s.len === len && (len === m.prompt || s.path === path));
export function heads(p: Pack<Sentence>, m: Pick<Meta, 'layers' | 'heads' | 'headSize'>, path: number): Head[][] {
  const rows = pathRows(p.meta, path);
  const N = p.meta.names.length;
  return Array.from({ length: m.layers }, (_, b) => {
    const [q, k] = [p.get(`q${b}`).data, p.get(`k${b}`).data];
    return Array.from({ length: m.heads }, (_, h) => attend(rowsOf(q, N, m.headSize, h, rows), rowsOf(k, N, m.headSize, h, rows), m.headSize, true));
  });
}
export function scoresAt(p: Pack<Sentence>, step: number): Scores {
  const s = p.meta.steps[step];
  const n = s.names.length;
  const w = p.get('bins').shape[1];
  return { names: s.names, top: p.get('scores').data.slice(step * n, step * n + n), bins: p.get('bins').data.slice(step * w, step * w + w), lo: s.lo, hi: s.hi };
}
/** The learned list of a candidate piece: `at` counts the saved lists. */
export function pieceList(p: Pack<unknown>, at: number): Float32Array {
  const scale = p.get('listScale').data;
  const D = scale.length;
  return p.get('lists').data.slice(at * D, (at + 1) * D).map((v, i) => v * scale[i]);
}
