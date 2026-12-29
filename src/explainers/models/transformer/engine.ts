import type { Pack } from '../../engine/pack.ts';
import { layerNorm, linear, softmax } from '../../engine/math.ts';

/** torch.nn.Transformer with its default settings (ReLU, rescaling after each part), evaluation mode. */
export interface Meta {
  d_model: number;
  nhead: number;
  num_encoder_layers: number;
  num_decoder_layers: number;
  dim_feedforward: number;
  /** Tokens the encoder knows. */
  src: string[];
  /** Tokens the decoder writes. The last, `edge`, is the start token when read and the end token when written. */
  tgt: string[];
  edge: number;
  maxSource: number;
  maxTarget: number;
  exact: number;
  right: number;
  tests: number;
  heldDates: number;
  seenDates: number;
  styles: number;
  params: number;
  refText: string;
  refAnswer: number[];
  answers: Record<string, number[]>;
  torch: string;
}
/** One attention. Rows look (queries), columns are looked at (keys). */
export interface Attention {
  rows: number;
  cols: number;
  /** heads × rows × head size, and heads × cols × head size for k and v. */
  q: Float32Array;
  k: Float32Array;
  v: Float32Array;
  /** heads × rows × cols: dot product ÷ √(head size), before the mask. */
  scores: Float32Array;
  /** heads × rows × cols: shares. Each row adds up to 1. */
  attn: Float32Array;
  /** rows × width: what the attention hands back, all heads joined and mixed. */
  out: Float32Array;
}
export interface Mlp {
  /** What the MLP receives. */
  input: Float32Array;
  /** Widened, then after ReLU, then back to the token width. */
  wide: Float32Array;
  act: Float32Array;
  narrow: Float32Array;
  /** Input plus narrow, rescaled: the block's output. */
  out: Float32Array;
}
export interface EncoderBlock {
  self: Attention;
  mlp: Mlp;
}
export interface DecoderBlock {
  self: Attention;
  cross: Attention;
  mlp: Mlp;
}
export interface Embedded {
  /** tokens × width: the learned list of each token, and with its position added. */
  own: Float32Array;
  sum: Float32Array;
}
export interface Encoded {
  ids: number[];
  embed: Embedded;
  blocks: EncoderBlock[];
  /** The encoder's result: what every cross-attention reads. */
  memory: Float32Array;
}
export interface Decoded {
  ids: number[];
  embed: Embedded;
  blocks: DecoderBlock[];
  /** The last block's output, rescaled: what the output layer reads. */
  final: Float32Array;
  /** tokens × vocabulary. Row i scores the token that comes after input i. */
  logits: Float32Array;
}

type Get = (name: string) => Float32Array;
const EPS = 1e-5;

/** Words, single digits and separators. Spaces are dropped; `unknown` lists what the model has no token for. */
export function tokenize(m: Meta, text: string): { ids: number[]; unknown: string[]; cut: boolean } {
  const parts = text.toLowerCase().match(/[a-z]+|[0-9]|[^a-z0-9\s]/g) ?? [];
  const known = parts.filter((t) => m.src.includes(t));
  return { ids: known.slice(0, m.maxSource).map((t) => m.src.indexOf(t)), unknown: [...new Set(parts.filter((t) => !m.src.includes(t)))], cut: known.length > m.maxSource };
}

/** The fixed wave that marks a position: sine in even places, cosine in odd ones. */
export const wave = (pos: number, i: number, D: number) => {
  const angle = pos / 10000 ** ((i - (i % 2)) / D);
  return i % 2 ? Math.cos(angle) : Math.sin(angle);
};

function embed(table: Float32Array, ids: number[], D: number): Embedded {
  const own = new Float32Array(ids.length * D);
  ids.forEach((id, t) => own.set(table.subarray(id * D, id * D + D), t * D));
  return { own, sum: own.map((v, i) => v + wave(Math.floor(i / D), i % D, D)) };
}

const add = (a: Float32Array, b: Float32Array) => a.map((v, i) => v + b[i]);
const norm = (g: Get, name: string, x: Float32Array, rows: number) => layerNorm(x, rows, g(`${name}.weight`), g(`${name}.bias`), EPS);

/** nn.MultiheadAttention: queries from `x`, keys and values from `from`. With `mask`, no row sees a later column. */
function attend(g: Get, name: string, H: number, x: Float32Array, from: Float32Array, rows: number, cols: number, mask: boolean): Attention {
  const D = x.length / rows;
  const hd = D / H;
  const W = g(`${name}.in_proj_weight`);
  const b = g(`${name}.in_proj_bias`);
  const [q, k, v] = [x, from, from].map((input, part) => {
    const n = input.length / D;
    const y = linear(input, n, W.subarray(part * D * D, (part + 1) * D * D), b.subarray(part * D, (part + 1) * D), D);
    const heads = new Float32Array(y.length);
    for (let h = 0; h < H; h++) for (let t = 0; t < n; t++) for (let i = 0; i < hd; i++) heads[(h * n + t) * hd + i] = y[t * D + h * hd + i];
    return heads;
  });
  const scores = new Float32Array(H * rows * cols);
  const attn = new Float32Array(H * rows * cols);
  const joined = new Float32Array(rows * D);
  for (let h = 0; h < H; h++)
    for (let r = 0; r < rows; r++) {
      const at = (h * rows + r) * cols;
      for (let c = 0; c < cols; c++) {
        let s = 0;
        for (let i = 0; i < hd; i++) s += q[(h * rows + r) * hd + i] * k[(h * cols + c) * hd + i];
        scores[at + c] = s / Math.sqrt(hd);
      }
      const seen = mask ? r + 1 : cols;
      attn.set(softmax(scores.subarray(at, at + seen)), at);
      for (let c = 0; c < seen; c++) for (let i = 0; i < hd; i++) joined[r * D + h * hd + i] += attn[at + c] * v[(h * cols + c) * hd + i];
    }
  return { rows, cols, q, k, v, scores, attn, out: linear(joined, rows, g(`${name}.out_proj.weight`), g(`${name}.out_proj.bias`), D) };
}

function mlp(g: Get, layer: string, normName: string, input: Float32Array, rows: number, wideDim: number): Mlp {
  const wide = linear(input, rows, g(`${layer}linear1.weight`), g(`${layer}linear1.bias`), wideDim);
  const act = wide.map((v) => Math.max(0, v));
  const narrow = linear(act, rows, g(`${layer}linear2.weight`), g(`${layer}linear2.bias`), input.length / rows);
  return { input, wide, act, narrow, out: norm(g, layer + normName, add(input, narrow), rows) };
}

export function encode(p: Pack<Meta>, ids: number[]): Encoded {
  const m = p.meta;
  const g: Get = (n) => p.get(n).data;
  const n = ids.length;
  const e = embed(g('src_emb.weight'), ids, m.d_model);
  let x = e.sum;
  const blocks: EncoderBlock[] = [];
  for (let i = 0; i < m.num_encoder_layers; i++) {
    const l = `net.encoder.layers.${i}.`;
    const self = attend(g, `${l}self_attn`, m.nhead, x, x, n, n, false);
    const mid = norm(g, `${l}norm1`, add(x, self.out), n);
    const ff = mlp(g, l, 'norm2', mid, n, m.dim_feedforward);
    blocks.push({ self, mlp: ff });
    x = ff.out;
  }
  return { ids, embed: e, blocks, memory: norm(g, 'net.encoder.norm', x, n) };
}

export function decode(p: Pack<Meta>, enc: Encoded, ids: number[]): Decoded {
  const m = p.meta;
  const g: Get = (n) => p.get(n).data;
  const n = ids.length;
  const e = embed(g('tgt_emb.weight'), ids, m.d_model);
  let y = e.sum;
  const blocks: DecoderBlock[] = [];
  for (let i = 0; i < m.num_decoder_layers; i++) {
    const l = `net.decoder.layers.${i}.`;
    const self = attend(g, `${l}self_attn`, m.nhead, y, y, n, n, true);
    const asked = norm(g, `${l}norm1`, add(y, self.out), n);
    const cross = attend(g, `${l}multihead_attn`, m.nhead, asked, enc.memory, n, enc.ids.length, false);
    const mid = norm(g, `${l}norm2`, add(asked, cross.out), n);
    const ff = mlp(g, l, 'norm3', mid, n, m.dim_feedforward);
    blocks.push({ self, cross, mlp: ff });
    y = ff.out;
  }
  const final = norm(g, 'net.decoder.norm', y, n);
  return { ids, embed: e, blocks, final, logits: linear(final, n, g('out.weight'), g('out.bias'), m.tgt.length) };
}

export const lastRow = (m: Meta, d: Decoded) => d.logits.slice((d.ids.length - 1) * m.tgt.length);

/** Writes on from `prefix` (tokens already written) until the end token or the longest answer. */
export function write(p: Pack<Meta>, enc: Encoded, prefix: number[], pick: (logits: Float32Array) => number): number[] {
  const m = p.meta;
  const out = [...prefix];
  while (out.length < m.maxTarget && out[out.length - 1] !== m.edge) out.push(pick(lastRow(m, decode(p, enc, [m.edge, ...out]))));
  return out;
}
export const best = (logits: Float32Array) => logits.indexOf(Math.max(...logits));
/** Draws a token by its chance. */
export const draw = (temperature: number) => (logits: Float32Array) => {
  const p = softmax(logits, temperature);
  let r = Math.random();
  let i = 0;
  while (i < p.length - 1 && (r -= p[i]) > 0) i++;
  return i;
};
