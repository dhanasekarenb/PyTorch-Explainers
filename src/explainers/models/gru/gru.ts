import type { Pack } from '../../engine/pack.ts';
import { linear, sigmoid } from '../../engine/math.ts';

export interface Grade {
  valLoss: number;
  top1: number;
  top3: number;
}
export interface GruMeta extends Grade {
  /** Every character the model knows; a character's position is its number. Position 0 is a line break: the start. */
  chars: string;
  embed: number;
  hidden: number;
  /** The same held-out test with one gate held, measured by PyTorch. Keys: update0, update1, reset0, reset1. */
  held: Record<HoldId, Grade>;
  trainChars: number;
  valChars: number;
  refText: string;
  params: number;
  torch: string;
}
export type HoldId = 'update0' | 'update1' | 'reset0' | 'reset1';
/** Gates kept at one value for every letter. */
export interface Hold {
  update?: 0 | 1;
  reset?: 0 | 1;
}

/** Each has `hidden` values. */
export interface GruStep {
  char: string;
  /** Gates, 0 to 1. In PyTorch a high update gate KEEPS the old memory. */
  reset: Float32Array;
  update: Float32Array;
  /** The old memory times its weights, plus the bias. The reset gate multiplies this, not the memory itself. */
  mixed: Float32Array;
  /** The letter's share of the new idea, before the reset part is added. */
  fromLetter: Float32Array;
  /** -1 to 1. */
  idea: Float32Array;
  /** Memory before and after this letter. It is also the output. */
  hPrev: Float32Array;
  h: Float32Array;
  /** One score per character for the next letter, before softmax. */
  logits: Float32Array;
}

/** Lower-cases and drops characters the model has never seen. */
export function cleanText(meta: GruMeta, text: string): string {
  return [...text.toLowerCase()].filter((c) => c !== '\n' && meta.chars.includes(c)).join('');
}

/** One letter through nn.Embedding, nn.GRU (one layer) and nn.Linear. */
export function gruStep(p: Pack<GruMeta>, char: string, prev?: Pick<GruStep, 'h'>, hold: Hold = {}): GruStep {
  const { embed: E, hidden: H, chars } = p.meta;
  const g = (n: string) => p.get(n).data;
  const id = chars.indexOf(char);
  if (id < 0) throw new Error(`Unknown character ${JSON.stringify(char)}`);
  const x = g('embed.weight').slice(id * E, id * E + E);
  const hPrev = prev?.h ?? new Float32Array(H);
  const a = linear(x, 1, g('gru.weight_ih_l0'), g('gru.bias_ih_l0'), 3 * H); // PyTorch's order: reset, update, new
  const b = linear(hPrev, 1, g('gru.weight_hh_l0'), g('gru.bias_hh_l0'), 3 * H);
  const gate = (from: number, held?: 0 | 1) => a.slice(from, from + H).map((v, i) => held ?? sigmoid(v + b[from + i]));
  const reset = gate(0, hold.reset);
  const update = gate(H, hold.update);
  const fromLetter = a.slice(2 * H);
  const mixed = b.slice(2 * H);
  const idea = fromLetter.map((v, i) => Math.tanh(v + reset[i] * mixed[i]));
  const h = hPrev.map((v, i) => (1 - update[i]) * idea[i] + update[i] * v);
  const logits = linear(h, 1, g('head.weight'), g('head.bias'), chars.length);
  return { char, reset, update, mixed, fromLetter, idea, hPrev, h, logits };
}

/** The start mark, then every letter of `text`. Step 0 is the start mark. */
export function runGru(p: Pack<GruMeta>, text: string, hold?: Hold): GruStep[] {
  const steps: GruStep[] = [];
  for (const ch of `\n${cleanText(p.meta, text)}`) steps.push(gruStep(p, ch, steps.at(-1), hold));
  return steps;
}

/** How often the first guess was the letter that really came next, inside this text. */
export function countRight(meta: GruMeta, steps: GruStep[]): { right: number; of: number } {
  let right = 0;
  for (let i = 0; i + 1 < steps.length; i++) {
    const s = steps[i].logits;
    if (meta.chars[s.indexOf(Math.max(...s))] === steps[i + 1].char) right++;
  }
  return { right, of: steps.length - 1 };
}

export interface Pull {
  cell: number;
  memory: number;
  weight: number;
  part: number;
}
/** How one number is made from this cell's row of weights. `slot`: 0 reset, 1 update, 2 new idea. */
export function sumFor(p: Pack<GruMeta>, s: GruStep, slot: 0 | 1 | 2, k: number): { letter: number; memory: number; bias: number; pulls: Pull[] } {
  const { embed: E, hidden: H, chars } = p.meta;
  const g = (n: string) => p.get(n).data;
  const row = slot * H + k;
  const c = chars.indexOf(s.char);
  const letter = linear(g('embed.weight').slice(c * E, c * E + E), 1, g('gru.weight_ih_l0').subarray(row * E, row * E + E), g('gru.bias_ih_l0').subarray(row, row + 1), 1)[0];
  const w = g('gru.weight_hh_l0').subarray(row * H, row * H + H);
  const bias = g('gru.bias_hh_l0')[row];
  const pulls = Array.from(s.hPrev, (memory, cell) => ({ cell, memory, weight: w[cell], part: memory * w[cell] }));
  return { letter, memory: pulls.reduce((t, q) => t + q.part, bias), bias, pulls: pulls.sort((x, y) => Math.abs(y.part) - Math.abs(x.part)) };
}
