import type { Pack } from '../../engine/pack.ts';
import { linear, softmax } from '../../engine/math.ts';

export interface RnnMeta {
  /** Every character the model knows; a character's position is its number. Position 0 is a line break: the start. */
  chars: string;
  embed: number;
  hidden: number;
  valLoss: number;
  top1: number;
  top3: number;
  trainChars: number;
  valChars: number;
  refText: string;
  params: number;
  torch: string;
  /** How many places in unseen text the distance test used. */
  farPlaces: number;
  /** Share of training steps whose gradient was cut, and the largest gradient seen. */
  clipped: number;
  largestGrad: number;
  /** The finished LSTM explainer's model, for comparison. */
  lstm: { top1: number; top3: number; params: number };
}

export interface RnnStep {
  char: string;
  /** The letter's own learned numbers. */
  x: Float32Array;
  hPrev: Float32Array;
  /** Letter × weights, and last memory × weights, without bias. */
  fromLetter: Float32Array;
  fromMemory: Float32Array;
  /** The two parts plus the bias, before tanh. */
  score: Float32Array;
  h: Float32Array;
  /** One score per character for the next letter, before softmax. */
  logits: Float32Array;
}

/** Lower-cases and drops characters the model has never seen. */
export const cleanText = (meta: RnnMeta, text: string) => [...text.toLowerCase()].filter((c) => c !== '\n' && meta.chars.includes(c)).join('');

export interface Weights {
  embed: Float32Array;
  wx: Float32Array;
  wh: Float32Array;
  bias: Float32Array;
  headW: Float32Array;
  headB: Float32Array;
}
const known = new WeakMap<object, Weights>();
/** PyTorch keeps two biases per cell and always adds both, so here they are one. */
export function weights(p: Pack<RnnMeta>): Weights {
  let w = known.get(p);
  if (!w) {
    const g = (n: string) => p.get(n).data;
    const b2 = g('rnn.bias_hh_l0');
    w = {
      embed: g('embed.weight'),
      wx: g('rnn.weight_ih_l0'),
      wh: g('rnn.weight_hh_l0'),
      bias: g('rnn.bias_ih_l0').map((v, i) => v + b2[i]),
      headW: g('head.weight'),
      headB: g('head.bias'),
    };
    known.set(p, w);
  }
  return w;
}

/** One letter through nn.Embedding, nn.RNN (one layer, tanh) and nn.Linear. */
export function rnnStep(p: Pack<RnnMeta>, char: string, prev?: Float32Array): RnnStep {
  const { embed: E, hidden: H, chars } = p.meta;
  const w = weights(p);
  const id = chars.indexOf(char);
  if (id < 0) throw new Error(`Unknown character ${JSON.stringify(char)}`);
  const x = w.embed.slice(id * E, id * E + E);
  const hPrev = prev ?? new Float32Array(H);
  const fromLetter = linear(x, 1, w.wx, null, H);
  const fromMemory = linear(hPrev, 1, w.wh, null, H);
  const score = fromLetter.map((v, i) => v + fromMemory[i] + w.bias[i]);
  const h = score.map(Math.tanh);
  return { char, x, hPrev, fromLetter, fromMemory, score, h, logits: linear(h, 1, w.headW, w.headB, chars.length) };
}

/** The start mark, then every letter of `text`. Step 0 is the start mark. */
export function runRnn(p: Pack<RnnMeta>, text: string): RnnStep[] {
  const steps: RnnStep[] = [];
  for (const ch of `\n${cleanText(p.meta, text)}`) steps.push(rnnStep(p, ch, steps.at(-1)?.h));
  return steps;
}

/** Share of the chance that sits on other letters: 0 is the same guess, 1 is a completely different one. */
export const moved = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / 2;
};

/* ------------------------------------------------ the effect of one earlier letter: change it and measure */

export interface Swaps {
  /** By position in the text (0 is the start mark, never swapped): how far this step's guess moves when that letter is
   *  another one, averaged over every other character. */
  guess: Float64Array;
  /** The same for the memory: the usual (root mean square) change of one memory cell. */
  memory: Float64Array;
  /** The memory now, had letter `i` been character number `c`: states[i][c]. */
  states: Float32Array[][];
}
/** The next memory, given the letter's part and the bias already added up. */
function carry(h: Float32Array, wh: Float32Array, ready: Float32Array): Float32Array {
  const H = h.length;
  const next = new Float32Array(H);
  for (let k = 0; k < H; k++) {
    // Four sums side by side (H is 64) run faster than one.
    let a = 0;
    let b = 0;
    let c = 0;
    let d = 0;
    for (let j = 0, m = k * H; j < H; j += 4, m += 4) {
      a += h[j] * wh[m];
      b += h[j + 1] * wh[m + 1];
      c += h[j + 2] * wh[m + 2];
      d += h[j + 3] * wh[m + 3];
    }
    next[k] = Math.tanh(ready[k] + a + b + c + d);
  }
  return next;
}
const memories = new WeakMap<object, Map<string, Float32Array[][]>>();
/** Kept per text, because typing one more letter needs only one more step from every kept memory. */
function swapped(p: Pack<RnnMeta>, steps: RnnStep[], at: number): Float32Array[][] {
  let cache = memories.get(p);
  if (!cache) memories.set(p, (cache = new Map()));
  const key = steps.slice(0, at + 1).map((s) => s.char).join('');
  const hit = cache.get(key);
  if (hit) return hit;
  const { chars } = p.meta;
  const { wh, bias } = weights(p);
  const cur = steps[at];
  const out: Float32Array[][] = [[]];
  if (at > 0) {
    // The letter's part is the same for every kept memory, so only the memory's part is worked out again.
    const ready = cur.fromLetter.map((v, k) => v + bias[k]);
    const before = swapped(p, steps, at - 1);
    for (let i = 1; i < at; i++) out[i] = before[i].map((h) => carry(h, wh, ready));
    out[at] = Array.from(chars, (c) => (c === cur.char ? cur.h : rnnStep(p, c, cur.hPrev).h));
  }
  if (cache.size > 300) cache.clear();
  cache.set(key, out);
  return out;
}

/** Reads the text again once for every other character at every position. */
export function swaps(p: Pack<RnnMeta>, steps: RnnStep[], at: number): Swaps {
  const V = p.meta.chars.length;
  const { headW, headB } = weights(p);
  const cur = steps[at];
  const states = swapped(p, steps, at);
  const base = softmax(cur.logits);
  const guess = new Float64Array(at + 1);
  const memory = new Float64Array(at + 1);
  for (let i = 1; i <= at; i++) {
    const own = p.meta.chars.indexOf(steps[i].char);
    states[i].forEach((h, c) => {
      if (c === own) return;
      guess[i] += moved(softmax(linear(h, 1, headW, headB, V)), base) / (V - 1);
      let sq = 0;
      for (let k = 0; k < h.length; k++) sq += (h[k] - cur.h[k]) ** 2;
      memory[i] += Math.sqrt(sq / h.length) / (V - 1);
    });
  }
  return { guess, memory, states };
}

/* ------------------------------------------------ the same question as a slope: what training uses */

/** d(memory after step `to`) / d(memory after step `from`), H × H: each step in between multiplies by (1 − h²) · W. */
export function slope(p: Pack<RnnMeta>, steps: RnnStep[], from: number, to: number): Float64Array {
  const H = p.meta.hidden;
  let J: Float64Array = new Float64Array(H * H);
  for (let i = 0; i < H; i++) J[i * H + i] = 1;
  for (let s = to; s > from; s--) J = stepBack(p, J, steps[s].h);
  return J;
}
function stepBack(p: Pack<RnnMeta>, J: Float64Array, h: Float32Array): Float64Array {
  const H = h.length;
  const { wh } = weights(p);
  const next = new Float64Array(H * H);
  for (let r = 0; r < H; r++)
    for (let m = 0; m < H; m++) {
      const v = J[r * H + m] * (1 - h[m] * h[m]);
      for (let c = 0; c < H; c++) next[r * H + c] += v * wh[m * H + c];
    }
  return next;
}
/** For every earlier step: how many times bigger a tiny random push to the memory there is when it arrives at `to`. */
export function pushes(p: Pack<RnnMeta>, steps: RnnStep[], to: number): Float64Array {
  const H = p.meta.hidden;
  const out = new Float64Array(to + 1);
  let J = slope(p, steps, to, to);
  for (let i = to; i >= 0; i--) {
    out[i] = Math.sqrt(J.reduce((s, v) => s + v * v, 0) / H);
    if (i > 0) J = stepBack(p, J, steps[i].h);
  }
  return out;
}
