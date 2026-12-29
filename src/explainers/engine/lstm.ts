import type { Pack } from './pack.ts';
import { linear, sigmoid } from './math.ts';

export interface LstmMeta {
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
}
export interface LstmStep {
  char: string;
  /** Each has `hidden` values. Gates are 0 to 1, candidate is -1 to 1. */
  input: Float32Array;
  forget: Float32Array;
  candidate: Float32Array;
  output: Float32Array;
  /** Memory before and after this letter. */
  cPrev: Float32Array;
  c: Float32Array;
  /** What the cell shows the outside, before and after this letter. */
  hPrev: Float32Array;
  h: Float32Array;
  /** One score per character for the next letter, before softmax. */
  logits: Float32Array;
}

/** Lower-cases and drops characters the model has never seen. */
export function cleanText(meta: LstmMeta, text: string): string {
  return [...text.toLowerCase()].filter((c) => c !== '\n' && meta.chars.includes(c)).join('');
}

/** One letter through nn.Embedding, nn.LSTM (one layer) and nn.Linear. */
export function lstmStep(p: Pack<LstmMeta>, char: string, prev?: Pick<LstmStep, 'h' | 'c'>): LstmStep {
  const { embed: E, hidden: H, chars } = p.meta;
  const g = (n: string) => p.get(n).data;
  const id = chars.indexOf(char);
  if (id < 0) throw new Error(`Unknown character ${JSON.stringify(char)}`);
  const x = g('embed.weight').slice(id * E, id * E + E);
  const hPrev = prev?.h ?? new Float32Array(H);
  const cPrev = prev?.c ?? new Float32Array(H);
  const a = linear(x, 1, g('lstm.weight_ih_l0'), g('lstm.bias_ih_l0'), 4 * H);
  const b = linear(hPrev, 1, g('lstm.weight_hh_l0'), g('lstm.bias_hh_l0'), 4 * H);
  const z = a.map((v, i) => v + b[i]); // PyTorch's order: input, forget, candidate, output
  const input = z.slice(0, H).map(sigmoid);
  const forget = z.slice(H, 2 * H).map(sigmoid);
  const candidate = z.slice(2 * H, 3 * H).map(Math.tanh);
  const output = z.slice(3 * H).map(sigmoid);
  const c = cPrev.map((v, i) => forget[i] * v + input[i] * candidate[i]);
  const h = c.map((v, i) => output[i] * Math.tanh(v));
  const logits = linear(h, 1, g('head.weight'), g('head.bias'), chars.length);
  return { char, input, forget, candidate, output, cPrev, c, hPrev, h, logits };
}

/** The start mark, then every letter of `text`. Step 0 is the start mark. */
export function runLstm(p: Pack<LstmMeta>, text: string): LstmStep[] {
  const steps: LstmStep[] = [];
  for (const ch of `\n${cleanText(p.meta, text)}`) steps.push(lstmStep(p, ch, steps.at(-1)));
  return steps;
}
