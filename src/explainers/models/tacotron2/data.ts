import type { Pack } from '../../engine/pack.ts';

export type RunId = 'normal' | 'again' | 'lost';
export interface Sentence {
  id: string;
  text: string;
  letters: string[];
  runs: Array<{ id: RunId; seed: number; frames: number; total: number; stopped: boolean }>;
}
export interface ModelMeta {
  sentences: Sentence[];
  pick: { layers: number[][]; codes: number[]; ah: number[]; dh: number[] };
  bands: number[];
  /** Per letter layer and drawn channel: bias, and the two numbers of batch norm. */
  conv: number[][][];
  post: Array<{ rows: number[]; consts: number[][] }>;
  gateBias: number;
  symbols: string[];
  params: Record<'letters' | 'encoder' | 'decoder' | 'postnet', number>;
  rate: number;
  hop: number;
  limit: number;
}

export const BANDS = 80;
export const TESTS = 128;
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const total = (a: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i];
  return s;
};

export interface ConvLayer {
  rows: number;
  len: number;
  /** What each of the five places under the filter adds: rows × len × 5. */
  parts: Float32Array;
  consts: number[][];
  act: 'relu' | 'tanh' | 'none';
  /** rows × len */
  out: Float32Array;
}
/** One output number: the five parts, the bias, batch norm, then the bend. */
export function convSum(l: Omit<ConvLayer, 'out'>, row: number, at: number) {
  const o = (row * l.len + at) * 5;
  const parts = Array.from(l.parts.subarray(o, o + 5));
  const [bias, slope, shift] = l.consts[row];
  const sum = total(parts) + bias;
  const normed = sum * slope + shift;
  return { parts, bias, slope, shift, sum, normed, value: l.act === 'relu' ? Math.max(0, normed) : l.act === 'tanh' ? Math.tanh(normed) : normed };
}
function convLayer(parts: { data: Float32Array; shape: number[] }, consts: number[][], act: ConvLayer['act']): ConvLayer {
  const l = { rows: parts.shape[0], len: parts.shape[1], parts: parts.data, consts, act };
  const out = new Float32Array(l.rows * l.len);
  for (let r = 0; r < l.rows; r++) for (let i = 0; i < l.len; i++) out[r * l.len + i] = convSum(l, r, i).value;
  return { ...l, out };
}
/** rows × cols turned into cols × rows. */
export function turned(a: ArrayLike<number>, rows: number, cols: number) {
  const out = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[c * rows + r] = a[r * cols + c];
  return out;
}

/** The loudness that WaveRNN gets: 0 is silent, 1 is loudest. The model's own numbers are natural logarithms. */
export const loud = (m: number) => Math.max(0, Math.min(1, (20 * Math.log10(Math.max(Math.exp(m), 1e-5)) + 100) / 100));

export function buildRun(model: Pack<ModelMeta>, pack: Pack<{ frames: number; total: number }>, lost: boolean) {
  const m = model.meta;
  const get = (n: string) => pack.get(n).data;
  const [T, L] = pack.get('alpha').shape;
  const alpha = get('alpha');
  const enc = [0, 1, 2].map((i) => convLayer(pack.get(`enc.conv${i}`), m.conv[i], 'relu'));
  const post = m.post.map((p, i) => convLayer(pack.get(`post${i}`), p.consts, i === 4 ? 'none' : 'tanh'));
  const mdec = get('mdec');
  const mctx = get('mctx');
  const bias = model.get('mel.bias').data;
  const draft = Float32Array.from(mdec, (v, i) => v + mctx[i] + bias[i % BANDS]);
  const change = get('change');
  const final = draft.map((v, i) => v + change[i]);
  const gate = get('gate');
  const stop = Float32Array.from({ length: T }, (_, t) => sigmoid(gate[t * 2] + gate[t * 2 + 1] + m.gateBias));
  const coin = pack.get('coin').data;
  /** For each letter, how much attention it had before frame t. */
  const cum = new Float32Array((T + 1) * L);
  for (let t = 0; t < T; t++) for (let j = 0; j < L; j++) cum[(t + 1) * L + j] = cum[t * L + j] + alpha[t * L + j];
  const top = Array.from({ length: T }, (_, t) => {
    let b = 0;
    for (let j = 1; j < L; j++) if (alpha[t * L + j] > alpha[t * L + b]) b = j;
    return b;
  });
  const codes = get('codes');
  const picks = m.pick.codes;
  const context = (t: number, channel: number) => {
    let s = 0;
    for (let j = 0; j < L; j++) s += alpha[t * L + j] * codes[j * 512 + channel];
    return s;
  };
  return {
    T,
    L,
    lost,
    alpha,
    cum,
    top,
    enc,
    post,
    codes,
    memory: get('memory'),
    emb: get('enc.emb'),
    shownCodes: Float32Array.from({ length: L * 10 }, (_, i) => codes[Math.floor(i / 10) * 512 + picks[i % 10]]),
    contexts: Float32Array.from({ length: T * 10 }, (_, i) => context(Math.floor(i / 10), picks[i % 10])),
    query: get('query'),
    pre: get('pre'),
    /** Whether the coin let this helper number through. */
    heads: (t: number, i: number) => ((coin[t * 32 + (i >> 3)] >> (7 - (i & 7))) & 1) === 1,
    cells: { ah: { parts: get('acell'), c: get('ac'), bias: model.get('abias').data }, dh: { parts: get('dcell'), c: get('dc'), bias: model.get('dbias').data } },
    mdec,
    mctx,
    bias,
    draft,
    change,
    final,
    gate,
    stop,
  };
}
export type Run = ReturnType<typeof buildRun>;

export type Memory = 'ah' | 'dh';
/** One unit of an LSTM at one frame. Gates come in PyTorch's order: input, forget, new idea, output. */
export function cellSum(run: Run, which: Memory, t: number, u: number) {
  const { parts, c, bias } = run.cells[which];
  const gates = [0, 1, 2, 3].map((g) => {
    const o = ((t * 10 + u) * 4 + g) * 3;
    const p = [parts[o], parts[o + 1], parts[o + 2], bias[u * 4 + g]];
    return { parts: p, sum: total(p) };
  });
  const [input, forget, , output] = gates.map((g) => sigmoid(g.sum));
  const idea = Math.tanh(gates[2].sum);
  const before = t ? c[(t - 1) * 10 + u] : 0;
  const after = forget * before + input * idea;
  return { gates, input, forget, idea, output, before, after, saved: c[t * 10 + u], out: output * Math.tanh(after) };
}

/** The attention's score for every letter at frame t, from the question, the letter and where it looked before. */
export function scores(model: Pack<ModelMeta>, run: Run, t: number) {
  const { L } = run;
  const w = model.get('loc.conv').data;
  const d = model.get('loc.dense').data;
  const v = model.get('v').data;
  const last = (j: number) => (t && j >= 0 && j < L ? run.alpha[(t - 1) * L + j] : 0);
  const seen = (j: number) => (!run.lost && j >= 0 && j < L ? run.cum[t * L + j] : 0);
  return Array.from({ length: L }, (_, j) => {
    const f = new Float64Array(32);
    for (let k = 0; k < 32; k++) for (let i = 0; i < 31; i++) f[k] += w[k * 62 + i] * last(j + i - 15) + w[k * 62 + 31 + i] * seen(j + i - 15);
    const place = new Float64Array(TESTS);
    const each = new Float64Array(TESTS);
    for (let a = 0; a < TESTS; a++) {
      for (let k = 0; k < 32; k++) place[a] += d[a * 32 + k] * f[k];
      each[a] = v[a] * Math.tanh(run.query[t * TESTS + a] + run.memory[j * TESTS + a] + place[a]);
    }
    return { place, each, score: total(each) };
  });
}
export const testWeight = (model: Pack<ModelMeta>, a: number) => model.get('v').data[a];

/** Which letter was read when, as stretches of frames. */
export function reading(run: Run) {
  const out: Array<{ letter: number; from: number; to: number }> = [];
  run.top.forEach((j, t) => {
    const last = out.at(-1);
    if (last && last.letter === j) last.to = t + 1;
    else out.push({ letter: j, from: t, to: t + 1 });
  });
  return out;
}
