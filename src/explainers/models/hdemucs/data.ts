import type { Pack } from '../../engine/pack.ts';

export type RunId = 'normal' | 'nowave' | 'nospec';
export interface RunInfo {
  id: RunId;
  /** How much each part is like the normal answer, in decibels (SI-SDR). Null for the normal run. */
  like: Array<number | null>;
  /** The share of each part's energy that the wave branch made. */
  share: number[];
  loud: number[];
  sum: number;
}
/** torchaudio's layers. Small f and w go down, big F and W come up. f and F are the spectrogram branch. */
export type Down = 'f0' | 'f1' | 'f2' | 'f3' | 'f4' | 'f5' | 'w0' | 'w1' | 'w2' | 'w3';
export type Up = 'F5' | 'F4' | 'F3' | 'F2' | 'F1' | 'W3' | 'W2' | 'W1';
export interface ModelMeta {
  stems: string[];
  runs: RunInfo[];
  rate: number;
  hop: number;
  frames: number;
  /** Samples per second of the sounds on the page. */
  play: number;
  start: number;
  edges: number[];
  bins: number[];
  map: [number, number];
  bias: Record<string, number>;
  pick: Record<string, number[]>;
  /** The channel and pitch row that each layer's sums are about. */
  row: Record<string, [number, number]>;
  emb: number;
  shapes: Record<string, number[]>;
  heads: number;
  params: Record<'spec' | 'wave' | 'shared', number>;
}
export const DRAWN = 10;
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
export const isWave = (name: string) => name.toLowerCase() === 'w' + name.slice(1);

export function buildRun(model: Pack<ModelMeta>, pack: Pack<unknown>, id: RunId) {
  const m = model.meta;
  const T = m.frames;
  const get = (n: string) => pack.get(n).data;
  /** Half of the numbers decide how much of the other half passes (GLU). */
  const gate = (name: string, t: number) => {
    const g = get(`${name}.glu`);
    const open = sigmoid(g[T + t]);
    return { value: g[t], score: g[T + t], open, out: g[t] * open };
  };
  /** The convolution at the start of a layer on the way down. */
  const conv = (name: string, t: number) => {
    const { data, shape } = pack.get(`${name}.taps`);
    const parts = Array.from({ length: shape[0] }, (_, k) => data[k * T + t]);
    const bias = m.bias[name];
    return { parts, bias, value: parts.reduce((s, v) => s + v, bias) };
  };
  /** What comes up from below plus what was saved on the way down. */
  const meet = (name: string, t: number) => {
    const a = get(`${name}.sum`);
    return { below: a[t], saved: a[T + t], value: a[t] + a[T + t] };
  };
  const join = (c: number, t: number) => {
    const a = get('join');
    const spec = a[c * T + t];
    const wave = a[(DRAWN + c) * T + t];
    return { spec, wave, value: spec + wave };
  };
  /** Where one moment listens: a share for every other moment. */
  const listen = (head: number, t: number) => {
    const a = get('att');
    return Float32Array.from({ length: T }, (_, s) => a[(head * T + s) * T + t]);
  };
  return { id, info: m.runs.find((r) => r.id === id)!, T, gate, conv, meet, join, listen, get, map: (name: string) => pack.get(`${name}.map`) };
}
export type Run = ReturnType<typeof buildRun>;
