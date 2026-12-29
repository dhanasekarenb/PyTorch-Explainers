import type { Pack } from '../../engine/pack.ts';
import { attend, rowsOf, type Head, type Scores } from '../gpt2/text.ts';

export interface Meta {
  runs: Array<{ title: string; text: string; out: string }>;
  tasks: Array<{ prefix: string; text: string; out: string }>;
  /** What is written with the distance values set to 0. */
  blind: Array<Record<'enc' | 'dec' | 'both', string>>;
  layers: number;
  heads: number;
  width: number;
  headSize: number;
  wide: number;
  vocab: number;
  buckets: number;
  far: number;
  params: number;
  tableParams: number;
  encParams: number;
  decParams: number;
  torch: string;
}
export interface Run {
  title: string;
  text: string;
  src: string[];
  srcIds: number[];
  /** Start token first, end token last. */
  tgt: string[];
  out: string;
  steps: Array<{ names: string[]; lo: number; hi: number; soft: number[] }>;
}
export type Kind = 'encSelf' | 'decSelf' | 'decCross';
export const KINDS: Kind[] = ['encSelf', 'decSelf', 'decCross'];

/** The bucket of a distance. The encoder keeps 16 for each direction; the decoder only looks back and uses all 32 for that. */
export function bucket(distance: number, both: boolean, buckets = 32, far = 128): number {
  const n = both ? buckets / 2 : buckets;
  const add = both && distance > 0 ? n : 0;
  const d = both ? Math.abs(distance) : Math.max(0, -distance);
  const exact = n / 2;
  if (d < exact) return add + d;
  return add + Math.min(n - 1, exact + Math.floor((Math.log(d / exact) / Math.log(far / exact)) * (n - exact)));
}
/** rows × cols of learned values: the same for every block. */
export function distances(model: Pack<Meta>, side: 'enc' | 'dec', head: number, rows: number, cols: number): Float32Array {
  const values = model.get(`${side}Bias`).data;
  const B = model.meta.buckets;
  return Float32Array.from({ length: rows * cols }, (_, i) => values[head * B + bucket((i % cols) - Math.floor(i / cols), side === 'enc', B, model.meta.far)]);
}
export function headsOf(p: Pack<Run>, model: Pack<Meta>, kind: Kind): Head[][] {
  const m = model.meta;
  const n = p.meta.src.length;
  const t = p.meta.tgt.length - 1;
  const [rows, cols] = [kind === 'encSelf' ? n : t, kind === 'decSelf' ? t : n];
  const list = (c: number) => Array.from({ length: c }, (_, i) => i);
  return list(m.layers).map((b) =>
    list(m.heads).map((h) =>
      attend(
        rowsOf(p.get(`${kind}Q${b}`).data, rows, m.headSize, h, list(rows)),
        rowsOf(p.get(`${kind}K${b}`).data, cols, m.headSize, h, list(cols)),
        m.headSize,
        kind === 'decSelf',
        kind === 'decCross' ? undefined : distances(model, kind === 'encSelf' ? 'enc' : 'dec', h, rows, cols),
        // T5 does not divide the dot product by the root of 64, as others do.
        1,
      ),
    ),
  );
}
export function scoresAt(p: Pack<Run>, step: number): Scores {
  const s = p.meta.steps[step];
  const n = p.get('scores').shape[1];
  const w = p.get('bins').shape[1];
  return { names: s.names, top: p.get('scores').data.slice(step * n, step * n + n), bins: p.get('bins').data.slice(step * w, step * w + w), lo: s.lo, hi: s.hi };
}
/** T5 writes a space as ▁ in front of a word. */
export const word = (s: string) => (s === '</s>' ? 'end' : s === '<pad>' ? 'start' : s === '▁' ? '␣' : s.replace(/^▁/, ''));
