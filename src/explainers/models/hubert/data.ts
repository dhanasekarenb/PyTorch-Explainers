import type { Pack } from '../../engine/pack.ts';
import type { FrontMeta } from '../wav2vec2/data.ts';

export interface HideRun {
  /** The nearest group and the likeness to the normal run, per moment. */
  group: number[];
  alike: number[];
}
export interface Meta extends FrontMeta {
  /** The block whose numbers were grouped, counted from 1. */
  layer: number;
  groups: number;
  /** Group of every moment, first recording first. */
  group: number[];
  /** Share of all differences that the flat map keeps. */
  flat: number;
  hide: { width: number; every: number; runs: Record<string, HideRun[]> };
  /** What the Wav2Vec2 explainer read, per moment. */
  labels: string[];
  letters: Record<string, number[]>;
  torch: string;
}
export const SIZE = 768;

/** The products behind the likeness of two moments, biggest first, and their sum. */
export function likeness(model: Pack<Meta>, a: number, b: number) {
  const u = model.get('unit').data;
  const parts = Array.from({ length: SIZE }, (_, i) => ({ i, a: u[a * SIZE + i], b: u[b * SIZE + i], value: u[a * SIZE + i] * u[b * SIZE + i] }));
  const sum = parts.reduce((s, p) => s + p.value, 0);
  return { parts: parts.sort((p, q) => Math.abs(q.value) - Math.abs(p.value)), sum };
}
/** Straight distance from one moment to every group centre. */
export function distances(model: Pack<Meta>, t: number): number[] {
  const u = model.get('unit').data;
  const c = model.get('centres').data;
  return Array.from({ length: model.meta.groups }, (_, g) => {
    let s = 0;
    for (let i = 0; i < SIZE; i++) s += (u[t * SIZE + i] - c[g * SIZE + i]) ** 2;
    return Math.sqrt(s);
  });
}
/** Stretches of the same group. */
export function runsOf(group: ArrayLike<number>, from: number, to: number): Array<{ g: number; from: number; to: number }> {
  const out: Array<{ g: number; from: number; to: number }> = [];
  for (let i = from; i < to; i++) {
    const last = out[out.length - 1];
    if (last && last.g === group[i]) last.to = i - from + 1;
    else out.push({ g: group[i], from: i - from, to: i - from + 1 });
  }
  return out;
}
/** The first silent moment of a run, and how many of the silent moments kept their group. */
export function keptIn(m: Meta, id: string, at: number) {
  const T = m.group.length / 2;
  const base = m.clips.findIndex((c) => c.id === id) * T;
  const from = Math.round((at * m.hide.every * m.rate) / m.hop);
  const to = Math.min(T, from + Math.round((m.hide.width * m.rate) / m.hop));
  const run = m.hide.runs[id][at];
  let kept = 0;
  for (let i = from; i < to; i++) kept += Number(run.group[i] === m.group[base + i]);
  return { base, from, to, kept, run };
}
/** Over every silence: moments kept, and what a blind guess by group size would keep. */
export function keptOverall(m: Meta) {
  const size = new Array(m.groups).fill(0);
  for (const g of m.group) size[g]++;
  let [kept, all, blind] = [0, 0, 0];
  for (const { id } of m.clips)
    m.hide.runs[id].forEach((_, at) => {
      const k = keptIn(m, id, at);
      kept += k.kept;
      all += k.to - k.from;
      for (let i = k.from; i < k.to; i++) blind += size[m.group[k.base + i]] / m.group.length;
    });
  return { kept: (kept / all) * 10, blind: (blind / all) * 10 };
}
/** All stretches of one group from both recordings, one after the other, with soft edges. */
export function groupSound(m: Meta, sounds: Float32Array[], g: number): Float32Array {
  const T = m.group.length / 2;
  const pieces = sounds.flatMap((s, n) =>
    runsOf(m.group, n * T, (n + 1) * T)
      .filter((r) => r.g === g)
      .map((r) => s.slice(r.from * m.hop, r.to * m.hop)),
  );
  const soft = 60;
  const out = new Float32Array(pieces.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of pieces) {
    for (let i = 0; i < p.length; i++) out[at + i] = p[i] * Math.min(1, i / soft, (p.length - 1 - i) / soft);
    at += p.length;
  }
  return out;
}
