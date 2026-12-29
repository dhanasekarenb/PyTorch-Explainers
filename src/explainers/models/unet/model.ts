import type { Pack } from '../../engine/pack.ts';
import { conv, grow, halve, maps, relu, rescale, type Maps } from './nn.ts';

export interface Judged {
  /** Shared area ÷ area of both together, over all test pictures. */
  overlap: number;
  /** Pictures with the right number of cells, and how far off the count was on average. */
  right: number;
  off: number;
}
export interface Meta {
  side: number;
  widths: number[];
  mean: number;
  std: number;
  examples: Array<{ cells: number; found: Record<string, number>; plain: number }>;
  /** Which eight maps are drawn, layer by layer, in the order of `STEPS`. */
  drawn: number[][];
  /** Test results by cut bridges: '' none, '0' the top one, '012' all. */
  runs: Record<string, Judged>;
  without: Judged;
  params: number;
  plainParams: number;
  train: number;
  test: number;
  steps: number;
  batch: number;
  seconds: number;
  device: string;
  torch: string;
}
export const LEVELS = 4;
/** Every drawn layer, in the order it runs. */
export type Role = 'one' | 'two' | 'up';
export interface Step {
  key: string;
  side: 'down' | 'up';
  level: number;
  role: Role;
}
export const STEPS: Step[] = [
  ...[0, 1, 2, 3].flatMap((level) => (['one', 'two'] as const).map((role) => ({ key: `down${level}.${role}`, side: 'down' as const, level, role }))),
  ...[2, 1, 0].flatMap((level) => (['up', 'one', 'two'] as const).map((role) => ({ key: `up${level}.${role}`, side: 'up' as const, level, role }))),
];
export const stepOf = (key: string) => STEPS.findIndex((s) => s.key === key);
/** The names PyTorch gives a 3×3 layer. */
export const layerName = (s: Step) => ({ conv: `${s.side === 'down' ? 'down' : 'join'}.${s.level}.c${s.role === 'one' ? 1 : 2}.weight`, norm: `${s.side === 'down' ? 'down' : 'join'}.${s.level}.b${s.role === 'one' ? 1 : 2}` });

export interface Run {
  input: Maps;
  /** What each layer gave, by step key, and what each 3×3 layer read. */
  out: Record<string, Maps>;
  read: Record<string, Maps>;
  score: Float32Array;
}
export function runUNet(p: Pack<Meta>, pixels: ArrayLike<number>, cut: ReadonlySet<number> = new Set()): Run {
  const m = p.meta;
  const g = (n: string) => p.get(n).data;
  const input = maps(1, m.side, m.side, Float32Array.from(pixels, (v) => (v / 255 - m.mean) / m.std));
  const out: Run['out'] = {};
  const read: Run['read'] = {};
  const layer = (s: Step, x: Maps) => {
    const n = layerName(s);
    read[s.key] = x;
    return (out[s.key] = rescale(conv(x, g(n.conv), m.widths[s.level], 3, 1, 1), g(`${n.norm}.slope`), g(`${n.norm}.shift`), relu));
  };
  let x = input;
  for (const s of STEPS) {
    if (s.role === 'up') x = out[s.key] = grow(x, g(`up.${s.level}.weight`), m.widths[s.level], 2, 2, 0, g(`up.${s.level}.bias`));
    else {
      if (s.side === 'down' && s.role === 'one' && s.level > 0) x = halve(x);
      if (s.side === 'up' && s.role === 'one') x = join(x, out[`down${s.level}.two`], cut.has(s.level));
      x = layer(s, x);
    }
  }
  return { input, out, read, score: conv(x, g('out.weight'), 1, 1, 1, 0, g('out.bias')).d };
}
/** The enlarged maps first, then the copies from the way down. A cut bridge brings only zeros. */
function join(up: Maps, copy: Maps, cut: boolean): Maps {
  const y = maps(up.c + copy.c, up.h, up.w);
  y.d.set(up.d);
  if (!cut) y.d.set(copy.d, up.d.length);
  return y;
}

/** Groups of touching cells of the answer (sides, not corners). Groups under 12 pixels do not count. */
export function countCells(score: ArrayLike<number>, side: number) {
  const id = new Int16Array(side * side);
  const sizes: number[] = [];
  const todo: number[] = [];
  for (let s = 0; s < id.length; s++) {
    if (id[s] || !(score[s] > 0)) continue;
    const k = sizes.push(0);
    id[s] = k;
    todo.push(s);
    while (todo.length) {
      const i = todo.pop()!;
      sizes[k - 1]++;
      const c = i % side;
      for (const j of [i - side, i + side, c > 0 ? i - 1 : -1, c < side - 1 ? i + 1 : -1])
        if (j >= 0 && j < id.length && !id[j] && score[j] > 0) {
          id[j] = k;
          todo.push(j);
        }
    }
  }
  const big = sizes.map((n) => n >= 12);
  return { id, big, count: big.filter(Boolean).length };
}
/** Shared area ÷ area of both together. */
export function overlap(score: ArrayLike<number>, truth: ArrayLike<number>) {
  let both = 0;
  let any = 0;
  for (let i = 0; i < truth.length; i++) {
    const [a, b] = [score[i] > 0, truth[i] > 0];
    if (a && b) both++;
    if (a || b) any++;
  }
  return any ? both / any : 1;
}
