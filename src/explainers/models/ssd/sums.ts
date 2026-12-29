/** A saved cell as a sum that a reader can follow. Written by `explain` in tools/explainers/ssd.py. */
export interface Sum {
  cell: [row: number, col: number];
  /** How many maps the filter reads. */
  maps: number;
  /** A 3×3 filter: one subtotal per place, over all maps. */
  parts?: number[];
  /** A 7×7 filter over the photo: one subtotal per colour. */
  colors?: number[];
  /** A 1×1 filter: the maps that count most, and all others together. */
  top?: Array<[map: number, value: number, weight: number]>;
  rest?: number;
  bias?: number;
  /** Batch norm in use: slope and shift. */
  line?: [number, number];
  act?: 'relu' | 'relu6' | 'hardswish' | '';
  /** What a shortcut adds. */
  add?: number | null;
  /** SSD's first map: a value, the length over all maps at this cell, and the learned scale. */
  raw?: number;
  length?: number;
  scale?: number;
  out: number;
}
const add = (a: number[]) => a.reduce((t, v) => t + v, 0);
export const activate = (v: number, act: Sum['act']) => (act === 'relu' ? Math.max(0, v) : act === 'relu6' ? Math.min(6, Math.max(0, v)) : act === 'hardswish' ? (v * Math.min(6, Math.max(0, v + 3))) / 6 : v);
/** The steps of a sum: products, then batch norm, then the shortcut, then the activation. */
export function solve(s: Sum) {
  if (s.raw !== undefined) return { total: s.raw, normed: s.raw / s.length!, joined: 0, out: (s.raw / s.length!) * s.scale! };
  const total = add(s.parts ?? s.colors ?? s.top!.map(([, v, w]) => v * w)) + (s.rest ?? 0) + (s.bias ?? 0);
  const normed = s.line ? total * s.line[0] + s.line[1] : total;
  const joined = normed + (s.add ?? 0);
  return { total, normed, joined, out: activate(joined, s.act) };
}
