/** Board geometry, in design pixels. One dense block is wide and the others are thin; the total width never changes. */
export const W = 1600;
export const H = 752;
export const S = 36;
export const TOP = 178;
export const GAP = 44;
export const rowY = (r: number) => TOP + r * GAP;
export const midY = (r: number) => rowY(r) + S / 2;
export const BOTTOM = rowY(9) + S;
export const INPUT_X = 24;
export const OUT_X = 1482;
export const BARS = { base: 708, height: 44 };
const LAST_X = OUT_X - 84;
const PAD = 13;

export interface Col {
  x: number;
  w: number;
}
export function layout(layers: number[], open: number, making: boolean) {
  const conv = making ? 380 : 122;
  const first = [conv, conv + 42, conv + 84];
  const from = first[2] + S + PAD;
  const all = layers.reduce((a, b) => a + b, 0);
  const room = LAST_X - PAD - from - 3 * (S + 2 * PAD);
  const n = layers[open];
  const wide = Math.min(46, (room - (all - n) * 7) / n);
  const thin = (room - n * wide) / (all - n);
  let x = from;
  const blocks: Col[][] = [];
  const ends: Col[] = [];
  layers.forEach((count, k) => {
    const pitch = k === open ? wide : thin;
    const w = Math.min(S, pitch - (k === open ? 3 : 2));
    blocks.push(Array.from({ length: count }, (_, i) => ({ x: x + i * pitch + (pitch - w) / 2, w })));
    x += count * pitch + PAD;
    ends.push({ x: k === 3 ? LAST_X : x, w: S });
    x += S + PAD;
  });
  /** Everything that has links in a block: what comes in, its layers, and what takes them all. */
  const nodes = blocks.map((b, k) => [k === 0 ? { x: first[2], w: S } : ends[k - 1], ...b, ends[k]].map((c) => c.x + c.w / 2));
  return { conv: first, blocks, ends, nodes, pitch: wide };
}
export type Layout = ReturnType<typeof layout>;

/** The link from one part of a block to a later one, over the top of everything between them. */
export function arc(nodes: number[], from: number, to: number) {
  const [a, b] = [nodes[from], nodes[to]];
  const all = nodes[nodes.length - 1] - nodes[0];
  const h = 8 + Math.min(100, all * 0.42) * ((b - a) / all) ** 0.75;
  const y = TOP - 5;
  return `M${a.toFixed(1)} ${y}C${a.toFixed(1)} ${(y - h * 1.33).toFixed(1)} ${b.toFixed(1)} ${(y - h * 1.33).toFixed(1)} ${b.toFixed(1)} ${y}`;
}
