import type { Pack } from '../../engine/pack.ts';

/** The parts FCN, DeepLabV3 and LRASPP share: 21 small maps of scores, enlarged to the photo, one winner per pixel. */
export const CLASSES = 21;
export interface Cell {
  row: number;
  col: number;
}
/** 21 maps of scores, one after the other, for a photo of `h` × `w` pixels. */
export interface Scores {
  data: Float32Array;
  rows: number;
  cols: number;
  h: number;
  w: number;
}
export interface PhotoInfo {
  id: string;
  credit: string;
}
export const mapOf = (a: { data: Float32Array; shape: number[] }, i: number) => {
  const n = a.shape.at(-1)! * a.shape.at(-2)!;
  return a.data.subarray(i * n, i * n + n) as Float32Array;
};

/** One colour per class; background has none. Mid tones, so each one stands out on a white and on a dark board (see check.mjs). */
export const COLORS = [
  '#7a828e', '#2f7fd6', '#b5722a', '#158f9e', '#5a67d8', '#a8641c', '#6d7f1f', '#c2491d', '#d1561f', '#9a5fd0', '#8a7a10',
  '#0f8a5f', '#cc5a2b', '#a06a35', '#d43f6a', '#c2389c', '#3f9130', '#7d8a2a', '#b0508e', '#4a7f9e', '#7b6fd0',
];

/** Where a pixel of the big picture reads the small map, along one side: two cells and how much of the second.
 *  The same rule as PyTorch's bilinear interpolate with align_corners=False. */
export function place(pixel: number, small: number, large: number) {
  const at = Math.max(0, ((pixel + 0.5) * small) / large - 0.5);
  const a = Math.min(small - 1, Math.floor(at));
  return { a, b: Math.min(small - 1, a + 1), t: at - a };
}
/** The four cells a pixel reads, with their shares. */
export function corners(s: Pick<Scores, 'rows' | 'cols' | 'h' | 'w'>, p: Cell) {
  const y = place(p.row, s.rows, s.h);
  const x = place(p.col, s.cols, s.w);
  return [
    { row: y.a, col: x.a, share: (1 - y.t) * (1 - x.t) },
    { row: y.a, col: x.b, share: (1 - y.t) * x.t },
    { row: y.b, col: x.a, share: y.t * (1 - x.t) },
    { row: y.b, col: x.b, share: y.t * x.t },
  ];
}
/** The 21 scores of one pixel. */
export function scoresAt(s: Scores, p: Cell): number[] {
  const c = corners(s, p);
  const n = s.rows * s.cols;
  return Array.from({ length: CLASSES }, (_, k) => c.reduce((t, q) => t + q.share * s.data[k * n + q.row * s.cols + q.col], 0));
}
export function softmax(v: number[]): number[] {
  const top = Math.max(...v);
  const e = v.map((x) => Math.exp(x - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / sum);
}
export const best = (v: ArrayLike<number>) => {
  let k = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[k]) k = i;
  return k;
};

/** The winning class of every pixel of the photo, and how many pixels each class wins. */
export function labels(s: Scores): { map: Uint8Array; counts: number[] } {
  const { data, rows, cols, h, w } = s;
  const n = rows * cols;
  const map = new Uint8Array(h * w);
  const counts = Array<number>(CLASSES).fill(0);
  const xs = Array.from({ length: w }, (_, c) => place(c, cols, w));
  const line = new Float64Array(cols);
  const top = new Float64Array(w);
  for (let r = 0; r < h; r++) {
    const y = place(r, rows, h);
    top.fill(-Infinity);
    for (let k = 0; k < CLASSES; k++) {
      const [a, b] = [k * n + y.a * cols, k * n + y.b * cols];
      for (let c = 0; c < cols; c++) line[c] = data[a + c] * (1 - y.t) + data[b + c] * y.t;
      for (let c = 0; c < w; c++) {
        const x = xs[c];
        const v = line[x.a] * (1 - x.t) + line[x.b] * x.t;
        if (v > top[c]) {
          top[c] = v;
          map[r * w + c] = k;
        }
      }
    }
    for (let c = 0; c < w; c++) counts[map[r * w + c]]++;
  }
  return { map, counts };
}

/** For each class with at least `least` of the pixels, the pixel that is deepest inside its area: a good place for its name. */
export function anchors(map: Uint8Array, h: number, w: number, counts: number[], least = 0.02): Array<Cell & { k: number }> {
  const step = 8;
  const [rows, cols] = [Math.floor(h / step), Math.floor(w / step)];
  const at = (r: number, c: number) => (r < 0 || c < 0 || r >= rows || c >= cols ? 255 : map[(r * step + 4) * w + c * step + 4]);
  return counts.flatMap((n, k) => {
    if (n < least * h * w) return [];
    let found: Cell & { k: number; d: number } = { k, row: 0, col: 0, d: 0 };
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < cols; c++) {
        if (at(r, c) !== k) continue;
        let d = 1;
        while (d < 40 && [-d, 0, d].every((i) => [-d, 0, d].every((j) => at(r + i, c + j) === k))) d++;
        if (d > found.d) found = { k, row: r * step + 4, col: c * step + 4, d };
      }
    return found.d ? [{ k, row: found.row, col: found.col }] : [];
  });
}

/* ---------------------------------------------------------------- sums at one cell */

/** Batch norm and ReLU. `line` is [slope, shift]. */
export const finish = (z: number, line: ArrayLike<number>) => Math.max(0, z * line[0] + line[1]);
export const finishMap = (z: Float32Array, line: ArrayLike<number>) => z.map((v) => finish(v, line));

/** The cell with the largest value, at least `edge` cells away from the border. */
export function strongest(map: Float32Array, rows: number, cols: number, edge = 0): Cell {
  let at = { row: edge, col: edge };
  for (let row = edge; row < rows - edge; row++) for (let col = edge; col < cols - edge; col++) if (map[row * cols + col] > map[at.row * cols + at.col]) at = { row, col };
  return at;
}
export interface Nine {
  cells: Array<Cell & { inside: boolean; value: number; weight: number }>;
  /** What these nine products add up to. */
  nine: number;
  /** What the other input maps add. */
  rest: number;
  z: number;
}
/** A 3×3 filter with `gap` cells from one weight to the next, on one input map. Outside the map counts as 0. */
export function nineAt(input: Float32Array, z: Float32Array, weight: ArrayLike<number>, rows: number, cols: number, gap: number, at: Cell): Nine {
  const cells = Array.from({ length: 9 }, (_, i) => {
    const row = at.row + (Math.floor(i / 3) - 1) * gap;
    const col = at.col + ((i % 3) - 1) * gap;
    const inside = row >= 0 && col >= 0 && row < rows && col < cols;
    return { row, col, inside, value: inside ? input[row * cols + col] : 0, weight: weight[i] };
  });
  const nine = cells.reduce((t, c) => t + c.value * c.weight, 0);
  const total = z[at.row * cols + at.col];
  return { cells, nine, rest: total - nine, z: total };
}
export interface Mix {
  values: number[];
  weights: number[];
  /** What the maps that are not drawn add. */
  rest: number;
  bias: number;
  z: number;
}
/** A 1×1 filter at one cell: the drawn input maps one by one, the others together. */
export function mixAt(maps: Float32Array[], weights: ArrayLike<number>, bias: number, z: number, k: number): Mix {
  const values = maps.map((m) => m[k]);
  const w = Array.from(weights);
  return { values, weights: w, bias, z, rest: z - bias - values.reduce((t, v, i) => t + v * w[i], 0) };
}

/** The scores of an exported run. */
export const scoresOf = (p: Pack<unknown>, name: string, h: number, w: number): Scores => {
  const a = p.get(name);
  return { data: a.data, rows: a.shape[1], cols: a.shape[2], h, w };
};
/** Contrast of two hex colours. */
export function contrast(a: string, b: string) {
  const lum = (hex: string) => {
    const [r, g, bl] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * bl;
  };
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}
