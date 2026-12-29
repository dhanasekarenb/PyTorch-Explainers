import type { Pack } from '../../engine/pack.ts';

export interface Result {
  name?: string;
  loss: number;
  auc: number;
  right: number;
}
export interface Meta {
  films: Array<{ title: string; genres: number[]; decade: number; ratings: number }>;
  genres: string[];
  decades: string[];
  inputs: string[];
  dense: string[];
  pairs: Array<[number, number]>;
  dim: number;
  wide: number;
  mid: number;
  /** Rows of the four tables. */
  sizes: number[];
  people: Array<{ mean: number; ratings: number }>;
  /** Ratings for training, for choosing when to stop, and for the test. */
  counts: number[];
  liked: number[];
  results: Result[];
  /** Test results with one input off, then with one product off. */
  off: Result[];
  info: { epochs: number; seconds: number; curve: number[][]; params: number };
  info2: { epochs: number; seconds: number; params: number };
  pull: number;
  torch: string;
}
/** One layer: every output is all inputs × its weights, added, plus a bias. */
export function layer(x: Float32Array, w: Float32Array, b: Float32Array): Float32Array {
  return b.map((bias, o) => x.reduce((a, v, i) => a + v * w[o * x.length + i], bias));
}
export const relu = (a: Float32Array) => a.map((v) => Math.max(0, v));
export const sigmoid = (v: number) => 1 / (1 + Math.exp(-v));

export interface Guess {
  /** The five vectors: person, film, genres, decade, numbers. */
  vectors: Float32Array[];
  raw: Float32Array;
  ready: Float32Array;
  /** Inner numbers of the small network for the five numbers, before ReLU. */
  low: Float32Array;
  products: Float32Array;
  /** What the second network reads: the 16 numbers, then the 10 products. */
  top: Float32Array;
  /** Before ReLU. */
  h1: Float32Array;
  h2: Float32Array;
  score: number;
  p: number;
}
/** The whole network for one person and one film. `off`: input 0 to 4 or product 5 to 14 set to 0. */
export function guess(m: Pack<Meta>, person: number, film: number, off: number | null = null): Guess {
  const M = m.meta;
  const D = M.dim;
  const f = M.films[film];
  const row = (name: string, i: number) => m.get(name).data.slice(i * D, i * D + D);
  const genres = new Float32Array(D);
  for (const g of f.genres) row('genre', g).forEach((v, i) => (genres[i] += v / f.genres.length));
  const n = M.dense.length;
  const at = (person * M.films.length + film) * n;
  const raw = m.get('numbers').data.slice(at, at + n);
  const ready = raw.map((v, i) => (v - m.get('mid').data[i]) / m.get('spread').data[i]);
  const low = layer(ready, m.get('b1w').data, m.get('b1b').data);
  const vectors = [row('person', person), row('film', film), genres, row('decade', f.decade), layer(relu(low), m.get('b2w').data, m.get('b2b').data)];
  if (off !== null && off < 5) vectors[off] = new Float32Array(D);
  const products = Float32Array.from(M.pairs, ([a, b], i) => (off === 5 + i ? 0 : vectors[a].reduce((s, v, j) => s + v * vectors[b][j], 0)));
  const top = Float32Array.from([...vectors[4], ...products]);
  const h1 = layer(top, m.get('t1w').data, m.get('t1b').data);
  const h2 = layer(relu(h1), m.get('t2w').data, m.get('t2b').data);
  const score = layer(relu(h2), m.get('t3w').data, m.get('t3b').data)[0];
  return { vectors, raw, ready, low, products, top, h1, h2, score, p: sigmoid(score) };
}
/** “Matrix, The (1999)” → “The Matrix (1999)”, without other names in brackets. */
export function title(s: string): string {
  const year = /\s*\((\d{4})\)\s*$/.exec(s);
  const name = s.slice(0, year ? year.index : undefined).replace(/\s*\([^)]*\)/g, '').trim();
  const m = /^(.*), (The|A|An|Les|Le|La|El|Il|Das|Der|Die)$/.exec(name);
  return `${m ? `${m[2]} ${m[1]}` : name}${year ? ` (${year[1]})` : ''}`;
}
