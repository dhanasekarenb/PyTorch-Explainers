import type { Pack } from '../../engine/pack.ts';
import { maps } from '../unet/nn.ts';
import { dense, runAll, slide, type Done, type Layer } from '../vae/seq.ts';

export interface Round {
  /** r<step>: the normal contest. f<step>: the forger trained on against a detective that no longer learns. */
  name: string;
  step: number;
  /** Average "real" score of 1,000 real test pictures and of 1,000 forgeries. */
  real: number;
  fake: number;
  /** Share of them that scored above one half. */
  realSeen: number;
  fooled: number;
  /** Share of these forgeries that fool the detective of the last round. */
  lastFooled: number;
  /** Squared difference per pixel to the nearest training picture, and between two forgeries. */
  gap: number;
  variety: number;
}
export interface Meta {
  rounds: Round[];
  /** Average scores of [real, forged] in training, every 100 steps. */
  history: Array<[number, number]>;
  freeze: number;
  batch: number;
  seconds: number;
  reality: { gap: number; variety: number };
  forger: number;
  detective: number;
  train: number;
  torch: string;
}
/** One test picture of each kind, in the data's own order. */
export const NAMES = ['T-shirt', 'Trousers', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot'];
export const NOISE = 16;
export const FORGER: Layer[] = [dense('g1', 'unfold', [64, 7, 7], 'relu', true), slide('grow', 'g2', 'enlarge', [32, 14, 14], 'relu', true), slide('grow', 'g3', 'enlarge', [1, 28, 28], 'sigmoid')];
export const DETECTIVE: Layer[] = [slide('conv', 'd1', 'filters', [24, 14, 14], 'leaky'), slide('conv', 'd2', 'filters', [48, 7, 7], 'leaky'), dense('d3', 'score', [1, 1, 1], 'none')];

export const forge = (p: Pack<Meta>, round: string, noise: ArrayLike<number>): Done[] => runAll(p, `${round}.`, FORGER, maps(NOISE, 1, 1, Float32Array.from(noise)));
export const judge = (p: Pack<Meta>, round: string, picture: ArrayLike<number>): Done[] => runAll(p, `${round}.`, DETECTIVE, maps(1, 28, 28, Float32Array.from(picture)));
export const scoreOf = (d: Done[]) => d[2].out.d[0];
export const chance = (score: number) => 1 / (1 + Math.exp(-score));
/** −log of a chance, straight from the score, so that it stays exact for large scores. */
export const cost = (score: number) => (score > 0 ? Math.log1p(Math.exp(-score)) : -score + Math.log1p(Math.exp(score)));
