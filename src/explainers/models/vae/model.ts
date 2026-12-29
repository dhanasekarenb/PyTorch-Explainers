import type { Pack } from '../../engine/pack.ts';
import { maps } from '../unet/nn.ts';
import { dense, runAll, runLayer, slide, type Done, type Layer } from './seq.ts';

export type Which = 'shaped' | 'free';
export type Two = [number, number];
export interface Trained {
  name: Which;
  seconds: number;
  /** Average losses on all test pictures. */
  picture: number;
  shape: number;
  spread: number;
  reach: number;
  middle: number;
  /** Squared distance per pixel to the nearest training picture: of pictures made at random places, and of rebuilt test pictures. */
  madeGap: number;
  backGap: number;
  ref: { dice: Two; picture: number[]; shape: number[] };
}
export interface Meta {
  names: string[];
  labels: number[];
  models: Trained[];
  epochs: number;
  batch: number;
  train: number;
  test: number;
  params: number;
  torch: string;
}
export const ENCODER: Layer[] = [slide('conv', 'e1', 'filters', [16, 14, 14], 'relu'), slide('conv', 'e2', 'filters', [32, 7, 7], 'relu'), dense('e3', 'mix', [64, 1, 1], 'relu')];
const MEAN = dense('mean', 'middle', [2, 1, 1], 'none');
const LOGVAR = dense('logvar', 'spread', [2, 1, 1], 'none');
export const DECODER: Layer[] = [dense('d1', 'mix', [64, 1, 1], 'relu'), dense('d2', 'unfold', [32, 7, 7], 'relu'), slide('grow', 'd3', 'enlarge', [16, 14, 14], 'relu'), slide('grow', 'd4', 'enlarge', [1, 28, 28], 'sigmoid')];

export interface Encoded {
  layers: Done[];
  mean: Done;
  logvar: Done;
  spread: Two;
}
export function encode(p: Pack<Meta>, which: Which, picture: ArrayLike<number>): Encoded {
  const layers = runAll(p, `${which}.`, ENCODER, maps(1, 28, 28, Float32Array.from(picture)));
  const h = layers[2].out;
  const mean = runLayer(p, `${which}.`, MEAN, h);
  const logvar = runLayer(p, `${which}.`, LOGVAR, h);
  return { layers, mean, logvar, spread: [Math.exp(logvar.out.d[0] / 2), Math.exp(logvar.out.d[1] / 2)] };
}
export const place = (e: Encoded, dice: Two): Two => [e.mean.out.d[0] + e.spread[0] * dice[0], e.mean.out.d[1] + e.spread[1] * dice[1]];
export const decode = (p: Pack<Meta>, which: Which, z: Two) => runAll(p, `${which}.`, DECODER, maps(2, 1, 1, Float32Array.from(z)));

/** What one pixel costs: small when the rebuilt pixel is near the real one. PyTorch stops the logarithm at −100. */
export const pixelLoss = (real: number, made: number) => -(real * Math.max(-100, Math.log(made)) + (1 - real) * Math.max(-100, Math.log(1 - made)));
export const pictureLoss = (real: ArrayLike<number>, made: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < real.length; i++) s += pixelLoss(real[i], made[i]);
  return s;
};
export const shapeLoss = (mean: number, logvar: number) => 0.5 * (mean * mean + Math.exp(logvar) - 1 - logvar);
