import type { Pack } from '../../engine/pack.ts';
import { decode, place, sigmoid, type Box, type Level } from '../ssd/boxes.ts';
import { readRun } from '../ssd/data.ts';
import { buildPyramid, gridsOf, type PyramidModel, type PyramidPhoto } from './pyramid.ts';

export interface RetinaMeta extends PyramidModel {
  /** Nine base boxes for each map size, around the point 0, 0. */
  presets: Box[][];
  sizes: number[][];
  coder: number[];
  gammas: number[];
}
export interface RetinaPhoto extends PyramidPhoto {
  pairs: { run: number; flat: number };
  loss: { truth: Array<[label: number, x1: number, y1: number, x2: number, y2: number]>; yes: number; no: number; background: number; between: number; sums: [number[], number[]]; loss: number };
}
export type Run = 'run' | 'flat';

/** Cuts a value per cell, saved for all maps in a row, into one grid per map. */
export function perLevel(levels: Level[], data: Float32Array) {
  let at = 0;
  return levels.map((l) => data.subarray(at, (at += l.rows * l.cols)));
}

export function buildRetina(model: Pack<RetinaMeta>, photo: Pack<RetinaPhoto>, id: string) {
  const m = model.meta;
  const pyramid = buildPyramid(model, photo, id);
  const { info, levels } = pyramid;
  const preset = (a: number): Box => {
    const p = place(levels, a);
    const b = m.presets[p.level][p.slot];
    const [y, x] = [p.row * levels[p.level].stride[0], p.col * levels[p.level].stride[1]];
    return [b[0] + x, b[1] + y, b[2] + x, b[3] + y];
  };
  const boxOf = (a: number, move: ArrayLike<number>) => decode(preset(a), move, m.coder).box;
  const run = (name: Run) => {
    const score = perLevel(levels, photo.get(`${name}.cell`).data);
    const n = photo.get(`${name}.cell`).data.length;
    const move = [0, 1, 2, 3].map((i) => perLevel(levels, photo.get(`${name}.move`).data.subarray(i * n, i * n + n)));
    const anchors = photo.get(`${name}.anchor`).data;
    const delta = photo.get(`${name}.delta`).data;
    return {
      all: readRun(photo, name, levels, info.net, info, boxOf),
      cells: levels.map((_, k) => ({ score: score[k], move: move.map((v) => v[k]) })),
      moveOf: (a: number) => {
        const i = anchors.indexOf(a);
        return Array.from(delta.subarray(i * 4, i * 4 + 4));
      },
    };
  };
  const flatMaps = pyramid.maps.map((g, k) => (k < 2 ? gridsOf(photo.get(`flat.map${k}`)) : g));
  return { ...pyramid, preset, boxOf, run: run('run'), flat: run('flat'), flatMaps };
}
export type Retina = ReturnType<typeof buildRetina>;

const softplus = (x: number) => (x > 30 ? x : Math.log1p(Math.exp(x)));
/** torchvision's focal loss for one answer with raw score x. "Yes" answers count a quarter, "no" answers three quarters. */
export const focalLoss = (x: number, yes: boolean, gamma: number) => (yes ? 0.25 * sigmoid(-x) ** gamma * softplus(-x) : 0.75 * sigmoid(x) ** gamma * softplus(x));
/** Upper ends of the groups of "no" answers, by the share the network gives them. */
export const GROUPS = [0.01, 0.1, 1];
/** The loss of every answer for one photo. Answers that should be "no" are counted in steps of 0.01 of the raw score. */
export function lossOf(photo: Pack<RetinaPhoto>, gamma: number) {
  const [x, n] = [photo.get('no.x').data, photo.get('no.count').data];
  const no = GROUPS.map(() => ({ count: 0, loss: 0 }));
  for (let i = 0; i < x.length; i++) {
    const g = no[GROUPS.findIndex((top) => sigmoid(x[i]) <= top)];
    g.count += n[i];
    g.loss += n[i] * focalLoss(x[i], false, gamma);
  }
  const yes = { count: photo.meta.loss.yes, loss: 0 };
  if (yes.count) for (const v of photo.get('yes.x').data) yes.loss += focalLoss(v, true, gamma);
  const noLoss = no.reduce((t, g) => t + g.loss, 0);
  return { no, yes, noLoss, total: noLoss + yes.loss };
}
