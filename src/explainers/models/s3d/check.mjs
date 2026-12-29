// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/s3d/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { CELLS, FILM, FRAMES, LANE, MODULE_DEPTH, PATHS, TIMES, at, buildNet, filmOf, framesSeen, stepOf, weigh } from './data.ts';

const root = new URL('../../../../public/explainers-data/s3d/', import.meta.url);
const load = (p) => {
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const add = (a) => a.reduce((t, v) => t + v, 0);
const model = load('model');
const m = model.meta;
same('Weights of each module', m.modules.map((q) => add(weigh(q).map((p) => p.split))), m.modules.map((q) => q.weights), 0);
same('Maps joined in each module', m.modules.map((q) => add(weigh(q).map((p) => p.out))), m.modules.map((q) => q.out), 0);
same('Each module takes what the one before gives', m.modules.slice(1).map((q) => q.in), m.modules.slice(0, 8).map((q) => q.out), 0);
const back = (upto, step) => {
  let s = new Set([step]);
  for (const [w, d, p] of TIMES.slice(0, upto).reverse()) s = new Set([...s].flatMap((t) => Array.from({ length: w }, (_, j) => t * d - p + j)));
  return [Math.max(0, Math.min(...s)), Math.min(FRAMES - 1, Math.max(...s))];
};
const tries = [[1, 9], [2, 0], ...MODULE_DEPTH.map((d, i) => [d, i % 4])];
same('Frames a step has seen', tries.flatMap(([d, s]) => framesSeen(d, s)), tries.flatMap(([d, s]) => back(d, s)), 0);
same('Moments and steps fit', [64, 32, 16].flatMap((n) => Array.from({ length: FILM }, (_, i) => filmOf(stepOf(i, n), n))), [64, 32, 16].flatMap(() => Array.from({ length: FILM }, (_, i) => i)), 0);

for (const { id } of m.clips) {
  const p = load(id);
  const net = buildNet(model, p);
  const sums = [...Object.keys(CELLS).flatMap((k) => net.stem[k].sums), ...net.modules.flatMap((rows) => rows.flatMap((r) => Object.values(r).flatMap((s) => (s.sum ? [s.sum] : []))))];
  same(`${id}: sums of every card`, sums.map((s) => add(s.parts.map((q) => add(q.values.map((v, i) => v * q.weights[i])))) + s.rest), sums.map((s) => s.z), 2e-3);
  same(`${id}: norm and ReLU`, sums.map((s) => Math.max(0, s.z * s.slope + s.shift)), sums.map((s) => s.value), 1e-3);
  // The value a card ends with is the marked cell of the drawn map, and one of the inputs of the next card.
  const inMap = [];
  const linked = [];
  net.modules.forEach((rows, k) => rows.forEach((r, i) => {
    const { side, steps } = m.modules[k];
    const path = PATHS[LANE[i]];
    path.forEach((step, j) => {
      const { data, sum, peak, map } = r[step];
      const s = sum ?? peak;
      const range = Math.max(...data);
      inMap.push((at(data, side, filmOf(s.t, steps))[s.row * side + s.col] - s.value) / Math.max(range, 1));
      if (j === path.length - 1) return;
      const next = r[path[j + 1]].sum.parts.find((q) => q.map === map);
      linked.push(Math.min(...next.values.map((v) => Math.abs(v - s.value))));
    });
  }));
  same(`${id}: card results in the drawn maps, in shares of their range`, inMap, inMap.map(() => 0), 0.03);
  same(`${id}: each card's result is an input of the next`, linked, linked.map(() => 0), 1e-3);
  const peaks = [...net.pools, ...net.modules.flatMap((rows) => rows.flatMap((r) => (r.pool ? [r.pool.peak] : [])))];
  same(`${id}: largest of the pooled values`, peaks.map((q) => Math.max(...q.values)), peaks.map((q) => q.value), 1e-4);
  const { why, expSum, probs, runs } = p.meta;
  const mo = p.get('moments').data;
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: a class score is the mean of its seven moments`, why.map((_, j) => add([...mo.subarray(j * 7, j * 7 + 7)]) / 7), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: the run with all frames is the clip as shown`, runs[0].probs, probs, 1e-5);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
