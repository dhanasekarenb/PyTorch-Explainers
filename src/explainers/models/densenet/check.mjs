// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/densenet/check.mjs
import { readFileSync } from 'node:fs';
import { conv1At, normalise } from '../../engine/conv.ts';
import { readPack } from '../../engine/pack.ts';
import { average4, buildNet, joined, madeBy } from './data.ts';

const root = new URL('../../../../public/explainers-data/densenet/', import.meta.url);
const load = (p) => {
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  const ok = worst <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const add = (a) => a.reduce((t, v) => t + v, 0);

const model = load('model');
const m = model.meta;
same('Joined maps per block, last ones as in PyTorch', m.dense.map((d, k) => joined(m, k, d.layers) / (k < 3 ? 2 : 1)), m.dense.map((d) => d.end), 0);
same('A block starts with what the transition gives', m.dense.slice(1).map((d) => d.in), m.dense.slice(0, 3).map((d) => d.end), 0);
if (madeBy(m, 511) !== 'transition 3' || madeBy(m, 512) !== 'layer 1' || madeBy(m, 1023) !== 'layer 16') failed++;

for (const { id } of m.photos) {
  const p = load(id);
  const x = normalise(p.get('pixels').data, m.mean, m.std);
  const conv = [];
  for (let f = 0; f < 4; f++) for (let r = 0; r < 112; r += 16) for (let c = 0; c < 112; c += 16) conv.push(conv1At(x, 224, model.get('conv1.weight').data, f, r, c));
  same(`${id}: first layer`, conv, p.get('ref.conv1').data, 2e-4);
  const net = buildNet(model, p);
  same(`${id}: rescale, relu and pool`, net.first.pool.flatMap((a) => Array.from({ length: 49 }, (_, i) => a[Math.floor(i / 7) * 8 * 56 + (i % 7) * 8])), p.get('ref.pool').data, 2e-4);

  const hows = net.blocks.flatMap((b) => b.how.flatMap((l, i) => l.map((h, r) => ({ h, i, map: b.news[i][r], side: b.side }))));
  same(`${id}: one part per source`, hows.map(({ h }) => h.sources.length), hows.map(({ i }) => i + 1), 0);
  same(`${id}: 1x1 sums over all sources`, hows.map(({ h }) => add(h.sources)), hows.map(({ h }) => h.z), 1e-3);
  same(`${id}: rescale and relu give the window cell`, hows.map(({ h }) => Math.max(0, h.z * h.slope + h.shift)), hows.map(({ h }) => h.window[h.place]), 1e-3);
  same(`${id}: 3x3 sums give the new value`, hows.map(({ h }) => add(h.window.map((v, j) => v * h.weight[j])) + h.rest), hows.map(({ h }) => h.value), 1e-3);
  same(`${id}: that value is in the drawn map`, hows.map(({ h, map, side }) => map[h.row * side + h.col]), hows.map(({ h }) => h.value), 1e-3);

  const mean = [];
  const end = [];
  net.ends.forEach((e, k) => e.wide?.forEach((w, r) => e.maps[r].forEach((v, i) => (mean.push(average4(w, m.dense[k].side, Math.floor(i / e.side), i % e.side)), end.push(v)))));
  same(`${id}: transitions average 2 by 2`, mean, end, 2e-3);

  const { why, expSum, probs, off } = p.meta;
  same(`${id}: averages of the last maps`, why.flatMap((_, j) => Array.from({ length: 10 }, (_, i) => add(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)) / 49)), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  // Taking out the last layer, or "the last layer and the rest", is the same run.
  same(`${id}: both kinds of removal agree on a block's last layer`, off.one.map((b) => b.at(-1).probs[0]), off.rest.map((b) => b.at(-1).probs[0]), 1e-6);
  same(`${id}: a run for every layer`, [...off.one, ...off.rest].map((b) => b.length), [...m.dense, ...m.dense].map((d) => d.layers), 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
