// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/lraspp/check.mjs
import { checkAnswer, done, loader, pairs, same } from '../fcn/check.mjs';
import { labels, mixAt } from '../fcn/seg.ts';
import { CHANGES, buildNet } from './data.ts';

const load = loader('lraspp');
const model = load('model');
const get = (n) => model.get(n).data;
const ten = (n, i) => get(n).subarray(i * 10, i * 10 + 10);
const all = Array.from({ length: 21 }, (_, k) => k);
for (const { id } of model.meta.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const ref = (n) => p.get(`ref.${n}`).data;
  const { high, low } = net;
  CHANGES.forEach((c, i) => {
    checkAnswer(`${id}, ${c}`, p, i ? c : 'all', net.runs[c].scores, p.meta.runs[i].counts, 2e-3);
    if (i) {
      const [a, b] = [labels(net.runs.full.scores).map, labels(net.runs[c].scores).map];
      same(`${id}, ${c}: part of the pixels that keep their name`, [a.reduce((t, v, k) => t + (v === b[k]), 0) / a.length], [p.meta.runs[i].same], 1e-3);
    }
  });
  const { turned, late, lateUp, early } = net.runs.full;
  const cells = pairs(ref('cells'));
  const lowCells = pairs(ref('lowCells'));
  const k = (c) => c.row * high.cols + c.col;
  const q = (c) => c.row * low.cols + c.col;
  same(`${id}: maps times their dial`, cells.flatMap((c) => turned.map((v) => v[k(c)])), ref('turned'), 1e-3);
  same(`${id}: 1×1, the maps that are not shown`, cells.flatMap((c) => net.z.map((z, i) => mixAt(high.maps, ten('map.weight', i), 0, z[k(c)], k(c)).rest)), ref('mapRest'), 2e-3);
  same(`${id}: late scores, the maps that are not shown`, cells.flatMap((c) => all.map((i) => mixAt(turned, ten('late.weight', i), get('late.bias')[i], late[i][k(c)], k(c)).rest)), ref('lateRest'), 2e-3);
  same(`${id}: early scores, the maps that are not shown`, lowCells.flatMap((c) => all.map((i) => mixAt(low.maps, ten('early.weight', i), get('early.bias')[i], early[i][q(c)], q(c)).rest)), ref('earlyRest'), 2e-3);
  same(`${id}: late scores, enlarged`, lowCells.flatMap((c) => lateUp.map((v) => v[q(c)])), ref('lateUp'), 1e-3);
  same(`${id}: early scores`, lowCells.flatMap((c) => early.map((v) => v[q(c)])), ref('early'), 1e-3);
  same(`${id}: averages of the drawn maps`, high.maps.map((v) => v.reduce((t, x) => t + x, 0) / v.length), net.average.map((v) => v[0]), 1e-3);
  same(`${id}: dials, the maps that are not shown`, Array.from(net.dialSums, (z, i) => mixAt(net.average, ten('dial.weight', i), 0, z, 0).rest), ref('dialRest'), 1e-3);
  same(`${id}: dials, sigmoid of the sum`, Array.from(net.dialSums, (z) => 1 / (1 + Math.exp(-z))), net.runs.full.dial, 1e-5);
}
done();
