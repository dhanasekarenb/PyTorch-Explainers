// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/faster-rcnn/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { finish, roiAlign } from './boxes.ts';
import { buildNet } from './data.ts';

const root = new URL('../../../../public/explainers-data/faster-rcnn/', import.meta.url);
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
const dot = (a, w, from = 0) => a.reduce((t, v, i) => t + v * w[from + i], 0);

const model = load('model');
const m = model.meta;
same('the 15 anchor shapes from their formula', m.anchorShapes.flatMap((r) => m.anchorSizes.flatMap((s) => [s / Math.sqrt(r) / 2, (s * Math.sqrt(r)) / 2].map(Math.round))), m.baseAnchors.flatMap((b) => [b[2], b[3]]), 0);

for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const { size, resized } = p.meta;
  same(`${id}: candidates before removing doubles`, [net.before.length], [p.meta.before], 0);
  same(`${id}: proposals`, net.proposals.flatMap((a) => a.box), p.get('ref.proposals').data, 2e-3);
  same(`${id}: objectness`, net.proposals.map((a) => a.score), p.get('ref.objectness').data, 1e-5);
  const start = [0, net.levels[0].logits.length, net.levels[0].logits.length + net.levels[1].logits.length];
  same(`${id}: each proposal knows its anchor`, net.proposals.map((a) => start[a.level] + (a.row * net.levels[a.level].cols + a.col) * 15 + a.shape), p.get('ref.anchor').data, 0);
  const inputs = net.proposals.map((a) => net.levels[a.level].hidden(a.row, a.col));
  same(`${id}: 256 products give the objectness score`, net.proposals.map((a, i) => dot(inputs[i], model.get('score.weight').data, a.shape * 256) + model.get('score.bias').data[a.shape]), net.proposals.map((a) => a.logit), 2e-3);
  same(`${id}: 256 products give each of the four numbers`, net.proposals.flatMap((a, i) => [0, 1, 2, 3].map((d) => dot(inputs[i], model.get('move.weight').data, (a.shape * 4 + d) * 256) + model.get('move.bias').data[a.shape * 4 + d])), net.proposals.flatMap((a) => a.move), 2e-3);
  const l = net.levels[0];
  same(`${id}: crops`, net.proposals.slice(0, 40).flatMap((a) => l.maps.flatMap((map) => [...roiAlign(map, l.rows, l.cols, a.box, net.cropScale)])), p.get('ref.crops').data, 5e-4);
  const some = net.proposals.flatMap((_, i) => [0, 1, 17, 47, 53, 62].map((c) => [i, c]));
  same(`${id}: 1,024 products give a class score`, some.map(([i, c]) => dot(net.features(i), model.get('cls.weight').data, c * 1024) + model.get('cls.bias').data[c]), some.map(([i, c]) => net.cls(i)[c]), 3e-3);
  const compare = (name, found, ref) => {
    same(`${id}: ${name}, classes`, [found.length, ...found.map((d) => d.label)], [ref.labels.length, ...ref.labels], 0);
    same(`${id}: ${name}, shares and boxes`, [1, ...found.flatMap((d) => [d.score, ...net.toPhoto(d.box).map((v) => v / 100)])], [1, ...ref.scores.flatMap((s, i) => [s, ...ref.boxes[i].map((v) => v / 100)])], 2e-4);
  };
  for (const r of p.meta.limits) compare(`score limit ${r.score}, overlap limit ${r.overlap}`, finish(net.candidates, r.score, r.overlap).final, r);
  for (const r of p.meta.fewer) compare(`${r.proposals} proposals`, finish(net.candidates.filter((c) => c.proposal < r.proposals), 0.05, 0.5).final, r);
  same(`${id}: the photo keeps its shape`, [size[1] / size[0]], [resized[1] / resized[0]], 0.01);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
