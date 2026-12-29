// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/keypoint-rcnn/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { overlap } from '../faster-rcnn/boxes.ts';
import { headMaps, levelFor, part } from '../mask-rcnn/data.ts';
import { HEAT, JOINTS, LOW, buildPeople, hottest, place, stretch, twice } from './data.ts';

const root = new URL('../../../../public/explainers-data/keypoint-rcnn/', import.meta.url);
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
const J = Array.from({ length: JOINTS }, (_, j) => j);

for (const { id } of m.photos) {
  const p = load(id);
  const { detail, size, resized, level, cells, covered } = p.meta;
  const people = buildPeople(p);
  const deep = people.slice(0, detail).map((q) => q.index);
  same(`${id}: size of the box picks the level`, people.map((q) => levelFor(q.inner).level), level.map((l) => l + 1), 0);
  for (let i = 0; i < 8; i++) {
    const w = model.get(`conv${i}.weight`).data;
    const sums = deep.flatMap((o) => m.head[i + 1].map((_, r) => {
      const inputs = part(p.get(`read${i}`), o);
      return dot(inputs, w, r * inputs.length) + model.get(`conv${i}.bias`).data[r];
    }));
    same(`${id}: head layer ${i + 1}, all products`, sums, p.get(`ref.sum${i}`).data, 1e-2);
    same(`${id}: ... give the drawn cell`, sums.map((v) => Math.max(0, v)), deep.flatMap((o) => headMaps(p, `head${i + 1}`, o).maps.map((a) => a[7 * 14 + 7])), 1e-2);
  }
  const low = (o, j) => part(p.get('low'), o, j);
  same(`${id}: hottest small cell`, deep.flatMap((o) => J.map((j) => hottest(low(o, j)))), cells.map(([r, c]) => r * LOW + c), 0);
  const sums = deep.flatMap((o) => J.map((j) => {
    const [r, c, a, b] = cells[o * JOINTS + j];
    let t = model.get('low.bias').data[j];
    // A cell of the small map reads 2 x 2 cells of the last layer. Which of the 4 x 4 weights are used follows from its place.
    for (const [k, y, x] of [[0, 0, 0], [1, 0, 1], [2, 1, 0], [3, 1, 1]])
      t += dot(part(p.get('reads'), o * JOINTS + j).subarray(k * 512, k * 512 + 512), model.get('low.weight').data, ((j * 4 + (r + 1 - 2 * (a + y))) * 4 + (c + 1 - 2 * (b + x))) * 512);
    return t;
  }));
  same(`${id}: 2,048 products give that cell`, sums, deep.flatMap((o) => J.map((j) => low(o, j)[cells[o * JOINTS + j][0] * LOW + cells[o * JOINTS + j][1]])), 1e-2);
  const heats = deep.map((o) => J.map((j) => twice(low(o, j))));
  const fifth = Array.from({ length: 12 }, (_, i) => i * 5);
  same(`${id}: twice as large`, heats.flat().flatMap((h) => fifth.flatMap((r) => fifth.map((c) => h[r * HEAT + c]))), p.get('ref.heat').data, 1e-3);
  const all = people.map((q) => J.map((j) => place(stretch(q.index < detail ? heats[q.index][j] : twice(part(p.get('lowRest'), q.index - detail, j)), q.inner), q.inner)));
  for (const [name, list, off] of [['saved in full', all.slice(0, detail), 0], ['the others', all.slice(detail), detail]]) {
    if (!list.length) continue;
    const at = off * JOINTS * 2;
    same(`${id}: joints in the resized photo, ${name}`, list.flat().flatMap((q) => [q.x, q.y]), p.get('innerPoints').data.subarray(at, at + list.length * JOINTS * 2), 1.5);
    same(`${id}: height of the peaks, ${name}`, list.flat().map((q) => q.score), people.slice(off, off + list.length).flatMap((q) => q.joints.map((j) => j.score)), 1e-2);
  }
  same(`${id}: joints in the photo`, people.flatMap((q) => J.flatMap((j) => [(p.get('innerPoints').data[(q.index * JOINTS + j) * 2] * size[1]) / resized[1], (p.get('innerPoints').data[(q.index * JOINTS + j) * 2 + 1] * size[0]) / resized[0]])), people.flatMap((q) => q.joints.flatMap((j) => [j.x, j.y])), 1e-2);
  same(`${id}: every box is near its proposal`, people.map((q) => +(overlap(q.inner, q.proposal.box).iou > 0.1)), people.map(() => 1), 0);
  same(`${id}: one run per covered joint`, [covered.length], [JOINTS], 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
