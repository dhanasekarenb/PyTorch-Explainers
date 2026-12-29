// The sums on the AlexNet page against values saved from PyTorch. Run: node src/explainers/models/alexnet/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { CONVS, buildNet, mixOf, totals } from './data.ts';

const root = new URL('../../../../public/explainers-data/alexnet/', import.meta.url);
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
const flat = (maps) => maps.flatMap((m) => [...m]);

const model = load('model');
const { layers, total, keep, kept, stay, photos } = model.meta;
same('weights per layer add up', [layers.reduce((t, l) => t + l.weights + l.bias, 0)], [total], 0);
for (const [group, part] of [['conv', layers.slice(0, 5)], ['full', layers.slice(5)]])
  same(`kept ${group} weights are the stated share`, kept[group], keep.map((k) => k * part.reduce((t, l) => t + l.weights, 0)), 5);
const seen = { conv: keep.map(() => 0), full: keep.map(() => 0) };
for (const { id } of photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const m = p.meta;
  // conv1 is calculated on the page; PyTorch saved every sixth stop.
  same(`${id}: conv1`, net.conv[0].flatMap((v) => Array.from({ length: 100 }, (_, i) => v[Math.floor(i / 10) * 6 * 55 + (i % 10) * 6])), p.get('ref.conv0').data, 2e-4);
  for (const i of [0, 1, 4]) same(`${id}: ReLU and pooling after ${CONVS[i].name}`, flat(net.pool[i]), p.get(`ref.pool${i}`).data, 1e-3);
  for (let i = 1; i < 5; i++) {
    const sums = net.conv[i].flatMap((_, r) => {
      const x = mixOf(p, i, r);
      return Array.from(x.rest, (v, k) => x.parts.reduce((t, part) => t + part[k], v + net.bias[i][r]));
    });
    same(`${id}: ${CONVS[i].name}, five maps + the rest + bias`, sums, flat(net.conv[i]), 3e-3);
  }
  m.neurons.forEach((units, i) => {
    same(`${id}: fc${i + 6} neurons add up`, units.map((u) => totals(u).at(-1)), units.map((u) => u.score), 1e-3);
    same(`${id}: fc${i + 6} strip holds the same values`, units.map((u) => net.full[i][u.index]), units.map((u) => u.score), 1e-3);
  });
  same(`${id}: softmax`, m.neurons[2].map((u) => Math.exp(u.score) / m.expSum), m.probs, 1e-5);
  same(`${id}: softmax over the drawn strip`, m.classes.map((c) => Math.exp(net.full[2][c]) / net.full[2].reduce((t, v) => t + Math.exp(v), 0)), m.probs, 1e-3);
  same(`${id}: share of silent neurons`, [0, 1].map((i) => net.full[i].filter((v) => v === 0).length / 4096), m.zeros, 1e-3);
  for (const g of ['conv', 'full']) {
    same(`${id}: keeping all ${g} weights changes nothing`, m.cuts[g][0].probs, m.probs, 1e-5);
    m.cuts[g].forEach((c, j) => (seen[g][j] += c.best[0] === m.classes[0]));
  }
}
same('photos that keep their answer', [...seen.conv, ...seen.full], [...stay.conv, ...stay.full], 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
