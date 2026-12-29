// The sums on the VGG page against values saved from PyTorch. Run: node src/explainers/models/vgg/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { CONVS, FULLS, buildNet, fieldOf, mixOf, opsOf, totals } from './data.ts';

const root = new URL('../../../../public/explainers-data/vgg/', import.meta.url);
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
/** Every `step`th value of a square map in both directions. */
const thin = (map, step) => {
  const side = Math.sqrt(map.length);
  const out = [];
  for (let r = 0; r < side; r += step) for (let c = 0; c < side; c += step) out.push(map[r * side + c]);
  return out;
};

const model = load('model');
const { layers, total, family, fields, stay, remove, photos } = model.meta;
same('weights per layer add up', [layers.reduce((t, l) => t + l.weights + l.bias, 0)], [total], 0);
same('layer table has the real shapes', [...CONVS, ...FULLS].flatMap((l, i) => [l.out, l.from]), layers.flatMap((l) => l.shape.slice(0, 2)), 0);
same('billions of multiplications', [layers.reduce((t, l, i) => t + opsOf(i, l.weights), 0) / 1e9], [family[0].ops], 1e-3);
same('patch one cell sees, first and last pixel', fields.flatMap(([c], i) => { const f = fieldOf(i, false, c, c); return [f.row, f.row + f.size - 1]; }), fields.flatMap((f) => f.slice(1)), 0);
const seen = CONVS.map(() => remove.map(() => 0));
for (const { id } of photos) {
  const p = load(id);
  const m = p.meta;
  const net = buildNet(model, p);
  same(`${id}: conv1`, net.conv[0].flatMap((v) => thin(v, 20)), p.get('ref.conv0').data, 2e-4);
  CONVS.forEach((l, i) => {
    if (l.pooled) same(`${id}: ReLU and pooling after ${l.name}`, net.pool[i].flatMap((v) => thin(v, Math.max(1, Math.floor(l.pooled / 14)))), p.get(`ref.pool${i}`).data, 2e-3);
    // The page finds "all other maps" by taking away; PyTorch saved the same sum made by adding.
    if (i) same(`${id}: ${l.name}, all other maps`, net.conv[i].flatMap((_, r) => thin(mixOf(net, p, i, r).rest, l.side / 7 | 0)), p.get(`ref.rest${i}`).data, 6e-3);
  });
  m.neurons.forEach((units, i) => {
    same(`${id}: ${FULLS[i].name} neurons add up`, units.map((u) => totals(u).at(-1)), units.map((u) => u.score), 1e-3);
    same(`${id}: ${FULLS[i].name} strip holds the same values`, units.map((u) => net.full[i][u.index]), units.map((u) => u.score), 1e-3);
  });
  same(`${id}: softmax`, m.neurons[2].map((u) => Math.exp(u.score) / m.expSum), m.probs, 1e-5);
  same(`${id}: softmax over the drawn strip`, m.classes.map((c) => Math.exp(net.full[2][c]) / net.full[2].reduce((t, v) => t + Math.exp(v), 0)), m.probs, 1e-3);
  same(`${id}: removing nothing changes nothing`, m.off.flatMap((o) => o.runs[0].probs), m.off.flatMap(() => m.probs), 1e-4);
  m.off.forEach((o, i) => o.runs.forEach((r, j) => (seen[i][j] += r.best[0] === m.classes[0])));
}
same('photos that keep their answer', seen.flat(), stay.flat(), 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
