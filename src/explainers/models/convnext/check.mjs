// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/convnext/check.mjs
import { readFileSync } from 'node:fs';
import { gelu } from '../../engine/math.ts';
import { readPack } from '../../engine/pack.ts';
import { buildNet, mixSum, patchOf, spread, under } from './data.ts';

const root = new URL('../../../../public/explainers-data/convnext/', import.meta.url);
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
const TEN = Array.from({ length: 10 }, (_, r) => r);

const model = load('model');
const m = model.meta;
same('weights of a block from its sizes', m.blocks.map((b) => b.maps * 50 + b.maps * 2 + (b.maps + 1) * b.wide + (b.wide + 1) * b.maps + b.maps), m.blocks.map((b) => b.weights), 0);
same('the parts of a block add up', m.blocks.map((b) => add(b.steps)), m.blocks.map((b) => b.weights), 0);
same('every block widens by 4', m.blocks.map((b) => b.wide / b.maps), m.blocks.map(() => 4), 0);

for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const { spots, shrinkSpots, why, end, probs, expSum, off, all } = p.meta;
  const pick = (maps) => maps.flatMap((a) => TEN.concat(10, 11).map((i) => a[i * Math.floor(a.length / 12)]));
  same(`${id}: patch layer`, pick(net.patch.raw), p.get('ref.patch.raw').data, 1e-4);
  same(`${id}: patch layer, layer norm`, pick(net.patch.maps), p.get('ref.patch').data, 1e-3);
  const at = 20 * 56 + 31;
  same(`${id}: the 48 products of the patch card`, TEN.map((r) => add(net.planes.map((v, c) => add(patchOf(v, 20, 31).map((a, i) => a * net.patch.weight[r][c * 16 + i])))) + net.patch.bias[r]), TEN.map((r) => net.patch.raw[r][at]), 1e-4);

  same(`${id}: 7x7 filters, 18 blocks`, net.blocks.flatMap((b) => pick(b.filtered)), p.get('ref.filter').data, 3e-3);
  same(`${id}: layer norm`, net.blocks.flatMap((b) => pick(b.norm)), p.get('ref.norm').data, 5e-3);
  same(`${id}: GELU`, net.blocks.flatMap((b) => pick(b.active)), p.get('ref.gelu').data, 1e-3);
  same(`${id}: input + scale x narrow`, net.blocks.flatMap((b) => pick(b.out)), p.get('ref.out').data, 3e-3);
  const cells = net.blocks.flatMap((b) => TEN.map((r) => ({ b, r, row: b.side >> 1, col: b.side - 1 })));
  same(`${id}: 49 products of the filter card`, cells.map(({ b, r, row, col }) => add(under(b.input[r], b.side, row, col).map((v, i) => v * b.filter.weight[r][i])) + b.filter.bias[r]), cells.map(({ b, r, row, col }) => b.filtered[r][row * b.side + col]), 1e-4);

  // One place per block with all maps: the whole block can be followed there.
  const cell = (b, i, map) => map[spots[i][0] * b.side + spots[i][1]];
  const every = (f) => net.blocks.flatMap((b, i) => TEN.map((r) => f(b, i, r)));
  same(`${id}: layer norm over all maps gives the drawn cell`, every((b, i, r) => b.spot().norm[b.channels[r]]), every((b, i, r) => cell(b, i, b.norm[r])), 3e-3);
  same(`${id}: ... and the saved mean and spread`, net.blocks.flatMap((b) => spread(b.spot().filtered)), net.blocks.flatMap((b, i) => [cell(b, i, p.get(`mean${i}`).data), cell(b, i, p.get(`sd${i}`).data)]), 1e-3);
  same(`${id}: widening sums over all maps`, every((b, i, r) => mixSum(b.widenMix(r))), net.blocks.flatMap((b, i) => [...p.get(`ref.spot${i}.wide`).data]), 2e-3);
  same(`${id}: ... give the drawn cell`, every((b, i, r) => mixSum(b.widenMix(r))), every((b, i, r) => cell(b, i, b.wideMaps[r])), 2e-3);
  same(`${id}: GELU of them is what the narrowing sum reads`, every((b, i, r) => gelu(mixSum(b.widenMix(r)))), every((b, i, r) => b.spot().active[b.wides[r]]), 2e-3);
  same(`${id}: narrowing sums over all maps`, every((b, i, r) => mixSum(b.narrowMix(r))), net.blocks.flatMap((b, i) => [...p.get(`ref.spot${i}.narrow`).data]), 2e-3);
  same(`${id}: ... give the drawn cell`, every((b, i, r) => mixSum(b.narrowMix(r))), every((b, i, r) => cell(b, i, b.narrow[r])), 2e-3);
  const shr = net.shrinks.flatMap((s, k) => TEN.map((r) => ({ s, k, r })));
  same(`${id}: shrinking sums`, shr.map(({ s, r }) => mixSum(s.mix(r))), net.shrinks.flatMap((_, k) => [...p.get(`ref.shrink${k}`).data]), 2e-3);
  same(`${id}: ... give the drawn cell`, shr.map(({ s, r }) => mixSum(s.mix(r))), shr.map(({ s, k, r }) => s.maps[r][shrinkSpots[k][0] * s.side + shrinkSpots[k][1]]), 2e-3);

  same(`${id}: averages`, why.flatMap((_, j) => Array.from({ length: 8 }, (_, i) => add(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)) / 49)), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: last layer norm`, why.flatMap((w) => w.average.map((v, i) => ((v - end[0]) / end[1]) * w.slope[i] + w.shift[i])), why.flatMap((w) => w.normed), 1e-4);
  same(`${id}: class scores add up`, why.map((w) => add(w.normed.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: a run for every block`, [off.k3.length, off.change.length, off.shortcut.length, Object.keys(all).length], [18, 18, 18, 2], 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
