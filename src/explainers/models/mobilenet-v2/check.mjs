// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/mobilenet-v2/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { buildNet, groupOf, mixSum, relu6, under, withNormal } from './data.ts';

const root = new URL('../../../../public/explainers-data/mobilenet-v2/', import.meta.url);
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
// Costs: PyTorch's counts against the sizes the page states.
const b = m.blocks;
same('weights of a block', b.map((x) => (x.widens ? x.in * x.wide : 0) + x.wide * 9 + x.wide * x.out), b.map((x) => x.cost.block.weights), 0);
same('multiplications of a block', b.map((x) => (x.widens ? x.in * x.wide * x.sideIn ** 2 : 0) + (x.wide * 9 + x.wide * x.out) * x.side ** 2), b.map((x) => x.cost.block.mults), 0);
same('a normal filter reads every map', b.map((x) => x.wide ** 2 * 9), b.map((x) => x.cost.normal.weights), 0);
same('one normal 3x3 for the whole block', b.map((x) => x.in * x.out * 9 * x.side ** 2), b.map((x) => x.cost.plain.mults), 0);
same('whole network: normal minus real is the 17 filters', ['weights', 'mults'].map((k) => m.whole.normal[k] - m.whole.real[k]), ['weights', 'mults'].map((k) => add(b.map((x) => withNormal(x, k) - x.cost.block[k]))), 0);
same('shortcuts only with stride 1 and equal maps', b.map((x) => +x.shortcut), b.map((x) => +(x.stride === 1 && x.in === x.out)), 0);

for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const grid = (maps) => maps.flatMap((a) => Array.from({ length: 49 }, (_, i) => a[Math.floor(i / 7) * 16 * 112 + (i % 7) * 16]));
  same(`${id}: first convolution`, grid(net.conv), p.get('ref.conv').data, 2e-4);
  same(`${id}: first batch norm and ReLU6`, grid(net.relu), p.get('ref.relu').data, 5e-4);

  const every = (map, total) => {
    const step = Math.max(1, Math.floor(total / 49));
    return Array.from({ length: 49 }, (_, i) => map[i * step]);
  };
  same(`${id}: depthwise, batch norm and ReLU6, all blocks`, net.blocks.flatMap((x) => x.filtered.flatMap((f) => every(f, f.length))), p.get('ref.filtered').data, 1.5e-3);
  // The filter card adds up nine products itself: compare with the whole-map version.
  const cells = net.blocks.flatMap((x) => x.wideMaps.map((w, r) => ({ x, w, r, row: x.side >> 1, col: x.side - 1 })));
  same(`${id}: nine products of the filter card`, cells.map(({ x, w, r, row, col }) => add(under(w, x.sideIn, x.stride, row, col).map((v, i) => v * x.depth.weight[r][i]))), cells.map(({ x, r, row, col }) => x.depth.raw[r][row * x.side + col]), 1e-4);

  const wid = net.blocks.flatMap((x) => (x.widen ?? []).map((mix, r) => ({ mix, v: x.wideMaps[r][mix.row * x.sideIn + mix.col] })));
  same(`${id}: widening sums over all maps`, wid.map(({ mix }) => mixSum(mix)), wid.map(({ mix }) => mix.saved), 1e-3);
  same(`${id}: ... give the drawn cell`, wid.map(({ mix }) => relu6(mixSum(mix) * mix.line[0] + mix.line[1])), wid.map(({ v }) => v), 1e-3);
  const nar = net.blocks.flatMap((x) => x.narrow.map((mix, r) => ({ mix, v: x.change[r][mix.row * x.side + mix.col] })));
  same(`${id}: narrowing sums over all maps`, nar.map(({ mix }) => mixSum(mix)), nar.map(({ mix }) => mix.saved), 1e-3);
  same(`${id}: ... give the drawn cell, with no activation`, nar.map(({ mix }) => mixSum(mix) * mix.line[0] + mix.line[1]), nar.map(({ v }) => v), 2e-3);
  // Stored with 16 bits, a value is off by at most half a step. A sum over shortcuts can be off by one half step per part.
  const { arrays } = JSON.parse(readFileSync(new URL(`${id}.json`, root), 'utf8'));
  let slack = 0;
  net.blocks.forEach((x, i) => {
    const half = arrays[`change${i}`].hi / 65535;
    slack = x.shortcut ? slack + half : half;
    const ref = p.get(`ref.out${i}`);
    const map = x.outMaps;
    const step = Math.max(1, Math.floor(map[0].length / 49));
    const n = ref.shape[1];
    const mine = map.flatMap((a) => Array.from({ length: n }, (_, k) => a[k * step]));
    if (x.shortcut) same(`${id}: block ${i + 1}, group ${groupOf(m, i) + 1}, input + change`, mine, ref.data, slack + 1e-4);
  });

  const { why, expSum, probs, off } = p.meta;
  same(`${id}: last layer sums`, net.last.mix.map((x) => relu6(mixSum(x) * x.line[0] + x.line[1])), net.last.mix.map((x, r) => net.last.maps[r][x.row * 7 + x.col]), 1e-3);
  same(`${id}: averages of the last maps`, why.flatMap((_, j) => Array.from({ length: 10 }, (_, i) => add(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)) / 49)), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: a run for every shortcut and every block`, [off.shortcut, off.change, off.relu].map((r) => r.filter(Boolean).length), [10, 10, 17], 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
