// The page's whole-number sums against PyTorch's 8-bit engine. Run: node src/explainers/models/quantization/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { buildNet, coarse, finish, mixSum, reach, sizeOf, toDecimal, under } from './data.ts';

const root = new URL('../../../../public/explainers-data/quantization/', import.meta.url);
const load = (p) => {
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
const same = (name, a, b, tol = 0) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  let off = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity;
    worst = Math.max(worst, d);
    if (d > tol) off++;
  }
  const ok = worst <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}${off ? `, ${off} differ` : ''}`);
};
const add = (a) => a.reduce((t, v) => t + v, 0);
const all = (maps) => maps.flatMap((m) => [...m]);

const model = load('model');
const m = model.meta;
const names = ['first', ...m.blocks.flatMap((b, i) => [...(b.widens ? [`widen${i}`] : []), `filter${i}`, `narrow${i}`]), 'last'];
const infoOf = (n) => (n === 'first' || n === 'last' ? m[n] : m.blocks[+n.match(/\d+/)[0]].weights[n.match(/\D+/)[0]]);
same('every histogram counts all weights of its layer', names.map((n) => add(model.get(`${n}.hist`).data)), names.map((n) => infoOf(n).count));
same('... also with fewer bits', names.flatMap((n) => [6, 4, 3, 2].map((b) => add(model.get(`${n}.hist${b}`).data))), names.flatMap((n) => [6, 4, 3, 2].map(() => infoOf(n).count)));
same('the drawn weights of a filter with its own scale stay within their steps', names.flatMap((n) => [6, 4, 3, 2].map((b) => Math.max(...[...model.get(`${n}.top`).data].map((t) => Math.abs(coarse(t, b, t)))))), names.flatMap(() => [6, 4, 3, 2].map(reach)));
same('all layers but the classifier, plus the classifier', [add(names.map((n) => infoOf(n).count)) + 1280 * 1000, names.length + 1], [m.counts.weights, m.counts.layers]);
same('weights and biases explain the measured file, within 3%', [sizeOf(m.counts, 8) / m.files.eight], [1], 0.03);

for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  same(`${id}: the photo as whole numbers`, all(net.input).filter((_, i) => i % 37 === 0), p.get('ref.input').data);
  same(`${id}: first layer`, all(net.conv).filter((_, i) => i % 37 === 0), p.get('ref.first').data);
  const sample = (maps, of) => {
    const v = all(maps);
    const step = Math.max(1, Math.floor(v.length / of));
    return Array.from({ length: Math.min(of, Math.ceil(v.length / step)) }, (_, i) => v[i * step]);
  };
  same(`${id}: depthwise filters of all blocks`, net.blocks.flatMap((b) => sample(b.filtered, 240)), p.get('ref.filtered').data);
  same(`${id}: shortcut sums and block results`, net.blocks.flatMap((b) => sample(b.outMaps, 240)), p.get('ref.out').data);

  const cells = net.blocks.flatMap((b) => b.wideMaps.map((w, r) => ({ b, w, r, row: b.side >> 1, col: b.side - 1 })));
  same(`${id}: nine products of the filter card`, cells.map(({ b, w, r, row, col }) => add(under(w, b.sideIn, b.stride, row, col, b.grids.wide.zero).map((v, i) => (v - b.grids.wide.zero) * b.layers.filter.weight[r][i])) + b.layers.filter.bias[r]), cells.map(({ b, r, row, col }) => b.sums[r][row * b.side + col]));
  const z = m.grids.input.zero;
  same(`${id}: 27 products of the first card`, net.conv.map((_, r) => add(net.input.map((v, c) => add(under(v, 224, 2, 50, 111, z).map((a, i) => (a - z) * net.first.weight[r][c * 9 + i])))) + net.first.bias[r]), net.conv.map((_, r) => net.sums[r][50 * 112 + 111]));

  const drawn = (mix, maps, side) => mix.map((x, r) => [finish(mixSum(x), x.end), maps[r][x.row * side + x.col]]);
  const wid = net.blocks.flatMap((b) => (b.widenMix ? drawn(b.widenMix, b.wideMaps, b.sideIn) : []));
  same(`${id}: widening sums over all maps give the drawn cell`, wid.map((v) => v[0]), wid.map((v) => v[1]));
  const nar = net.blocks.flatMap((b) => drawn(b.narrowMix, b.change, b.side));
  same(`${id}: narrowing sums over all maps give the drawn cell`, nar.map((v) => v[0]), nar.map((v) => v[1]));
  const las = drawn(net.last.mix, net.last.maps, 7);
  same(`${id}: last layer sums give the drawn cell`, las.map((v) => v[0]), las.map((v) => v[1]));

  const { why, probs, expSum, classes, bits, fair } = p.meta;
  const { average, score } = m.grids;
  // The average is itself rounded to a whole number.
  same(`${id}: averages of the last maps`, [...net.last.average], net.last.maps.map((map) => add([...map]) / 49), 0.51);
  same(`${id}: averages behind the answers`, why.flatMap((w) => w.average), why.flatMap((_, j) => Array.from({ length: 8 }, (_, i) => add(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)) / 49)), 0.51);
  same(`${id}: class sums give the stored score`, why.map((w) => finish(add(w.average.map((v, i) => (v - average.zero) * w.weight[i])) + w.rest + w.bias, { factor: (average.scale * m.head.scale) / score.scale, zero: score.zero })), why.map((w) => w.score));
  same(`${id}: softmax of the scores`, why.map((w) => Math.exp(toDecimal(w.score, score)) / expSum), probs, 1e-5);
  same(`${id}: a run for every setting`, Object.values(bits).flatMap((v) => [v.layer.probs.length, v.filter.probs.length]), Array(8).fill(classes.length));
  same(`${id}: the fair pair has four answers each`, [fair.before.probs.length, fair.after.probs.length], [4, 4]);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
