// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/mvit/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { KEY, NUMBERS, PLACES, STEPS, buildNet, cost, covered, drawnSide, place, slice } from './data.ts';

const root = new URL('../../../../public/explainers-data/mvit/', import.meta.url);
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
const dot = (a, b) => add(a.map((v, i) => v * b[i]));
const model = load('model');
const m = model.meta;
same('Sizes follow from the strides', m.blocks.flatMap((b) => [b.from / b.strideQ, b.from / b.strideK]), m.blocks.flatMap((b) => [b.side, b.keySide]), 0);
same('Each block takes what the one before gives', m.blocks.slice(1).flatMap((b) => [b.from, b.inDim]), m.blocks.slice(0, 15).flatMap((b) => [b.side, b.dim]), 0);
same('Heads of 96 numbers', m.blocks.map((b) => b.heads * NUMBERS), m.blocks.map((b) => b.dim), 0);
same('Tokens at the start and the end', [cost(m.blocks[0]).before, cost(m.blocks[15]).queries], [25089, 393], 0);

for (const { id } of m.clips) {
  const p = load(id);
  const { examples: ex, why, probs, expSum, patch, most, least, place: pl } = p.meta;
  const net = buildNet(model, p);
  const s = p.get('patch.sums').data;
  same(`${id}: patch sum`, [add([...s]) + patch.bias, dot([...p.get('patch.values').data], [...p.get('patch.weights').data])], [patch.value, s[patch.color * 3 + patch.part]], 1e-3);
  const pooled = ex.map((e, i) => { const a = [...p.get(`b${i}.pool27`).data]; return dot(a.slice(0, 27), a.slice(27)); });
  same(`${id}: pooling, 27 products`, pooled, ex.map((e) => e.pool.sum), 1e-3);
  same(`${id}: layer norm after pooling`, ex.map((e) => e.pool.sum * e.pool.slope + e.pool.shift), ex.map((e) => e.pool.value), 1e-3);
  same(`${id}: the pooled number is a key number of the match`, ex.map((e) => e.match.k[0]), ex.map((e) => e.pool.value), 1e-3);
  same(`${id}: match`, ex.flatMap((e) => [dot(e.match.q, e.match.k) + e.match.rest, e.match.sum / Math.sqrt(NUMBERS) + add(e.match.pos)]), ex.flatMap((e) => [e.match.sum, e.match.score]), 2e-3);
  same(`${id}: share`, ex.map((e) => Math.exp(e.match.score) / e.match.expSum), ex.map((e) => e.match.share), 1e-5);
  same(`${id}: mix`, ex.flatMap((e) => [dot(e.mix.shares, e.mix.values) + e.mix.rest, e.mix.sum + e.mix.own]), ex.flatMap((e) => [e.mix.sum, e.mix.value]), 1e-3);
  same(`${id}: MLP and shortcut`, ex.flatMap((e) => [dot(e.mlp.values, e.mlp.weights) + e.mlp.rest + e.mlp.bias, e.mlp.sum + e.mlp.before]), ex.flatMap((e) => [e.mlp.sum, e.mlp.value]), 1e-3);
  const late = ex.map((e, i) => ({ e, i })).filter(({ e }) => e.side < 56);
  same(`${id}: MLP results in the drawn maps, in shares of their range`, late.map(({ e, i }) => { const d = drawnSide(e.side); const map = net.blocks[i].out[m.stage[m.blocks[i].stage].indexOf(e.mlp.chan)]; return (slice(map, d, pl[0])[place(pl[1], d) * d + place(pl[2], d)] - e.mlp.value) / Math.max(...net.blocks[i].out.flatMap((a) => [...a].map(Math.abs))); }), late.map(() => 0), 5e-3);
  const sums = m.blocks.flatMap((b, i) => Array.from({ length: b.heads }, (_, h) => add([...net.look(i, 'class', 0, h)])));
  same(`${id}: shares of the class token stay below 1`, sums.map((v) => Number(v <= 1.001 && v > 0.05)), sums.map(() => 1), 0);
  const looks = m.blocks.flatMap((_, i) => [0, 12, 24].map((w) => add([...net.look(i, w, 4)])));
  same(`${id}: shares of places stay below 1`, looks.map((v) => Number(v <= 1.02 && v > 0.05)), looks.map(() => 1), 0);
  const last = net.look(15, 'class', 0);
  same(`${id}: covered places are the most looked at`, m.cover.map((n) => add([...covered(net.order, 'most', n)].map((k) => last[k]))), p.meta.covered, 2e-3);
  same(`${id}: every place once`, [new Set(net.order).size, covered(net.order, 'least', 98).size], [STEPS * KEY * KEY, 98], 0);
  same(`${id}: class scores add up`, why.map((w) => dot(w.average, w.weight) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: runs`, [most.length, least.length, p.get('b0.look').shape[1]], [3, 3, PLACES * PLACES], 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
