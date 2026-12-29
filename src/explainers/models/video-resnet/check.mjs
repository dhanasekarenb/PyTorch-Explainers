// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/video-resnet/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { FRAMES, HALF, buildNet, framesSeen, pieces, slice } from './data.ts';

const root = new URL('../../../../public/explainers-data/video-resnet/', import.meta.url);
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
const every = (n, step) => Array.from({ length: Math.ceil(n / step) }, (_, i) => i * step);

const model = load('model');
const m = model.meta;
same('Weights of the four steps of a block', m.blocks.map((b) => add(pieces(b))), m.blocks.map((b) => b.split), 0);
same('Each block takes what the one before gives', m.blocks.slice(1).map((b) => b.in), m.blocks.slice(0, 7).map((b) => b.out), 0);
// Frames seen, found by following every path back, one filter at a time.
const back = (depth, step) => {
  const strides = [1, ...m.blocks.flatMap((b) => [b.stride, 1])].slice(0, depth);
  let set = new Set([step]);
  for (const s of strides.reverse()) set = new Set([...set].flatMap((t) => [t * s - 1, t * s, t * s + 1]));
  return [Math.max(0, Math.min(...set)), Math.min(FRAMES - 1, Math.max(...set))];
};
const tries = [[1, 0], [1, 9], [3, 5], [4, 2], [5, 3], [7, 6], [9, 2], [13, 0], [17, 1]];
same('Frames a step has seen', tries.flatMap(([d, t]) => framesSeen(m.blocks, d, t)), tries.flatMap(([d, t]) => back(d, t)), 0);

for (const { id } of m.clips) {
  const p = load(id);
  const net = buildNet(model, p);
  const pick = (at) => every(FRAMES, 5).flatMap((t) => every(HALF, 9).flatMap((r) => every(HALF, 9).map((c) => at(t)[r * HALF + c])));
  same(`${id}: first space step`, m.stemMid.flatMap((f) => pick((t) => net.space(t).subarray(f * HALF * HALF))), p.get('ref.space').data, 1e-3);
  same(`${id}: first time step`, m.stem.flatMap((f) => { const kept = {}; return pick((t) => (kept[t] ??= net.time(f, t))); }), p.get('ref.time').data, 1e-3);
  const one = net.timeAt(m.stem[2], 7, 20, 30);
  same(`${id}: a time sum in the first card`, [add(one.parts.map((q) => add(q.values.map((v, i) => v * q.weights[i])))) + one.rest, one.value], [one.z, net.time(m.stem[2], 7)[20 * HALF + 30]], 1e-4);
  const halves = net.blocks.flatMap((b, i) => b.halves.map((h, k) => ({ h, k, b, i })));
  const times = halves.flatMap(({ h, k }) => h.timeSum.map((s) => ({ s, k })));
  const spaces = halves.flatMap(({ h }) => h.spaceSum);
  same(`${id}: time sums`, times.map(({ s }) => add(s.parts.map((q) => add(q.values.map((v, i) => v * q.weights[i])))) + s.rest), times.map(({ s }) => s.z), 2e-3);
  same(`${id}: norm after time`, times.map(({ s, k }) => (k ? s.z * s.slope + s.shift : Math.max(0, s.z * s.slope + s.shift))), times.map(({ s }) => s.value), 1e-3);
  same(`${id}: space sums`, spaces.map((s) => add(s.values.map((v, i) => v * s.weights[i])) + s.rest), spaces.map((s) => s.z), 2e-3);
  same(`${id}: norm and ReLU after space`, spaces.map((s) => Math.max(0, s.z * s.slope + s.shift)), spaces.map((s) => s.value), 1e-3);
  same(`${id}: the space card explains a number of the time card`, spaces.map((s) => s.value), halves.flatMap(({ h, k, i }) => h.timeSum.map((s, r) => s.parts[0].values[h.spaceSum[r].t - s.t * (k ? 1 : m.blocks[i].stride) + 1])), 1e-3);
  same(`${id}: shortcut + change`, net.blocks.flatMap((b) => b.add.map((a) => Math.max(0, a.skip + a.change))), net.blocks.flatMap((b) => b.add.map((a) => a.out)), 1e-3);
  same(`${id}: change in both cards`, net.blocks.flatMap((b) => b.add.map((a) => a.change)), net.blocks.flatMap((b) => b.halves[1].timeSum.map((s) => s.value)), 1e-3);
  const late = net.blocks.slice(2);
  const range = (a) => Math.max(...a) - Math.min(...a);
  same(`${id}: results are in the drawn maps, in shares of their range`, late.flatMap((b) => b.add.map((a, r) => { const s = b.halves[1].timeSum[r]; return (slice(b.out[r], b.drawn, s.t)[s.row * b.drawn + s.col] - a.out) / range(b.out.flatMap((o) => [...o])); })), late.flatMap((b) => b.add.map(() => 0)), 3e-3);
  const { why, expSum, probs, freeze, reverse, shuffle } = p.meta;
  same(`${id}: averages in the class sums`, why.flatMap((_, j) => every(8, 1).map((i) => add([...p.get(`why${j}`).data.slice(i * 98, i * 98 + 98)]) / 98)), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: a real run for every order`, [freeze.length, reverse.probs.length, ...shuffle.map((s) => new Set(s.order).size)], [16, 8, 16, 16, 16, 16, 16], 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
