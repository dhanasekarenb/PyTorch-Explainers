// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/googlenet/check.mjs
import { readFileSync } from 'node:fs';
import { conv1At } from '../../engine/conv.ts';
import { readPack } from '../../engine/pack.ts';
import { AFTER, LANE, branchOf, buildNet, modelInput, saving } from './data.ts';

const root = new URL('../../../../public/explainers-data/googlenet/', import.meta.url);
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
const every = (maps, side, step) => maps.flatMap((m) => Array.from(m).filter((_, i) => Math.floor(i / side) % step === 0 && (i % side) % step === 0));

const model = load('model');
const m = model.meta;
same('Joined maps go into the next module', m.modules.slice(0, 8).map((b) => add(b.out)), m.modules.slice(1).map((b) => b.in), 0);
same('Multiplications with the 1×1 first, as counted from the weights', m.modules.flatMap((b) => [1, 2].flatMap((j) => [saving(b, j).reduce, saving(b, j).filter])), m.modules.flatMap((b) => b.ops.slice(1, 5)), 0);
same('Which branch made a map', [0, 63, 64, 191, 192, 223, 224, 255].map((c) => branchOf([64, 128, 32, 32], c)), [0, 0, 1, 1, 2, 2, 3, 3], 0);

for (const { id } of m.photos) {
  const p = load(id);
  const x = modelInput(p.get('pixels').data);
  const conv = [];
  for (let f = 0; f < 4; f++) for (let r = 0; r < 112; r += 16) for (let c = 0; c < 112; c += 16) conv.push(conv1At(x, 224, model.get('conv1.weight').data, f, r, c));
  same(`${id}: first layer, on the rescaled input`, conv, p.get('ref.conv1').data, 2e-4);
  const net = buildNet(model, p);
  same(`${id}: batch norm, relu and pool 1`, every(net.pool1, 56, 5), p.get('ref.pool1').data, 3e-4);
  same(`${id}: pool 2`, every(net.pool2, 28, 3), p.get('ref.pool2').data, 1e-3);
  for (const i of Object.keys(AFTER)) same(`${id}: pool after ${m.modules[i].name}`, net.after[i].flatMap((a) => [...a]), p.get(`ref.after${i}`).data, 1e-3);
  net.modules.forEach((b, i) => same(`${id}: pooling inside ${b.name}`, every(b.middle.slice(8), b.side, 3), p.get(`ref.pooled${i}`).data, 1e-3));

  const ones = [...net.conv2One.map((o, r) => ({ o, map: net.conv2[r], side: 56 })), ...net.modules.flatMap((b) => b.one.map((o, r) => ({ o, map: LANE[r] === 1 || LANE[r] === 2 ? b.middle[r] : b.maps[r], side: b.side })))];
  const threes = [...net.conv3Three.map((o, r) => ({ o, map: net.conv3[r], side: 56 })), ...net.modules.flatMap((b) => b.three.flatMap((o, r) => (o ? [{ o, map: b.maps[r], side: b.side, mid: b.middle[r], first: b.one[r] }] : [])))];
  same(`${id}: 1×1 sums`, ones.map(({ o }) => add(o.values.map((v, i) => v * o.weights[i])) + o.rest), ones.map(({ o }) => o.z), 1e-3);
  same(`${id}: 3×3 sums`, threes.map(({ o }) => add(o.window.map((v, i) => v * o.weight[i])) + o.rest), threes.map(({ o }) => o.z), 1e-3);
  const all = [...ones, ...threes];
  same(`${id}: batch norm and relu`, all.map(({ o }) => Math.max(0, o.z * o.slope + o.shift)), all.map(({ o }) => o.value), 1e-3);
  same(`${id}: that value is in the drawn map`, all.map(({ o, map, side }) => map[o.row * side + o.col]), all.map(({ o }) => o.value), 1e-3);
  const chain = threes.filter((t) => t.first);
  same(`${id}: the 1×1 card explains a cell of the 3×3 card`, chain.map(({ first }) => first.value), chain.map(({ o }) => o.window[o.place]), 1e-3);
  same(`${id}: the nine cells are in the middle map`, chain.flatMap(({ o, mid, side }) => o.window.map((_, i) => {
    const [r, c] = [o.row - 1 + Math.floor(i / 3), o.col - 1 + (i % 3)];
    return r < 0 || c < 0 || r >= side || c >= side ? 0 : mid[r * side + c];
  })), chain.flatMap(({ o }) => o.window), 1e-3);
  const pools = net.modules.flatMap((b) => [8, 9].map((r) => ({ b, r })));
  same(`${id}: the pooled map gives the first input of the 1×1`, pools.map(({ b, r }) => b.middle[r][b.one[r].row * b.side + b.one[r].col]), pools.map(({ b, r }) => b.one[r].values[0]), 1e-3);

  same(`${id}: averages of the drawn last maps`, net.average, p.get('ref.average').data, 1e-3);
  const { why, expSum, probs, off } = p.meta;
  same(`${id}: averages in the class sums`, why.flatMap((_, j) => Array.from({ length: 10 }, (_, i) => add(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)) / 49)), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: a real run for every branch`, off.map((b) => b.length), m.modules.map(() => 4), 0);
}
const packs = m.photos.map((p) => load(p.id).meta);
same('On how many photos the answer stays', m.modules.flatMap((_, i) => [0, 1, 2, 3].map((j) => packs.filter((p) => p.off[i][j].best[0] === p.classes[0]).length)), m.stay.flat(), 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
