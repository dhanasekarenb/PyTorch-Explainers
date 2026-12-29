// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/efficientnet/check.mjs [photo ...]
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { EVERY, buildNet, heldDial, mean, takeApart } from './data.ts';

const root = new URL('../../../../public/explainers-data/efficientnet/', import.meta.url);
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
/** The same 7 by 7 cells of each map that the exporter kept. */
const cells = (side) => Array.from({ length: 49 }, (_, i) => Math.floor(i / 7) * (side / 7) * side + (i % 7) * (side / 7));
const pick = (maps, side) => {
  const at = cells(side);
  return maps.flatMap((m) => at.map((k) => m[k]));
};

const model = load('model');
const m = model.meta;
same('Blocks per stage', m.sizes[0].blocks, m.sizes[0].blocks.map((_, s) => m.blocks.filter((b) => b.stage === s).length), 0);
same('Maps after each stage', m.sizes[0].channels, m.sizes[0].channels.map((_, s) => m.blocks.find((b) => b.stage === s).out), 0);

const kept = { one: [0, 0], same: [0, 0], usual: [0, 0] };
for (const { id } of m.photos) {
  const { off, classes } = load(id).meta;
  for (const k in off) off[k].forEach((o, i) => (kept[k][i === EVERY ? 1 : 0] += o.best[0] === classes[0]));
}
same('Kept answers over all photos', Object.values(kept).flat(), ['one', 'same', 'usual'].flatMap((k) => m.kept[k]), 0);

for (const [at, { id, dials }] of m.photos.entries()) {
  if (process.argv.length > 2 && !process.argv.includes(id)) continue;
  const p = load(id);
  const ref = (n) => p.get(`ref.${n}`).data;
  const net = buildNet(model, p);
  const first = ref('first');
  same(`${id}: first convolution`, pick(net.conv, 112), m.inner[0].flatMap((f) => [...first.subarray(f * 49, f * 49 + 49)]), 1e-3);
  const all = (f) => net.blocks.flatMap(f);
  same(`${id}: depthwise filters, batch norm and SiLU`, all((b) => pick(b.dw, b.side)), all((_, i) => [...ref(`b${i}.dw`)]), 1e-2);
  same(`${id}: averages of the drawn maps`, all((b) => b.squeeze.map((s) => s.average)), all((b, i) => m.inner[i].map((c) => b.averages[c])), 1e-3);
  same(`${id}: first small layer`, all((b) => b.hidden.map((h) => h.sum)), all((_, i) => [...p.get(`b${i}.hidden`).data]), 3e-3);
  same(`${id}: dials`, all((b) => b.squeeze.map((s) => s.dial)), all((b, i) => m.inner[i].map((c) => b.dials[c])), 1e-3);
  same(`${id}: dials in the table of photos`, all((b) => b.squeeze.map((s) => s.dial)), dials.flat(), 1e-3);
  same(`${id}: blocks, with their shortcuts`, all((b) => pick(b.result, b.side)), all((_, i) => [...ref(`b${i}.out`)]), 3e-3);
  // The channels that are not drawn: the page takes them as what is left over, PyTorch added them up.
  const rest = (sources, l, maps, side) => maps.flatMap((map, r) => cells(side).map((k) => takeApart(sources, l, r, map[k], k).others));
  same(`${id}: widen, the channels that are not drawn`, all((b) => (b.widen ? rest(b.input, b.widen, b.raw, b.from) : [])), all((b, i) => (b.widen ? [...ref(`b${i}.widen`)] : [])), 5e-3);
  same(`${id}: narrow, the channels that are not drawn`, all((b) => rest(b.turned, b.narrow, b.change, b.side)), all((_, i) => [...ref(`b${i}.narrow`)]), 5e-3);
  same(`${id}: last layer, the channels that are not drawn`, rest(net.blocks[15].result, net.last.line, net.last.raw, 7), ref('last'), 5e-3);
  same(`${id}: last averages`, net.last.averages, ref('averages'), 1e-3);

  const { why, expSum, probs, off } = p.meta;
  same(`${id}: averages in the class sums`, why.flatMap((_, j) => Array.from({ length: 10 }, (_, i) => mean(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)))), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: 17 held runs of each kind`, Object.values(off).map((o) => o.length), [17, 17, 17], 0);
  same(`${id}: held dials`, ['one', 'usual'].map((mode) => heldDial(m, net.blocks[7], 7, 3, { block: EVERY, mode })), [1, mean(m.photos.map((q) => q.dials[7][3]))], 1e-6);
  if (m.photos[at].best !== p.meta.classes[0]) failed++;
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
