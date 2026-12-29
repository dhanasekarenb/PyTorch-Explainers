// The sums on the Inception V3 page against values saved from PyTorch. Run: node src/explainers/models/inception-v3/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { STEM, buildNet, lineOf, opsOf, roleOf, swapOf, together, weightsOf } from './data.ts';

const root = new URL('../../../../public/explainers-data/inception-v3/', import.meta.url);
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
const add = (a) => a.reduce((t, v) => t + v, 0);

const model = load('model');
const { modules, compare, photos, stay, stem } = model.meta;
// Size and work of the whole network, counted from the table that the page shows.
const early = STEM.filter((l) => l.name !== 'pool').map((l, i) => ({ h: l.name === '1×1' ? 1 : 3, w: l.name === '1×1' ? 1 : 3, in: [3, 32, 32, 64, 80][i], out: l.maps, side: l.side }));
const steps = [...early, ...modules.flatMap((m) => m.branches.flatMap((b) => b.steps.flat()))].filter((s) => !s.pool);
same('layers with filters', [steps.length], [compare[1].convs], 0);
same('weights, batch norm and last layer', [add(steps.map((s) => weightsOf(s) + 2 * s.out)) + 2048 * 1000 + 1000], [compare[1].params], 0);
same('billions of multiplications', [(add(steps.map(opsOf)) + 2048 * 1000) / 1e9], [compare[1].ops], 1e-3);
same('maps out of one module are maps into the next', modules.slice(0, -1).map((m) => add(m.branches.map((b) => b.out))), modules.slice(1).map((m) => m.in), 0);

const seen = stay.map((r) => r.map((v) => (v === null ? null : 0)));
for (const { id } of photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const m = p.meta;
  same(`${id}: first layer, sums`, net.raw.flatMap((a) => thin(a, 16)), p.get('ref.z1a').data, 1e-4);
  same(`${id}: first layer, after batch norm and ReLU`, net.stem['1a'].flatMap((a) => thin(a, 16)), p.get('ref.1a').data, 1e-4);
  same(`${id}: second layer`, net.stem['2a'].flatMap((a) => thin(a, 16)), p.get('ref.2a').data, 1e-3);
  // The third layer is stored in 8 bits, for drawing only.
  same(`${id}: first pooling`, net.stem.p1.flatMap((a) => thin(a, 8)), p.get('ref.p1').data, Math.max(...net.stem['2b'].map((a) => a.reduce((t, v) => Math.max(t, v), 0))) / 500);
  same(`${id}: second pooling`, net.stem.p2.flatMap((a) => thin(a, 5)), p.get('ref.p2').data, 1e-3);

  const cards = [];
  const chain = [];
  const card = (s, map, tol) => {
    const parts = s.maps ? s.values.map((v, i) => v * s.weights[i]) : s.window.map((v, i) => v * s.weight[i]);
    cards.push([add(parts) + s.rest, s.z], [Math.max(0, s.z * s.slope + s.shift), s.value]);
    chain.push([map[s.row * Math.sqrt(map.length) + s.col], s.value, tol]);
  };
  for (const k of ['2a', '2b', '3b', '4a']) net.sums[k].forEach((s, r) => card(s, net.stem[k][r], k === '2b'));
  same(`${id}: batch norm of the second layer`, net.sums['2a'].flatMap((s, r) => Object.values(lineOf(model, '2a', stem['2a'][r]))), net.sums['2a'].flatMap((s) => [s.slope, s.shift]), 1e-4);
  const pairs = [];
  net.modules.forEach((mod, i) => {
    const pooled = [];
    mod.rows.forEach((row, r) => {
      row.links.forEach((l, k) => {
        if (l.src) pooled.push(...thin(l.data, 3));
        const s = l.one ?? l.wide;
        if (s) card(s, l.data, false);
        // The value one card explains is the value the next card reads.
        const next = row.links[k + 1];
        if (next && s) chain.push([next.one ? next.one.values[0] : next.wide.window[next.wide.place], s.value, false]);
        if (next && l.src) chain.push([l.data[next.one.row * mod.side + next.one.col], next.one.values[0], false]);
      });
      if (roleOf(mod, row.pile) !== row.role) failed++;
      if (id === 'cat' && model.has(`ref.pair${i}.${r}`)) {
        const swap = swapOf(mod.branches.find((b) => b.role === row.role));
        const [a, b] = [row.links[swap.at - 1], row.links[swap.at]];
        pairs.push([together(a.wide.weight, a.step, b.wide.weight, b.step), model.get(`ref.pair${i}.${r}`).data]);
      }
    });
    same(`${id}: pooling in ${mod.name}`, pooled, p.get(`ref.pool${i}`).data, 1e-3);
  });
  if (pairs.length) same('two small filters as one big one', pairs.flatMap((x) => [...x[0]]), pairs.flatMap((x) => [...x[1]]), 1e-6);
  same(`${id}: every sum in the cards adds up`, cards.map((c) => c[0]), cards.map((c) => c[1]), 2e-3);
  const fine = chain.filter((c) => !c[2]);
  same(`${id}: maps and cards show the same values`, fine.map((c) => c[0]), fine.map((c) => c[1]), 1e-3);
  same(`${id}: class scores`, m.why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), m.why.map((w) => w.score), 1e-3);
  same(`${id}: averages`, m.why.flatMap((_, j) => { const a = p.get(`why${j}`).data; return Array.from({ length: 10 }, (_, i) => add(a.subarray(i * 64, i * 64 + 64)) / 64); }), m.why.flatMap((w) => w.average), 1e-3);
  same(`${id}: softmax`, m.why.map((w) => Math.exp(w.score) / m.expSum), m.probs, 1e-5);
  m.off.forEach((o, i) => o.forEach((r, j) => r && (seen[i][j] += r.best[0] === m.classes[0])));
}
same('photos that keep their answer', seen.flat().map((v) => v ?? -1), stay.flat().map((v) => v ?? -1), 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
