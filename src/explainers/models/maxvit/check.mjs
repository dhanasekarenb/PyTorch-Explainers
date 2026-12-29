// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/maxvit/check.mjs [photo ...]
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { gelu } from '../../engine/math.ts';
import { EVERY, MODES, buildNet, dialOf, groupOf, look, patchOf, reach, settle, sum } from './data.ts';

const root = new URL('../../../../public/explainers-data/maxvit/', import.meta.url);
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
const model = load('model');
const m = model.meta;
same('Blocks per stage', m.facts.blocks, [0, 1, 2, 3].map((s) => m.layers.filter((l) => l.stage === s).length), 0);

// Who hears whom: going to a group and back ends at the same patch, and block and grid are the same in the last stage.
const trip = ['w', 'g'].flatMap((t) => [56, 28, 14, 7].flatMap((side) => Array.from({ length: side ** 2 }, (_, k) => {
  const { g, cell } = groupOf(t, side, { row: Math.floor(k / side), col: k % side });
  const p = patchOf(t, side, g, cell);
  return p.row * side + p.col - k;
})));
same('Group and back', trip, trip.map(() => 0), 0);
same('A block is 7 patches wide, a grid is spread over the photo', [patchOf('w', 28, 5, 48).row - patchOf('w', 28, 5, 0).row, patchOf('g', 28, 5, 48).row - patchOf('g', 28, 5, 0).row], [6, 24], 0);
same('Reach of the convolution alone', [sum(reach({ side: 28, stride: 1 }, { row: 9, col: 9 }, 1).set)], [9], 0);
same('Reach of convolution and block', [sum(reach({ side: 28, stride: 1 }, { row: 9, col: 9 }, 2).set)], [81], 0);
same('Reach after a whole block', [reach({ side: 28, stride: 1 }, { row: 9, col: 9 }, 3).part], [1], 0);

const kept = Object.fromEntries(MODES.map((k) => [k, [0, 0]]));
for (const { id, best, off: all } of m.photos) {
  const p = load(id);
  const { off, classes, probs, why, expSum } = p.meta;
  for (const k of MODES) off[k].forEach((o, i) => (kept[k][i === EVERY ? 1 : 0] += o.best[0] === classes[0]));
  if (process.argv.length > 2 && !process.argv.includes(id)) continue;
  const net = buildNet(model, p, id);
  const ref = (name) => p.get(`ref.${name}`).data;
  const L = net.layers;
  same(`${id}: first filters`, net.first.flatMap((a) => Array.from({ length: 49 }, (_, i) => a[Math.floor(i / 7) * 16 * 112 + (i % 7) * 16])), ref('first'), 1e-3);
  const [share, wantShare, out, wantOut, dials, way, wantWay] = [[], [], [], [], [], [], []];
  for (const l of L) {
    for (const t of ['w', 'g']) {
      for (const s of l.spots) {
        const place = settle(l, { row: ((s.row + 0.5) * 56) / l.side, col: ((s.col + 0.5) * 56) / l.side });
        if (place.row !== s.row || place.col !== s.col) failed++, console.log('FAIL settle', l.index);
        for (const h of [0, 1]) {
          const a = look(model, p, l, t, h, place);
          share.push(...a.share);
          out.push(...a.out);
        }
      }
      wantShare.push(...ref(`l${l.index}.${t}.share`));
      wantOut.push(...ref(`l${l.index}.${t}.head`));
    }
    dials.push(...l.dials.map((_, r) => dialOf(model, l, r).dial));
    const cells = l.whole ? Array.from({ length: l.side ** 2 }, (_, k) => ({ row: Math.floor(k / l.side), col: k % l.side })) : l.spots;
    // Some channels hold large values and others small ones, so each is compared on its own scale.
    for (let r = 0; r < 10; r++) {
      const top = l.out[r].reduce((a, v) => Math.max(a, Math.abs(v)), 0);
      for (const c of cells) {
        const [a, b, d, mid, e, f, end] = l.way(r, c);
        way.push((a + b + d) / top, (mid + e + f) / top);
        wantWay.push(mid / top, end / top);
      }
    }
  }
  same(`${id}: shares`, share, wantShare, 2e-4);
  same(`${id}: shares times values`, out, wantOut, 2e-3);
  same(`${id}: dials`, dials, L.flatMap((l) => l.dials), 2e-5);
  same(`${id}: the way through a block, as parts of the largest value`, way, wantWay, 2e-4);
  same(`${id}: 3 x 3 filters`, L.flatMap((l) => l.filter.map((f) => gelu(sum(f.cells.map((v, i) => v * f.weights[i])) * f.slope + f.shift))), L.flatMap((l) => l.filter.map((f) => f.value)), 1e-3);
  const narrow = L.flatMap((l) => l.narrow);
  same(`${id}: back to fewer channels, plus the shortcut`, narrow.map((s) => sum(s.input.map((v, i) => v * s.weight[i])) + s.rest + s.bias + s.short), narrow.map((s) => s.value), 1e-3);
  const hidden = L.flatMap((l) => [...l.hidden.w, ...l.hidden.g]);
  same(`${id}: MLP sums`, hidden.map((s) => sum(s.pre.map((v, i) => gelu(v) * s.weight[i])) + s.rest + s.bias), hidden.map((s) => s.value), 1e-3);
  const tops = L.at(-1).out.map((a) => a.reduce((t, v) => Math.max(t, Math.abs(v)), 0));
  same(`${id}: averages, as parts of the largest value`, net.averages.map((v, r) => v / tops[r]), [...p.get('averages').data].map((v, r) => v / tops[r]), 1e-5);
  same(`${id}: class scores add up`, why.map((w) => sum(w.value.map((v, i) => v * w.weight[i])) + w.rest), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  if (best !== classes[0] || MODES.some((k) => all[k][0] !== off[k][EVERY].best[0])) failed++, console.log('FAIL answers');
}
same('Kept answers over all photos', MODES.flatMap((k) => kept[k]), MODES.flatMap((k) => m.kept[k]), 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
