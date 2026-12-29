// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/swin/check.mjs [photo ...]
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { EVERY, MODES, WIN, buildNet, hiddenAfter, look, mean, patchOf, reach, settle, sum, windowOf } from './data.ts';

const root = new URL('../../../../public/explainers-data/swin/', import.meta.url);
const load = (p) => {
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
const maxAbs = (a) => a.reduce((t, v) => Math.max(t, Math.abs(v)), 0);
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
same('Blocks per stage', m.sizes[0].blocks, [0, 1, 2, 3].map((s) => m.blocks.filter((b) => b.stage === s).length), 0);

// Where windows are: going to a window and back ends at the same patch.
const trip = m.blocks.flatMap((b) => Array.from({ length: b.side ** 2 }, (_, k) => {
  const w = windowOf(b.side, b.shift, Math.floor(k / b.side), k % b.side);
  const p = patchOf(b.side, b.shift, w, w.cell);
  return p.row * b.side + p.col - k;
}));
same('Window and back', trip, trip.map(() => 0), 0);
same('Reach after block 1 is one window', [sum(reach(m.blocks, 1, { row: 20, col: 20 }, true))], [WIN * WIN], 0);
same('Without shifts, stage 3 stays in a quarter of the photo', [sum(reach(m.blocks, 10, { row: 20, col: 20 }, false))], [28 * 28], 0);

const kept = Object.fromEntries(MODES.map((k) => [k, [0, 0]]));
for (const [n, { id, best, off: all }] of m.photos.entries()) {
  const p = load(id);
  const { off, classes, probs, why, expSum, spots, merges } = p.meta;
  for (const k of MODES) off[k].forEach((o, i) => (kept[k][i === EVERY ? 1 : 0] += o.best[0] === classes[0]));
  if (process.argv.length > 2 && !process.argv.includes(id)) continue;
  const net = buildNet(model, p);
  const ref = (name) => p.get(`ref.${name}`).data;
  same(`${id}: patch embedding`, Array.from({ length: 490 }, (_, i) => net.maps[i % 10][Math.floor(i / 70) * 8 * 56 + (Math.floor(i / 10) % 7) * 8]), ref('first'), 1e-3);
  const [share, wantShare, out, wantOut, res, wantRes] = [[], [], [], [], [], []];
  for (const b of net.blocks) {
    const nw = b.area.n ** 2;
    for (let w = 0; w < nw; w++)
      for (let h = 0; h < 3; h++) {
        const win = { row: b.area.row + Math.floor(w / b.area.n), col: b.area.col + (w % b.area.n) };
        const l = look(model, p, b, h, w, win, 17);
        share.push(...l.share);
        out.push(...l.out);
        const at = patchOf(b.side, b.shift, win, 17);
        const s = settle(b, { row: ((at.row + 0.5) * 56) / b.side, col: ((at.col + 0.5) * 56) / b.side });
        if (s.saved !== w || s.cell !== 17 || s.moved) failed++, console.log('FAIL settle', b.index, w);
      }
    wantShare.push(...ref(`b${b.index}.share`));
    wantOut.push(...ref(`b${b.index}.head`));
    const side = b.parts.side;
    const few = Array.from({ length: Math.ceil(side / 3) }, (_, i) => i * 3);
    // Some channels hold values above 300 and others stay under 1, so each map is compared on its own scale.
    const top = b.parts.total.map(maxAbs);
    res.push(...b.parts.total.flatMap((t, j) => few.flatMap((r) => few.map((c) => t[r * side + c] / top[j]))));
    wantRes.push(...[...ref(`b${b.index}.out`)].map((v, i) => v / top[Math.floor(i / few.length ** 2)]));
  }
  same(`${id}: shares`, share, wantShare, 2e-4);
  same(`${id}: shares times values`, out, wantOut, 2e-3);
  same(`${id}: input + attention + MLP, as parts of the largest value`, res, wantRes, 5e-5);
  const every = spots.flat();
  same(`${id}: MLP sums`, every.map((s) => sum(s.pre.map((v, i) => hiddenAfter(v) * s.weight[i])) + s.rest + s.bias), every.map((s) => s.sum), 1e-3);
  same(`${id}: MLP sums are the map's values`, net.blocks.flatMap((b) => (b.side > 14 ? [] : b.spots.map((s, r) => b.parts.mlp[r][s.at]))), net.blocks.flatMap((b) => (b.side > 14 ? [] : b.spots.map((s) => s.sum))), 1e-3);
  same(`${id}: all heads together`, every.map((s) => sum(s.each) + s.projBias), every.map((s) => s.attn), 1e-3);
  same(`${id}: patch merging`, merges.flat().map((g) => sum(g.value.map((v, i) => v * g.weight[i])) + g.rest), merges.flatMap((g, s) => g.map((x, r) => net.merged[s][r][x.at])), 1e-3);
  same(`${id}: averages`, net.averages, ref('averages'), 1e-3);
  same(`${id}: averages in the class sums`, why.flatMap((_, j) => Array.from({ length: 10 }, (_, i) => mean(net.why[j][i]))), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => sum(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  if (best !== classes[0] || MODES.some((k) => all[k][0] !== off[k][EVERY].best[0])) failed++;
}
same('Kept answers over all photos', MODES.flatMap((k) => kept[k]), MODES.flatMap((k) => m.kept[k]), 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
