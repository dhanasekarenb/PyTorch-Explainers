// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/swin3d/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { NUMBERS, SEATS, SHIFT, STEP, STEPS, WIN, buildNet, drawnSide, place, reach, shareOf, slice, token, windowOf } from './data.ts';

const root = new URL('../../../../public/explainers-data/swin3d/', import.meta.url);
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
same('Lists of 32 numbers per head', m.blocks.map((b) => b.heads * NUMBERS), m.blocks.map((b) => b.dim), 0);
same('Every second block shifts, not in space at the end', m.blocks.flatMap((b) => b.shift), m.blocks.flatMap((b, i) => SHIFT.map((s, a) => (i % 2 && (a === 0 || b.side > 7) ? s : 0))), 0);
// Which tokens change after each block, token by token, against real runs with one patch turned grey.
for (const mode of ['on', 'none']) {
  const bits = model.get(`reach.${mode}`).data;
  const real = [];
  for (const v of bits) for (let k = 7; k >= 0; k--) real.push((v >> k) & 1);
  const ours = reach(m.blocks, 4, STEP, mode).flatMap((a) => [...a]);
  same(`Reach of the middle token, shift ${mode}`, ours, real.slice(0, ours.length), 0);
  console.log('    ', reach(m.blocks, 4, STEP, mode).map((a) => `${(shareOf(a) * 100).toFixed(1)}%`).join(' '));
}
for (const { id } of m.clips) {
  const p = load(id);
  const { examples: ex, why, probs, expSum, patch, merged, runs } = p.meta;
  const net = buildNet(model, p);
  const s = p.get('patch.sums').data;
  same(`${id}: patch sum and layer norm`, [add([...s]) + patch.bias, dot([...p.get('patch.values').data], [...p.get('patch.weights').data]), patch.sum * patch.slope + patch.shift], [patch.sum, s[patch.color * 2 + patch.part], patch.value], 1e-3);
  same(`${id}: match`, ex.flatMap((e) => [dot(e.match.q, e.match.k) + e.match.rest, e.match.sum / Math.sqrt(NUMBERS) + e.match.pos]), ex.flatMap((e) => [e.match.sum, e.match.score]), 2e-3);
  same(`${id}: share`, ex.map((e) => Math.exp(e.match.score) / e.match.expSum), ex.map((e) => e.match.share), 1e-5);
  same(`${id}: mix`, ex.map((e) => dot(e.mix.shares, e.mix.values) + e.mix.rest), ex.map((e) => e.mix.value), 1e-3);
  same(`${id}: MLP and shortcut`, ex.flatMap((e) => [dot(e.mlp.values, e.mlp.weights) + e.mlp.rest + e.mlp.bias, e.mlp.sum + e.mlp.before]), ex.flatMap((e) => [e.mlp.sum, e.mlp.value]), 1e-3);
  const late = ex.map((e, i) => ({ e, i, b: m.blocks[i] })).filter(({ b }) => b.side < 56);
  same(`${id}: MLP results in the drawn maps, in shares of their range`, late.map(({ e, i, b }) => { const c = place(1, b.side); const map = net.out[i][m.stage[b.stage].indexOf(e.mlp.chan)]; return (slice(map, drawnSide(b.side), STEP)[c * b.side + c] - e.mlp.value) / Math.max(...net.out[i].flatMap((a) => [...a].map(Math.abs))); }), late.map(() => 0), 5e-3);
  same(`${id}: merging`, merged.map((g) => add(g.sums)), merged.map((g) => g.value), 1e-3);
  // Shares fill the window and nothing outside the clip.
  const sums = [];
  const bounds = [];
  const outside = [];
  m.blocks.forEach((b, i) => {
    for (let t = 0; t < STEPS; t++)
      for (let who = 0; who < 9; who++) {
        const look = net.look(i, who, t);
        const o = windowOf(token(who, t, b.side), b.shift);
        sums.push(add([...look]));
        bounds.push((SEATS * Math.max(...look)) / 510);
        outside.push(add([...look].filter((_, k) => { const at = [o[0] + Math.floor(k / 49), o[1] + (Math.floor(k / WIN[2]) % WIN[1]), o[2] + (k % WIN[2])]; return at[0] < 0 || at[0] >= STEPS || at.slice(1).some((v) => v < 0 || v >= b.side); })));
      }
  });
  // A share is stored as 0 to 255 parts of the largest one, so each can be off by half a part.
  same(`${id}: shares add up to 1, in shares of what 8 bits allow`, sums.map((v, k) => (v - 1) / bounds[k]), sums.map(() => 0), 1);
  same(`${id}: no share outside the clip`, outside, outside.map(() => 0), 1e-9);
  same(`${id}: the best key is in the window`, ex.flatMap((e, i) => { const o = windowOf(token(4, STEP, m.blocks[i].side), m.blocks[i].shift); return e.key.map((v, a) => Number(v >= o[a] && v < o[a] + WIN[a])); }), ex.flatMap(() => [1, 1, 1]), 0);
  same(`${id}: class scores add up`, why.map((w) => dot(w.average, w.weight) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: the run with all shifts is the normal one`, runs.on.probs, probs, 1e-5);
  same(`${id}: seats`, [net.look(0, 4, 8).length], [SEATS], 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
