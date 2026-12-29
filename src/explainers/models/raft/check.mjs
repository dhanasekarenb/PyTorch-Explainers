// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/raft/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { COLS, DEPTH, FH, FW, PLACES, ROWS, SIDE, apart, buildNet, enlarge, levelSize, lookup, truth } from './data.ts';

const root = new URL('../../../../public/explainers-data/raft/', import.meta.url);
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
const every = (n, step) => Array.from({ length: Math.ceil(n / step) }, (_, i) => i * step);
const thin = (map, rows, cols, dy, dx) => every(rows, dy).flatMap((r) => every(cols, dx).map((c) => map[r * cols + c]));

const model = load('model');
const m = model.meta;
for (const { id } of m.pairs) {
  const p = load(id);
  const net = buildNet(model, p);
  same(`${id}: first layer`, net.first.flat().flatMap((f) => thin(f.raw, 96, 144, 12, 12)), p.get('ref.first').data, 1e-4);
  same(`${id}: instance norm and ReLU`, net.first.flat().flatMap((f) => thin(f.out, 96, 144, 12, 12)), p.get('ref.firstout').data, 1e-3);
  for (const s of [0, 1, 2]) {
    const rows = Array.from({ length: 8 }, (_, i) => p.get(`sum${s}`).data.subarray(i * 5, i * 5 + 5));
    same(`${id}: stage ${s + 1}, input + change`, rows.map((r) => Math.max(0, r[2] + r[3])), rows.map((r) => r[4]), 1e-3);
    const { maps, cols } = net.stages[s];
    same(`${id}: stage ${s + 1}, that value is in the drawn map`, rows.map((r, i) => maps.flat()[i][r[0] * cols + r[1]]), rows.map((r) => r[4]), 0.1);
  }
  const places = every(PLACES, 97).map((i) => ({ row: Math.floor(i / COLS), col: i % COLS }));
  const scores = places.map((q) => net.scores(q));
  same(`${id}: match scores`, scores.flatMap((s) => [...s[0]]), p.get('ref.score').data, 2e-3);
  for (const l of [1, 2, 3]) same(`${id}: match scores, size ${l + 1}`, scores.flatMap((s) => [...s[l]]), p.get(`ref.level${l}`).data, 2e-3);
  const one = net.describe(0, places[2]);
  const two = net.describe(1, places[5]);
  same(`${id}: 128 products give one score`, [one.reduce((t, v, i) => t + v * two[i], 0) / Math.sqrt(DEPTH)], [scores[2][0][places[5].row * COLS + places[5].col]], 1e-4);
  // PyTorch lists the 49 looks column by column.
  const mine = [0, 3, 11].flatMap((s) => {
    const at = every(ROWS, 5).flatMap((row) => every(COLS, 7).map((col) => ({ row, col })));
    const seen = at.map((q) => {
      const sc = net.scores(q);
      return [0, 1, 2, 3].map((l) => lookup(sc, q, net.guessAt(s, q), l));
    });
    return [0, 1, 2, 3].flatMap((l) => Array.from({ length: 49 }, (_, i) => seen.map((v) => v[l][(i % SIDE) * SIDE + Math.floor(i / SIDE)])).flat());
  });
  same(`${id}: looking around the guess, three steps`, mine, p.get('ref.look').data, 6e-3);
  same(`${id}: memory after every update`, Array.from({ length: m.usual }, (_, s) => net.memory(s + 1).flatMap((h) => thin(h, ROWS, COLS, 5, 7))).flat(), p.get('ref.memory').data, 5e-4);
  const spots = every(FH, 13).flatMap((y) => every(FW, 17).map((x) => [x, y]));
  const up = spots.map(([x, y]) => enlarge(net.guess(m.usual), x, y).motion);
  same(`${id}: enlarged motion`, [...up.map((v) => v[0]), ...up.map((v) => v[1])], p.get('ref.up').data, 5e-3);
  const real = spots.map(([x, y]) => truth(p.meta, x, y));
  same(`${id}: true motion`, [...real.map((v) => v[0]), ...real.map((v) => v[1])], p.get('ref.true').data, 1e-3);
  const all = m.usual;
  for (const s of [0, 1, all]) {
    let sum = 0;
    for (let y = 0; y < FH; y++) for (let x = 0; x < FW; x++) sum += apart(enlarge(net.guess(s), x, y).motion, truth(p.meta, x, y));
    same(`${id}: average error of all pixels after ${s} updates`, [sum / (FW * FH)], [p.meta.errors[s][1]], 5e-3);
  }
}
same('Match map sizes', [0, 1, 2, 3].flatMap((l) => Object.values(levelSize(l))), [24, 36, 12, 18, 6, 9, 3, 4], 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
