// What the page computes for SAM against PyTorch. Run: node src/explainers/models/sam/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { codeAll, inside, maskAt, pairAt, part, pixelOf } from './model.ts';

const root = new URL('../../../../public/explainers-data/sam/', import.meta.url);
const open = (n) => {
  const b = readFileSync(new URL(`${n}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${n}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
const same = (name, a, c, tol) => {
  let worst = a.length === c.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const sum = (a) => a.reduce((t, v) => t + v, 0);
const m = open('model');
const totals = [0, 0, 0];
for (const { id } of m.meta.photos) {
  const p = open(id);
  const s = p.meta;
  same(`${id}: areas of the masks`, s.points.flatMap((_, i) => [0, 1, 2].map((k) => sum(maskAt(p, i * 3 + k)))), p.get('ref.area').data, 0);
  const pairs = s.points.map((_, i) => pairAt(p, i));
  same(`${id}: areas with a second point`, pairs.map(sum), p.get('ref.pairArea').data, 0);
  const asked = s.points.map((_, i) => i).filter((i) => i !== s.first && inside(p, pairs[s.first], i));
  const got3 = [asked.length, asked.filter((i) => !inside(p, pairs[i], i)).length, asked.filter((i) => inside(p, pairs[i], s.first)).length];
  same(`${id}: places given up`, got3, [s.asked, s.obeyed, s.keptFirst], 0);
  got3.forEach((v, i) => (totals[i] += v));
  // Row 1 is an empty point that the library adds when there is no box.
  same(`${id}: the point as 256 numbers`, codeAll(m, s.points[s.first], 'yes'), part(p, 'ref.code', 0), 1e-4);
  const cells = p.get('up').shape[1] * p.get('up').shape[2];
  const got = [];
  for (let k = 0; k < 3; k++) for (let c = 0; c < cells; c++) got.push(sum(pixelOf(p, s.first, k, c).map((q) => q.adds)));
  same(`${id}: mask pixels`, got, p.get('ref.logits').data, 0.02);
  const input = p.get('scoreIn').data;
  same(`${id}: scores`, [0, 1, 2].map((k) => sum(part(m, 'score.w', k + 1).map((w, i) => w * input[i])) + m.get('score.b').data[k + 1]), part(p, 'scores', s.first), 1e-4);
  const px = p.get('pixels').data;
  same(`${id}: patch times filters`, m.meta.filters.map((_, k) => sum(part(m, 'filters', k).map((w, i) => w * px[i])) + m.get('filterBias').data[k]), m.meta.filters.map((_, k) => part(p, 'patch', k, s.place[0])[s.place[1]]), 2e-3);
  const shares = Array.from({ length: 12 }, (_, l) => sum(part(p, 'shares', l)));
  if (!shares.every((v) => v > 0 && v < 1.002)) failed++;
  console.log(`     ${id}: shares that fall on the photo, per layer: ${shares.map((v) => v.toFixed(2)).join(' ')}`);
}
same('counts of all photos', totals, [m.meta.totals.asked, m.meta.totals.obeyed, m.meta.totals.keptFirst], 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
