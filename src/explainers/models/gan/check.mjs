// The browser's GAN against PyTorch's. Run: node src/explainers/models/gan/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { checkSums } from '../vae/sums.mjs';
import { chance, cost, forge, judge, scoreOf } from './model.ts';

const root = new URL('../../../../public/explainers-data/gan/', import.meta.url);
const b = readFileSync(new URL('model.bin', root));
const p = readPack(JSON.parse(readFileSync(new URL('model.json', root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
let failed = 0;
const same = (name, a, c, tol) => {
  let worst = a.length === c.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
for (const { name } of p.meta.rounds) {
  const made = [];
  const scores = [[], []];
  for (let j = 0; j < 4; j++) {
    const g = forge(p, name, p.get('noise').data.slice(j * 16, j * 16 + 16));
    const pic = g[2].out.d;
    for (let r = 0; r < 28; r += 3) for (let c = 0; c < 28; c += 3) made.push(pic[r * 28 + c]);
    const d = judge(p, name, pic);
    scores[0].push(scoreOf(d));
    scores[1].push(scoreOf(judge(p, name, p.get('ref.real').data.slice(j * 784, j * 784 + 784).map((v) => v / 255))));
    if (!j) checkSums(p, [...g, ...d], (n, a, c) => same(`${name}, ${n}`, a, c, 2e-3));
  }
  same(`${name}: forged pictures`, made, p.get(`${name}.ref.made`).data, 1e-3);
  same(`${name}: scores`, scores.flat(), p.get(`${name}.ref.judge`).data, 1e-3);
}
const s = [-30, -2, -0.1, 0, 0.4, 3, 20];
same('losses from scores', s.map(cost), s.map((v) => -Math.log(chance(v))), 1e-6);
const size = (names) => names.reduce((t, n) => t + p.get(`r0.${n}`).data.length, 0);
// Batch norm has two learned numbers per map; the pack stores them folded into slope and shift.
same('learned numbers', [size(['g1.weight', 'g1.slope', 'g1.shift', 'g2.weight', 'g2.slope', 'g2.shift', 'g3.weight', 'g3.bias']), size(['d1.weight', 'd1.bias', 'd2.weight', 'd2.bias', 'd3.weight', 'd3.bias'])], [p.meta.forger, p.meta.detective], 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
