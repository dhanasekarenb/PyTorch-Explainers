// The browser's U-Net against PyTorch's. Run: node src/explainers/models/unet/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { STEPS, countCells, layerName, runUNet } from './model.ts';
import { readConv, readGrow } from './nn.ts';

const root = new URL('../../../../public/explainers-data/unet/', import.meta.url);
const b = readFileSync(new URL('model.bin', root));
const p = readPack(JSON.parse(readFileSync(new URL('model.json', root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const m = p.meta;
let failed = 0;
const say = (ok, text) => {
  if (!ok) failed++;
  console.log(ok ? 'ok  ' : 'FAIL', text);
};
const same = (name, a, c, tol) => {
  let worst = a.length === c.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  say(worst <= tol, `${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const every = (d, side, n) => Array.from({ length: Math.ceil(side / n) ** 2 }, (_, i) => d[Math.floor(i / Math.ceil(side / n)) * n * side + (i % Math.ceil(side / n)) * n]);
const cuts = Object.keys(m.runs);
m.examples.forEach((ex, j) => {
  const x = p.get(`x${j}`).data;
  const run = runUNet(p, x);
  const mid = STEPS.map((s) => {
    const o = run.out[s.key];
    const got = [];
    for (let c = 0; c < o.c; c += 3) got.push(...every(o.d.subarray(c * o.h * o.w, (c + 1) * o.h * o.w), o.h, 7));
    return got;
  });
  same(`picture ${j + 1}, every layer`, mid.flat(), STEPS.flatMap((_, n) => [...p.get(`mid${j}.${n}`).data]), 2e-3);
  same(`picture ${j + 1}, scores`, every(run.score, m.side, 5), p.get(`ref${j}`).data, 2e-3);
  for (const c of ['0', '1', '2', '012']) same(`picture ${j + 1}, scores with bridges ${c} cut`, every(runUNet(p, x, new Set([...c].map(Number))).score, m.side, 5), p.get(`ref${j}.${c}`).data, 2e-3);
  const found = cuts.map((c) => countCells(runUNet(p, x, new Set([...c].map(Number))).score, m.side).count);
  say(found.every((n, i) => n === ex.found[cuts[i]]), `picture ${j + 1}, cells counted for all ${cuts.length} ways to cut: ${found}`);
  // The sums a card shows give the value in the map.
  const got = [];
  const want = [];
  for (const s of STEPS)
    for (let t = 0; t < 6; t++) {
      const o = run.out[s.key];
      const [c, row, col] = [(t * 5) % o.c, (t * 7) % o.h, (t * 11 + 3) % o.w];
      if (s.role === 'up') {
        const from = run.out[s.level === 2 ? 'down3.two' : `up${s.level + 1}.two`];
        got.push(readGrow(from, p.get(`up.${s.level}.weight`).data, o.c, 2, 2, 0, c, row, col).reduce((a, q) => a + q.adds, p.get(`up.${s.level}.bias`).data[c]));
      } else {
        const n = layerName(s);
        const z = readConv(run.read[s.key], p.get(n.conv).data, 3, 1, 1, c, row, col).reduce((a, q) => a + q.adds, 0);
        got.push(Math.max(0, z * p.get(`${n.norm}.slope`).data[c] + p.get(`${n.norm}.shift`).data[c]));
      }
      want.push(o.d[(c * o.h + row) * o.w + col]);
    }
  same(`picture ${j + 1}, sums in the cards`, got, want, 1e-4);
});
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
