// What the page computes for YOLOX-Tiny against PyTorch. Run: node src/explainers/models/yolo/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { SCALES, answer, boxAt, candidates, scoreAt, silu, solve, whereIs } from './model.ts';

const root = new URL('../../../../public/explainers-data/yolo/', import.meta.url);
const open = (n) => {
  const b = readFileSync(new URL(`${n}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${n}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
const m = open('model');
let failed = 0;
const worst = {};
const same = (name, a, b, tol) => {
  const d = Number.isFinite(a) && Number.isFinite(b) ? Math.abs(a - b) : Infinity;
  const w = (worst[name] ??= { d: 0, n: 0, tol });
  w.n++;
  w.d = Math.max(w.d, d);
};
const dot = (w, v) => v.reduce((t, x, i) => t + x * w[i], 0);
const row = (p, name, ...at) => {
  const { data, shape } = p.get(name);
  const n = shape.slice(at.length).reduce((a, b) => a * b, 1);
  const i = at.reduce((t, v, k) => t * shape[k] + v, 0);
  return data.subarray(i * n, i * n + n);
};
for (const { id } of m.meta.photos)
  for (const scale of SCALES) {
    const p = open(`${id}-${scale}`);
    const s = p.meta;
    for (const list of Object.values(s.sums)) for (const c of list) same('cells of the maps', solve(c).out, c.out, 2e-4);
    s.sums.stem.forEach((c, k) => {
      // The first layer straight from the photo's pixels, cut into four.
      const px = row(p, 'patch', k);
      const w = row(m, 'stem', k);
      for (let i = 0; i < 9; i++) {
        let t = 0;
        for (let q = 0; q < 4; q++) for (let ch = 0; ch < 3; ch++) t += px[ch * 36 + (Math.floor(i / 3) * 2 + (q % 2)) * 6 + (i % 3) * 2 + (q >> 1)] * w[(q * 3 + ch) * 9 + i];
        same('first layer from pixels', t, c.parts[i], 2e-3);
      }
    });
    const all = candidates(p);
    m.meta.subsets.forEach((use, k) => {
      const got = answer(all, [0, 1, 2].map((g) => use.includes(g)), m.meta.limits).kept;
      same('number of answers, all choices of grids', got.length, s.ref[k].length, 0);
      s.ref[k].forEach(([place, label, score, ...box], i) => {
        const g = got[i];
        same('place and class', (g?.anchor ?? -1) * 100 + (g?.label ?? 0), place * 100 + label, 0);
        same('score', g?.score, score, 2e-4);
        box.forEach((v, j) => same('box in pixels', g?.box[j], v, 0.1));
      });
      if (!k) same('places above the limit', answer(all, [true, true, true], m.meta.limits).strong.length, s.strong, 0);
    });
    s.keep.forEach((place, i) => {
      const g = whereIs(place).grid;
      const [r, c] = [row(p, 'feat.reg', i), row(p, 'feat.cls', i)];
      const want = row(p, 'ref.raw', i);
      for (let k = 0; k < 4; k++) same('box numbers from 96 values', dot(row(m, 'w.reg', g, k), r) + row(m, 'b.reg', g)[k], want[k], 1e-4);
      same('"something here" from 96 values', dot(row(m, 'w.obj', g), r) + m.get('b.obj').data[g], want[4], 1e-4);
      const at = scoreAt(p, place);
      same('class score from 96 values', dot(row(m, 'w.cls', g, at.label), c) + row(m, 'b.cls', g)[at.label], want[5], 2e-3);
      same('saved numbers', at.obj, want[4], 1e-3);
      same('saved numbers', boxAt(p, place).w, want[2], 1e-3);
    });
  }
same('SiLU', silu(1), 0.7310586, 1e-6);
for (const [name, { d, n, tol }] of Object.entries(worst)) {
  if (!(d <= tol)) failed++;
  console.log(`${d <= tol ? 'ok  ' : 'FAIL'} ${name}: ${n} values, largest difference ${d.toExponential(1)}`);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
