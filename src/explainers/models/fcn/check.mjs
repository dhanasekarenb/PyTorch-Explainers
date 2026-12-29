// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/fcn/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { buildNet } from './data.ts';
import { COLORS, contrast, finish, labels, mixAt, nineAt, scoresAt, softmax } from './seg.ts';

export const loader = (folder) => (p) => {
  const root = new URL(`../../../../public/explainers-data/${folder}/`, import.meta.url);
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
export const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  const ok = worst <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
export const pairs = (a) => Array.from({ length: a.length / 2 }, (_, i) => ({ row: a[i * 2], col: a[i * 2 + 1] }));
/** Enlarging, softmax and the winner of every pixel, for one run. `tol` is for its scores. */
export const checkAnswer = (name, p, key, scores, counts, tol) => {
  const at = pairs(p.get(`ref.${key}.at`).data);
  const got = at.map((c) => scoresAt(scores, c));
  same(`${name}: enlarged scores`, got.flat(), p.get(`ref.${key}.score`).data, tol);
  same(`${name}: softmax`, got.map(softmax).flat(), p.get(`ref.${key}.share`).data, tol);
  const all = scores.h * scores.w;
  same(`${name}: share of the photo each class wins`, labels(scores).counts.map((c) => c / all), counts.map((c) => c / all), 1e-3);
};
export const done = () => {
  console.log(failed ? `${failed} failed` : 'All match PyTorch.');
  process.exit(failed ? 1 : 0);
};

if (process.argv[1] === new URL(import.meta.url).pathname) {
  const load = loader('fcn');
  const model = load('model');
  const m = model.meta;
  same('Class colours stand out on the light and the dark board', COLORS.map((c) => Math.min(3, contrast(c, '#fafafa'), contrast(c, '#14181f'))), COLORS.map(() => 3), 0);
  same('Class colours are all different', [new Set(COLORS).size], [21], 0);
  for (const { id } of m.photos) {
    const p = load(id);
    const net = buildNet(model, p);
    for (const r of p.meta.runs) checkAnswer(`${id} at ${r.side}`, p, `s${r.side}`, net.runs[r.side], r.counts, r.side === 780 ? 0.12 : 1e-3);
    const cells = pairs(p.get('ref.cells').data);
    const { rows, cols, data } = net.runs[520];
    const w = model.get('head.weight').data;
    const deep = net.columns[5].maps;
    same(`${id}: head values after batch norm and relu`, cells.flatMap((c) => net.head.map((h) => h[c.row * cols + c.col])), p.get('ref.head').data, 1e-3);
    same(`${id}: 3×3 sums, the maps that are not shown`, cells.flatMap((c) => net.headZ.map((z, i) => nineAt(deep[m.pair[i]], z, w.subarray(i * 9, i * 9 + 9), rows, cols, 1, c).rest)), p.get('ref.headRest').data, 2e-3);
    const cw = model.get('class.weight').data;
    const bias = model.get('class.bias').data;
    same(`${id}: class sums, the maps that are not shown`, cells.flatMap((c) => Array.from({ length: 21 }, (_, k) => mixAt(net.head, cw.subarray(k * 10, k * 10 + 10), bias[k], data[(k * rows + c.row) * cols + c.col], c.row * cols + c.col).rest)), p.get('ref.classRest').data, 2e-3);
    // The filters with gaps: the exporter checks the split-up run against the model; here the shown line must be finite and add up.
    m.gap.forEach((g, i) => {
      const [a, z] = [p.get(`gap${i}.in`), p.get(`gap${i}.z`)];
      const [gr, gc] = a.shape;
      const some = [[0, 0], [gr >> 1, gc >> 1], [gr - 1, gc - 1]].map(([row, col]) => nineAt(a.data, z.data, model.get('gap.weight').data.subarray(i * 9, i * 9 + 9), gr, gc, g.gap, { row, col }));
      same(`${id}: stage ${i + 1} filter, the maps that are not shown`, some.map((s) => s.rest), p.get(`ref.gap${i}`).data, 2e-3);
      same(`${id}: stage ${i + 1} filter, value`, some.map((s) => finish(s.z, model.get('gap.line').data.subarray(i * 2, i * 2 + 2))), p.get(`ref.gapValue${i}`).data, 1e-3);
    });
  }
  done();
}
