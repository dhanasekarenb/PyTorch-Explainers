// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/deeplabv3/check.mjs
import { checkAnswer, done, loader, pairs, same } from '../fcn/check.mjs';
import { mixAt, nineAt } from '../fcn/seg.ts';
import { buildNet, placesInside } from './data.ts';

const load = loader('deeplabv3');
const model = load('model');
const m = model.meta;
const get = (n) => model.get(n).data;
for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const { rows, cols } = net;
  net.runs.forEach((s, i) => checkAnswer(`${id}, ${i ? `without branch ${i}` : 'full model'}`, p, i ? `off${i - 1}` : 'all', s, p.meta.runs[i].counts, 1e-3));
  const cells = pairs(p.get('ref.cells').data);
  const at = (maps) => cells.flatMap((c) => maps.map((x) => x[c.row * cols + c.col]));
  same(`${id}: branches after batch norm and relu`, at(net.branch), p.get('ref.branch').data, 1e-3);
  same(`${id}: the joining 1×1, added up from five branches`, at(net.project), p.get('ref.project').data, 1e-3);
  same(`${id}: the last 3×3 after batch norm and relu`, at(net.last), p.get('ref.head').data, 1e-3);
  const k = (c) => c.row * cols + c.col;
  const mix = (inputs, w, i, b, z, c) => mixAt(inputs, get(w).subarray(i * 10, i * 10 + 10), b, z, k(c)).rest;
  same(`${id}: 1×1 branch, the maps that are not shown`, cells.flatMap((c) => [0, 1].map((i) => mix(net.deep, 'one.weight', i, 0, net.branchZ[i][k(c)], c))), p.get('ref.oneRest').data, 2e-3);
  const n = rows * cols;
  same(`${id}: class sums, the maps that are not shown`, cells.flatMap((c) => Array.from({ length: 21 }, (_, q) => mix(net.last, 'class.weight', q, get('class.bias')[q], net.runs[0].data[q * n + k(c)], c))), p.get('ref.classRest').data, 2e-3);
  const means = Array.from(p.get('average.in').data, (v) => Float32Array.of(v));
  same(`${id}: averages of the drawn maps`, net.deep.map((x) => x.reduce((t, v) => t + v, 0) / n), means.map((v) => v[0]), 1e-3);
  same(`${id}: average branch, the maps that are not shown`, [0, 1].map((i) => mixAt(means, get('average.weight').subarray(i * 10, i * 10 + 10), 0, net.branchZ[8 + i][0], 0).rest), p.get('ref.averageRest').data, 1e-3);
  const w9 = (name, i) => get(name).subarray(i * 9, i * 9 + 9);
  same(`${id}: filters with gaps, the maps that are not shown`, [0, 1, 2, 3, 4, 5].flatMap((i) => cells.map((c) => nineAt(net.deep[m.gapPair[i >> 1][i % 2]], net.branchZ[2 + i], w9('gap.weight', i), rows, cols, m.gaps[i >> 1], c).rest)), p.get('ref.gapRest').data, 2e-3);
  same(`${id}: last 3×3, the maps that are not shown`, m.last.flatMap((_, i) => cells.map((c) => nineAt(net.project[m.pair[i]], net.lastZ[i], w9('head.weight', i), rows, cols, 1, c).rest)), p.get('ref.headRest').data, 2e-3);
  same(
    `${id}: places inside the map, by counting`,
    m.gaps.map((g) => placesInside(rows, cols, g)),
    m.gaps.map((g) => {
      let t = 0;
      for (let row = 0; row < rows; row++) for (let col = 0; col < cols; col++) t += nineAt(net.deep[0], net.branchZ[0], new Float32Array(9), rows, cols, g, { row, col }).cells.filter((c) => c.inside).length;
      return t / n;
    }),
    1e-9,
  );
}
done();
