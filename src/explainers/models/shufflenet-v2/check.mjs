// The page's sums and channel paths against the values saved from PyTorch. Run: node src/explainers/models/shufflenet-v2/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { HALF, ROWS, buildNet, cellAt, follow, reach, relu, rowAfter, rowBefore, shuffled, total } from './data.ts';

const root = new URL('../../../../public/explainers-data/shufflenet-v2/', import.meta.url);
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
const add = (a) => Array.from(a).reduce((t, v) => t + v, 0);
const upTo = (n) => Array.from({ length: n }, (_, i) => i);

const model = load('model');
const m = model.meta;
m.stages.forEach((s, k) => {
  const n = s.channels;
  same(`Stage ${k + 2}: shuffle rule as torchvision's channel_shuffle`, upTo(n).map((p) => shuffled(p, n)), Array.from(model.get(`order${k}`).data), 0);
  // Every drawn line is a real path, and the drawn rows split into the same halves as the real places.
  same(`Stage ${k + 2}: drawn lines are real paths`, upTo(s.units).flatMap((u) => upTo(ROWS).map((r) => shuffled(m.places[k][u][r], n))), upTo(s.units).flatMap((u) => upTo(ROWS).map((r) => m.places[k][u + 1][rowAfter(r)])), 0);
  same(`Stage ${k + 2}: drawn rows rest or work like their places`, m.places[k].slice(0, -1).flatMap((p) => p.map((v) => Number(v >= n / 2))), m.places[k].slice(0, -1).flatMap(() => upTo(ROWS).map((r) => Number(r >= HALF))), 0);
  for (const kind of ['with', 'without'])
    same(`Stage ${k + 2}: how far news gets, ${kind} shuffle, from every place`, upTo(n).flatMap((c) => reach(n, c, s.units - 1, kind === 'with').map(total)), Array.from(model.get(`reach${k}.${kind}`).data), 0);
  same(`Stage ${k + 2}: weights of the working half`, s.params.slice(1), s.params.slice(1).map(() => 2 * (n / 2) ** 2 + 9 * (n / 2)), 0);
});
same('Rows: before undoes after', upTo(ROWS).map((r) => rowBefore(rowAfter(r))), upTo(ROWS), 0);

for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const raw = net.parts.flatMap((c) => upTo(49).map((i) => add(c.map((a) => a[Math.floor(i / 7) * 16 * 112 + (i % 7) * 16]))));
  same(`${id}: conv1`, raw, p.get('ref.conv1').data, 2e-4);
  same(`${id}: rescale, relu and pool`, net.pool.flatMap((a) => upTo(49).map((i) => a[Math.floor(i / 7) * 8 * 56 + (i % 7) * 8])), p.get('ref.pool').data, 2e-4);

  // A followed channel is the same picture in every unit that carries it.
  const [a, b] = [[], []];
  m.stages.forEach((s, k) =>
    upTo(s.units).forEach((u) =>
      upTo(ROWS).forEach((r) => {
        const path = follow(s.units, u, r);
        if (path.rows[u - path.born] !== r) failed++;
        path.rows.forEach((row, i) => (a.push(...net.stages[k][path.born + i].out[row]), b.push(...net.stages[k][path.born].out[path.rows[0]])));
      }),
    ),
  );
  same(`${id}: followed channels do not change`, a, b, 2e-3);

  const hows = net.stages.flatMap((s, k) => s.flatMap((u, i) => u.how.map((h, j) => ({ h, k, i, j, out: u.out[rowAfter(j)], side: m.stages[k].side }))));
  same(`${id}: untouched rows have no work`, hows.map(({ h }) => Number(!h)), hows.map(({ i, j }) => Number(i > 0 && j < HALF)), 0);
  const work = hows.filter((x) => x.h);
  const mixes = work.flatMap(({ h }) => [h.last, ...(h.first ? [h.first] : [])]);
  const sum = (x) => add(x.values.map((v, i) => v * x.weights[i])) + x.rest;
  same(`${id}: 1x1 sums`, mixes.map(sum), mixes.map((x) => x.z), 1e-3);
  same(`${id}: first 1x1 gives the marked window cell`, work.filter(({ h }) => h.first).map(({ h }) => relu(h.first)), work.filter(({ h }) => h.first).map(({ h }) => h.deep.window[h.deep.at]), 1e-3);
  same(`${id}: 3x3 sums`, work.map(({ h }) => add(h.deep.window.map((v, i) => v * h.deep.weights[i]))), work.map(({ h }) => h.deep.z), 1e-3);
  same(`${id}: 3x3 result is the largest term of the last 1x1`, work.map(({ h }) => h.deep.z * h.deep.slope + h.deep.shift), work.map(({ h }) => h.last.values[0]), 1e-3);
  same(`${id}: last 1x1 gives the new value`, work.map(({ h }) => relu(h.last)), work.map(({ h }) => h.value), 1e-3);
  same(`${id}: that value is in the drawn channel`, work.map(({ h, out, side }) => out[h.row * side + h.col]), work.map(({ h }) => h.value), 1e-3);
  // The whole 3×3 map, not only the shown cell.
  const [mine, saved] = [[], []];
  for (const { h, side } of work) {
    const from = Math.sqrt(h.before.length);
    const step = from / side;
    h.after.forEach((v, i) => {
      const [r, c] = [Math.floor(i / side) * step - 1, (i % side) * step - 1];
      mine.push(add(upTo(9).map((q) => cellAt(h.before, from, r + Math.floor(q / 3), c + (q % 3)) * h.deep.weights[q])) * h.deep.slope + h.deep.shift);
      saved.push(v);
    });
  }
  same(`${id}: 3x3 at every place of its map`, mine, saved, 5e-3);

  same(`${id}: conv5 sums`, net.last.map((l) => sum(l.mix)), net.last.map((l) => l.mix.z), 1e-3);
  same(`${id}: conv5 values`, net.last.flatMap((l) => [relu(l.mix), l.map[l.row * 7 + l.col]]), net.last.flatMap((l) => [l.value, l.value]), 1e-3);
  const { why, expSum, probs, off, classes } = p.meta;
  same(`${id}: averages of the conv5 maps`, why.flatMap((_, j) => upTo(8).map((i) => add(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)) / 49)), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  same(`${id}: a run for every unit`, off.one.map((s) => s.length), m.stages.map((s) => s.units), 0);
  const runs = [...off.one.flat(), ...off.stage];
  same(`${id}: runs agree about the first answer`, runs.filter((r) => r.best[0] === classes[0]).map((r) => r.best[1]).concat(0), runs.filter((r) => r.best[0] === classes[0]).map((r) => r.probs[0]).concat(0), 1e-6);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
