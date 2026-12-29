// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/retinanet/check.mjs
import { sigmoid } from '../ssd/boxes.ts';
import { answers, done, load, same, sums } from '../ssd/checking.mjs';
import { buildRetina, lossOf } from './data.ts';

const model = load('retinanet/model');
const m = model.meta;
const rule = { ...m.limits, by: 'level' };
for (const { id } of m.photos) {
  const p = load(`retinanet/${id}`);
  const s = buildRetina(model, p, id);
  const at = [...p.get('run.anchor').data.slice(0, 200)];
  same(`${id}: number of boxes`, [s.levels.reduce((t, l) => t + l.rows * l.cols * l.per, 0)], [p.meta.boxes], 0);
  same(`${id}: preset boxes`, at.flatMap((a) => s.preset(a)), p.get('ref.preset').data, 1e-3);
  same(`${id}: moved boxes`, at.flatMap((a) => s.boxOf(a, s.run.moveOf(a))), p.get('ref.box').data, 2e-2);
  for (const [name, of] of [['run', s.run], ['flat', s.flat]]) {
    same(`${id} ${name}: number of candidates`, [of.all.length], [p.meta.pairs[name]], 0);
    m.settings.forEach((l, i) => answers(`${id} ${name}`, of.all, l, rule, p.get(`${name}.answer${i}`)));
    // The best class of the best box of a cell is what the board draws.
    const best = s.levels.map(() => new Map());
    for (const c of of.all) {
      const l = s.levels[c.level];
      const cell = Math.floor((c.anchor - l.start) / l.per);
      best[c.level].set(cell, Math.max(c.score, best[c.level].get(cell) ?? 0));
    }
    const pairs = best.flatMap((b, k) => [...b].map(([cell, v]) => [of.cells[k].score[cell], v]));
    same(`${id} ${name}: best score of each cell`, pairs.map((v) => v[0]), pairs.map((v) => v[1]), 1e-4);
  }
  for (let k = 0; k < 3; k++) {
    const n = s.merged[k][0].data.length;
    const step = Math.floor(n / 60);
    same(`${id}: pyramid level ${k + 1}, side plus above`, s.merged[k].flatMap((g) => Array.from({ length: 60 }, (_, i) => g.data[i * step])), p.get(`ref.merged${k}`).data, 5e-3);
  }
  sums(id, [...p.meta.sums.cols, ...p.meta.sums.lateral, ...p.meta.sums.maps].flat());
  const picks = p.get('run.pick.anchor').data;
  const logits = p.get('run.pick.logits').data;
  const tops = [...picks].map((_, i) => Math.max(...logits.subarray(i * 91, i * 91 + 91)));
  const parts = p.get('run.pick.parts').data;
  same(`${id}: nine subtotals and the bias give the class score`, tops.map((_, i) => parts.subarray(i * 10, i * 10 + 10).reduce((t, v) => t + v, 0)), tops, 1e-2);
  const first = new Map();
  for (const c of s.run.all) if (!first.has(c.anchor)) first.set(c.anchor, c.score);
  same(`${id}: sigmoid gives the saved share`, tops.map(sigmoid), [...picks].map((a) => first.get(a)), 1e-5);
  const ls = p.meta.loss;
  const mine = m.gammas.map((g) => lossOf(p, g));
  const near = (name, a, b) => same(`${id}: ${name}`, a.map((v, i) => (b[i] ? v / b[i] : v)), b.map((v) => (v ? 1 : 0)), 2e-3);
  near('loss of all "no" answers for six gammas', mine.map((l) => l.noLoss), ls.sums[0]);
  near('loss of all "yes" answers for six gammas', mine.map((l) => l.yes.loss), ls.sums[1]);
  same(`${id}: how many "no" answers`, [mine[0].no.reduce((t, g) => t + g.count, 0)], [ls.no], 0);
}
done();
