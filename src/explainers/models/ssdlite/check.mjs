// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/ssdlite/check.mjs
import { relu6 } from '../mobilenet-v2/data.ts';
import { softmax } from '../ssd/boxes.ts';
import { answers, done, load, same, sums } from '../ssd/checking.mjs';
import { buildLite, depthSum, twoSum } from './data.ts';

const model = load('ssdlite/model');
const m = model.meta;
const rule = { ...m.limits, by: 'class' };
const add = (a) => a.reduce((t, v) => t + v, 0);
same('3,234 preset boxes', [add(m.levels.map((l) => l.rows * l.cols * l.per))], [3234], 0);
// Costs: PyTorch's counts against the sizes the page states.
const h = m.cost.heads;
const cells = m.levels.map((l) => l.rows * l.cols);
same('weights, two steps', h.map((c, k) => 2 * 9 * m.levels[k].channels + m.levels[k].channels * add(c.out)), h.map((c) => c.lite.weights), 0);
same('multiplications, two steps', h.map((c, k) => (18 * m.levels[k].channels + m.levels[k].channels * add(c.out)) * cells[k]), h.map((c) => c.lite.mults), 0);
same('multiplications, normal filters', h.map((c, k) => 9 * m.levels[k].channels * add(c.out) * cells[k]), h.map((c) => c.normal.mults), 0);
same('multiplications, SSD', h.map((c) => 9 * c.ssdMap[0] * add(c.ssdOut) * c.ssdMap[1] * c.ssdMap[2]), h.map((c) => c.ssd.mults), 0);
same('all heads together', ['lite', 'ssd'].map((w) => add(h.map((c) => c[w].mults))), ['lite', 'ssd'].map((w) => m.cost.whole[w].head.mults), 0);
same("torchvision's published billions", ['lite', 'ssd'].map((w) => (m.cost.whole[w].head.mults + m.cost.whole[w].backbone.mults) / 1e9), ['lite', 'ssd'].map((w) => m.published[w].ops), 1e-3);
for (const { id } of m.photos) {
  const p = load(`ssdlite/${id}`);
  const s = buildLite(model, p, id);
  const at = [...p.get('ref.at').data];
  same(`${id}: preset boxes`, at.flatMap((a) => s.preset(a)), p.get('ref.preset').data, 1e-3);
  same(`${id}: moved boxes`, at.flatMap((a) => s.boxOf(a, s.moves.subarray(a * 4, a * 4 + 4))), p.get('ref.box').data, 2e-3);
  same(`${id}: number of candidates`, [s.all.length], [p.meta.pairs], 0);
  m.settings.forEach((l, i) => answers(id, s.all, l, rule, p.get(`run.answer${i}`)));
  m.settings.forEach((l, i) => answers(`${id} without neighbours`, s.alone, l, rule, p.get(`alone.answer${i}`)));
  sums(id, [...p.meta.sums.cols, ...p.meta.sums.used].flat());
  m.levels.forEach((l, k) => {
    const ref = p.get(`ref.filtered${k}`);
    const step = Math.max(1, Math.floor((l.rows * l.cols) / 40));
    same(`${id}: map ${k + 1} through its own filters`, s.filtered[k].flatMap((f) => Array.from({ length: ref.shape[1] }, (_, i) => f[i * step])), ref.data, 2e-3);
  });
  const picks = p.get('run.pick.anchor').data;
  const row = (i) => p.get('run.pick.logits').data.subarray(i * 91, i * 91 + 91);
  const two = p.meta.two;
  same(`${id}: softmax gives the saved share`, [...picks].map((a, i) => softmax(row(i))[s.bestLabel[a]]), [...picks].map((a) => s.best[a]), 1e-5);
  same(`${id}: step 1 gives the value step 2 reads`, two.map((t) => relu6(depthSum(t) * t.line[0] + t.line[1])), two.map((t) => t.top[0][1]), 1e-3);
  same(`${id}: step 2 gives the class score`, two.map(twoSum), [...picks].map((a, i) => row(i)[s.bestLabel[a]]), 1e-2);
}
done();
