// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/ssd/check.mjs
import { softmax } from './boxes.ts';
import { answers, done, load, same, sums } from './checking.mjs';
import { buildSsd } from './data.ts';

const model = load('ssd/model');
const m = model.meta;
const rule = { ...m.limits, by: 'class' };
same('8,732 preset boxes', [m.levels.reduce((t, l) => t + l.rows * l.cols * l.per, 0)], [8732], 0);
for (const { id } of m.photos) {
  const p = load(`ssd/${id}`);
  const s = buildSsd(model, p, id);
  const at = [...p.get('ref.at').data];
  same(`${id}: preset boxes`, at.flatMap((a) => s.preset(a)), p.get('ref.preset').data, 1e-3);
  same(`${id}: moved boxes`, at.flatMap((a) => s.boxOf(a, s.moves.subarray(a * 4, a * 4 + 4))), p.get('ref.box').data, 2e-3);
  same(`${id}: number of candidates`, [s.all.length], [p.meta.pairs], 0);
  m.settings.forEach((l, i) => answers(id, s.all, l, rule, p.get(`run.answer${i}`)));
  m.levels.forEach((_, k) => answers(`${id} without map ${k + 1}`, s.all.filter((c) => c.level !== k), m.settings[0], rule, p.get(`without${k}.answer0`)));
  sums(id, [...p.meta.sums.cols, ...p.meta.sums.used].flat());
  const [n, picks, logits, parts] = [p.get('pick.anchor').data.length, p.get('pick.anchor').data, p.get('pick.logits').data, p.get('pick.parts').data];
  const rows = Array.from({ length: n }, (_, i) => logits.subarray(i * 91, i * 91 + 91));
  same(`${id}: softmax gives the saved share`, rows.map((r, i) => softmax(r)[s.bestLabel[picks[i]]]), [...picks].map((a) => s.best[a]), 1e-5);
  same(`${id}: nine places and bias give the class score`, rows.map((_, i) => parts.subarray(i * 10, i * 10 + 10).reduce((a, b) => a + b, 0)), rows.map((r, i) => r[s.bestLabel[picks[i]]]), 1e-2);
}
done();
