// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/fcos/check.mjs
import { sigmoid } from '../ssd/boxes.ts';
import { answers, done, load, same, sums } from '../ssd/checking.mjs';
import { buildFcos, combine } from './data.ts';

const model = load('fcos/model');
const m = model.meta;
const rule = { ...m.limits, by: 'level' };
for (const { id } of m.photos) {
  const p = load(`fcos/${id}`);
  const s = buildFcos(model, p, id);
  const at = [...p.get('ref.at').data];
  same(`${id}: number of places`, [s.levels.reduce((t, l) => t + l.rows * l.cols, 0), s.cls.length], [p.meta.boxes, p.meta.boxes], 0);
  same(`${id}: boxes from four distances`, at.flatMap((a) => s.boxOf(a, s.rawOf(a))), p.get('ref.box').data, 1e-2);
  same(`${id}: class and centre combined`, at.map((a) => s.score(a, 'run')), p.get('ref.score').data, 1e-5);
  for (const name of ['run', 'plain']) {
    same(`${id} ${name}: number of candidates`, [s[name].length], [p.meta.pairs[name]], 0);
    m.settings.forEach((l, i) => answers(`${id} ${name}`, s[name], l, rule, p.get(`${name}.answer${i}`)));
    const own = s[name].filter((c) => c.label === s.bestLabel[c.anchor]);
    same(`${id} ${name}: score of every candidate`, own.map((c) => s.score(c.anchor, name)), own.map((c) => c.score), 1e-5);
  }
  // Pointing at a place must find that place again.
  const inside = at.filter((a) => s.spot(a)[0] < s.info.net[1] && s.spot(a)[1] < s.info.net[0]);
  const level = (a) => s.levels.findLastIndex((l) => l.start <= a);
  same(`${id}: pointing finds the place`, inside.map((a) => s.nearest(level(a), (s.spot(a)[0] * s.info.w) / s.info.net[1], (s.spot(a)[1] * s.info.h) / s.info.net[0])), inside, 0);
  for (let k = 0; k < 3; k++) {
    const step = Math.floor(s.merged[k][0].data.length / 60);
    same(`${id}: pyramid level ${k + 1}, side plus above`, s.merged[k].flatMap((g) => Array.from({ length: 60 }, (_, i) => g.data[i * step])), p.get(`ref.merged${k}`).data, 5e-3);
  }
  sums(id, [...p.meta.sums.cols, ...p.meta.sums.lateral, ...p.meta.sums.maps].flat());
  const picks = [...p.get('pick.anchor').data];
  const logits = p.get('pick.logits').data;
  const parts = p.get('pick.parts').data;
  const own = picks.map((a, i) => logits[i * 91 + s.bestLabel[a]]);
  same(`${id}: nine subtotals and the bias give the class score`, own.map((_, i) => parts.subarray(i * 10, i * 10 + 10).reduce((t, v) => t + v, 0)), own, 1e-2);
  same(`${id}: scores of the class table`, own.map((v, i) => combine(sigmoid(v), s.centre[picks[i]])), picks.map((a) => s.score(a, 'run')), 1e-5);
}
done();
