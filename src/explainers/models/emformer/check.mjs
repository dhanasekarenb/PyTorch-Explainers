// The sums on the page against PyTorch. Run: node src/explainers/models/emformer/check.mjs
import { checker } from '../wav2vec2/checking.mjs';
import { ROWS, layerSum, sameWords, square, windowShares, windowSum } from './data.ts';

const c = checker('emformer');
const model = c.load('model');
const m = model.meta;
for (const k of m.clips) {
  const clip = c.load(k.id);
  const T = k.steps;
  const got = [];
  const saved = [];
  for (let h = 0; h < m.heads; h++) for (let t = 0; t < T; t += 20) { got.push(...windowSum(m, clip, h, t).shares); saved.push(...windowShares(m, clip, m.open, h, t)); }
  c.same(`${k.id} shares of all 8 heads from query and key`, got, clip.get('ref.share').data, 1e-3);
  c.same(`${k.id} saved shares`, saved, clip.get('ref.share').data, 1e-4);
  const all = [];
  for (let l = 0; l < m.layers; l++) for (let r = 0; r < ROWS; r++) for (let t = 0; t < T; t++) all.push(layerSum(model, clip, l, r, t));
  c.same(`${k.id} all 20 layers: both sums and the layer norm`, all.map((a) => a.out), all.map((a) => a.real), 3e-3);
  const sq = square(m, clip, m.open, 0, T);
  const rows = Array.from({ length: T - m.segment }, (_, t) => sq.subarray(t * T, (t + 1) * T).reduce((a, v) => a + v, 0));
  c.same(`${k.id} rows of the square add up to 1`, rows, rows.map(() => 1), 0.06);
  c.ok(`${k.id} hearing it live gives the same numbers`, k.off < 1e-3 && k.ways.live === k.text, String(k.off));
  c.ok(`${k.id} normal past gives the normal text, no past gives none`, k.ways[m.left] === k.text && k.ways[0] === '');
  c.ok(`${k.id} written pieces spell the text`, k.said.map((s) => s[1]).join('').replaceAll('▁', ' ').trim() === k.text);
}
c.ok('same words', sameWords('a b x c', 'a b c d') === 3 && sameWords('', 'a') === 0);
c.done();
