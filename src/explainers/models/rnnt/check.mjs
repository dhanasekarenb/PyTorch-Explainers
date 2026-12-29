// The sums on the page against PyTorch. Run: node src/explainers/models/rnnt/check.mjs
import { checker } from '../wav2vec2/checking.mjs';
import { ROWS, best, cell, joinSum, rowsOf, spell, stepSum } from './data.ts';

const c = checker('rnnt');
const model = c.load('model');
const m = model.meta;
for (const k of m.clips) {
  const clip = c.load(k.id);
  const [T, U] = [k.steps, k.tokens.length + 1];
  const got = [];
  for (let i = 0; i < T * U; i += 37) for (const b of best(clip, Math.floor(i / U), i % U)) got.push(joinSum(model, clip, Math.floor(i / U), i % U, b.id));
  c.same(`${k.id} joiner scores`, got.map((g) => g.score), clip.get('ref.top').data, 2e-3);
  const want = [];
  for (let i = 0; i < T * U; i += 37) want.push(...best(clip, Math.floor(i / U), i % U).map((b) => b.share));
  c.same(`${k.id} joiner shares`, got.map((g) => g.share), want, 4e-4);
  c.ok(`${k.id} every decision is the best answer at its place`, k.path.every(([t, u, a]) => best(clip, t, u)[0].id === a));
  c.ok(`${k.id} the path writes the text`, spell(m, k.path.filter((p) => p[2] !== m.blank).map((p) => p[2])) === k.text, k.text);
  const steps = rowsOf(clip.get('step'));
  const sums = [];
  const real = [];
  for (let r = 0; r < ROWS; r++) for (let t = 0; t < T; t++) { sums.push(stepSum(model, clip, r, t).sum); real.push(steps[r][t]); }
  c.same(`${k.id} four frames become a step`, sums, real, 3e-3);
  const cells = [];
  for (let l = 0; l < 3; l++) for (let r = 0; r < ROWS; r++) for (let u = 0; u < U; u++) cells.push(cell(clip, l, r, u));
  c.same(`${k.id} memory: keep and add`, cells.map((v) => v.sum), cells.map((v) => v.raw), 1e-3);
  c.same(`${k.id} memory: what is shown`, cells.map((v) => v.out), cells.map((v) => v.h), 1e-3);
}
c.done();
