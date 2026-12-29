// The page's sums against values saved from PyTorch. Run: node <this file>
import { checker, load } from '../gpt2/checking.mjs';
import { chances } from '../gpt2/text.ts';
import { headsOf, route, scoresAt } from './run.ts';

const { say, same, done } = checker();
const model = load('moe/model');
const m = model.meta;
m.texts.forEach((text, s) => {
  const p = load(`moe/t${s}`);
  const ref = load(`moe/check${s}`);
  console.log(`\n${text}`);
  same('shares of all heads', headsOf(p, m).flat().map((h) => h.share), ref.get('share').data, 1e-3);
  const [score, weight] = [[], []];
  const D = 16;
  const mix = new Float32Array(p.get('mlp').data.length);
  let who = true;
  for (let b = 0; b < m.layers; b++)
    for (let t = 0; t < m.slots; t++) {
      const r = route(p, model, b, t);
      score.push(r.score);
      weight.push(Float32Array.from({ length: m.experts }, (_, e) => (r.who.includes(e) ? r.weight[r.who.indexOf(e)] : 0)));
      const o = b * m.slots + t;
      r.who.forEach((e, j) => {
        who &&= p.get('who').data[o * 2 + j] === e;
        for (let d = 0; d < D; d++) mix[o * D + d] += r.weight[j] * p.get('each').data[(o * 2 + j) * D + d];
      });
    }
  same('router scores', score, ref.get('score').data, 2e-3);
  same('weights of the chosen two', weight, ref.get('weight').data, 1e-3);
  say(who, 'the same two experts are chosen everywhere');
  same('weight × expert, added = what the MLP gives', mix, p.get('mlp').data, 2e-3);
  let gap = 0;
  const [pre, att, mlp] = ['pre', 'att', 'mlp'].map((n) => p.get(n).data);
  for (let i = 0; i < (m.layers - 1) * m.slots * D; i++) gap = Math.max(gap, Math.abs(pre[i] + att[i] + mlp[i] - pre[i + m.slots * D]));
  say(gap < 1e-4, `in + attention + experts = next block, largest difference ${gap.toExponential(1)}`);
  const c = [];
  for (let t = 0; t < m.slots; t++) {
    const sc = scoresAt(p, model, t);
    const q = chances(sc, 1).p;
    const row = new Float32Array(m.chars.length);
    sc.order.forEach((l, i) => (row[l] = q[i]));
    c.push(row);
  }
  same('chances of all letters', c, ref.get('chance').data, 1e-3);
});
const count = model.get('count').data;
const load4 = m.result.balanced.load;
let worst = 0;
for (let b = 0; b < m.layers; b++)
  for (let e = 0; e < m.experts; e++) {
    let n = 0;
    for (let l = 0; l < m.chars.length; l++) n += count[(b * m.chars.length + l) * m.experts + e];
    worst = Math.max(worst, Math.abs(n / m.heldLetters / m.top - load4[b][e]));
  }
say(worst < 1e-5, `letter counts give the saved loads, largest difference ${worst.toExponential(1)}`);
for (const k of ['balanced', 'free'])
  m.result[k].balance.forEach((v, b) => {
    const sum = m.experts * m.result[k].load[b].reduce((a, l, e) => a + l * m.result[k].chance[b][e], 0);
    say(Math.abs(sum - v) < 1e-3, `${k}, block ${b + 1}: balance ${v.toFixed(3)}`);
  });
done();
