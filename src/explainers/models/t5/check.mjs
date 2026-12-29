// The page's sums against values saved from PyTorch. Run: node <this file>
import { checker, load } from '../gpt2/checking.mjs';
import { chances, pieceList } from '../gpt2/text.ts';
import { KINDS, headsOf, scoresAt } from './run.ts';

const { say, same, done } = checker();
const model = load('t5/model');
model.meta.runs.forEach(({ text }, r) => {
  const p = load(`t5/r${r}`);
  const ref = load(`t5/check${r}`);
  const S = p.meta;
  console.log(`\n${text}`);
  for (const k of KINDS) same(`${k} shares, all 48 heads`, headsOf(p, model, k).flat().map((h) => h.share), ref.get(k).data, 2e-3);
  let [worst, far] = [0, 0];
  const D = model.meta.width;
  S.steps.forEach((st, i) => {
    const sc = scoresAt(p, i);
    const c = chances(sc, 1).p;
    st.soft.forEach((v, j) => (worst = Math.max(worst, Math.abs(v - c[j]))));
    const f = p.get('final').data.subarray(i * D, i * D + D);
    for (let j = 0; j < 6; j++) far = Math.max(far, Math.abs(pieceList(p, p.get('which').data[i * 6 + j]).reduce((a, v, d) => a + v * f[d], 0) - sc.top[j]));
    if (st.names[0] !== S.tgt[i + 1]) say(false, `step ${i + 1} writes ${st.names[0]}, saved ${S.tgt[i + 1]}`);
  });
  say(worst < 5e-4, `chances in ${S.steps.length} steps, largest difference ${worst.toExponential(1)}`);
  say(far < 0.01, `last row × piece list = score, largest difference ${far.toExponential(1)}`);
  let gap = 0;
  for (const side of ['enc', 'dec']) {
    const parts = ['Pre', 'SelfOut', ...(side === 'dec' ? ['CrossOut'] : []), 'Mlp'].map((n) => p.get(side + n).data);
    p.get(side + 'Block').data.forEach((v, i) => (gap = Math.max(gap, Math.abs(parts.reduce((a, x) => a + x[i], 0) - v))));
  }
  say(gap < 2e-3, `in + attention + MLP = out, largest difference ${gap.toExponential(1)}`);
});
done();
