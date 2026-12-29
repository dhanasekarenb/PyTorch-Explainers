// The page's sums against values saved from PyTorch. Run: node <this file>
import { checker, load } from '../gpt2/checking.mjs';
import { chances, pieceList } from '../gpt2/text.ts';
import { dot, headsOf, raw, scoresAt, silu, turned } from './run.ts';

const { say, same, done } = checker();
const model = load('llama/model');
const m = model.meta;
m.sentences.forEach(({ text }, s) => {
  const p = load(`llama/s${s}`);
  const ref = load(`llama/check${s}`);
  const S = p.meta;
  const N = S.names.length;
  console.log(`\n${text}`);
  same(`shares of ${m.layers * m.heads} heads, queries and keys turned here`, headsOf(p, m).flat().map((h) => h.share), ref.get('share').data, 2e-3);
  for (const [n, rms, w] of [['n1', 'rms1', 'w1'], ['n2', 'rms2', 'w2']]) {
    const D = p.get('pre').shape[2];
    const out = p.get('pre').data.map((v, i) => ((n === 'n1' ? v : v + p.get('att').data[i]) / p.get(rms).data[Math.floor(i / D)]) * model.get(w).data[Math.floor(i / D / N) * D + (i % D)]);
    same(`${n}: number ÷ root of the mean square × learned number`, out, ref.get(n).data, 2e-3);
  }
  same('MLP: SiLU(gate) × value', p.get('gate').data.map((g, i) => silu(g) * p.get('up').data[i]), ref.get('inner').data, 2e-2);
  let gap = 0;
  const D = p.get('pre').shape[2];
  for (let b = 0; b < m.layers - 1; b++)
    for (let i = 0; i < N * D; i++) {
      const o = b * N * D + i;
      gap = Math.max(gap, Math.abs(p.get('pre').data[o] + p.get('att').data[o] + p.get('mlp').data[o] - p.get('pre').data[o + N * D]));
    }
  say(gap < 1e-3, `in + attention + MLP = next block, largest difference ${gap.toExponential(1)}`);
  let [worst, far, move] = [0, 0, 0];
  const W = m.width;
  S.steps.forEach((st, i) => {
    const sc = scoresAt(p, i);
    const c = chances(sc, 1).p;
    st.soft.forEach((v, j) => (worst = Math.max(worst, Math.abs(v - c[j]))));
    const f = p.get('final').data.subarray(i * W, i * W + W);
    for (let j = 0; j < 6; j++) far = Math.max(far, Math.abs(dot(pieceList(p, p.get('which').data[i * 6 + j]), f) - sc.top[j]));
  });
  say(worst < 5e-4, `chances in ${S.steps.length} steps, largest difference ${worst.toExponential(1)}`);
  say(far < 0.02, `last row × piece list = score, largest difference ${far.toExponential(1)}`);
  const [q, k] = [raw(p, m, 'q', 17, 4, N - 1), raw(p, m, 'k', 17, 4, 2)];
  for (const by of [1, 100, 1000]) move = Math.max(move, Math.abs(dot(turned(q, N - 1 + by, m.theta), turned(k, 2 + by, m.theta)) - dot(turned(q, N - 1, m.theta), turned(k, 2, m.theta))));
  say(move < 1e-2, `both pieces moved by the same count: the product stays, largest difference ${move.toExponential(1)}`);
});
done();
