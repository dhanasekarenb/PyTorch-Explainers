// The page's sums against values saved from PyTorch. Run: node <this file>
import { checker, load } from './checking.mjs';
import { chances, heads, pathRows, pieceList, scoresAt } from './text.ts';

const { say, same, done } = checker();
const model = load('gpt2/model');
const m = model.meta;
for (let s = 0; s < m.sentences.length; s++) {
  const p = load(`gpt2/s${s}`);
  const S = p.meta;
  console.log(`\n${S.text}`);
  const T = S.prompt + S.new;
  const mine = heads(p, m, 0).flatMap((b) => b.map((h) => h.share));
  same('attention shares, all 144 heads', mine, load(`gpt2/check${s}`).get('share').data, 2e-3);
  let worst = 0;
  let far = 0;
  S.steps.forEach((st, i) => {
    const sc = scoresAt(p, i);
    for (const [t, ref] of Object.entries(st.soft)) ref.forEach((r, j) => (worst = Math.max(worst, Math.abs(chances(sc, Number(t)).p[j] - r))));
    // Last row · list of the piece = its score
    const D = m.width;
    const f = p.get('final').data.subarray(st.row * D, (st.row + 1) * D);
    const which = p.get('which').data;
    for (let j = 0; j < 10; j++) {
      const w = pieceList(p, which[i * 10 + j]);
      far = Math.max(far, Math.abs(f.reduce((a, v, d) => a + v * w[d], 0) - sc.top[j]));
    }
  });
  say(worst < 5e-4, `chances at 5 temperatures in ${S.steps.length} steps, largest difference ${worst.toExponential(1)}`);
  say(far < 0.005, `last row × piece list = score, largest difference ${far.toExponential(1)}`);
  // before + attention + MLP = what the next block receives
  const n = p.get('pre').shape[2];
  const N = S.names.length;
  let gap = 0;
  for (let b = 0; b + 1 < m.layers; b++)
    for (let i = 0; i < N * n; i++) {
      const at = b * N * n + i;
      gap = Math.max(gap, Math.abs(p.get('pre').data[at] + p.get('att').data[at] + p.get('mlp').data[at] - p.get('pre').data[at + N * n]));
    }
  say(gap < 1e-3, `in + attention + MLP = out, largest difference ${gap.toExponential(1)}`);
  const e = p.get('emb').data.map((v, i) => Math.abs(v + p.get('pos').data[i] - p.get('pre').data[i]));
  say(Math.max(...e) < 1e-5, 'piece + position = what block 1 receives');
  say(pathRows(S, 2).length === T && S.names.length === S.prompt + S.paths * S.new, 'rows of every path');
}
done();
