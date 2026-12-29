// The page's sums against values saved from PyTorch. Run: node <this file>
import { checker, load } from '../gpt2/checking.mjs';
import { chances, pieceList } from '../gpt2/text.ts';
import { headsOf, passage, rescale, runName, scoresOf } from './run.ts';

const { say, same, done } = checker();
const model = load('bert/model');
const m = model.meta;
m.sentences.forEach(({ text, words }, s) =>
  words.forEach((word, w) => {
    const p = load(runName(s, w));
    const S = p.meta;
    console.log(`\n${text} Hidden: ${word}`);
    same('attention shares, all 144 heads', headsOf(p, m).flat().map((h) => h.share), load(runName(s, w).replace('/s', '/check')).get('share').data, 2e-3);
    const sc = scoresOf(p);
    const c = chances(sc, 1).p;
    say(S.soft.every((v, i) => Math.abs(v - c[i]) < 5e-4) && Math.abs(S.sides.both.guesses[0][1] - c[0]) < 5e-4, 'chances of the best guesses');
    const f = p.get('final').data;
    let far = 0;
    for (let i = 0; i < 10; i++) far = Math.max(far, Math.abs(pieceList(p, i).reduce((a, v, d) => a + v * f[d], 0) + p.get('bias').data[i] - sc.top[i]));
    say(far < 0.005, `hidden row × piece list + bias = score, largest difference ${far.toExponential(1)}`);
    let gap = 0;
    const n = S.names.length;
    for (let b = 0; b < m.layers; b++)
      for (let t = 0; t < n; t++) {
        const x = passage(p, model, b, t);
        x.mid.forEach((v, i) => (gap = Math.max(gap, Math.abs(v - x.savedMid[i]), Math.abs(x.out[i] - x.savedOut[i]))));
      }
    const D = p.get('piece').shape[1];
    p.get('emb').data.forEach((v, i) => {
      const [t, d] = [Math.floor(i / D), i % D];
      const st = p.get('embStat').data;
      const sum = p.get('piece').data[i] + p.get('place').data[i] + p.get('part').data[d];
      gap = Math.max(gap, Math.abs(rescale(sum, st[t * 2], st[t * 2 + 1], model.get('w0').data[d], model.get('b0').data[d]) - v));
    });
    say(gap < 1e-4, `every rescaled sum, largest difference ${gap.toExponential(1)}`);
  }),
);
done();
