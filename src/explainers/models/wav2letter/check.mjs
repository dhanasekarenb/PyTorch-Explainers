// The sums on the page against PyTorch. Run: node src/explainers/models/wav2letter/check.mjs
import { checker } from '../wav2vec2/checking.mjs';
import { ctcText, readScores } from '../wav2vec2/ctc.ts';
import { LAST, ROWS, convSum, level, reach, views } from './data.ts';

const c = checker('wav2letter');
const model = c.load('model');
const m = model.meta;
const L = m.chars.length;
c.same('the view of one letter, in samples', [views(m)[LAST].sees], [31130], 0);
c.same('the same view, walked back from the letter', [reach(m, -1, 100)].map(([a, b]) => b - a), [31130], 0);
for (const k of m.clips) {
  const clip = c.load(k.id);
  const sound = level(c.sound(k.id), k);
  const first = [];
  for (let r = 0; r < ROWS; r++) for (let i = 0; i < k.lengths[0]; i += 7) first.push(convSum(m, model, clip, sound, 0, r, i));
  c.same(`${k.id} layer 1 from the sound itself`, first.map((s) => s.raw), first.map((s) => s.real), 2e-3);
  const drawn = [];
  for (let l = 1; l < LAST; l++) for (let r = 0; r < ROWS; r++) drawn.push(convSum(m, model, clip, sound, l, r, Math.floor(k.lengths[l] / 2)).drawn);
  c.same(`${k.id} what the ten channels add, layers 2 to 11`, drawn, clip.get('ref.drawn').data, 3e-3);
  const scores = clip.get('last').data.map((v) => Math.max(0, v));
  const read = readScores(scores, L);
  c.same(`${k.id} letters: ReLU, softmax, log`, read.shares.map(Math.log), clip.get('ref.logp').data, 1e-3);
  c.ok(`${k.id} the CTC rule writes the text`, ctcText(read.best, m.chars, 0, ' ').trim().replace(/ +/g, ' ') === k.text, k.text);
  c.ok(`${k.id} right or wrong as the page says`, (k.said === k.text) === (k.id !== 'wrong'));
}
c.done();
