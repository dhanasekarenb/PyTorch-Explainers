// The sums on the page against PyTorch. Run: node src/explainers/models/deepspeech/check.mjs
import { checker } from '../wav2vec2/checking.mjs';
import { ctcText, readScores } from '../wav2vec2/ctc.ts';
import { at, denseSum, letterSum, rnnSum } from './data.ts';

const c = checker('deepspeech');
const model = c.load('model');
const m = model.meta;
const L = m.chars.length;
const read = (a) => ctcText(readScores(a, L).best, m.chars, 0, ' ').trim().replace(/ +/g, ' ');
for (const k of m.clips) {
  const clip = c.load(k.id);
  for (const n of ['fc1', 'fc2', 'fc3', 'fc4']) {
    const got = [];
    const real = [];
    for (let t = 0; t < k.steps; t += 5) for (const u of m.keep[n]) { got.push(denseSum(m, model, clip, n, u, t).out); real.push(at(clip, n, t)[u]); }
    c.same(`${k.id} ${n}, all inputs`, got, real, 1e-2);
  }
  for (const w of ['forward', 'backward']) {
    const got = [];
    const real = [];
    for (let t = 0; t < k.steps; t++) for (const u of m.keep.rnn) { got.push(rnnSum(model, clip, w, u, t).out); real.push(at(clip, w, t)[u]); }
    c.same(`${k.id} reading ${w}, every step`, got, real, 1e-2);
  }
  const scores = Array.from({ length: k.steps }, (_, t) => m.chars.map((_, l) => letterSum(model, clip, l, t).sum)).flat();
  c.same(`${k.id} letter scores`, scores, clip.get('scores').data, 1e-2);
  c.same(`${k.id} letters: softmax`, readScores(clip.get('scores').data, L).shares, clip.get('ref.logp').data.map(Math.exp), 1e-3);
  c.ok(`${k.id} the CTC rule writes the text`, read(clip.get('scores').data) === k.text, k.text);
  for (const w of ['forward', 'backward', 'none']) c.ok(`${k.id} text with ${w}`, read(clip.get(`scores.${w}`).data) === k.ways[w], k.ways[w]);
}
c.done();
