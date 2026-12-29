// The sums on the page against PyTorch. Run: node src/explainers/models/conformer/check.mjs
import { checker } from '../wav2vec2/checking.mjs';
import { ctcText, readScores } from '../wav2vec2/ctc.ts';
import { letterSum } from '../deepspeech/data.ts';
import { ROWS, attention, blockSum, windowSum } from './data.ts';

const c = checker('conformer');
const model = c.load('model');
const m = model.meta;
const L = m.chars.length;
const read = (a) => ctcText(readScores(a, L).best, m.chars, 0, ' ').trim().replace(/ +/g, ' ');
for (const k of m.clips) {
  const clip = c.load(k.id);
  const T = k.steps;
  const shares = [];
  for (let b = 0; b < m.layers; b++) for (let h = 0; h < m.heads; h++) { const a = attention(m, clip, b, h); for (let t = 0; t < T; t += 25) shares.push(...a.shares.subarray(t * T, (t + 1) * T)); }
  c.same(`${k.id} shares of all blocks and heads from query and key`, shares, clip.get('ref.share').data, 1e-3);
  const blocks = [];
  const windows = [];
  for (let b = 0; b < m.layers; b++) for (let r = 0; r < ROWS; r++) for (let t = 0; t < T; t++) { blocks.push(blockSum(model, clip, b, r, t)); windows.push(windowSum(m, model, clip, b, r, t)); }
  c.same(`${k.id} all blocks: four parts added, layer norm`, blocks.map((s) => s.out), blocks.map((s) => s.real), 3e-3);
  c.same(`${k.id} all convolutions: gate and window`, windows.map((s) => s.deep), windows.map((s) => s.real.deep), 3e-3);
  c.same(`${k.id} all convolutions: evened out`, windows.map((s) => s.even), windows.map((s) => s.real.even), 5e-3);
  const scores = Array.from({ length: T }, (_, t) => m.chars.map((_, l) => letterSum(model, clip, l, t).sum)).flat();
  c.same(`${k.id} letter scores`, scores, clip.get('scores').data, 2e-3);
  c.same(`${k.id} letters: softmax`, readScores(clip.get('scores').data, L).shares, clip.get('ref.logp').data.map(Math.exp), 1e-3);
  c.ok(`${k.id} the CTC rule writes the text`, read(clip.get('scores').data) === k.text, k.text);
  for (const w of Object.keys(k.ways)) c.ok(`${k.id} text with ${w}`, read(clip.get(`scores.${w}`).data) === k.ways[w], k.ways[w]);
}
c.done();
