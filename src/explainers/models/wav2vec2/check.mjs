// The sums on the page against PyTorch. Run: node src/explainers/models/wav2vec2/check.mjs
import { checker, seven } from './checking.mjs';
import { ctcSteps, ctcText, readScores, stretches } from './ctc.ts';
import { blockSum, buildFront, convSum, headShares, reach, startSum, HEADS, ROWS, WIDE } from './data.ts';

/** The parts that HuBERT has too. */
export function checkFront({ same, ok }, model, clip, sound, id) {
  const m = model.meta;
  const f = buildFront(model, clip);
  for (let l = 0; l < 7; l++) {
    const at = seven(m.lengths[l]);
    const all = Array.from({ length: ROWS }, (_, r) => at.map((t) => convSum(model, sound, f, l, r, t))).flat();
    same(`${id} convolution ${l + 1}: the drawn part of the sum`, all.map((s) => s.drawn), clip.get(`ref.part${l}`).data, 3e-3);
    if (!l) same(`${id} convolution 1: products add up to the whole value`, all.map((s) => s.drawn), all.map((s) => s.raw), 1e-3);
    same(`${id} convolution ${l + 1}: after GELU`, all.map((s) => s.out), clip.get(`ref.out${l}`).data, 3e-3);
  }
  const each = (fn) => Array.from({ length: ROWS * f.steps }, (_, i) => fn(Math.floor(i / f.steps), i % f.steps));
  same(`${id} start: place added, then layer norm`, each((r, t) => startSum(model, f, r, t).out), each((r, t) => f.start[r][t]), 2e-3);
  for (let b = 0; b < 12; b++) same(`${id} block ${b + 1}: both sums and both layer norms`, each((r, t) => blockSum(model, f, b, r, t).out), each((r, t) => f.blocks[b].out[r][t]), 3e-3);
  const [a, z] = reach(m, 6, 1);
  ok(`${id} one step sees 400 samples, 320 apart`, a === 320 && z - a === 400);
  return f;
}

if (process.argv[1]?.endsWith('wav2vec2/check.mjs')) {
  const c = checker('wav2vec2');
  const model = c.load('model');
  const m = model.meta;
  for (const { id, words } of m.clips) {
    const clip = c.load(id);
    const f = checkFront(c, model, clip, c.sound(id), id);
    const T = f.steps;
    const got = [];
    for (let h = 0; h < HEADS; h++) {
      const { shares } = headShares(clip, h, T);
      for (let q = 0; q < T; q += 24) got.push(...shares.subarray(q * T, (q + 1) * T));
    }
    c.same(`${id} attention shares of all 12 heads`, got, clip.get('ref.share').data, 2e-3);
    const last = clip.get('last').data;
    const w = model.get('aux.w').data;
    const bias = model.get('aux.b').data;
    const L = m.labels.length;
    const scores = Array.from({ length: T * L }, (_, i) => {
      const [t, l] = [Math.floor(i / L), i % L];
      let s = bias[l];
      for (let d = 0; d < WIDE; d++) s += last[t * WIDE + d] * w[l * WIDE + d];
      return s;
    });
    c.same(`${id} letter scores`, scores, clip.get('logits').data, 5e-3);
    const read = readScores(clip.get('logits').data, L);
    c.ok(`${id} best letters`, read.best.join() === clip.meta.best.join());
    c.ok(`${id} text`, ctcText(read.best, m.labels).trim().toLowerCase() === words.toLowerCase(), ctcText(read.best, m.labels));
    c.ok(`${id} written letters`, stretches(read.best).length === ctcSteps(read.best).filter((s) => s.why === 'new').length);
    c.ok(`${id} silence runs`, m.hide.runs[id].length === 33 && m.hide.runs[id].every((r) => r.length === T));
  }
  const by = (b) => ctcText(b, ['-', '|', 'A', 'B']);
  c.ok('CTC rule', by([2, 2, 0, 2, 3, 3, 1, 1, 0]) === 'AAB ' && by([0, 0]) === '');
  c.done();
}
