// The page's sums against values saved from PyTorch. Run: node <this file>
import { readFileSync } from 'node:fs';
import { checker, load } from '../gpt2/checking.mjs';
import { chances, pieceList } from '../gpt2/text.ts';
import { parseWav } from '../tacotron2/sound/wav.ts';
import { STEP, backs, filterAt, looks, scoresAt } from './run.ts';

const { say, same, done } = checker();
const model = load('whisper/model');
const m = model.meta;
for (const { key } of m.runs) {
  const p = load(`whisper/${key}`);
  const ref = load(`whisper/check-${key}`);
  const S = p.meta;
  console.log(`\n${S.text}`);
  same('looks at the sound, all 24 heads', looks(p, m).flat().map((h) => h.share), ref.get('cross').data, 2e-3);
  same('looks at the text, all 24 heads', backs(p, m).flat().map((h) => h.share), ref.get('self').data, 2e-3);
  let [worst, far] = [0, 0];
  S.steps.forEach((st, i) => {
    const sc = scoresAt(p, i);
    const c = chances(sc, 1).p;
    st.soft.forEach((v, j) => (worst = Math.max(worst, Math.abs(v - c[j]))));
    const f = p.get('final').data.subarray(i * m.width, (i + 1) * m.width);
    for (let j = 0; j < 6; j++) far = Math.max(far, Math.abs(pieceList(p, p.get('which').data[i * 6 + j]).reduce((a, v, d) => a + v * f[d], 0) - sc.top[j]));
    if (st.names[0] !== S.names[S.start + i] || st.took) say(false, `step ${i + 1} writes ${st.names[0]}`);
  });
  say(worst < 5e-4, `chances in ${S.steps.length} steps, largest difference ${worst.toExponential(1)}`);
  say(far < 0.01, `last row × piece list = score, largest difference ${far.toExponential(1)}`);
  const conv = p.get('conv1').data;
  let gap = 0;
  for (let f = 0; f < S.frames * 2; f++) gap = Math.max(gap, Math.abs(filterAt(p, model, f).out - conv[f]));
  say(gap < 2e-3, `filter ${m.unit} at ${S.frames * 2} frames, largest difference ${gap.toExponential(1)}`);
  for (const file of [S.file, ...S.noise.map((x) => x.file)]) {
    const b = readFileSync(new URL(`../../../../public/explainers-data/${file}`, import.meta.url));
    const s = parseWav(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
    if (Math.abs(s.seconds - S.seconds) > 1e-6 || Math.abs(s.seconds - S.frames * STEP) > STEP) say(false, `${file} lasts ${s.seconds} s`);
  }
  say(S.first.every((v, i) => i === 0 || v >= S.first[i - 1]) && S.first.length === S.steps.length, 'words follow each other in time');
}
done();
