// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/tacotron2/check.mjs
import { existsSync, readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { buildRun, cellSum, scores, sigmoid } from './data.ts';
import { parseWav, peakOf } from './sound/wav.ts';

const root = new URL('../../../../public/explainers-data/tacotron2/', import.meta.url);
const file = (n) => {
  const b = readFileSync(new URL(n, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
};
const load = (p) => readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), file(`${p}.bin`));
let failed = 0;
const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const model = load('model');
const m = model.meta;
for (const s of m.sentences)
  for (const r of s.runs) {
    const id = `${s.id}-${r.id}`;
    const pack = load(id);
    const run = buildRun(model, pack, r.id === 'lost');
    const { T, L } = run;
    same(`${id}: frames and letters`, [T, L], [r.frames, s.letters.length], 0);
    const mine = [];
    for (let t = 0; t < T; t++) {
      const e = scores(model, run, t).map((x) => x.score);
      const top = Math.max(...e);
      const all = e.reduce((a, v) => a + Math.exp(v - top), 0);
      mine.push(...e.map((v) => Math.exp(v - top) / all));
    }
    same(`${id}: attention from its 128 tests and softmax`, mine, run.alpha, 2e-4);
    const c = { mine: [], ref: [] };
    for (const w of ['ah', 'dh']) for (let t = 0; t < T; t++) for (let u = 0; u < 10; u++) { const x = cellSum(run, w, t, u); c.mine.push(x.after); c.ref.push(x.saved); }
    same(`${id}: both memories, cell by cell`, c.mine, c.ref, 2e-3);
    same(`${id}: first draft plus change`, run.final, pack.get('ref.final').data, 2e-3);
    same(`${id}: stop chance`, run.stop, Array.from(pack.get('ref.gate').data, sigmoid), 1e-5);
    if (r.id !== 'lost') same(`${id}: stops at the first chance over a half`, [run.stop.findIndex((v) => v > 0.5)], [T - 1], 0);
    const last = run.post[4];
    const [a, b] = [[], []];
    m.bands.forEach((band, row) => { for (let t = 0; t < T; t++) { a.push(last.out[row * T + t]); b.push(run.change[t * 80 + band]); } });
    same(`${id}: the last correcting layer`, a, b, 3e-3);
    if (existsSync(new URL(`${id}.wav`, root))) {
      const w = parseWav(file(`${id}.wav`));
      same(`${id}: sound length`, [w.rate, w.length], [m.rate, T * m.hop], 0);
      if (peakOf(w) < 0.05) failed++;
    } else { failed++; console.log(`FAIL ${id}: no sound`); }
  }
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
