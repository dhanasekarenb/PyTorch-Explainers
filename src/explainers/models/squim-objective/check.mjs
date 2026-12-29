// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/squim-objective/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { parseWav, siSdr } from '../tacotron2/sound/wav.ts';
import { DRAWN, IN_BRANCH, STEPS, buildRun } from './data.ts';

const root = new URL('../../../../public/explainers-data/squim-objective/', import.meta.url);
const file = (n) => {
  const b = readFileSync(new URL(n, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
};
const load = (p) => readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), file(`${p}.bin`));
const wave = (n) => parseWav(file(`${n}.wav`)).channels[0];
let failed = 0;
const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const model = load('model');
const m = model.meta;
const clean = wave('clean');
for (const info of m.runs) {
  const sound = wave(info.id);
  const run = buildRun(model, load(info.id), info, sound);
  const d = m.pick.enc.indexOf(m.mainEnc);
  const one = run.get('encOne');
  same(`${info.id}: filter over 64 samples`, Array.from(one, (_, t) => run.filter(d, t).value), one, 2e-4 * Math.max(...one));
  const last = run.get('last');
  const got = [];
  for (let a = 0; a < m.piece; a++) for (let p = 0; p < m.pieces; p++) got.push(run.step(STEPS - 1, a, p).value);
  same(`${info.id}: four steps added`, got, last, 1e-3);
  // The cut into pieces: every moment, in its later piece, holds what the filter gave.
  const e = m.pick.enc.indexOf(m.mainStep);
  if (e >= 0) same(`${info.id}: place of every moment`, Array.from(one, (_, t) => run.filter(e, t).value), Array.from(one, (_, t) => run.get('piece')[run.home(t).place * m.pieces + run.home(t).piece]), 1e-3);
  for (let b = 0; b < 3; b++)
    same(`${info.id}: weighted average, score ${b + 1}`, Array.from({ length: IN_BRANCH }, (_, c) => run.pool(b, c).value), Array.from({ length: IN_BRANCH }, (_, c) => run.pool(b, c).want), 2e-3);
  same(`${info.id}: three scores`, [0, 1, 2].map((b) => run.score(b).value), info.scores, 2e-4);
  if (info.level !== null) {
    same(`${info.id}: true SI-SDR`, [siSdr(sound, clean)], [info.true], 0.02);
    const noise = wave(`noise-${info.noise}`);
    same(`${info.id}: voice plus noise`, Array.from(sound, (_, i) => clean[i] * info.gains[0] + noise[i] * info.gains[1]), sound, 1.5e-4);
  }
}
// The filter that the picture starts from is not in the steps' channel list, so check the cut on its own numbers.
const r = buildRun(model, load('clean'), m.runs[0], wave('clean'));
const twice = [];
for (let t = 71; t < m.frames - 71; t++) {
  const { piece, place } = r.home(t);
  const [p2, a2] = place < 36 ? [piece - 1, place + 35] : [piece + 1, place - 36];
  twice.push(r.get('piece')[place * m.pieces + piece] - r.get('piece')[a2 * m.pieces + p2]);
}
same('every moment is in two pieces with the same value', twice, twice.map(() => 0), 1e-6);
if (DRAWN !== m.pick.enc.length) failed++;
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
