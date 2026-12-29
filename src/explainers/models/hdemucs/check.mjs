// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/hdemucs/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { parseWav, siSdr } from '../tacotron2/sound/wav.ts';
import { DRAWN, buildRun } from './data.ts';

const root = new URL('../../../../public/explainers-data/hdemucs/', import.meta.url);
const file = (n) => {
  const b = readFileSync(new URL(n, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
};
const load = (p) => readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), file(`${p}.bin`));
const wave = (n) => parseWav(file(`${n}.wav`));
let failed = 0;
/** `tol` is a share of the largest value. */
const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length ? 0 : Infinity;
  let top = 0;
  for (let i = 0; i < a.length; i++) {
    worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
    top = Math.max(top, Math.abs(b[i]));
  }
  const ok = worst <= tol * (top || 1);
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}, largest value ${top.toPrecision(3)}`);
};
const model = load('model');
const m = model.meta;
const all = Array.from({ length: m.frames }, (_, t) => t);
const song = wave('song');
same('song: rate and length', [song.rate, song.length], [m.play, (m.frames * m.hop) / 2], 0);
for (const { id } of m.runs) {
  const run = buildRun(model, load(id), id);
  for (const n of ['f0', 'f1', 'f2', 'f3', 'f4', 'f5', 'w0', 'w1', 'w2', 'w3']) {
    same(`${id} ${n}: convolution from its places`, all.map((t) => run.conv(n, t).value), run.get(`${n}.conv`), 1e-4);
    same(`${id} ${n}: gate and answer`, all.map((t) => run.gate(n, t).out), run.get(`${n}.ref`), 1e-5);
  }
  for (const n of ['F5', 'F4', 'F3', 'F2', 'F1', 'W3', 'W2', 'W1']) same(`${id} ${n}: gate and answer`, all.map((t) => run.gate(n, t).out), run.get(`${n}.ref`), 1e-5);
  const c = m.pick.f4.indexOf(m.row.f4[0]);
  same(`${id}: the spectrogram side of the meeting point`, all.map((t) => run.join(c, t).spec), run.get('f4.conv'), 1e-6);
  same(`${id}: attention shares add up to 1`, all.flatMap((t) => [0, 1, 2, 3].map((h) => run.listen(h, t).reduce((a, v) => a + v, 0))), all.flatMap(() => [1, 1, 1, 1]), 5e-4);
  const stems = m.stems.map((s) => wave(`${id}-${s}`).channels[0]);
  same(`${id}: sound lengths`, stems.map((s) => s.length), stems.map(() => song.length), 0);
  const sum = stems[0].map((v, i) => stems.reduce((a, s) => a + s[i], 0));
  console.log(`     four parts added against the song: ${siSdr(sum, song.channels[0]).toFixed(1)} dB (both ears at full rate: ${run.info.sum.toFixed(1)})`);
  if (id === 'normal')
    m.stems.forEach((s, k) => {
      const spec = wave(`spec-${s}`).channels[0];
      let [a, b] = [0, 0];
      spec.forEach((v, i) => ((a += v * v), (b += (stems[k][i] - v) ** 2)));
      console.log(`     ${s}: ${((b / (a + b)) * 100).toFixed(1)}% from the wave branch (both ears at full rate: ${(run.info.share[k] * 100).toFixed(1)}%)`);
    });
}
if (DRAWN !== m.pick.f0.length) failed++;
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
