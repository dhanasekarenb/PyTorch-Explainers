// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/conv-tasnet/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { parseWav, siSdr } from '../tacotron2/sound/wav.ts';
import { BLOCKS, DRAWN, buildMix, split } from './data.ts';

const root = new URL('../../../../public/explainers-data/conv-tasnet/', import.meta.url);
const file = (n) => {
  const b = readFileSync(new URL(n, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
};
const load = (p) => readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), file(`${p}.bin`));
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
for (const info of m.mixes) {
  const wave = (n) => parseWav(file(`${info.id}-${n}.wav`)).channels[0];
  const [mix, true1, true2, out1, out2] = ['mix', 'true1', 'true2', 'out1', 'out2'].map(wave);
  const x = buildMix(model, load(info.id), info, mix, [out1, out2]);
  same(`${info.id}: length`, [mix.length, x.f.length / DRAWN], [m.length, m.frames], 0);
  same(`${info.id}: the mix is the two voices added`, Array.from(true1, (v, i) => v + true2[i]), mix, 5e-4);
  const c = { filter: [[], []], gap: [[], []], adds: [[], []], join: [[], []] };
  let open = 0;
  let shut = 0;
  for (let t = 0; t < x.T; t += 3) {
    for (let d = 0; d < DRAWN; d++) c.filter[0].push(x.filter(d, t).value), c.filter[1].push(x.f[d * x.T + t]);
    for (let b = 0; b < BLOCKS; b++) c.gap[0].push(x.gap(b, t).value), c.gap[1].push(x.tapped[b * x.T + t]);
    c.adds[0].push(x.adds(t).reduce((a, v) => a + v, 0)), c.adds[1].push(x.sum[m.one * x.T + t]);
    for (const v of [0, 1]) for (let d = 0; d < DRAWN; d++) x.mask(v, d, t).value ? open++ : shut++;
  }
  same(`${info.id}: ten filters over the sound`, ...c.filter, 1e-3);
  same(`${info.id}: three values with a gap, 24 blocks`, ...c.gap, 1e-4);
  same(`${info.id}: 24 blocks added up`, ...c.adds, 1e-4);
  [[out1, true1], [out2, true2]].forEach(([o, t], i) => {
    same(`${info.id}: SI-SDR of voice ${i + 1}, before and after`, [split(mix, t).db, split(o, t).db], [info.before[i], info.after[i]], 1e-3);
    same(`${info.id}: SI-SDR, two ways to work it out`, [split(o, t).db], [siSdr(o, t)], 1e-6);
  });
  console.log(`     ${Math.round((shut / (open + shut)) * 100)}% of the drawn mask values are 0`);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
