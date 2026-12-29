// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/wavernn/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { parseWav, peakOf } from '../tacotron2/sound/wav.ts';
import { BANDS, LEVELS, UNITS, buildMoment, heard, loudnessOf } from './data.ts';

const root = new URL('../../../../public/explainers-data/wavernn/', import.meta.url);
const file = (n) => {
  const b = readFileSync(new URL(n, root));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
};
const load = (p) => readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), file(`${p}.bin`));
let failed = 0;
const same = (name, a, b, tol) => {
  // Large sums carry a larger 32-bit rounding error.
  tol *= Math.max(1, b.reduce((t, v) => Math.max(t, Math.abs(v)), 0) / 20);
  let worst = a.length === b.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const model = load('model');
const m = model.meta;
for (const s of m.sentences) {
  const base = load(s.id);
  same(`${s.id}: frames`, [base.get('mel').shape[1]], [s.frames], 0);
  for (const run of ['dice', 'sure']) {
    const id = `${s.id}-${run}`;
    const pack = load(id);
    const wave = parseWav(file(`${id}.wav`));
    same(`${id}: sound length`, [wave.rate, wave.length], [m.rate, s.frames * m.hop], 0);
    if (peakOf(wave) < 0.05) failed++;
    const c = {};
    const put = (k, a, b) => ((c[k] ??= [[], []])[0].push(a), c[k][1].push(b));
    s.moments.forEach((frame, q) => {
      const x = buildMoment(model, pack, q);
      for (let t = 0; t < x.S; t++) {
        ['fc', 'h1', 'h2', 'f1', 'f2'].forEach((layer, k) => {
          for (let u = 0; u < UNITS; u++) put(layer, x.shown[layer][t * UNITS + u], x.ref[(t * 5 + k) * UNITS + u]);
        });
        // What a GRU keeps is what it starts from one step later.
        if (t + 1 < x.S) for (const k of [1, 2]) for (let u = 0; u < UNITS; u++) put('memory carried on', x.gru(k, t, u).after, x.gru(k, t + 1, u).before);
        if (t) put('pick goes back in', (2 * x.levels[t - 1]) / 255 - 1, x.before[t]);
        else if (!frame) put('pick goes back in', x.before[0], 0);
        for (let b = 0; b < BANDS; b++) put('stretched picture', x.stretched(t, b).value, x.up[t * BANDS + b]);
        put('sound from the level', loudnessOf(heard(x.levels[t])), wave.channels[0][frame * m.hop + t]);
        const row = x.chances.subarray(t * LEVELS, t * LEVELS + LEVELS);
        put('chances add up to 1', row.reduce((a, v) => a + v, 0), 1);
        if (run === 'sure') put('picks the most likely', row[x.levels[t]], Math.max(...row));
      }
    });
    const tol = { 'chances add up to 1': 1e-5, 'pick goes back in': 1e-6, 'sound from the level': 4e-5, 'stretched picture': 1e-4, 'picks the most likely': 1e-4 };
    for (const [k, [a, b]] of Object.entries(c)) same(`${id}: ${k}`, a, b, tol[k] ?? 5e-5);
  }
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
