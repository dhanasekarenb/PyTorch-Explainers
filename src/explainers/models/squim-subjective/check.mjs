// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/squim-subjective/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { parseWav } from '../tacotron2/sound/wav.ts';
import { DRAWN, PROJ, buildSide, compare } from './data.ts';

const root = new URL('../../../../public/explainers-data/squim-subjective/', import.meta.url);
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
const all = Array.from({ length: m.frames }, (_, t) => t);
const sides = {};
for (const name of [...m.tests, 'other', 'noisy']) {
  const s = buildSide(model, load(name), parseWav(file(`${name}.wav`)).channels[0]);
  sides[name] = s;
  same(`${name}: first filter, evened out, GELU`, all.map((t) => s.first(t).value), s.get('first'), 2e-4 * Math.max(...s.get('first')));
  same(`${name}: one of the 32 numbers`, all.map((t) => s.project(t).value), all.map((t) => s.proj[t * PROJ + m.out]), 1e-5);
  same(`${name}: attention shares add up to 1`, m.look.flatMap((l) => all.map((t) => s.listen(l, t).reduce((a, v) => a + v, 0))), m.look.flatMap(() => all.map(() => 1)), 2e-3);
}
for (const t of m.tests) m.refs.forEach((r, i) => same(`${t} against ${r}: score ${m.table[t][i].toFixed(3)}`, [compare(model, sides[t], sides[r]).score], [m.table[t][i]], 2e-5));
if (DRAWN !== m.pick.c0.length) failed++;
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
