// The in-between values shown on the page must lead to exactly what the engine gives. Run: node <this file>
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { linear } from '../../engine/math.ts';
import { runVit } from '../../engine/vit.ts';
import { blockDetail, classVector } from './detail.ts';

const at = (e) => readFileSync(new URL(`../../../../public/explainers-data/vit/model.${e}`, import.meta.url));
const b = at('bin');
const pack = readPack(JSON.parse(at('json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const all = pack.get('examples').data;
let worst = 0;
const same = (a, c) => a.forEach((v, i) => (worst = Math.max(worst, Math.abs(v - c[i]))));
pack.meta.labels.forEach((_, i) => {
  const run = runVit(pack, all.slice(i * 64, i * 64 + 64));
  run.layers.forEach((l, li) => same(blockDetail(pack, run, li).out, l.out));
  same(linear(classVector(pack, run), 1, pack.get('heads.head.weight').data, pack.get('heads.head.bias').data, 10), run.logits);
});
console.log(worst < 1e-5 ? 'ok  ' : 'FAIL', `block details and scores equal the engine, largest difference ${worst.toExponential(1)}`);
process.exit(worst < 1e-5 ? 0 : 1);
