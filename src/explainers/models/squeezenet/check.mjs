// The browser's SqueezeNet against values saved from PyTorch. Run: node src/explainers/models/squeezenet/check.mjs
// The five photos are checked at the same time, each in its own process. Add a photo's name to check only that one.
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { normalise } from '../../engine/conv.ts';
import { softmax, topK } from '../../engine/math.ts';
import { readPack } from '../../engine/pack.ts';
import { FIRES, TOTAL_WORK, readWeights, runSqueezeNet } from './engine.ts';
import { mixOf, sourceOf } from './data.ts';
import { prepare } from './resize.ts';

const root = new URL('../../../../public/explainers-data/squeezenet/', import.meta.url);
const load = (p) => {
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
const only = process.argv[2];
/** `share`: the difference is measured against the largest value, for layers whose values run into the hundreds. */
const same = (name, a, b, tol, share = false) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  const unit = share ? b.reduce((t, v) => Math.max(t, Math.abs(v)), 0) : 1;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) / unit : Infinity);
  const ok = worst <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}${share ? ` of ${unit.toFixed(0)}` : ''}`);
};

const model = load('model');
const { layers, total, stride, mean, std, stay, sizes, channels, photos } = model.meta;
if (!only) {
  same('weights per layer add up', [layers.reduce((t, l) => t + l.weights, 0)], [total], 0);
  same('fire module weights are the sum of their parts', layers.slice(1, 9).map((l) => l.squeeze + l.one + l.three), layers.slice(1, 9).map((l) => l.weights), 0);
  same('multiply-adds in billions, against torchvision', [TOTAL_WORK / 1e9], [sizes[2].ops], 6e-4);
  for (const [w, h] of [[641, 427], [300, 533], [120, 91]]) {
    const px = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) px[(y * w + x) * 4 + c] = (x * 7 + y * 13 + c * 50 + ((x * y) % 97) * 2) % 256;
    const out = prepare(px, w, h);
    same(`resize and crop a ${w}×${h} picture, bytes`, Array.from({ length: 28 * 28 * 3 }, (_, i) => out[(Math.floor(i / 84) * 8 * 224 + Math.floor((i % 84) / 3) * 8) * 3 + (i % 3)]), model.get(`ref.resize${w}x${h}`).data, 0);
  }
}

const weights = readWeights(model);
const every = (a) => Array.from({ length: Math.ceil(a.length / stride) }, (_, i) => a[i * stride]);
for (const id of only ? [only] : []) {
  const p = load(id);
  const x = normalise(p.get('pixels').data, mean, std);
  const t = performance.now();
  const run = runSqueezeNet(weights, x);
  console.log(`${id}: ${Math.round(performance.now() - t)} ms`);
  const at = (name, a) => same(`${id}: ${name}`, every(a), p.get(`ref.${name}`).data, 1e-3, true);
  at('conv1', run.conv1);
  at('pool1', run.pool1);
  run.fires.forEach((l, i) => ['squeeze', 'expand', 'out'].forEach((k) => at(`${k}${i}`, l[k])));
  at('conv10', run.conv10);
  same(`${id}: all 1,000 scores`, run.scores, p.get('ref.scores').data, 5e-3);
  const probs = softmax(run.scores);
  const best = topK(probs, 10);
  same(`${id}: ten best answers`, best.map((b) => b.index), p.meta.classes, 0);
  same(`${id}: their shares`, best.map((b) => b.value), p.meta.probs, 5e-4);
  // The cards add up a filter's result map by map. That must give the engine's own result.
  const cards = [...FIRES.flatMap((_, i) => [...channels.fires[i].squeeze.map((ch) => ['squeeze', i, ch]), ...channels.fires[i].expand.map((ch) => ['expand', i, ch])]), ...p.meta.classes.map((ch) => ['conv10', 0, ch])];
  let worst = 0;
  for (const [kind, i, ch] of cards) {
    const src = sourceOf(run, weights, { kind, fire: i, channel: ch });
    const mix = mixOf(src);
    for (let k = 0; k < src.out.length; k++) worst = Math.max(worst, Math.abs(mix.parts.reduce((s, part) => s + part[k], mix.rest[k] + src.bias) - src.out[k]));
  }
  same(`${id}: sums in the cards, ${cards.length} filters`, [worst], [0], 1e-3);
  for (const half of ['one', 'three']) {
    const cuts = FIRES.map((_, fire) => softmax(runSqueezeNet(weights, x, { fire, half }, run).scores));
    const tops = cuts.map((q) => topK(q, 1)[0]);
    const ref = p.meta.cuts[half];
    same(`${id}: without the ${half} half of each module, best answer`, tops.map((q) => q.index), ref.map((c) => c.best), 0);
    same(`${id}: and its share`, [...tops.map((q) => q.value), ...cuts.map((q) => q[best[0].index])], [...ref.map((c) => c.prob), ...ref.map((c) => c.was)], 1e-3);
  }
}
if (!only) {
  // PyTorch's own count of unchanged answers. Each photo's process checks that the browser gives the same answers.
  const metas = photos.map(({ id }) => load(id).meta);
  for (const half of ['one', 'three']) same(`photos that keep their answer without the ${half} half`, FIRES.map((_, i) => metas.filter((m) => m.cuts[half][i].best === m.classes[0]).length), stay[half], 0);
  const codes = await Promise.all(photos.map(({ id }) => new Promise((done) => spawn(process.execPath, [fileURLToPath(import.meta.url), id], { stdio: 'inherit' }).on('close', done))));
  failed += codes.filter((code) => code !== 0).length;
}
console.log(failed ? `${only ?? 'all'}: ${failed} failed` : `${only ?? 'Everything'} matches PyTorch.`);
process.exit(failed ? 1 : 0);
