// The browser maths against values saved from PyTorch. Run: node src/explainers/engine/engine.check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from './pack.ts';
import { runVit } from './vit.ts';
import { runLstm } from './lstm.ts';
import { conv1At, normalise } from './conv.ts';
import { buildNet } from '../models/resnet/data.ts';

const root = new URL('../../../public/explainers-data/', import.meta.url);
const load = (p) => {
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
const same = (name, a, b, tol = 2e-4) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  const ok = worst <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};

const vit = load('vit/model');
const ex = vit.get('examples').data;
const img = (i) => ex.slice(i * 64, i * 64 + 64);
const run = runVit(vit, img(vit.meta.refExample));
same('ViT patches', run.patches, vit.get('ref.patches').data);
run.layers.forEach((l, i) => {
  same(`ViT block ${i} attention`, l.attn, vit.get(`ref.attn${i}`).data);
  same(`ViT block ${i} output`, l.out, vit.get(`ref.block${i}`).data);
});
same('ViT scores, every example', vit.meta.labels.flatMap((_, i) => [...runVit(vit, img(i)).logits]), vit.get('ref.logits_all').data);

const lstm = load('lstm/model');
const steps = runLstm(lstm, lstm.meta.refText);
same('LSTM h', steps.flatMap((s) => [...s.h]), lstm.get('ref.h').data);
same('LSTM memory', steps.flatMap((s) => [...s.c]), lstm.get('ref.c').data);
same('LSTM scores', steps.flatMap((s) => [...s.logits]), lstm.get('ref.logits').data);

const res = load('resnet/model');
for (const { id } of res.meta.photos) {
  const p = load(`resnet/${id}`);
  const x = normalise(p.get('pixels').data, res.meta.mean, res.meta.std);
  const out = [];
  for (let f = 0; f < 4; f++) for (let r = 0; r < 112; r += 16) for (let c = 0; c < 112; c += 16) out.push(conv1At(x, 224, res.get('conv1.weight').data, f, r, c));
  same(`ResNet first layer, ${id}`, out, p.get('ref.conv1').data);
  const net = buildNet(res, p);
  const pool = net.pool.flatMap((m) => Array.from({ length: 49 }, (_, i) => m[Math.floor(i / 7) * 8 * 56 + (i % 7) * 8]));
  same(`ResNet normalise, relu and pool, ${id}`, pool, p.get('ref.pool').data);
  let worst = 0;
  for (const b of net.blocks) b.out.forEach((o, r) => o.forEach((v, i) => (worst = Math.max(worst, Math.abs(v - Math.max(0, b.skip[r][i] + b.change[r][i]))))));
  same(`ResNet 16 blocks add up, ${id}`, [worst], [0], 2e-3);
  const { why, expSum, probs } = p.meta;
  same(`ResNet class scores add up, ${id}`, why.map((w) => w.average.reduce((t, v, i) => t + v * w.weight[i], w.rest + w.bias)), why.map((w) => w.score), 1e-3);
  same(`ResNet softmax, ${id}`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
