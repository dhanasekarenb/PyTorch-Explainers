// What the page computes for CLIP against PyTorch. Run: node src/explainers/models/clip/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { LAYERS, dot, lookAll, pairLoss, part, readPatch, toArrow } from './model.ts';

const root = new URL('../../../../public/explainers-data/clip/', import.meta.url);
const b = readFileSync(new URL('model.bin', root));
const p = readPack(JSON.parse(readFileSync(new URL('model.json', root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const m = p.meta;
let failed = 0;
const same = (name, a, c, tol) => {
  let worst = a.length === c.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const got = [];
const want = [];
for (let i = 0; i < 6; i++)
  for (let k = 0; k < m.drawn.length; k++)
    for (const [r, c] of [[0, 0], [3, 3], [6, 2]]) {
      got.push(readPatch(p, i, k, r, c).reduce((t, q) => t + q.adds, 0));
      want.push(part(p, 'patch', i, k, r)[c]);
    }
same('patches times filters', got, want, 2e-3);
const shares = [];
for (let i = 0; i < 6; i++) for (let l = 0; l < LAYERS; l++) shares.push(...lookAll(p, 'photo', i, l).slice(1));
same('where the summary looks, average of the heads', shares, p.get('ref.share').data, 1e-4);
const photos = m.photos.map((_, i) => toArrow(p, 'photo', part(p, 'photo.state', i)).arrow);
const texts = m.sentences.map((_, i) => toArrow(p, 'text', part(p, 'text.state', i)).arrow);
same('photo arrows', [...photos[0], ...photos[1]], p.get('ref.photo').data, 1e-4);
same('sentence arrows', [...texts[0], ...texts[1]], p.get('ref.text').data, 1e-4);
const sim = photos.map((a) => texts.map((t) => dot(a, t)));
same('similarities', sim.flat(), p.get('ref.sim').data, 1e-4);
const all = (name, n) => Array.from({ length: n }, (_, i) => toArrow(p, 'text', part(p, name, i)).arrow).flatMap((t) => photos.map((a) => dot(a, t)));
const mixed = all('mixed.state', 120);
same('shuffled sentences', mixed, p.get('ref.mixed').data, 1e-4);
same('swapped sentences', all('swap.state', 6), p.get('ref.swap').data, 1e-4);
same('right photo kept', m.shuffle.map((_, i) => Array.from({ length: m.tries }, (_, t) => mixed.slice((i * m.tries + t) * 6, (i * m.tries + t + 1) * 6)).filter((r) => r.indexOf(Math.max(...r)) === i).length), m.shuffle.map((s) => s.kept), 0);
const loss = pairLoss(sim.map((r) => r.slice(0, 6)), m.scale);
same('loss of the six pairs', [loss.photos, loss.texts], m.loss, 2e-6);
const c = m.counts;
same('weights add up', [c.patches + c.photoRest + c.photoProject + c.words + c.textRest + c.textProject + 1], [c.all], 0);
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
