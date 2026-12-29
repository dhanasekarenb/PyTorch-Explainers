// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/mask-rcnn/check.mjs
import { readFileSync } from 'node:fs';
import { sigmoid } from '../../engine/math.ts';
import { readPack } from '../../engine/pack.ts';
import { overlap } from '../faster-rcnn/boxes.ts';
import { N, buildThings, headMaps, levelFor, part, paste, pixel } from './data.ts';

const root = new URL('../../../../public/explainers-data/mask-rcnn/', import.meta.url);
const load = (p) => {
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
let failed = 0;
const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const dot = (a, w, from = 0) => a.reduce((t, v, i) => t + v * w[from + i], 0);
const model = load('model');
const m = model.meta;

for (const { id } of m.photos) {
  const p = load(id);
  const { detail, classes, size, level } = p.meta;
  const things = buildThings(p);
  same(`${id}: size of the box picks the level`, things.map((t) => levelFor(t.inner).level), level.map((l) => l + 1), 0);
  const objects = Array.from({ length: detail }, (_, i) => i);
  for (let i = 0; i < 4; i++) {
    const w = model.get(`conv${i}.weight`).data;
    const sums = objects.flatMap((o) => m.head[i + 1].map((_, r) => dot(part(p.get(`read${i}`), o), w, r * 2304) + model.get(`conv${i}.bias`).data[r]));
    same(`${id}: mask layer ${i + 1}, 2,304 products`, sums, p.get(`ref.sum${i}`).data, 5e-3);
    same(`${id}: ... give the drawn cell`, sums.map((v) => Math.max(0, v)), objects.flatMap((o) => headMaps(p, `head${i + 1}`, o).maps.map((a) => a[7 * 14 + 7])), 5e-3);
  }
  const up = objects.flatMap((o) => m.up.map((_, r) => dot(part(p.get('read4'), o), model.get('up.weight').data, r * 256) + model.get('up.bias').data[r]));
  same(`${id}: doubling layer, 256 products`, up, p.get('ref.up').data, 3e-3);
  same(`${id}: ... give the drawn cell`, up.map((v) => Math.max(0, v)), objects.flatMap((o) => headMaps(p, 'up', o).maps.map((a) => a[14 * N + 14])), 3e-3);
  const cells = objects.flatMap((o) => m.cells.flatMap((r, i) => m.cells.map((c, j) => ({ o, at: r * N + c, sum: dot(part(p.get('cells'), o, i * 5 + j), model.get('mask.weight').data, things[o].label * 256) + model.get('mask.bias').data[things[o].label] }))));
  same(`${id}: 256 products give a mask cell`, cells.map((c) => c.sum), cells.map((c) => things[c.o].logits[c.at]), 5e-3);
  same(`${id}: the first class mask is the object's own`, objects.flatMap((o) => [...part(p.get('byclass'), o, 0)].map(sigmoid)), objects.flatMap((o) => [...things[o].mask]), 1e-3);
  same(`${id}: ten classes per object`, classes.map((c) => c.length), objects.map(() => 10), 0);
  const [H, W] = size;
  const pasted = things.map((t) => paste(t.mask, t.box, size));
  const at = (q, x, y) => (x < q.x || y < q.y || x >= q.x + q.w || y >= q.y + q.h ? 0 : q.value[(y - q.y) * q.w + x - q.x]);
  const grid = pasted.flatMap((q) => Array.from({ length: Math.ceil(H / 20) }, (_, j) => Array.from({ length: Math.ceil(W / 20) }, (_, i) => at(q, i * 20, j * 20))).flat());
  same(`${id}: masks pasted into the photo`, grid, p.get('ref.pasted').data, 2e-3);
  const count = [0.3, 0.5, 0.8].flatMap((v) => pasted.map((q) => q.value.reduce((t, a) => t + (a > v), 0)));
  // 16 bits per value: a pixel that sits exactly on the limit may fall on the other side.
  same(`${id}: pixels above 0.3, 0.5 and 0.8`, count, p.get('ref.count').data, 25);
  same(`${id}: one pixel of the paste card`, pasted.map((q, i) => pixel(things[i].mask, q.frame, q.x + (q.w >> 1), q.y + (q.h >> 1)).value), pasted.map((q) => q.value[(q.h >> 1) * q.w + (q.w >> 1)]), 1e-6);
  same(`${id}: every box is near its proposal`, things.map((t) => +(overlap(t.inner, t.proposal.box).iou > 0.1)), things.map(() => 1), 0);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
