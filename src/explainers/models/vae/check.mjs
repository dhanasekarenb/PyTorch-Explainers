// The browser's VAE against PyTorch's. Run: node src/explainers/models/vae/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { decode, encode, pictureLoss, place, shapeLoss } from './model.ts';
import { checkSums } from './sums.mjs';

const root = new URL('../../../../public/explainers-data/vae/', import.meta.url);
const b = readFileSync(new URL('model.bin', root));
const p = readPack(JSON.parse(readFileSync(new URL('model.json', root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
let failed = 0;
const same = (name, a, c, tol) => {
  let worst = a.length === c.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  if (!(worst <= tol)) failed++;
  console.log(`${worst <= tol ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
for (const m of p.meta.models) {
  const all = { mean: [], logvar: [], out: [], picture: [], shape: [] };
  for (let j = 0; j < 10; j++) {
    const x = p.get('x').data.slice(j * 784, j * 784 + 784).map((v) => v / 255);
    const e = encode(p, m.name, x);
    const d = decode(p, m.name, place(e, m.ref.dice));
    const made = d[3].out.d;
    all.mean.push(...e.mean.out.d);
    all.logvar.push(...e.logvar.out.d);
    for (let r = 0; r < 28; r += 3) for (let c = 0; c < 28; c += 3) all.out.push(made[r * 28 + c]);
    all.picture.push(pictureLoss(x, made));
    all.shape.push(shapeLoss(e.mean.out.d[0], e.logvar.out.d[0]) + shapeLoss(e.mean.out.d[1], e.logvar.out.d[1]));
    if (j < 3) checkSums(p, [...e.layers, e.mean, e.logvar, ...d], (n, a, c) => same(`${m.name}, picture ${j + 1}, ${n}`, a, c, 2e-3));
  }
  same(`${m.name}: middles`, all.mean, p.get(`${m.name}.ref.mean`).data, 1e-3);
  same(`${m.name}: spreads`, all.logvar, p.get(`${m.name}.ref.logvar`).data, 1e-3);
  same(`${m.name}: rebuilt pictures`, all.out, p.get(`${m.name}.ref.out`).data, 1e-3);
  same(`${m.name}: picture loss`, all.picture, m.ref.picture, 0.05);
  same(`${m.name}: map loss`, all.shape, m.ref.shape, 5e-3);
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
