// Shared by the check of each one-look detector.
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { finish } from './boxes.ts';
import { solve } from './sums.ts';

let failed = 0;
export const load = (path) => {
  const file = (ext) => readFileSync(new URL(`../../../../public/explainers-data/${path}.${ext}`, import.meta.url));
  const b = file('bin');
  return readPack(JSON.parse(file('json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
export const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  const ok = worst <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
/** The browser's answers against PyTorch's, for one pair of limits: same boxes, same classes, same scores, same order. */
export const answers = (name, all, [score, iou], rule, saved) => {
  const mine = finish(all, { score, iou }, rule).kept;
  const theirs = Array.from({ length: saved.shape[0] }, (_, i) => saved.data.slice(i * 6, i * 6 + 6)).filter((r) => r[5] > 0);
  const flat = (rows) => (rows.length ? rows.flat() : [0]);
  same(`${name}, score ${score}, overlap ${iou}: ${theirs.length} answers`, flat(mine.map((c) => [...c.box, c.label * 1000, c.score * 1000])), flat(theirs.map((r) => [...r.slice(0, 4), r[4] * 1000, r[5] * 1000])), 0.05);
};
export const sums = (name, list) => {
  const off = (s) => (solve(s).out - s.out) / Math.max(1, Math.abs(s.out));
  same(`${name}: shown sums give the drawn cell`, list.map(off), list.map(() => 0), 2e-3);
};
export const done = () => {
  console.log(failed ? `${failed} failed` : 'All match PyTorch.');
  process.exit(failed ? 1 : 0);
};
