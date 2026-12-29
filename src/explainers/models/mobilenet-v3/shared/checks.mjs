// What the checks of the phone network pages share: the page's sums against values saved from PyTorch.
import { readFileSync } from 'node:fs';
import { readPack } from '../../../engine/pack.ts';
import { add, mean, takeApart } from './maths.ts';

let failed = 0;
export const same = (name, a, b, tol) => {
  let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
  const ok = worst <= tol;
  if (!ok) failed++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
export const finish = () => {
  console.log(failed ? `${failed} failed` : 'All match PyTorch.');
  process.exit(failed ? 1 : 0);
};
export const loader = (folder) => (p) => {
  const root = new URL(`../../../../../public/explainers-data/${folder}/`, import.meta.url);
  const b = readFileSync(new URL(`${p}.bin`, root));
  return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
};
/** The same n by n cells of each map that the exporter kept. */
export const cells = (side, n = 7) => {
  const k = Math.floor(side / n);
  return Array.from({ length: n * n }, (_, i) => Math.floor(i / n) * k * side + (i % n) * k);
};
export const pick = (maps, side, n) => maps.flatMap((m) => cells(side, n).map((k) => m[k]));
/** The channels that are not drawn: the page takes them as what is left over, PyTorch added them up. */
export const rest = (sources, l, maps, side, n) => maps.flatMap((map, r) => cells(side, n).map((k) => takeApart(sources, l, r, map, k)));
/** Their difference from PyTorch, counted in the last digit the card shows: at most one. */
export const sameRest = (name, mine, ref) => same(`${name}, in shown digits`, mine.map((t, i) => (t.others - ref[i]) * 10 ** t.digits), mine.map(() => 0), 1);

export function checkCosts(blocks) {
  same('weights of the steps', blocks.flatMap((b) => [b.widen ? b.in * b.wide : 0, b.kernel ** 2 * b.wide, 2 * b.wide * b.squeeze, b.wide * b.out]), blocks.flatMap((b) => Object.values(b.cost).map((c) => c.weights)), 0);
  same('multiplications of the steps', blocks.flatMap((b) => [b.widen ? b.in * b.wide * b.from ** 2 : 0, b.kernel ** 2 * b.wide * b.side ** 2, 2 * b.wide * b.squeeze, b.wide * b.out * b.side ** 2]), blocks.flatMap((b) => Object.values(b.cost).map((c) => c.mults)), 0);
  same('shortcuts only where nothing changes shape', blocks.map((b) => +b.shortcut), blocks.map((b) => +(b.stride === 1 && b.in === b.out)), 0);
}
/** Every split block of one photo. */
export function checkBlocks(id, p, blocks, inner, n) {
  const ref = (b, n) => [...p.get(`ref.b${b.index}.${n}`).data];
  const all = (f) => blocks.flatMap(f);
  same(`${id}: filters, batch norm and curve`, all((b) => pick(b.dw, b.side, n)), all((b) => ref(b, 'dw')), 1e-2);
  same(`${id}: blocks, with their shortcuts`, all((b) => pick(b.result, b.side, n)), all((b) => ref(b, 'out')), 3e-3);
  if (blocks.some((b) => b.widen)) sameRest(`${id}: widen, the maps that are not drawn`, all((b) => (b.widen ? rest(b.input, b.widenLine, b.raw, b.from, n) : [])), all((b) => (b.widen ? ref(b, 'widen') : [])));
  sameRest(`${id}: narrow, the maps that are not drawn`, all((b) => rest(b.turned, b.narrow, b.change, b.side, n)), all((b) => ref(b, 'narrow')));
  const dialled = blocks.filter((b) => b.dials);
  if (!dialled.length) return;
  same(`${id}: first small layer of the dials`, dialled.flatMap((b) => b.dials.hidden.map((h) => h.sum)), dialled.flatMap((b) => ref(b, 'hidden')), 3e-3);
  same(`${id}: dials`, dialled.flatMap((b) => b.dials.each.map((d) => d.dial)), dialled.flatMap((b) => ref(b, 'dial')), 1e-3);
  same(`${id}: dials among all dials`, dialled.flatMap((b) => b.dials.each.map((d) => d.dial)), dialled.flatMap((b) => inner[b.index].map((c) => b.dials.all[c])), 1e-3);
}
export function checkWhy(name, why) {
  same(`${name} add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
}
export function checkEnd(id, p, maps) {
  const { why, expSum, probs } = p.meta;
  checkWhy(`${id}: class scores`, why);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
  if (maps) same(`${id}: averages in the class sums`, why.flatMap((_, j) => why[j].channels.map((_, i) => mean(p.get(`why${j}`).data.slice(i * maps, i * maps + maps)))), why.flatMap((w) => w.average), 1e-3);
}
