// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/wide-resnet/check.mjs
import { checker, checkEnds, cells } from '../resnext/checking.mjs';
import { takeApart, takeWindow } from '../resnext/shared.ts';
import { EVERY, STEPS, buildNet, isOff, readCut, sum } from './data.ts';

const { load, same, done } = checker('wide-resnet');
const model = load('model');
const m = model.meta;
const zero = () => ({ weak: Array(STEPS).fill(0), random: Array(STEPS).fill(0) });
const kept = { wide: zero(), plain: zero() };
const single = { wide: Array(STEPS).fill(0), plain: Array(STEPS).fill(0) };
const steps = Array.from({ length: STEPS }, (_, n) => n);
for (const { id } of m.photos) {
  const p = load(id);
  const ref = (n) => [...p.get(`ref.${n}`).data];
  const net = buildNet(model, p);
  const all = (f) => net.blocks.flatMap(f);
  const pick = (maps, side) => maps.flatMap((q) => cells(side).map((k) => q[k]));
  same(`${id}: first layer`, pick(net.first, 112), ref('first'), 1e-3);
  same(`${id}: pooling`, pick(net.pool, 56), ref('pool'), 1e-3);
  same(`${id}: blocks, with their shortcuts`, all((b) => pick(b.result, b.side)), all((_, i) => ref(`b${i}.out`)), 2e-3);
  // Channels that are not drawn: the page takes them as what is left over, PyTorch added them up.
  const rest = (sources, l, maps, side) => maps.flatMap((q, r) => cells(side).map((k) => takeApart(sources, l, r, q[k], k).others));
  same(`${id}: 1x1 in, channels that are not drawn`, all((b) => rest(b.input, b.reduce, b.rawA, b.from)), all((_, i) => ref(`b${i}.a`)), 5e-3);
  same(`${id}: 1x1 out, channels that are not drawn`, all((b) => rest(b.b, b.widen, b.change, b.side)), all((_, i) => ref(`b${i}.c`)), 5e-3);
  same(`${id}: 3x3, channels that are not drawn`, all((b) => b.rawB.flatMap((q, r) => cells(b.side).map((k) => takeWindow(b.a, b.from, b.stride, b.filter, r, q[k], Math.floor(k / b.side), k % b.side).others))), all((_, i) => ref(`b${i}.b`)), 5e-3);
  checkEnds(same, id, p, net.averages);

  const goal = { wide: p.meta.classes[0], plain: p.meta.plain.best };
  const share = { wide: p.meta.probs[0], plain: p.meta.plain.share };
  for (const which of ['wide', 'plain']) {
    const run = (order, block, n) => readCut(p, which, { order, block, n });
    same(`${id}: ${which}, nothing removed is the full network`, ['weak', 'random'].flatMap((o) => Array.from({ length: 17 }, (_, b) => run(o, b, 0).probs[0])), Array(34).fill(share[which]), 3e-4);
    const draws = p.get(`${which}.draws`);
    const best = p.get(`${which}.draws.best`).data;
    same(`${id}: ${which}, the first draw is the thick line`, [...draws.data.subarray(0, STEPS)], steps.map((n) => run('random', EVERY, n).probs[0]), 3e-4);
    for (const n of steps) {
      kept[which].weak[n] += run('weak', EVERY, n).best[0] === goal[which];
      for (let d = 0; d < m.draws; d++) kept[which].random[n] += best[d * STEPS + n] === goal[which];
      for (let b = 0; b < 16; b++) single[which][n] += run('weak', b, n).best[0] === goal[which];
    }
  }
}
for (const w of ['wide', 'plain']) {
  same(`${w}: kept answers, all blocks`, [...kept[w].weak, ...kept[w].random], [...m.kept[w].weak, ...m.kept[w].random], 0);
  same(`${w}: kept answers, one block`, single[w], m.single[w], 0);
}
same('Weights of the drawn blocks', m.blocks.map((b) => sum(b.weights)), m.blocks.map((b) => b.in * b.mid + 9 * b.mid ** 2 + b.mid * b.out), 0);
same('Weights of the same blocks of ResNet-50', m.blocks.map((b) => sum(b.plain.weights)), m.blocks.map((b) => b.in * b.plain.mid + 9 * b.plain.mid ** 2 + b.plain.mid * b.out), 0);
same('Only the middle is twice as wide', m.blocks.map((b) => b.mid), m.blocks.map((b) => 2 * b.plain.mid), 0);
same('Nothing is marked as removed at 0', m.blocks.map((_, i) => Number(isOff(m, { block: EVERY, order: 'weak', n: 0 }, i, 0))), Array(16).fill(0), 0);
done();
