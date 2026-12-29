// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/resnext/check.mjs
import { checker, checkEnds, cells } from './checking.mjs';
import { EVERY, LANES, ROWS, buildNet, groupsOff, memberAt, orderOf, runOf } from './data.ts';
import { relu, takeApart, takeWindow } from './shared.ts';

const { load, same, done } = checker('resnext');
const model = load('model');
const m = model.meta;
const kept = m.blocks.map(() => 0);
for (const { id } of m.photos) {
  const p = load(id);
  const ref = (n) => [...p.get(`ref.${n}`).data];
  const net = buildNet(model, p);
  const all = (f) => net.blocks.flatMap(f);
  const pick = (maps, side) => maps.flatMap((q) => cells(side).map((k) => q[k]));
  same(`${id}: first layer`, pick(net.first, 112), ref('first'), 1e-3);
  same(`${id}: pooling`, pick(net.pool, 56), ref('pool'), 1e-3);
  same(`${id}: grouped filters`, all((b) => pick(b.rawGrouped, b.side)), all((_, i) => ref(`b${i}.b`)), 2e-3);
  same(`${id}: blocks, with their shortcuts`, all((b) => pick(b.result, b.side)), all((_, i) => ref(`b${i}.out`)), 2e-3);
  // Channels that are not drawn: the page takes them as what is left over, PyTorch added them up.
  const rest = (sources, l, maps, side) => maps.flatMap((q, r) => cells(side).map((k) => takeApart(sources, l, r, q[k], k).others));
  same(`${id}: first 1x1, channels that are not drawn`, all((b) => rest(b.input, b.reduce, b.raw, b.from)), all((_, i) => ref(`b${i}.a`)), 5e-3);
  same(`${id}: mixing 1x1, channels that are not drawn`, all((b) => rest(b.grouped, b.widen, b.change, b.side)), all((_, i) => ref(`b${i}.c`)), 5e-3);
  const window = (b, r, k) => takeWindow(b.members.slice(Math.floor(r / 2) * 4, Math.floor(r / 2) * 4 + 4), b.from, b.stride, b.group, r, b.rawGrouped[r][k], Math.floor(k / b.side), k % b.side);
  same(`${id}: rest of each group`, all((b) => b.rawGrouped.flatMap((_, r) => cells(b.side).map((k) => window(b, r, k).others))), all((b, i) => (b.each > 4 ? ref(`b${i}.group`) : Array(80).fill(0))), 5e-3);
  same(`${id}: drawn maps belong to their group`, all((b) => b.lanes.flatMap((l) => [...l.outs, ...l.members].map((c) => Math.floor(c / b.each) - l.group))), Array(16 * LANES * 6).fill(0), 0);
  same(`${id}: first column shows saved maps`, all((b) => Array.from({ length: ROWS }, (_, r) => relu(b.raw[memberAt(r)])[0])), all((b) => Array.from({ length: ROWS }, (_, r) => b.members[memberAt(r)][0])), 0);
  checkEnds(same, id, p, net.averages);
  // Runs: the ends of the two orders meet, and one group off is the same run in every list.
  const probs = (cut) => [...runOf(p, cut).probs];
  same(`${id}: all groups off, whichever goes first`, [3, 9, EVERY].flatMap((block) => probs({ kind: 'many', block, order: 'weak', n: 32 })), [3, 9, EVERY].flatMap((block) => probs({ kind: 'many', block, order: 'strong', n: 32 })), 2e-4);
  same(`${id}: first group off is the one-group run`, all((_, i) => probs({ kind: 'many', block: i, order: 'strong', n: 1 })), all((_, i) => probs({ kind: 'one', block: i, group: orderOf(p, i, 'strong')[0] })), 2e-4);
  same(`${id}: groups marked as off`, [groupsOff(p, { kind: 'many', block: EVERY, order: 'weak', n: 7 }, 4).length, groupsOff(p, { kind: 'one', block: 2, group: 5 }, 4).length], [7, 0], 0);
  all((_, i) => Array.from({ length: 32 }, (_, g) => (kept[i] += runOf(p, { kind: 'one', block: i, group: g }).best[0] === p.meta.classes[0])));
}
same('Kept answers with one group off', kept, m.stay, 0);
same('Weights of the drawn blocks', m.blocks.map((b) => b.weights.reduce((a, v) => a + v)), m.blocks.map((b) => b.in * b.mid + b.mid * b.each * 9 + b.mid * b.out), 0);
same('Weights of the same blocks of ResNet-50', m.blocks.map((b) => b.plain.weights.reduce((a, v) => a + v)), m.blocks.map((b) => b.in * b.plain.mid + b.plain.mid ** 2 * 9 + b.plain.mid * b.out), 0);
done();
