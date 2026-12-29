// The page's sums against the values saved from PyTorch, and its rule against torchvision's. Run: node src/explainers/models/regnet/check.mjs
import { checker, checkEnds, cells } from '../resnext/checking.mjs';
import { takeApart, takeWindow } from '../resnext/shared.ts';
import { GROUP, buildNet, laneOf, makeSmall, memberAt, placed, runOf, setDial } from './data.ts';
import { costOf, draw, fromList } from './rule.ts';

const { load, same, done } = checker('regnet');
const model = load('model');
const m = model.meta;
const kept = m.runs.map(() => 0);
for (const { id } of m.photos) {
  const p = load(id);
  const ref = (n) => [...p.get(`ref.${n}`).data];
  const net = buildNet(model, p);
  const all = (f) => net.blocks.flatMap(f);
  const pick = (maps, side) => maps.flatMap((q) => cells(side).map((k) => q[k]));
  same(`${id}: first layer`, pick(net.first, 112), ref('first'), 1e-3);
  same(`${id}: grouped filters`, all((b) => pick(b.rawGrouped, b.side)), all((_, i) => ref(`b${i}.b`)), 2e-3);
  same(`${id}: averages of the drawn maps`, all((b) => b.average), all((_, i) => ref(`b${i}.average`)), 1e-3);
  same(`${id}: small numbers, channels that are not drawn`, all((b) => Array.from(b.squeeze.hidden, (_, j) => makeSmall(b, j).others)), all((_, i) => ref(`b${i}.small`)), 2e-3);
  same(`${id}: dials`, all((b) => b.own.map((_, r) => setDial(b, r).dial)), all((b) => b.own), 1e-5);
  same(`${id}: blocks, with their shortcuts`, all((b) => pick(b.result, b.side)), all((_, i) => ref(`b${i}.out`)), 2e-3);
  // Channels that are not drawn: the page takes them as what is left over, PyTorch added them up.
  const rest = (sources, l, maps, side) => maps.flatMap((q, r) => cells(side).map((k) => takeApart(sources, l, r, q[k], k).others));
  same(`${id}: first 1x1, channels that are not drawn`, all((b) => rest(b.input, b.reduce, b.raw, b.from)), all((_, i) => ref(`b${i}.a`)), 5e-3);
  same(`${id}: mixing 1x1, channels that are not drawn`, all((b) => rest(b.turned, b.widen, b.change, b.side)), all((_, i) => ref(`b${i}.c`)), 5e-3);
  const own = (b, r) => b.members.slice(laneOf(r) * GROUP, (laneOf(r) + 1) * GROUP);
  same(`${id}: nothing is left out of a group`, all((b) => b.rawGrouped.flatMap((q, r) => cells(b.side).map((k) => takeWindow(own(b, r), b.from, b.stride, b.group, r, q[k], Math.floor(k / b.side), k % b.side).others))), Array(1600).fill(0), 2e-3);
  same(`${id}: the first column shows maps of the lane's group`, all((b) => b.outs.map((o, r) => Math.floor(b.channels[memberAt(b, r)] / GROUP) - Math.floor(o / GROUP))), Array(160).fill(0), 0);
  checkEnds(same, id, p, net.averages);
  m.runs.forEach((_, i) => (kept[i] += runOf(p, i).best[0] === p.meta.classes[0]));
}
same('Kept answers of the changed networks', kept, m.stay, 0);
same('Places after a swap and a skip', [placed({ swap: [2, 3] }, 2), placed({ swap: [2, 3] }, 3), placed({ swap: [2, 3] }, 4), placed({ skip: 2 }, 2) === null ? 1 : 0], [3, 2, 4, 1], 0);

const flat = (s) => [s.depths.length, ...s.depths, ...s.widths, ...s.groups];
const rules = load('rules').meta.rules;
same(`The rule, for ${rules.length} random settings`, rules.flatMap(([k]) => flat(draw(fromList([...k, 0])))), rules.flatMap(([, depths, widths, groups]) => flat({ depths, widths, groups })), 0);
same('The rule, for the real family', m.family.flatMap((f) => flat(draw(fromList(f.rule)))), m.family.flatMap(flat), 0);
const costs = m.family.map((f) => costOf(draw(fromList(f.rule)), !!f.rule[5]));
same('Weights of the real family', costs.map((c) => c.weights), m.family.map((f) => f.params), 0);
same('Multiplications of the real family, in billions', costs.map((c) => c.ops / 1e9), m.family.map((f) => f.ops), 6e-4);
done();
