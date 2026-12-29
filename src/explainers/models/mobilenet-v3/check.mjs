// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/mobilenet-v3/check.mjs
import { buildNet } from './data.ts';
import { checkBlocks, checkCosts, checkEnd, checkWhy, finish, loader, pick, rest, same, sameRest } from './shared/checks.mjs';
import { CURVES, total } from './shared/maths.ts';

const load = loader('mobilenet-v3');
const model = load('model');
const m = model.meta;
checkCosts(m.blocks);
const sum = (what) => m.blocks.reduce((t, b) => t + total(b, what), 0) + m.tailCost.reduce((t, c) => t + c[what], 0);
same('all parts together are the whole network', [sum('weights') + 3 * 16 * 9, sum('mults') + 3 * 16 * 9 * 112 ** 2], [m.whole.weights, m.whole.mults], 0);
same('the wide layer in front of the average', [m.tailCost[1].mults * 49], [m.early.mults], 0);

const kept = { smooth: [0, 0, 0], relu: [0, 0, 0], open: [0, 0, 0] };
for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  same(`${id}: first layer`, pick(net.first.maps, 112), p.get('ref.first').data, 1e-3);
  checkBlocks(id, p, net.blocks, m.inner);
  sameRest(`${id}: last layer, the maps that are not drawn`, rest(net.blocks[10].result, net.last.line, net.last.raw, 7), p.get('ref.last').data);
  same(`${id}: averages`, net.last.averages, p.get('ref.averages').data, 1e-3);
  checkWhy(`${id}: the 1,024 numbers`, p.meta.tail);
  // The class sums read the numbers after the curve: compare where a drawn number is also among the ten.
  const both = p.meta.why.flatMap((w) => w.channels.flatMap((c, i) => (m.tail.includes(c) ? [[w.average[i], CURVES.hardswish(p.meta.tail[m.tail.indexOf(c)].score)]] : [])));
  if (both.length) same(`${id}: numbers after Hardswish`, both.map((v) => v[0]), both.map((v) => v[1]), 1e-4);
  checkEnd(id, p);
  for (const mode in kept) p.meta.off[mode].forEach((r, i) => r && (i < 11 ? ((kept[mode][1] += 1), (kept[mode][0] += r.best[0] === p.meta.classes[0])) : (kept[mode][2] += r.best[0] === p.meta.classes[0])));
}
same('kept answers', Object.values(kept).flat(), Object.values(m.kept).flat(), 0);
finish();
