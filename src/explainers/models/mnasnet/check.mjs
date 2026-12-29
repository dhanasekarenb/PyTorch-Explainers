// The page's sums against the values saved from PyTorch. Run: node src/explainers/models/mnasnet/check.mjs
import { checkBlocks, checkCosts, checkEnd, finish, loader, pick, rest, same, sameRest } from '../mobilenet-v3/shared/checks.mjs';
import { total } from '../mobilenet-v3/shared/maths.ts';
import { buildNet, recipes } from './data.ts';

const load = loader('mnasnet');
const model = load('model');
const m = model.meta;
checkCosts(m.blocks);
const sum = (what) => m.blocks.reduce((t, b) => t + total(b, what), 0) + m.ends.reduce((t, c) => t + c[what], 0);
same('all parts together are the whole network', ['weights', 'mults'].map(sum), [m.whole.weights, m.whole.mults], 0);
same('one recipe for each group', recipes(m).flatMap((r) => r.ks.map((k) => m.blocks[k].kernel * 100 + (m.blocks[k].widen ? m.blocks[k].wide / m.blocks[k].in : 0))), recipes(m).flatMap((r) => r.ks.map(() => r.kernel * 100 + r.widen)), 0);
same('5x5 blocks in the reach card are the real blocks', m.reach.flatMap((r) => (r ? [r[0].mults] : [])), m.blocks.filter((b) => b.kernel === 5).map((b) => total(b, 'mults')), 0);

// Claims in the text that rest on measured times.
const cost = m.blocks.map((b) => total(b, 'mults'));
same('block 17 counts about twice block 1 and is not slower', [+(cost[16] / cost[0] > 2), +(m.ms[17] <= m.ms[1])], [1, 1], 0);
same('two 3x3 blocks take more work and time than one 5x5', m.reach.flatMap((r) => (r ? [+(r[2].mults > r[0].mults), +(r[2].ms > r[0].ms)] : [])), m.reach.flatMap((r) => (r ? [1, 1] : [])), 0);
same('the last layer multiplies more than any block', [+(m.ends[1].mults > Math.max(...cost))], [1], 0);

const kept = { ring: { 3: [0, 0], 5: [0, 0], all: 0 }, shortcut: { 3: [0, 0], 5: [0, 0], all: 0 } };
for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  same(`${id}: first layer`, pick(net.first.maps, 112), p.get('ref.first').data, 1e-3);
  checkBlocks(id, p, net.blocks, m.inner);
  sameRest(`${id}: last layer, the maps that are not drawn`, rest(net.blocks[16].result, net.last.line, net.last.raw, 7), p.get('ref.last').data);
  same(`${id}: averages`, net.last.averages, p.get('ref.averages').data, 1e-3);
  checkEnd(id, p, 49);
  for (const mode in kept)
    p.meta.off[mode].forEach((r, i) => {
      if (!r) return;
      const ok = r.best[0] === p.meta.classes[0];
      if (i === 17) return (kept[mode].all += ok);
      const v = kept[mode][m.blocks[i].kernel];
      v[0] += ok;
      v[1]++;
    });
}
const flat = (k) => ['ring', 'shortcut'].flatMap((x) => [...k[x]['3'], ...k[x]['5'], k[x].all]);
same('kept answers', flat(kept), flat(m.kept), 0);
finish();
