// node check.mjs : the sums the page shows, against values saved from PyTorch, for every photo.
import { checkBlocks, checkEnd, finish, loader, rest, same, sameRest } from '../mobilenet-v3/shared/checks.mjs';
import { EVERY, FUSED, SMALL, buildNet, countOf, stepsOf, sumOf, wholes } from './data.ts';

const load = loader('efficientnetv2');
const model = load('model');
const m = model.meta;
const pair = (c) => [c.weights, c.mults];
for (const kind of ['fused', 'split']) same(`counted steps of all 40 blocks as ${kind}`, m.blocks.flatMap((b) => pair(sumOf(stepsOf(b, kind)))), m.blocks.flatMap((b) => pair(countOf(b, kind))), 0);
const w = wholes(m);
same('blocks and ends make the whole network', pair(sumOf([w.mixed, ...m.ends])), pair(m.whole), 0);
same('fused first, then split', m.blocks.map((b) => +b.fused), m.blocks.map((_, i) => +(i < FUSED)), 0);
// Claims in the text that rest on measured times.
same('every early shape trains faster fused', m.steps.slice(0, FUSED).map(([f, s]) => +(f < s)), m.steps.slice(0, FUSED).map(() => 1), 0);
same('of the later blocks, only 11 and 26 train faster fused', m.steps.flatMap(([f, s], i) => (i >= FUSED && f < s ? [i + 1] : [])), [11, 26], 0);
same('the mix trains fastest', [+(w.mixed.ms < w.fused.ms && w.mixed.ms < w.split.ms)], [1], 0);

const kept = { skip: [0, 0, 0], open: [0, 0, 0] };
for (const { id } of m.photos) {
  const p = load(id);
  const net = buildNet(model, p);
  const flat = (f) => net.fused.flatMap(f);
  // The exporter saved spots × maps, the page keeps maps × spots.
  const turn = (maps) => Array.from(maps[0], (_, s) => maps.map((x) => x[s])).flat();
  same(`${id}: first layer`, turn(net.first.values), p.get('ref.first').data, 2e-3);
  same(`${id}: fused 3x3 with batch norm, all spots`, flat((b) => turn(b.sums.map((s, r) => s.map((v) => v * b.line.slope[r] + b.line.shift[r])))), flat((b) => [...p.get(`ref.b${b.index}.raw`).data]), 3e-3);
  same(`${id}: fused blocks, narrowed`, flat((b) => turn(b.change)), flat((b) => [...p.get(`ref.b${b.index}.change`).data]), 3e-3);
  same(`${id}: fused blocks, with their shortcuts`, flat((b) => turn(b.sent)), flat((b) => [...p.get(`ref.b${b.index}.out`).data]), 3e-3);
  // The pictures have 8 bits. Compared after averaging down to 4 × 4, relative to the strongest value.
  const k = SMALL / 4;
  const down = (x) => Array.from({ length: 16 }, (_, c) => { let t = 0; for (let i = 0; i < k * k; i++) t += x[(Math.floor(c / 4) * k + Math.floor(i / k)) * SMALL + (c % 4) * k + (i % k)]; return t / k / k; });
  const top = (b) => Math.max(...b.pics.flatMap((x) => [...x].map(Math.abs)));
  same(`${id}: pictures of the early maps`, flat((b) => b.pics.flatMap((x) => down(x).map((v) => v / top(b)))), flat((b) => [...p.get(`ref.b${b.index}.outmap`).data].map((v) => v / top(b))), 5e-3);
  checkBlocks(id, p, net.split, m.inner, 4);
  sameRest(`${id}: last layer, the maps that are not drawn`, rest(net.split.at(-1).result, net.last.line, net.last.raw, 12, 4), p.get('ref.last').data);
  same(`${id}: averages`, net.last.averages, p.get('ref.averages').data, 1e-3);
  checkEnd(id, p, 144);
  for (const mode in kept)
    p.meta.off[mode].forEach((r, i) => {
      if (!r) return;
      const ok = r.best[0] === p.meta.classes[0];
      if (i === EVERY) return (kept[mode][2] += ok);
      kept[mode][0] += ok;
      kept[mode][1]++;
    });
}
same('kept answers', Object.values(kept).flat(), Object.values(m.kept).flat(), 0);
finish();
