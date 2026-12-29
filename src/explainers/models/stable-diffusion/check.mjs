// The shapes and counts of Stable Diffusion's page. No values exist to check: the model was not run. Run: node src/explainers/models/stable-diffusion/check.mjs
import { readFileSync } from 'node:fs';
import { groups, partCount, plan, product, sumOf, unetTiles } from './model.ts';

const m = JSON.parse(readFileSync(new URL('../../../../public/explainers-data/stable-diffusion/model.json', import.meta.url), 'utf8')).meta;
let failed = 0;
const ok = (name, good) => {
  if (!good) failed++;
  console.log(`${good ? 'ok  ' : 'FAIL'} ${name}`);
};
const tiles = unetTiles(m);
const all = [...tiles, ...m.vae.tiles];
const parts = [...all.flatMap((t) => t.parts), ...m.unet.time.parts, ...m.text.layer, ...m.text.tables, ...m.text.last];
ok(`counts of ${parts.length} layers follow from their weight shapes`, parts.every((p) => partCount(p) === p.count));
ok(`counts of ${all.length} parts are the sums of their layers, also in groups`, all.every((t) => sumOf(t.parts) === t.count && groups(t).reduce((a, [, n]) => a + n, 0) === t.count));
ok(`U-Net: ${m.unet.count}`, tiles.reduce((a, t) => a + t.count, 0) + m.unet.time.count === m.unet.count && sumOf(m.unet.time.parts) === m.unet.time.count);
ok(`decoder: ${m.vae.decoder}`, m.vae.tiles.reduce((a, t) => a + t.count, 0) === m.vae.decoder);
ok(`text encoder: ${m.text.count}`, m.text.layers * m.text.layerCount + sumOf(m.text.tables) + sumOf(m.text.last) === m.text.count && sumOf(m.text.layer) === m.text.layerCount);
const same = (a, b) => a.join() === b.join();
const way = [m.unet.conv_in, ...m.unet.down.flat(), ...m.unet.mid, ...m.unet.up.flat(), m.unet.out];
ok('each part of the U-Net takes what the part before gives, plus the bridge', way.every((t, i) => !i || same(t.in, [way[i - 1].out[0] + (t.skipShape?.[0] ?? 0), ...way[i - 1].out.slice(1)])));
ok('each part of the decoder takes what the part before gives', m.vae.tiles.every((t, i) => !i || same(t.in, m.vae.tiles[i - 1].out)));
const byId = new Map(tiles.map((t) => [t.id, t]));
const over = tiles.filter((t) => t.skip);
ok('12 bridges, each used once, with the right shape', over.length === 12 && new Set(over.map((t) => t.skip)).size === 12 && over.every((t) => same(byId.get(t.skip).out, t.skipShape)));
ok('16 attention parts, and all of them read 768 numbers per word piece', tiles.filter((t) => t.kind === 'attn').length === 16 && tiles.filter((t) => t.kind === 'attn').every((t) => t.parts.find((p) => p.name.endsWith('attn2.to_k')).weight[1] === 768));
ok('sizes: 4 × 64 × 64 in, 4 × 64 × 64 out, 3 × 512 × 512 at the end', same(way[0].in, [4, 64, 64]) && same(way.at(-1).out, [4, 64, 64]) && same(m.vae.tiles.at(-1).out, [3, 512, 512]) && product([3, 512, 512]) / product([4, 64, 64]) === 48);
const mine = plan(m.scheduler);
const worst = Math.max(...mine.map((v, i) => Math.abs(v - m.scheduler.kept[i])));
ok(`noise plan of ${mine.length} steps against diffusers, largest difference ${worst.toExponential(1)}`, mine.length === 1000 && worst < 2e-6);
ok('50 steps make 51 calls', m.scheduler.steps.length === 51);
ok('sentences: 77 pieces each, inside the table', m.prompts.every((p) => p.ids.length === 77 && p.ids.every((i) => i >= 0 && i < m.text.tables[0].weight[0])));
console.log(failed ? `${failed} failed` : 'All shapes and counts agree.');
process.exit(failed ? 1 : 0);
