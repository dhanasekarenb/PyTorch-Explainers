// The browser engine and the experiment against PyTorch. Run: node src/explainers/models/gru/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { softmax } from '../../engine/math.ts';
import { cleanText, countRight, runGru, sumFor } from './gru.ts';

const u = (x) => new URL(`../../../../public/explainers-data/${x}`, import.meta.url);
const b = readFileSync(u('gru/model.bin'));
const p = readPack(JSON.parse(readFileSync(u('gru/model.json'), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
let failed = 0;
const ok = (name, good, note = '') => {
  if (!good) failed++;
  console.log(`${good ? 'ok  ' : 'FAIL'} ${name}${note}`);
};
const same = (name, a, c, tol = 1e-4) => {
  let worst = a.length === c.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  ok(name, worst <= tol, `: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};
const { meta } = p;
const flat = (steps, k) => steps.flatMap((s) => [...s[k]]);

// The normal model, and nn.GRU itself with one gate held open or shut.
const HOLDS = { '': {}, 'update0.': { update: 0 }, 'update1.': { update: 1 }, 'reset0.': { reset: 0 }, 'reset1.': { reset: 1 } };
for (const [key, hold] of Object.entries(HOLDS)) {
  const steps = runGru(p, meta.refText, hold);
  same(`${key || 'normal.'} memory`, flat(steps, 'h'), p.get(`ref.${key}h`).data);
  same(`${key || 'normal.'} scores`, flat(steps, 'logits'), p.get(`ref.${key}logits`).data);
}

// The sums the cards show add up to the values on the board.
const steps = runGru(p, 'return the number of');
const got = { reset: [], update: [], mixed: [], idea: [] };
const want = { reset: [], update: [], mixed: [], idea: [] };
const sig = (x) => 1 / (1 + Math.exp(-x));
for (const s of steps)
  for (let k = 0; k < meta.hidden; k++) {
    const [r, z, n] = [0, 1, 2].map((slot) => sumFor(p, s, slot, k));
    got.reset.push(sig(r.letter + r.memory));
    got.update.push(sig(z.letter + z.memory));
    got.mixed.push(n.memory);
    got.idea.push(Math.tanh(n.letter + s.reset[k] * n.memory));
    for (const name in want) want[name].push(s[name][k]);
  }
for (const name in got) same(`card sum: ${name}`, got[name], want[name], 1e-5);
ok('every new memory lies between the old one and the new idea', steps.every((s) => s.h.every((v, k) => v >= Math.min(s.hPrev[k], s.idea[k]) - 1e-6 && v <= Math.max(s.hPrev[k], s.idea[k]) + 1e-6)));
ok('update gate held at 1: the memory stays empty', runGru(p, 'the text', { update: 1 }).every((s) => s.h.every((v) => v === 0)));
ok('update gate held at 0: the memory is the new idea', runGru(p, 'the text', { update: 0 }).every((s) => s.h.every((v, k) => v === s.idea[k])));
ok('unknown characters are dropped', cleanText(meta, 'A1b\n!') === 'ab' && runGru(p, '').length === 1);
ok('chances add up to 1', Math.abs(softmax(steps.at(-1).logits, 0.2).reduce((a, v) => a + v, 0) - 1) < 1e-5);

const { hidden: H, embed: E } = meta;
const v = meta.chars.length;
const lstm = JSON.parse(readFileSync(u('lstm/model.json'), 'utf8')).meta;
const cell = (parts) => parts * (H * E + H * H + 2 * H);
ok('weight counts are 3 and 4 equal blocks', meta.params === v * E + cell(3) + H * v + v && lstm.params === v * E + cell(4) + H * v + v, `: GRU ${meta.params}, LSTM ${lstm.params}`);
ok('same letters, sizes and test text as the LSTM', ['chars', 'embed', 'hidden', 'trainChars', 'valChars'].every((k) => lstm[k] === meta[k]));

for (const t of process.argv.slice(2)) {
  console.log(`\n${t}|`);
  for (const [k, hold] of Object.entries(HOLDS)) {
    const s = runGru(p, t, hold);
    const r = countRight(meta, s);
    const best = [...softmax(s.at(-1).logits)].map((q, i) => [q, meta.chars[i]]).sort((a, c) => c[0] - a[0]).slice(0, 4);
    const avg = (n) => (s.flatMap((x) => [...x[n]]).reduce((a, q) => a + q, 0) / s.length / H).toFixed(2);
    console.log((k || 'normal').padEnd(9), best.map(([q, c]) => `${JSON.stringify(c)} ${(q * 100).toFixed(0)}`).join('  '), ` ${r.right}/${r.of}  z ${avg('update')} r ${avg('reset')}`);
  }
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
