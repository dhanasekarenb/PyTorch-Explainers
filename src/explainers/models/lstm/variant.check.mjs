// The experiment's maths. Run: node src/explainers/models/lstm/variant.check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { runLstm } from '../../engine/lstm.ts';
import { runChanged, probsOf, scoreRun } from './variant.ts';
const u = (x) => new URL(`../../../../public/explainers-data/lstm/model.${x}`, import.meta.url);
const b = readFileSync(u('bin'));
const p = readPack(JSON.parse(readFileSync(u('json'), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
let bad = 0;
const ok = (n, v) => { if (!v) bad++; console.log(v ? 'ok  ' : 'FAIL', n); };
const eq = (a, c) => a.length === c.length && a.every((s, i) => ['h', 'c', 'logits', 'forget'].every((k) => s[k].every((v, j) => v === c[i][k][j])));
const text = 'return the number of';
const n = runLstm(p, text);
ok('no change equals the engine exactly', eq(runChanged(p, text, {}), n));
ok('wiping at the start changes nothing', eq(runChanged(p, text, { wipeAt: 0 }), n));
const f0 = runChanged(p, text, { forget: 0 });
ok('gate at 0: memory is only what was just written', f0.every((s) => s.c.every((v, k) => Math.abs(v - s.input[k] * s.candidate[k]) < 1e-6)));
const f1 = runChanged(p, text, { forget: 1 });
ok('gate at 1: all old memory stays', f1.every((s) => s.c.every((v, k) => Math.abs(v - s.cPrev[k] - s.input[k] * s.candidate[k]) < 1e-6)));
ok('each step starts from the changed memory', f1.every((s, i) => i === 0 || s.cPrev === f1[i - 1].c));
const w = runChanged(p, text, { wipeAt: 7 });
ok('wipe: same before, empty at the letter', eq(w.slice(0, 7), n.slice(0, 7)) && w[7].cPrev.every((v) => v === 0) && w[7].hPrev.every((v) => v === 0));
if (process.argv[2]) for (const t of process.argv.slice(2)) {
  console.log(`\n${t}|`);
  for (const [k, c] of Object.entries({ normal: {}, f0: { forget: 0 }, f1: { forget: 1 }, wipe: { wipeAt: t.length } })) {
    const s = runChanged(p, t, c); const pr = probsOf(s.at(-1));
    const r = scoreRun(p.meta, s);
    console.log(k.padEnd(7), [...pr].map((v, i) => [v, p.meta.chars[i]]).sort((a, c) => c[0] - a[0]).slice(0, 5).map(([v, c]) => `${JSON.stringify(c)} ${(v * 100).toFixed(0)}`).join('  '), ` ${r.right}/${r.of} peak ${r.peak.toFixed(1)}`);
  }
}
process.exit(bad ? 1 : 0);
