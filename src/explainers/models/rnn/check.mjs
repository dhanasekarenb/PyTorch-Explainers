// The browser maths against values saved from PyTorch. Run: node src/explainers/models/rnn/check.mjs
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { softmax } from '../../engine/math.ts';
import { cleanText, moved, pushes, rnnStep, runRnn, slope, swaps, weights } from './rnn.ts';

const u = (x) => new URL(`../../../../public/explainers-data/rnn/model.${x}`, import.meta.url);
const b = readFileSync(u('bin'));
const p = readPack(JSON.parse(readFileSync(u('json'), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const ref = (n) => p.get(`ref.${n}`).data;
let failed = 0;
const ok = (name, good, note = '') => {
  if (!good) failed++;
  console.log(good ? 'ok  ' : 'FAIL', name, note);
};
const same = (name, a, c, tol = 1e-4) => {
  let worst = a.length === c.length && a.length > 0 ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  ok(name, worst <= tol, `${a.length} values, largest difference ${worst.toExponential(1)}`);
};

const steps = runRnn(p, p.meta.refText);
const n = steps.length;
same('memory after every letter', steps.flatMap((s) => [...s.h]), ref('h'));
same('scores for the next letter', steps.flatMap((s) => [...s.logits]), ref('logits'));
const { bias } = weights(p);
same('letter + memory + bias, then tanh, is the new memory', steps.flatMap((s) => [...s.h].map((_, k) => Math.tanh(s.fromLetter[k] + s.fromMemory[k] + bias[k]))), ref('h'));

// Rows are the step now, columns the earlier step, as in rnn.py.
const table = (f) => {
  const t = new Float64Array(n * n);
  for (let at = 0; at < n; at++) f(at).forEach((v, i) => (t[at * n + i] = v));
  return t;
};
same('letter effect on the guess, every pair', table((at) => swaps(p, steps, at).guess), ref('swap_p'));
same('letter effect on the memory, every pair', table((at) => swaps(p, steps, at).memory), ref('swap_h'));
same('push sizes against autograd, every pair', table((at) => pushes(p, steps, at)), ref('gain'));
same('one whole slope matrix against autograd', slope(p, steps, n - 5, n - 1), ref('jacobian'));
ok('the reference is not all zeros', ref('gain').some((v) => v > 0.1 && v < 0.9) && ref('swap_p').some((v) => v > 0.1));

// The saved memories of a swapped text are what a fresh read of that text gives.
const fresh = runRnn(p, 'rexurn the ').at(-1);
same('a swapped letter equals reading the changed text', swaps(p, steps, n - 1).states[3][p.meta.chars.indexOf('x')], fresh.h, 1e-6);
ok('swapping changes the guess', moved(softmax(fresh.logits), softmax(steps.at(-1).logits)) > 0);
// Building on a shorter text gives the same answer as starting cold.
const again = readPack(JSON.parse(readFileSync(u('json'), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
swaps(p, runRnn(p, 'the d'), 5);
same('kept results equal fresh ones', swaps(p, runRnn(p, 'the default'), 11).guess, swaps(again, runRnn(again, 'the default'), 11).guess, 1e-12);

ok('empty text is the start mark only', runRnn(p, '').length === 1 && swaps(p, runRnn(p, ''), 0).guess.every((v) => v === 0));
ok('unknown characters are dropped', cleanText(p.meta, 'A1b\n#C') === 'abc');
ok('memory starts at 0', rnnStep(p, 'a').hPrev.every((v) => v === 0));
const t0 = performance.now();
const long = runRnn(p, 'if the file does not exist, it');
swaps(p, long, long.length - 1);
console.log(`     30 letters, every swap: ${Math.round(performance.now() - t0)} ms`);
if (process.argv[2]) for (const t of process.argv.slice(2)) {
  const s = runRnn(p, t), at = s.length - 1, f = (a) => [...a].map((v) => v.toFixed(2)).join(' ');
  console.log(`\n${t}|\nguess ${f(swaps(p, s, at).guess)}\npush  ${f(pushes(p, s, at))}\n`, [...softmax(s[at].logits)].map((v, i) => [v, p.meta.chars[i]]).sort((a, c) => c[0] - a[0]).slice(0, 5).map(([v, c]) => `${JSON.stringify(c)} ${(v * 100).toFixed(0)}`).join('  '));
}
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
