// The browser maths against values saved from PyTorch. Run: node <this file>
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { best, decode, encode, tokenize, write } from './engine.ts';

const at = (e) => readFileSync(new URL(`../../../../public/explainers-data/transformer/model.${e}`, import.meta.url));
const b = at('bin');
const pack = readPack(JSON.parse(at('json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
const m = pack.meta;
let failed = 0;
const say = (ok, text) => {
  if (!ok) failed++;
  console.log(ok ? 'ok  ' : 'FAIL', text);
};
const same = (name, a, ref, tol = 1e-4) => {
  const c = pack.get(ref).data;
  let worst = a.length === c.length && a.length ? 0 : Infinity;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - c[i]) : Infinity);
  say(worst <= tol, `${name}: ${a.length} values, largest difference ${worst.toExponential(1)}`);
};

const enc = encode(pack, tokenize(m, m.refText).ids);
const dec = decode(pack, enc, [m.edge, ...m.refAnswer.slice(0, -1)]);
enc.blocks.forEach((l, i) => {
  same(`encoder block ${i + 1} self-attention`, l.self.attn, `ref.enc${i}`);
  same(`encoder block ${i + 1} output`, l.mlp.out, `ref.encOut${i}`);
});
same('encoder output', enc.memory, 'ref.memory');
dec.blocks.forEach((l, i) => {
  same(`decoder block ${i + 1} masked self-attention`, l.self.attn, `ref.self${i}`);
  same(`decoder block ${i + 1} cross-attention`, l.cross.attn, `ref.cross${i}`);
  same(`decoder block ${i + 1} output`, l.mlp.out, `ref.decOut${i}`);
});
same('scores', dec.logits, 'ref.logits', 5e-4);

const all = Object.entries(m.answers);
const equal = all.filter(([text, ids]) => write(pack, encode(pack, tokenize(m, text).ids), [], best).join() === ids.join());
say(equal.length === all.length, `whole answers written token by token: ${equal.length} of ${all.length} equal PyTorch's`);

// The mask at work: earlier rows do not change when later tokens are added.
const short = decode(pack, enc, dec.ids.slice(0, 5));
const drift = Math.max(...short.logits.map((v, i) => Math.abs(v - dec.logits[i])));
say(drift < 1e-6, `later tokens never change earlier rows, largest difference ${drift.toExponential(1)}`);
const none = tokenize(m, 'hello, 5 worlds!');
say(none.unknown.join() === 'hello,worlds,!' && none.ids.length === 2, 'unknown words are reported and left out');
console.log(failed ? `${failed} failed` : 'All match PyTorch.');
process.exit(failed ? 1 : 0);
