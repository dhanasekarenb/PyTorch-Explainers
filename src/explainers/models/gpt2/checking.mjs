// Shared by the checks of the text models.
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';

export function load(path) {
  const at = (e) => readFileSync(new URL(`../../../../public/explainers-data/${path}.${e}`, import.meta.url));
  const b = at('bin');
  return readPack(JSON.parse(at('json')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
}
export function checker() {
  let failed = 0;
  const say = (ok, text) => {
    if (!ok) failed++;
    console.log(ok ? 'ok  ' : 'FAIL', text);
  };
  return {
    say,
    /** `a` may be a list of arrays that follow each other in `ref`. */
    same(name, a, ref, tol) {
      const parts = Array.isArray(a) ? a : [a];
      const count = parts.reduce((n, p) => n + p.length, 0);
      let worst = count === ref.length && count ? 0 : Infinity;
      let o = 0;
      for (const p of parts) for (const v of p) worst = Math.max(worst, Number.isFinite(v) ? Math.abs(v - ref[o++]) : Infinity);
      say(worst <= tol, `${name}: ${count} values, largest difference ${worst.toExponential(1)}`);
    },
    done() {
      console.log(failed ? `\n${failed} failed` : '\nAll match PyTorch.');
      process.exit(failed ? 1 : 0);
    },
  };
}
