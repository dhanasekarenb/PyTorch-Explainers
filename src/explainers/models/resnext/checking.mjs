// Helpers for the checks of ResNeXt, Wide ResNet and RegNet: load saved packs, compare lists of numbers.
import { readFileSync } from 'node:fs';
import { readPack } from '../../engine/pack.ts';
import { add, mean } from './shared.ts';

/** The cells of a map that the exporter kept: every fifth of a 7 by 7 grid. */
export const cells = (side) => Array.from({ length: 10 }, (_, i) => Math.floor((i * 5) / 7) * (side / 7) * side + ((i * 5) % 7) * (side / 7));

export function checker(folder) {
  const root = new URL(`../../../../public/explainers-data/${folder}/`, import.meta.url);
  let failed = 0;
  return {
    load(p) {
      const b = readFileSync(new URL(`${p}.bin`, root));
      return readPack(JSON.parse(readFileSync(new URL(`${p}.json`, root), 'utf8')), b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
    },
    same(name, a, b, tol) {
      let worst = a.length === b.length && a.length > 0 ? 0 : Infinity;
      for (let i = 0; i < a.length; i++) worst = Math.max(worst, Number.isFinite(a[i]) ? Math.abs(a[i] - b[i]) : Infinity);
      const ok = worst <= tol;
      if (!ok) failed++;
      console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}: ${a.length} values${a.length === b.length ? '' : ` against ${b.length}`}, largest difference ${worst.toExponential(1)}`);
    },
    done() {
      console.log(failed ? `${failed} failed` : 'All match PyTorch.');
      process.exit(failed ? 1 : 0);
    },
  };
}
/** The last averages, the class sums and softmax: the same on all three pages. */
export function checkEnds(same, id, p, averages) {
  const { why, expSum, probs } = p.meta;
  same(`${id}: last averages`, averages, [...p.get('ref.averages').data], 1e-3);
  same(`${id}: averages in the class sums`, why.flatMap((_, j) => Array.from({ length: 10 }, (_, i) => mean(p.get(`why${j}`).data.slice(i * 49, i * 49 + 49)))), why.flatMap((w) => w.average), 1e-3);
  same(`${id}: class scores add up`, why.map((w) => add(w.average.map((v, i) => v * w.weight[i])) + w.rest + w.bias), why.map((w) => w.score), 1e-3);
  same(`${id}: softmax`, why.map((w) => Math.exp(w.score) / expSum), probs, 1e-5);
}
